"""Drive the existing ResiHP control plane with committed Qwen sample progress."""

import json
import math
import os
import time
from dataclasses import asdict

import torch

from .control import ConsistentStop, ControlPlane
from .eval_contract import RUN_ENV
from .memory import common_device_runtime, estimate_memory, qwen_memory_budget
from .observe import Events, timed
from .plan import build_plan, InfeasiblePlan
from .planner.pp import peak_in_flight
from .recovery import initial_run


def placement(log, plan, run):
    estimate = None
    if run and run.runtime.micro_batches:
        rt, stage, c = run.runtime, run.stage, plan.config
        count = len(rt.micro_batches)
        estimate = estimate_memory(
            c,
            tp_degree=stage.tp_size,
            stage_layers=len(stage.layer_ids),
            micro_batches=count,
            sequence_length=c.seq,
            vocab_size=c.vocab,
            in_flight_micro_batches=peak_in_flight(
                count, stage_index=rt.stage_index, num_stages=rt.num_stages
            ),
            first=stage.is_first,
            last=stage.is_last,
        )
    input_batches = {s.tp_members[0]: [] for s in plan.stages if s.layer_range[0] == 0}
    for p in plan.placements:
        if p.executor_ranks[0] in input_batches:
            input_batches[p.executor_ranks[0]].append(p.micro_batch)
    log.write(
        "placement",
        active=list(plan.active_ranks),
        input_batches=input_batches,
        surviving=list(plan.live_ranks),
        idle=sorted(set(plan.live_ranks) - set(plan.active_ranks)),
        torch_rank=plan.live_ranks.index(log.rank),
        estimated_bytes=dict(asdict(estimate), total=estimate.total) if estimate else None,
        stages=[asdict(stage) for stage in plan.stages],
        layout_hash=plan.digest,
    )


def train(loaded, path, device):
    from .qwen_state import commit_progress
    from .train import runtime_identity, terminate_worker
    from .eval import ATOMIC, check_allocator, read, compare
    from .observe import root

    rank = int(os.environ["RANK"])
    # The killed generation must publish evidence before injection. Only the
    # bounded eight-step replacement can defer worker JSONL until shutdown.
    deferred = (os.environ.get("RESIHP_COMPONENT_STAGE") in ("m3a", "m3b")
                and os.environ.get("RESIHP_ATTEMPT") == "1")
    log = Events(rank, deferred=deferred)
    spans = log.spans
    c = loaded.train
    phase, step = "initialize", 0
    try:
        spec_path = root() / "configs/soft-spec.json"
        expected_ckpt = os.environ.get("RESIHP_METHOD") == "ckpt_restart"
        try:
            spec = read(spec_path)
        except FileNotFoundError:
            if expected_ckpt:
                raise
            spec = {}
        ckpt = spec.get("method") == "ckpt_restart"
        compare("checkpoint launch", expected_ckpt, ckpt)
        components = spec.get("mode") == "ckpt_components"
        m3 = components and spec["stage"] in ("m3a", "m3b")
        restart = ckpt and log.generation == 1
        if m3:
            from pathlib import Path
            from .component_clock import mark
            path = Path(spec["checkpoint_path"])
        if ckpt:
            from . import ckpt_io, ckpt_training
            if restart or m3:
                step = loaded.failures[0].after_iteration
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
        atomic = spec.get("mode") == ATOMIC or components
        if atomic:
            phase = "runtime_validation"
            check_allocator(os.environ)
            for key, value in spec["env"].items():
                compare(f"worker {key}", value, os.environ.get(key))
            if spec.get("_source"):
                for key, value in RUN_ENV.items():
                    compare(f"worker {key}", value, os.environ.get(key))
            for key, leaf in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor")):
                compare(key, f"/tmp/resihp-rank-{rank}/{leaf}", os.environ.get(key))
        if device.type == "cuda":
            properties = torch.cuda.get_device_properties(device)
            actual = dict(
                torch=str(torch.__version__),
                hip=torch.version.hip,
                device_name=properties.name,
                image=os.environ["RESIHP_IMAGE"],
                memory_bytes=properties.total_memory,
            )
            phase = "runtime_validation"
            if not spec.get("_source"):
                compare("runtime", read(root() / "launch.json")["evidence_identity"]["runtime"], actual)
            phase = "initialize"
        else:
            actual = None
        budget = c.memory_budget_bytes
        if m3:
            mark(log, "worker_ready")
        if ckpt:
            log.write("comm_start")
        with timed(spans, "world_init"):
            ctl = ControlPlane.initialize(
                vocab_size=c.vocab, sequence_length=c.seq, memory_budget=budget
            )
        if m3:
            mark(log, "world_ready")
        ctl.phase_observer = lambda name, duration: log.write(
            "recovery_phase", phase=name, duration_s=duration, iteration=step
        )
        if actual is not None:
            phase = "runtime_validation"
            devices = [None] * ctl.world_size
            with timed(spans, "device_check_sync"):
                torch.distributed.all_gather_object(devices, actual, group=ctl.world_group)
            if spec.get("_source"):
                capacity = common_device_runtime(devices, spec["image"])["memory_bytes"]
            else:
                capacity = min(d["memory_bytes"] for d in devices)
            budget = ctl.memory_budget = qwen_memory_budget(
                capacity, int(spec.get("env", {}).get("NU_PREALLOC_VRAM_GB", 0)), budget
            )
            phase = "initialize"
        with timed(spans, "runtime_evidence"):
            log.write(
                "runtime",
                reference_runtime=actual,
                runtime=runtime_identity(),
                local_rank=int(os.environ.get("LOCAL_RANK", 0)),
                capacity_bytes=actual["memory_bytes"] if actual else None,
                memory_budget_bytes=budget,
            )
        if ckpt:
            with timed(spans, "plan_build"):
                plan = ckpt_training.fixed_plan(c, ctl.world_size, step)
            c = plan.config
        else:
            plan = build_plan(
                c, step=0, version=0, sequence_length=c.seq, vocab_size=c.vocab, memory_budget=budget
            )
        if atomic:
            for stage in plan.stages:
                start = (stage.replica_id * c.pp + stage.stage_id) * c.tp
                compare("initial TP placement", list(range(start, start + c.tp)), list(stage.tp_members))
                if spec.get("_source"):
                    compare("initial PP placement", spec["initial_layer_ranges"][stage.stage_id],
                            list(stage.layer_range))
            compare("initial active ranks", list(range(c.world_size)), list(plan.active_ranks))
        with timed(spans, "groups_init"):
            ctl.build_training_groups(plan)
        if m3:
            mark(log, "groups_ready")
        ctl.attach_run(
            ckpt_training.start_run(ctl, plan, device, path, log, restart or m3, components=m3) if ckpt else initial_run(
                plan,
                rank=rank,
                vocab_size=c.vocab,
                sequence_length=c.seq,
                tp_group=ctl.tp_group,
                executor_group=ctl.executor_group,
                gradient_groups=ctl.gradient_groups,
                boundary_groups=ctl.boundary_groups,
                device=device,
            ),
            checkpoint_path=path,
            device=device,
        )
        with timed(spans, "placement_evidence"):
            placement(log, plan, ctl.training_run)
        schedule = {} if restart or components else {e.after_iteration: e for e in loaded.failures}
        failed = ()
        with timed(spans, "ready_evidence"):
            log.write("train_ready", iteration=step)
            if rank == 0:
                ctl.store.set("experiment/train_ready", "1")
        if m3 and not restart:
            # Finish all preload evidence before starting the injection clock.
            torch.distributed.barrier(group=ctl.world_group)
        for step in range(step + 1, c.iterations + 1):
            phase = "training"
            run = ctl.training_run
            if spans is not None:
                evidence_start = time.monotonic_ns()
            if device.type == "cuda" and not (restart and step == plan.step + 1):
                torch.cuda.reset_peak_memory_stats(device)
            log.write("step_start", iteration=step)
            if spans is not None:
                spans[f"start_evidence_{step}"] = [evidence_start, time.monotonic_ns()]
            if m3:
                mark(log, "step_start", step, ctl.store)
            compute_start = time.monotonic_ns()
            loss = ctl.training_step()
            if loss is not None and not math.isfinite(loss):
                raise FloatingPointError("non-finite loss")
            if spans is not None:
                sync_start = time.monotonic_ns()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            compute_end = time.monotonic_ns()
            compute_only_s = (compute_end - compute_start) / 1e9 if run else None
            if spans is not None:
                spans[f"train_{step}"] = [compute_start, sync_start]
                spans[f"device_sync_{step}"] = [sync_start, compute_end]
            phase = "commit"
            # Gate the write using the existing progress collective. No shard can
            # start before rank 0 has checked free space. Keep df out of save_s.
            # Short ckpt trials measure C only at the injection boundary. The
            # contract's nominal interval is not the projected Young–Daly p.
            checkpoint_saved = step in schedule if ckpt else step % c.checkpoint_interval == 0
            slot = None
            if components:
                checkpoint_saved = spec["stage"] == "m2" and step in (4, 5, 6)
            if ckpt and checkpoint_saved:
                directory = root() / "checkpoints" if components else path.parent.parent
                destination = directory / f"iter_{step:07d}" / "index.json"
            if ckpt and checkpoint_saved and rank == 0:
                phase = "disk_space"
                if components:
                    space = ckpt_io.check_space(c, m2=True)
                    slot = ckpt_io.reserve_slot(root(), step)
                else:
                    space = ckpt_io.check_space(c)
                    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=False)
                log.write("disk_space", iteration=step, **space)
            cursor = commit_progress(run, plan, ctl.world_group, spans=spans)
            if cursor != step:
                raise RuntimeError("committed cursor differs from training step")
            save_s = 0.0
            if checkpoint_saved:
                phase = "checkpoint"
                log.write("checkpoint_start", iteration=step)
                if ckpt:
                    io = ckpt_io.save(run, destination, plan, ctl.world_group, rank == 0,
                                      slot=slot, reserved=True)
                    save_s = io["duration_s"]
                    log.write("checkpoint_save", **io)
                    if spec.get("diagnostic") and os.environ.get("RESIHP_VERIFY_CHECKPOINT") == "1":
                        ckpt_io.verify(run, destination, plan)
                else:
                    save_start = time.monotonic_ns()
                    ctl.commit_checkpoint(plan)
                    save_s = (time.monotonic_ns() - save_start) / 1e9
            if spans is not None:
                evidence_start = time.monotonic_ns()
            log.write(
                "commit",
                iteration=step,
                compute_only_s=compute_only_s,
                checkpoint_saved=checkpoint_saved,
                **(dict(commit_wall_ns=time.time_ns(), lr=run.runtime.optimizer.adam.param_groups[0]["lr"],
                        optimizer_step=run.runtime.optimizer.completed) if components else {}),
                save_s=save_s,
                role_active=run is not None,
                loss=loss,
                consumed_samples=cursor * c.batch_size,
                effective_tokens=run.effective_tokens if run else None,
                samples=run.runtime.sample_witnesses if run else [],
                peak_bytes=(
                    torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
                ),
            )
            if m3:
                if not restart:
                    raise RuntimeError("fault missed the requested training step")
                if spans is not None:
                    spans[f"commit_evidence_{step}"] = [evidence_start, time.monotonic_ns()]
                mark(log, "commit", step)
            if slot is not None and step in (4, 5):
                phase = "checkpoint_cleanup"
                log.write("checkpoint_cleanup", **slot.retire())
            event = schedule.get(step)
            if step == c.iterations and rank == 0:
                ctl.store.set("experiment/last_commit", "1")
            if ckpt:
                if event:
                    ckpt_training.inject(ctl, event, log)
                continue
            expected = set(event.failed_ranks) & set(plan.active_ranks) if event else set()
            if event:
                prefix = f"experiment/{event.event_id}"
                if rank == 0:
                    log.write(
                        "fault_start" if expected else "no_active_target",
                        event_id=event.event_id,
                        iteration=step,
                        targets=sorted(expected),
                    )
                    ctl.store.set(
                        prefix + "/request",
                        json.dumps(
                            dict(
                                iteration=step,
                                failed_ranks=list(event.failed_ranks),
                                targets=sorted(expected),
                            )
                        ),
                    )
                ctl.store.get(prefix + "/release")
                if rank in expected:
                    log.write("victim", event_id=event.event_id, iteration=step)
                    terminate_worker()
            phase = "membership"
            observe_start = time.monotonic()
            lost = ctl.observe()
            if expected and rank == 0:
                log.write("recovery_phase", phase="detection", iteration=step,
                          duration_s=time.monotonic() - observe_start)
            if set(lost) != expected:
                raise RuntimeError(
                    f"unexpected membership change: expected {expected}, observed {lost}"
                )
            if lost:
                phase = "recovery"
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                log.write("recovery_entry", iteration=step)
                del run
                plan, failed = ctl.safe_point(c, plan, failed, lost, next_step=step)
                log.generation = plan.version
                run = ctl.training_run
                log.write(
                    "recovery_return",
                    iteration=step,
                    event_id=event.event_id,
                    cursor=run.cursor * c.batch_size if run else None,
                    sources=run.sources if run else {},
                    io_s=run.io_s if run else None,
                    rollback_steps=run.rollback_steps if run else None,
                    replay_s=run.replay_s if run else None,
                    state_digest=ctl.state_digest,
                    peak_bytes=torch.cuda.max_memory_allocated(device)
                    if device.type == "cuda"
                    else None,
                )
                placement(log, plan, run)
            if event and rank == 0:
                ctl.store.set(prefix + "/returned", "1")
        ctl.shutdown()
        log.write("finished", iteration=step)
    except BaseException as exc:
        if isinstance(exc, torch.OutOfMemoryError):
            status = "oom"
        elif phase in ("runtime_validation", "disk_space"):
            status = "blocked"
        elif isinstance(exc, ConsistentStop):
            status = "aborted" if exc.reason.code.startswith("no_") else "failed"
        elif isinstance(exc, InfeasiblePlan):
            status = "estimated_infeasible"
        else:
            status = "failed"
        log.write("error", status=status, iteration=step, phase=phase, error=repr(exc))
        raise
    finally:
        log.flush_deferred()
