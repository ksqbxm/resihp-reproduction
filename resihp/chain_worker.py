"""Measure an uninterrupted Qwen chain, including real discarded 1F1B prefixes."""

from dataclasses import asdict
import json
import math
import os
import statistics
import threading
import time

import torch

from .chain_capacity import predicted_step_s
from .chain_contract import events, plan_layout, rank_mapping, resolve_fault, train_config
from .control import ControlPlane
from .memory import RECOVERY_LIMIT_BYTES, STEADY_LIMIT_BYTES, common_device_runtime, plan_memory
from .observe import Events, root
from .plan import build_plan
from .qwen_state import gather
from .recovery import initial_run
from .recovery_timing import RecoveryClock, totals
from .sample_cache import verify_batch
from .train import terminate_worker


def _commit(ctl, layout, step, gbs, hashes, contribution, clock=None):
    """Commit the optimizer and ordered input evidence together, once per logical update."""
    run = ctl.training_run
    progress = (run.cursor, run.runtime.optimizer.completed, run.effective_tokens) if run else None
    local = run.runtime.sample_witnesses if run else []
    records = dict(zip(ctl.members, gather((progress, local, contribution), ctl.world_group), strict=True))
    if clock:
        clock.mark("commit_collective")
    states = {p for p, _, _ in records.values() if p is not None}
    if len(states) != 1 or next(iter(states))[:2] != (step, step):
        raise RuntimeError("inconsistent committed sample/Adam cursor")
    rows, terms = [], []
    for replica in layout["replicas"]:
        first, last = replica["stages"][0], replica["stages"][-1]
        witnesses = records[first["ranks"][0]][1]
        if len(witnesses) != replica["num_microbatches"]:
            raise RuntimeError("committed witnesses disagree with the actual placement")
        rows.extend(witnesses)
        # Each last-stage TP slot holds its own copy of the DP contribution.
        # Use this slot's value locally so a disagreement stays visible.
        source = ctl.rank if ctl.rank in last["ranks"] else last["ranks"][0]
        terms.append(records[source][2])
    if not all(math.isfinite(t) for t in terms):
        raise FloatingPointError("non-finite loss")
    if clock:
        clock.mark("commit_checks")
    checksum = verify_batch(rows, step, gbs, hashes)
    if clock:
        clock.mark("sample_verify")
    if run:
        run.effective_tokens += sum(row[1] for row in rows)
    return checksum, math.fsum(terms) if contribution is not None else None


def _prefix(run, count, device):
    """Do F/B work only. The next full update will read exactly the same batch."""
    state = (run.cursor, run.runtime.optimizer.completed, run.effective_tokens)
    if state[0] != state[1] or run.runtime.optimizer.grad:
        raise RuntimeError("fault prefix did not start at a completed update")
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        run.runtime.train_step(run.samples.batch(run.cursor), prefix_count=count)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    if state != (run.cursor, run.runtime.optimizer.completed, run.effective_tokens) or run.runtime.optimizer.grad:
        raise RuntimeError("uncommitted prefix modified training progress or left gradients")


def _window(ctl, step, durations, final):
    """Only the protected clock rank chooses when the SOFT window closes."""
    key = f"chain/window/{step}"
    if ctl.rank == 0:
        more = len(durations) < 6 and statistics.pstdev(durations) > .03 * statistics.mean(durations)
        answer = 0 if more else -1 if final else statistics.median(durations)
        ctl.store.set(key, str(answer))
    return float(ctl.store.get(key))


def _cut(ctl, event, step, reference, plan, failed, device, log):
    k, offset = event.fault_index, event.offset
    hit = resolve_fault(plan.active_ranks, failed, event.kind, event.u)
    victims = hit["failed_ranks"]
    signal = []
    timer = threading.Timer(offset * reference, lambda: signal.append(time.perf_counter()))
    start = time.perf_counter()
    timer.start()
    count = 0
    if ctl.training_run is not None:
        count = max(1, int(len(ctl.training_run.runtime.micro_batches) * offset))
        _prefix(ctl.training_run, count, device)
    failed.update(victims)
    key = f"chain/cut/{k}"
    timer.join()
    clock = RecoveryClock(signal[0])
    ready = clock.mark("prefix_drain")
    log.write("chain_fault", fault_index=k, iteration=step, reference_step_s=reference,
              injection_s=signal[0], requested_offset=offset, actual_offset_s=signal[0]-start,
              prefix_microbatches=count, exit_ready_s=ready,
              kind=event.kind, u=event.u, **hit)
    if ctl.rank in victims:
        # Flush the victim's last evidence before the release gate, never between
        # release and real process exit. The agent still reports the actual exit.
        log.write("victim", fault_index=k, iteration=step, phase="awaiting_release")
    clock.mark("fault_log")
    # The last arrival authorizes the cut, never the timer thread. All GPU
    # operations and gradients must drain before any worker can disappear.
    if ctl.store.add(key + "/ready", 1) == ctl.world_size:
        ctl.store.set(key, json.dumps([step-1, plan.active_ranks, victims]))
    clock.controller_log_s = float(ctl.store.get(key + "/release"))
    if ctl.rank in victims:
        terminate_worker()
    clock.mark("injection_wait")
    lost = ctl.observe()
    if sorted(lost) != victims:
        raise RuntimeError(f"expected {victims}, lost {lost}")
    clock.mark("observe_exit")
    previous = plan
    ctl.recovery_mark = clock.mark
    try:
        plan, _ = ctl.safe_point(plan.config, plan, tuple(failed), lost, next_step=step-1)
    finally:
        del ctl.recovery_mark
    log.generation = plan.version
    run = ctl.training_run
    if run and (run.cursor != step-1 or run.runtime.optimizer.completed != step-1
                or run.rollback_steps or run.sources["checkpoint"]):
        raise RuntimeError("peer recovery did not restore the last committed step")
    if not run:
        for name in ("model_rebuild", "optimizer_rebuild", "pipeline_rebuild", "sample_cache_open"):
            clock.parts[name] = 0.
    clock.mark("restored_check")
    log.write("restored", fault_index=k, cursor=run.cursor if run else None,
              sources=run.sources if run else {}, state_digest=ctl.state_digest)
    clock.mark("restored_log")
    if ctl.rank == 0:
        estimates = plan_memory(plan, previous)
        log.write("memory_plan", fault_index=k,
                  steady_bytes=max(m.steady_bytes for m in estimates.values()),
                  recovery_bytes=max(m.recovery_bytes for m in estimates.values()))
    clock.mark("memory_report")
    return plan, clock, hit


def _run(loaded, device, spec, log, hashes):
    c, rank = loaded.train, log.rank
    if [asdict(e) for e in loaded.failures] != spec["faults"]:
        raise ValueError("selection stream differs from the run contract")
    gpu = device.type == "cuda"
    ctl = ControlPlane.initialize(vocab_size=c.vocab, sequence_length=c.seq, memory_budget=c.memory_budget_bytes)
    capacity = None
    if gpu:
        if spec["faults"] != events(spec["case_id"], c.world_size)[:spec.get("prefix_events")]:
            raise ValueError("run events differ from the signed SOFT stream")
        if train_config(spec["case_id"], os.path.dirname(c.cache), world_size=c.world_size,
                        model_name=spec["model_name"], prefix_events=spec.get("prefix_events"),
                        library=spec.get("chain_library")) != c:
            raise ValueError("training options differ from the frozen chain contract")
        for name, value in spec["env"].items():
            if os.environ.get(name) != value:
                raise ValueError(f"chain environment mismatch: {name}")
        properties = torch.cuda.get_device_properties(device)
        actual = dict(torch=str(torch.__version__), hip=torch.version.hip, device_name=properties.name,
                      memory_bytes=properties.total_memory, image=os.environ["RESIHP_IMAGE"])
        capacity = properties.total_memory
        if common_device_runtime(gather(actual, ctl.world_group), spec["image"])["memory_bytes"] < RECOVERY_LIMIT_BYTES:
            raise ValueError("physical capacity below the frozen recovery budget")
    log.write("runtime", memory_bytes=capacity, runtime=actual if gpu else {"device": "cpu"},
              overlap_grad_reduce=False, checkpoint_interval=0, detection_poll_ms=20)
    plan = build_plan(c, step=0, version=0)
    layout = plan_layout(plan)
    mapping = rank_mapping(layout, c.world_size)
    if layout != spec["initial_layout"]:
        raise ValueError("initial v2 layout differs from SOFT")
    ctl.build_training_groups(plan)
    ctl.attach_run(initial_run(plan, rank=rank, vocab_size=c.vocab, sequence_length=c.seq,
                              tp_group=ctl.tp_group, executor_group=ctl.executor_group,
                              gradient_groups=ctl.gradient_groups, boundary_groups=ctl.boundary_groups,
                              device=device), checkpoint_path=None, device=device)
    if gpu:
        torch.cuda.synchronize(device)
    torch.distributed.barrier(group=ctl.world_group)
    log.write("train_ready")
    last = time.perf_counter()
    failed, durations = set(), []
    reference, index, injected = 0., 0, None
    previous_report_s = None
    for step in range(1, c.iterations + 1):
        recovery = None
        if gpu:
            torch.cuda.reset_peak_memory_stats(device)
        if reference > 0:
            event = loaded.failures[index]
            plan, recovery, hit = _cut(ctl, event, step, reference, plan, failed, device, log)
            injected, index, reference = step, index+1, 0.
            durations.clear()
            layout = plan_layout(plan)
            mapping = rank_mapping(layout, c.world_size)
            recovery.mark("layout_prepare")
            if rank == 0:
                log.write("chain_layout", fault_index=index, layout=layout, rank_mapping=mapping,
                          active_ranks=list(plan.active_ranks),
                          idle_ranks=sorted(set(range(c.world_size))-failed-set(plan.active_ranks)),
                          kind=event.kind, u=event.u, **hit, status="ok",
                          predicted_step_s=predicted_step_s(plan), strategy="tp_pp_static_dp")
            compute_start = recovery.mark("layout_report")
        contribution = ctl.training_step()
        if recovery:
            recovery.mark("training_step")
        if gpu:
            torch.cuda.synchronize(device)
        if recovery:
            recovery.mark("step_device_drain")
        batch_hash, loss = _commit(ctl, layout, step, c.batch_size, hashes, contribution, recovery)
        now = recovery.mark("commit_finish") if recovery else time.perf_counter()
        if recovery:
            phases = totals(recovery.parts)
            log.write("chain_recovery", fault_index=index, recovery_start_s=compute_start,
                      recovery_end_s=now, planning_s=phases["decide_s"], breakdown_s=recovery.parts,
                      controller_log_s=recovery.controller_log_s, **phases)
        allocated = reserved = None
        if gpu:
            allocated = torch.cuda.max_memory_allocated(device)
            reserved = torch.cuda.max_memory_reserved(device)
            limit = RECOVERY_LIMIT_BYTES if recovery else STEADY_LIMIT_BYTES
            if allocated > limit:
                raise MemoryError(f"step {step}: allocated {allocated} bytes exceeds {limit}")
        if ctl.training_run is not None:
            log.write("commit", iteration=step, interval_start_s=last, interval_end_s=now,
                      previous_report_s=previous_report_s,
                      active_count=len(plan.active_ranks), idle_count=ctl.world_size-len(plan.active_ranks),
                      learning_rate=ctl.training_run.runtime.optimizer.next_learning_rate(),
                      commit_interval_s=now-last, consumed_samples=step*c.batch_size,
                      sample_start=(step-1)*c.batch_size, samples=ctl.training_run.runtime.sample_witnesses,
                      effective_tokens=ctl.training_run.effective_tokens, adam_step=ctl.training_run.runtime.optimizer.completed,
                      batch_sha256=batch_hash, batch_verified=True, loss=loss, local_loss=contribution,
                      rank_location=mapping[rank], padded_vocab_size=c.vocab, recovery=bool(recovery),
                      skipped=False, peak_allocated_bytes=allocated, peak_reserved_bytes=reserved)
        elif gpu:
            log.write("idle_memory", iteration=step, peak_allocated_bytes=allocated, peak_reserved_bytes=reserved)
        # These writes follow the commit boundary and fall in the next interval.
        # Retain both tails that enter SOFT's two aftershock measurements.
        previous_report_s = (time.perf_counter() - now
                             if injected is not None and step - injected in (0, 1) else None)
        if step <= 20:
            durations.append(now-last)
            if step == 20:
                log.write("chain_t0_verified", steps=20, samples=20*c.batch_size)
                reference = _window(ctl, step, durations[3:], not loaded.failures)
        elif step >= injected + 3:
            durations.append(now-last)
            if len(durations) >= 3:
                reference = _window(ctl, step, durations, index == len(loaded.failures))
        last = now
        if reference < 0:
            break
    else:
        raise RuntimeError("chain ended before closing the final measurement window")
    if rank == 0:
        ctl.store.set("chain/done", str(step))
    ctl.store.get("chain/finish")
    ctl.shutdown()
    log.write("finished", iteration=step)


def train(loaded, device):
    log = Events(int(os.environ["RANK"]))
    try:
        spec = json.loads((root() / "spec.json").read_bytes())
        receipt = json.loads((root() / "measurements/shared_samples.json").read_bytes())
        _run(loaded, device, spec, log, receipt["batch_sha256"])
    except BaseException as exc:
        log.write("error", status="oom" if isinstance(exc, (MemoryError, torch.OutOfMemoryError)) else "failed",
                  message=repr(exc))
        raise
    finally:
        log.close()
