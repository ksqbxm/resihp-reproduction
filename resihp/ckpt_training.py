"""Fixed TP/PP training on fresh processes. Physical IDs are kept by the launcher."""

from dataclasses import replace
import json
import time

from .plan import ExecutionPlan, StagePlan, assert_invariants
from .planner.dp import DPPlacement


def fixed_plan(config, world_size, step):
    """Use a dense logical world within each attempt, without routing state."""
    dp, remainder = divmod(world_size, config.tp * config.pp)
    if remainder or not 1 <= dp <= config.dp or config.batch_size % dp or config.micro_batch_size != 1:
        raise ValueError("invalid checkpoint replica count")
    c = replace(config, dp=dp)
    stages, placements = [], []
    count = c.batch_size // dp
    for replica in range(dp):
        pipeline = []
        for i, layers in enumerate(c.initial_layer_ranges):
            start = (replica * c.pp + i) * c.tp
            members = tuple(range(start, start + c.tp))
            pipeline.append(StagePlan(replica, i, c.tp, members, tuple(layers)))
        stages.extend(pipeline)
        for mb in range(replica * count, (replica + 1) * count):
            placements.extend(DPPlacement(mb, s.stage_id, replica, s.tp_members) for s in pipeline)
    plan = ExecutionPlan(0, step, c, (), tuple(range(world_size)), tuple(stages), tuple(placements), ())
    assert_invariants(plan)
    return plan


def start_run(ctl, plan, device, path, log, restart, *, components=False):
    from . import ckpt_io
    from .qwen_state import Run, commit_progress
    import torch

    log.write("model_start")
    spans = getattr(log, "spans", None)
    run = Run.build(plan, log.rank, ctl.tp_group, ctl.executor_group, ctl.boundary_groups,
                    device, gradient_groups=ctl.gradient_groups, initialize=not restart, spans=spans)
    if restart:
        log.write("load_start")
        if components:
            from .component_clock import mark
            mark(log, "load_start")
        io = ckpt_io.load(run, path, plan, ctl.world_group, device, spans=spans)
        if components:
            mark(log, "load_done")
            if run.cursor != plan.step:
                raise RuntimeError("component measurements require the M2 step-6 checkpoint")
        log.write("checkpoint_load", **io)
        # Replay never advances the verified high-water mark or re-arms the fault.
        first = run.cursor
        start = time.monotonic()
        for i in range(first + 1, plan.step + 1):
            loss = run.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if commit_progress(run, plan, ctl.world_group) != i:
                raise RuntimeError("replay cursor mismatch")
            log.write("replay", iteration=i, samples=run.runtime.sample_witnesses, loss=loss)
        log.write("restored", iteration=run.cursor, effective_tokens=run.effective_tokens,
                  rollback_steps=plan.step - first, replay_s=time.monotonic() - start if first < plan.step else 0.)
    return run


def inject(ctl, event, log):
    """Stop at the injected boundary. The parent reaps the victim, then all peers."""
    from .train import terminate_worker

    prefix = f"experiment/{event.event_id}"
    targets = list(event.failed_ranks)
    # Every worker must have logged the boundary commit before the supervisor
    # can terminate it. Reuse the injection store, outside both timed intervals.
    if log.rank == 0:
        if ctl.world_size > 1:
            ctl.store.wait([f"{prefix}/committed/{r}" for r in range(1, ctl.world_size)])
        log.write("fault_start", iteration=event.after_iteration, event_id=event.event_id, targets=targets)
        ctl.store.set(prefix + "/request", json.dumps(dict(
            iteration=event.after_iteration, failed_ranks=targets, targets=targets)))
    else:
        ctl.store.set(f"{prefix}/committed/{log.rank}", "1")
    ctl.store.get(prefix + "/release")
    if log.rank in targets:
        log.write("victim", iteration=event.after_iteration, event_id=event.event_id)
        terminate_worker()
    # No worker may enter the next collective on this failed generation.
    ctl.store.get(prefix + "/terminated")
    raise RuntimeError("failed attempt was allowed to continue")
