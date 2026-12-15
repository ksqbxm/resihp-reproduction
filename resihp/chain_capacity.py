"""Static whole-microbatch weights and CPU replay for the 14B failure chains."""

from collections import Counter, defaultdict
from functools import cache
import json
from pathlib import Path


@cache
def _calibration():
    path = Path(__file__).resolve().parents[1] / "contracts/resihp_chain/calibration.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _pipeline_times_us(stages, counts=None):
    calibration = _calibration()
    comm = calibration["comm"]
    pipelines = defaultdict(list)
    for stage in stages:
        pipelines[stage.replica_id].append(stage)
    for replica, pipeline in pipelines.items():
        pipeline.sort(key=lambda s: s.stage_id)
        costs = []
        for i, stage in enumerate(pipeline):
            tp = str(stage.tp_degree)
            costs.append(sum(
                phase["theta_us_per_layer"][tp] * stage.stage_layers + phase["delta_us"][tp]
                + (phase["delta_F_us"][tp] if i == 0 else 0)
                + (phase["delta_L_us"][tp] if i == len(pipeline) - 1 else 0)
                for phase in calibration["compute"].values()
            ))
        links = 0.0
        for left, right in zip(pipeline, pipeline[1:]):
            kind = "intra" if left.tp_members[0] // 8 == right.tp_members[0] // 8 else "inter"
            links += (comm[f"link_{kind}_us"] +
                      1e6 * comm["boundary_payload_bytes"] / comm[f"p2p_{kind}_bytes_per_s"])
        batches = 128 if counts is None else counts[replica, pipeline[0].stage_id]
        yield replica, sum(costs) + 2 * links + (batches - 1) * max(costs)


def replica_capacities(stages) -> dict[int, int]:
    """Use 128 microbatches per replica for the original static allocation weights."""
    return {replica: round(1e12 / cost) for replica, cost in _pipeline_times_us(stages)}


def predicted_step_s(plan) -> float:
    """Slowest assigned pipeline, excluding DP gradient sync and the optimizer."""
    counts = Counter((p.replica_id, p.stage_id) for p in plan.placements)
    return max(cost for _, cost in _pipeline_times_us(plan.stages, counts)) / 1e6


def replay(case, *, world_size=256, steps=None):
    """Map each draw on the last committed plan, assuming six steps unless supplied."""
    from .chain_contract import events, resolve_fault, train_config
    from .plan import build_plan

    config = train_config(case, world_size=world_size)
    trace = events(case, world_size=world_size)
    if steps is None:
        steps = range(20, 20 + 6 * len(trace), 6)
    previous = build_plan(config, step=0, version=0)
    failed = set()
    for event, step in zip(trace, steps, strict=True):
        mapped = resolve_fault(previous.active_ranks, failed, event["kind"], event["u"])
        failed.update(mapped["failed_ranks"])
        plan = build_plan(config, step=step, version=previous.version + 1,
                          previous=previous, failed_ranks=failed)
        yield {**event, **mapped}, previous, plan
        previous = plan
