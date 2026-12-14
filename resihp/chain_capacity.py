"""Static whole-microbatch weights and CPU replay for the 14B failure chains."""

from collections import defaultdict
from functools import cache
import json
from pathlib import Path


@cache
def _calibration():
    path = Path(__file__).resolve().parents[1] / "contracts/resihp_chain/calibration.json"
    return json.loads(path.read_text(encoding="utf-8"))


def replica_capacities(stages) -> dict[int, int]:
    """Predict each replica's speed at the original 128 microbatches per step.

    Only the pipeline compute and adjacent PP links vary per replica. Synchronizing
    all gradients is a shared step cost and is not a per-replica speed weight.
    """
    calibration = _calibration()
    comm = calibration["comm"]
    pipelines = defaultdict(list)
    for stage in stages:
        pipelines[stage.replica_id].append(stage)
    capacities = {}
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
        capacities[replica] = round(1e12 / (sum(costs) + 2 * links + 127 * max(costs)))
    return capacities


def replay(case, *, steps=None):
    """Yield each raw event, prior plan and new plan, without a training runtime.

    Without observed commit steps use the six-step minimum window. An idle-only
    loss is marked unavailable for the next recovery and leaves the plan unchanged.
    """
    from .chain_contract import events, train_config
    from .plan import build_plan

    config = train_config(case)
    trace = events(case)
    if steps is None:
        steps = range(20, 20 + 6 * len(trace), 6)
    previous = build_plan(config, step=0, version=0)
    failed = set()
    for event, step in zip(trace, steps, strict=True):
        failed.update(event["failed_ranks"])
        if not failed.intersection(previous.active_ranks):
            yield event, previous, previous
            continue
        plan = build_plan(config, step=step, version=previous.version + 1,
                          previous=previous, failed_ranks=failed)
        yield event, previous, plan
        previous = plan
