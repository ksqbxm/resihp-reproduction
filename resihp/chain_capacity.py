"""Static whole-microbatch weights and CPU replay for segmented Qwen3 chains."""

import argparse
import json
from collections import Counter, defaultdict
from functools import cache

from .chain_contract import BURST_CASE, MODELS, _spec, calibration_path, plan_layout


@cache
def _calibration(layers, hidden, ffn, heads, groups, kv):
    # The legacy smoke (8 layers) and tiny CPU fixtures use the original 14B weights.
    if layers < 36:
        return json.loads(calibration_path("14b").read_bytes())
    dims = (layers, hidden, ffn, heads)
    name, = [key for key, values in MODELS.items() if values[:4] == dims]
    calibration = json.loads(calibration_path(name).read_bytes())
    if name in ("8b", "32b") and (calibration["model_name"] != name or calibration["model"] != dict(
            hidden=hidden, layers=layers, ffn=ffn, heads=heads, groups=groups, kv=kv)):
        raise ValueError("calibration differs from training model")
    return calibration


def _pipeline_times_us(stages, config, counts=None):
    calibration = _calibration(config.num_layers, config.model_dim, config.ffn,
                               config.num_heads, config.groups, config.kv)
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


def replica_capacities(stages, config) -> dict[int, int]:
    """Use 128 microbatches per replica for the original static allocation weights."""
    return {replica: round(1e12 / cost) for replica, cost in _pipeline_times_us(stages, config)}


def predicted_step_s(plan) -> float:
    """Slowest assigned pipeline, excluding DP gradient sync and the optimizer."""
    counts = Counter((p.replica_id, p.stage_id) for p in plan.placements)
    return max(cost for _, cost in _pipeline_times_us(plan.stages, plan.config, counts)) / 1e6


def replay(case, *, world_size=256, steps=None, model="14b"):
    """Map each draw on the last committed plan, assuming six steps unless supplied."""
    from .chain_contract import events, resolve_fault, train_config
    from .plan import build_plan

    config = train_config(case, world_size=world_size, model_name=model)
    trace = events(case, world_size=world_size)
    if steps is None:
        steps = range(20, 20 + 6 * len(trace), 6)
    previous = build_plan(config, step=0, version=0)
    failed = set()
    for event, step in zip(trace, steps, strict=True):
        mapped = resolve_fault(previous.active_ranks, failed, event["kind"], event.get("u"),
                               event.get("target_ranks"))
        failed.update(mapped["failed_ranks"])
        plan = build_plan(config, step=step, version=previous.version + 1,
                          previous=previous, failed_ranks=failed)
        yield {**event, **mapped}, previous, plan
        previous = plan


def preflight(world_size, model, only=None):
    """Replay the signed single cut with the training planner and its native memory gates."""
    from .memory import plan_memory

    case = BURST_CASE[world_size]
    if only is not None and case != only:
        raise ValueError(f"expected {case} for {world_size} cards")
    spec = _spec(case, world_size, model_name=model)
    (event, old, plan), = replay(case, model=model, world_size=world_size)
    if plan_layout(old) != spec["initial_layout"]:
        raise ValueError("unexpected initial layout")
    if any(r.donor_kind == "checkpoint" for r in plan.state_routes):
        raise ValueError("no surviving donor for checkpoint-free burst")
    usage = plan_memory(plan, old)
    return dict(model=model, world_size=world_size, sequence_id=case, gate_ok=True,
                sequence_sha256=spec["sequence_sha256"], calibration_sha256=spec["calibration_sha256"],
                failed_ranks=event["failed_ranks"], active=len(plan.active_ranks), layout=plan_layout(plan),
                initial_peak_bytes=max(m.steady_bytes for m in plan_memory(old).values()),
                steady_bytes=max(m.steady_bytes for m in usage.values()),
                recovery_bytes=max(m.recovery_bytes for m in usage.values()),
                steady_limit_gib=spec["budget_gib"], recovery_limit_gib=spec["recovery_limit_gib"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-size", choices=BURST_CASE, type=int, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--only", choices=BURST_CASE.values())
    print(json.dumps(preflight(**vars(parser.parse_args()))))
