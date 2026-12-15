"""Frozen physical layout of the TP4 × PP8 checkpoint component trials."""

import hashlib
import json

from .plan import boundary_hops


def _sha(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _layout(dp, gbs):
    if dp not in (1, 2, 4, 8) or gbs % dp:
        raise ValueError("unsupported checkpoint DP")
    replicas = []
    for d in range(dp):
        stages = []
        for p in range(8):
            start = d * 32 + p * 4
            stages.append(dict(layers=[p * 5, p * 5 + 5], tp_size=4, ranks=list(range(start, start + 4))))
        replicas.append(dict(replica_id=d, num_microbatches=gbs // dp, stages=stages))
    return dict(version=2, replicas=replicas)


def layout_fields(dp=8, gbs=1024):
    """Index rank_map by logical rank. Each entry is [replica, PP stage, TP index]."""
    ranks = [[r // 32, r % 32 // 4, r % 4] for r in range(dp * 32)]
    return dict(rank_map=ranks, rank_map_sha256=_sha(ranks), layout_v2_sha256=_sha(_layout(dp, gbs)),
                pp_boundaries=dict(in_node=4 * dp, cross_node=3 * dp))


def check_plan_layout(plan, physical):
    """Check the actual stages, microbatch routes and node boundaries after a step."""
    dp, gbs = plan.config.dp, plan.config.batch_size
    layout = _layout(dp, gbs)
    if (len(physical) != 32 * dp or len(plan.stages) != 8 * dp
            or tuple(range(len(physical))) != plan.active_ranks):
        raise ValueError("unexpected checkpoint layout size")
    nodes = [r // 8 for r in physical[::8]]
    if (len(set(nodes)) != len(nodes)
            or list(physical) != [n * 8 + t for n in nodes for t in range(8)]):
        raise ValueError("expected complete physical nodes in local rank order")
    for i, stage in enumerate(plan.stages):
        d, p = divmod(i, 8)
        expected = layout["replicas"][d]["stages"][p]
        if ((stage.replica_id, stage.stage_id) != (d, p)
                or dict(layers=list(stage.layer_range), tp_size=stage.tp_degree,
                        ranks=list(stage.tp_members)) != expected):
            raise ValueError(f"stage differs from layout v2 at replica {d}, stage {p}")
    if len(plan.placements) != gbs * 8:
        raise ValueError("incomplete checkpoint microbatch placements")
    for i, row in enumerate(plan.placements):
        mb, p = divmod(i, 8)
        d = mb // (gbs // dp)
        if ((row.micro_batch, row.stage_id, row.replica_id) != (mb, p, d)
                or row.executor_ranks != plan.stages[d * 8 + p].tp_members):
            raise ValueError(f"invalid microbatch route at batch {mb}, stage {p}")
    hops = boundary_hops(plan)
    cross = [h[0] for h in hops if len({physical[r] // 8 for r in h}) > 1]
    if len(hops) != 7 * dp or cross != [d * 32 + p * 4 for d in range(dp) for p in (1, 3, 5)]:
        raise ValueError("unexpected cross-node PP boundaries")
    return layout
