"""Check the real CPU plans without a SOFT checkout or a sample export."""

from dataclasses import replace
from pathlib import Path

import pytest

from resihp.ckpt_launch import survivors
from resihp.ckpt_training import fixed_plan
from resihp.component_contract import contract, train_config
from resihp.component_layout import check_plan_layout, layout_fields


def test_layout_fingerprint():
    work = contract()
    assert work["layout_v2_sha256"] == "3c9d76e47431b43212f824c97b399185220c9f2da91bb784681075480cfee3bc"
    assert work["rank_map_sha256"] == "e7f88ff7fed5c387703c451e5748c19083cf96804032c1ebbd6b063495b518a8"
    assert work["rank_map"] == [[d, p, t] for d in range(8) for p in range(8) for t in range(4)]


@pytest.mark.parametrize("stage,dp", [("m1", 8), ("m4dp4", 4), ("m4dp2", 2), ("m4dp1", 1)])
def test_real_layout(stage, dp):
    c = train_config(stage, Path("."))
    plan = fixed_plan(c, c.world_size, 0)
    v2 = check_plan_layout(plan, range(c.world_size))
    assert v2["version"] == 2 and len(v2["replicas"]) == dp
    assert all(rep["num_microbatches"] == 1024 // dp for rep in v2["replicas"])
    assert layout_fields(dp)["pp_boundaries"] == {"in_node": dp * 4, "cross_node": dp * 3}


def test_shrunk_layout_and_bad_routes():
    c = train_config("m3b", Path("."))
    ranks = survivors(c, (34,))
    assert [r // 8 for r in ranks[::8]] == [0, 1, 2, 3, *range(5, 17)]
    plan = fixed_plan(c, len(ranks), 6)
    check_plan_layout(plan, ranks)
    with pytest.raises(ValueError, match="physical nodes"):
        check_plan_layout(plan, ranks[4:] + ranks[:4])
    with pytest.raises(ValueError, match="stage differs"):
        check_plan_layout(replace(plan, stages=plan.stages[::-1]), ranks)
    with pytest.raises(ValueError, match="route"):
        check_plan_layout(replace(plan, placements=plan.placements[::-1]), ranks)
