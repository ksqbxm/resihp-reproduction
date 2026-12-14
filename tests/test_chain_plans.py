"""CPU replay of all 114 physical failures, with no sample cache or torch."""

from collections import Counter

import pytest

from resihp.chain_capacity import replay, replica_capacities
from resihp.memory import RECOVERY_LIMIT_BYTES, STEADY_LIMIT_BYTES, plan_memory
from resihp.plan import InfeasiblePlan, PlanInvariantError, build_plan


@pytest.mark.parametrize("case,length", [("A-11", 32), ("A-22", 32), ("A-33", 32), ("B-11", 18)])
def test_chain_plans(case, length, monkeypatch):
    unavailable = set()
    idle_events = []
    steady = recovery = 0
    for i, (event, old, plan) in enumerate(replay(case), 1):
        assert event["fault_index"] == i
        unavailable.update(event["failed_ranks"])
        assert not unavailable.intersection(plan.active_ranks)
        budgets = plan_memory(plan, old)
        if not set(event["failed_ranks"]).intersection(old.active_ranks):
            idle_events.append(i)
            assert old is plan and all(row.recovery_bytes == 0 for row in budgets.values())
            continue
        assert plan.version == old.version + 1
        assert set(plan.failed_ranks) == unavailable
        assert set(budgets) == set(range(256)) - unavailable
        assert all(r.donor_kind != "checkpoint" for r in plan.state_routes)
        steady = max(steady, max(x.steady_bytes for x in budgets.values()))
        recovery = max(recovery, max(x.recovery_bytes for x in budgets.values()))
        assert steady <= STEADY_LIMIT_BYTES
        assert recovery <= RECOVERY_LIMIT_BYTES
        for r, x in budgets.items():
            assert bool(x.old_state_bytes) == (r in old.active_ranks)
            assert bool(x.new_state_bytes) == (r in plan.active_ranks)
            assert x.recovery_bytes == x.old_state_bytes + x.new_state_bytes + x.scratch_bytes

        weights = replica_capacities(plan.stages)
        first = {(s.replica_id, s.stage_id) for s in plan.stages if s.layer_range[0] == 0}
        counts = Counter(p.replica_id for p in plan.placements if (p.replica_id, p.stage_id) in first)
        assert counts.keys() == weights.keys() == set(range(8))
        assert sum(counts.values()) == 1024
        for replica, weight in weights.items():
            stages = [s for s in plan.stages if s.replica_id == replica]
            assert [j for s in stages for j in range(*s.layer_range)] == list(range(40))
            assert abs(counts[replica] - 1024 * weight / sum(weights.values())) < 1
            for s in stages:
                start = 32 * replica + 4 * s.stage_id
                pool = sorted(set(range(start, start + 4)) - unavailable)
                assert list(s.tp_members) == pool[:(0, 1, 2, 2, 4)[len(pool)]]

        if case == "A-11" and i == 1:
            assert counts[1] < 128 < counts[0]
            with pytest.raises(InfeasiblePlan, match="steady memory"):
                build_plan(plan.config, step=20, version=1, previous=old, failed_ranks=unavailable,
                           memory_budget=max(x.steady_bytes for x in budgets.values()) - 1)
            with monkeypatch.context() as patch:
                patch.setattr("resihp.plan.RECOVERY_LIMIT_BYTES",
                              max(x.recovery_bytes for x in budgets.values()) - 1)
                with pytest.raises(InfeasiblePlan, match="recovery memory"):
                    build_plan(plan.config, step=20, version=1, previous=old, failed_ranks=unavailable)
            with pytest.raises(PlanInvariantError, match="monotonically"):
                build_plan(plan.config, step=26, version=2, previous=plan, failed_ranks=[32])
        if case == "A-11" and i == 2:
            assert 35 not in old.active_ranks and 35 in plan.active_ranks
        if case == "B-11" and i in (3, 17):
            stages = [s for s in plan.stages if s.replica_id == 6]
            assert [s.stage_id for s in stages] == ([0, 1, 4, 5, 6, 7] if i == 3 else [4, 5, 6, 7])
            assert [s.stage_layers for s in stages] == ([7, 7, 7, 7, 6, 6] if i == 3 else [10] * 4)
        if case in ("A-11", "B-11") and i == 16:
            survivor = 33 if case == "A-11" else 35
            stage = next(s for s in plan.stages if survivor in s.tp_members)
            assert stage.tp_degree == 1 and stage.layer_range == (0, 2)
            assert budgets[survivor].steady_bytes == 27_672_298_496
        if case == "B-11" and i == 17:
            assert budgets[35].recovery_bytes == 2 * 14 * 1_441_812_992 + (40 << 20)
    assert i == length and len(unavailable) == 32
    assert idle_events == {"A-22": [19, 28], "A-33": [11]}.get(case, [])
    print(case, len(plan.active_ranks), steady, recovery, sorted(counts.items()))
