"""Temporary selection vectors and CPU replay of all three chain sizes."""

import pytest

from resihp.chain_capacity import replay
from resihp.chain_contract import SEQUENCES, map_fault
from resihp.memory import RECOVERY_LIMIT_BYTES, STEADY_LIMIT_BYTES, plan_memory


def test_map_fault_vectors():
    # Local vectors until SOFT publishes the signed stream and reference targets.
    active = [26, 0, 17, 3, 8, 9, 9]
    assert map_fault(active, "single_gpu", 0) == [3]
    assert map_fault(active, "single_gpu", .4) == [9]
    assert map_fault(active, "single_gpu", .999) == [26]
    assert map_fault(active, "node_failure", 0) == list(range(8, 16))
    assert map_fault(active, "node_failure", .5) == list(range(16, 24))
    assert map_fault(active, "node_failure", .999) == list(range(24, 32))
    for ranks, kind, u in ((active, "single_gpu", 1), (active, "single_gpu", -.1),
                           ([0], "single_gpu", 0), ([0, 3], "node_failure", 0)):
        with pytest.raises(ValueError):
            map_fault(ranks, kind, u)


def test_chain_plans():
    total = 0
    for world, cases in SEQUENCES.items():
        for case in cases:
            lost = set()
            steady = recovery = count = 0
            for event, old, plan in replay(case, world_size=world):
                count += 1
                assert event["active_victims"]
                assert set(event["failed_ranks"]) == set(event["target_ranks"]) - lost
                lost.update(event["failed_ranks"])
                assert set(plan.failed_ranks) == lost and not lost.intersection(plan.active_ranks)
                assert event["cumulative_lost"] == len(lost)
                budgets = plan_memory(plan, old)
                steady = max(steady, max(m.steady_bytes for m in budgets.values()))
                recovery = max(recovery, max(m.recovery_bytes for m in budgets.values()))
                assert steady <= STEADY_LIMIT_BYTES and recovery <= RECOVERY_LIMIT_BYTES
            assert count == (world // 8 if case.startswith("A-") else world // 16 + max(1, world // 128))
            total += count
            print(case, count, steady, recovery)
    assert total == 152
