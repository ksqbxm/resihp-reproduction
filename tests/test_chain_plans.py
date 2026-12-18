"""SOFT 5358fc6 handoff vectors and CPU replay of the signed v2 streams."""

import json

from resihp.chain_capacity import replay
from resihp.chain_contract import SEQUENCES, _spec, events, map_fault, resolve_fault, stream_bytes
from resihp.memory import RECOVERY_LIMIT_BYTES, STEADY_LIMIT_BYTES, plan_memory


def test_rccl_channel_limit_only_on_256_cards():
    for world in (256, 128, 64):
        for case in ("t0", *SEQUENCES[world]):
            env = _spec(case, world)["env"]
            assert env.get("NCCL_MAX_NCHANNELS") == ("16" if world == 256 else None)
    assert "NCCL_MAX_NCHANNELS" not in _spec("smoke")["env"]


def test_map_fault_vectors():
    assert map_fault(range(64), "single_gpu", 0.12857020276919962) == [9]
    assert map_fault([14, 1, 3, 9], "single_gpu", .5) == [9]
    active = [0, 7, 9, 13, 16, 23]
    assert map_fault(active, "node_failure", .5) == list(range(16, 24))
    assert resolve_fault(active, [19], "node_failure", .5) == dict(
        target_ranks=list(range(16, 24)), previously_failed_ranks=[19], active_count_before=6,
        failed_ranks=[16, 17, 18, 20, 21, 22, 23], active_victims=[16, 23],
        idle_victims=[17, 18, 20, 21, 22], cumulative_lost=8)


def test_chain_plans():
    total = 0
    # The T5 short stream is covered by the first four A-11 transitions.
    assert json.loads(stream_bytes("A-11-short"))["events"] == events("A-11")[:4]
    for world, cases in {16: ("smoke",), **SEQUENCES}.items():
        for case in cases:
            lost = set()
            steady = recovery = count = 0
            for event, old, plan in replay(case, world_size=world):
                count += 1
                assert event["active_victims"]
                assert event["active_count_before"] == len(old.active_ranks)
                assert set(event["previously_failed_ranks"]) == set(event["target_ranks"]) & lost
                assert set(event["failed_ranks"]) == set(event["target_ranks"]) - lost
                lost.update(event["failed_ranks"])
                assert set(plan.failed_ranks) == lost and not lost.intersection(plan.active_ranks)
                assert event["cumulative_lost"] == len(lost)
                assert not any(r.donor_kind == "checkpoint" for r in plan.state_routes)
                if world == 16:
                    assert event["target_ranks"] == [[7], [10]][count-1]
                budgets = plan_memory(plan, old)
                steady = max(steady, max(m.steady_bytes for m in budgets.values()))
                recovery = max(recovery, max(m.recovery_bytes for m in budgets.values()))
                assert steady <= STEADY_LIMIT_BYTES and recovery <= RECOVERY_LIMIT_BYTES
            assert count == (world // 16 + max(1, world // 128) if case.startswith("B-") else world // 8)
            total += count
            print(case, count, steady, recovery, len(lost), len(plan.active_ranks))
    assert total == 152 + 2
