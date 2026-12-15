"""CPU acceptance for the SOFT v2 vectors and the eight ckpt shrink paths."""

import json
from types import SimpleNamespace

from resihp.ckpt_launch import survivors
from resihp.component_faults import FAULTS, first_fault, map_fault, resolve_event, routes


def test_mapping_vectors():
    assert map_fault(range(64), "single_gpu", 0.12857020276919962) == [9]
    assert map_fault([14, 1, 3, 9], "single_gpu", 0.5) == [9]
    row = resolve_event({"kind": "node_failure", "u": 0.5}, [0, 7, 9, 13, 16, 23],
                        set(range(24)) - {19}, 24)
    assert row["active_count_before"] == 6
    assert row["target_ranks"] == list(range(16, 24))
    assert row["previously_failed_ranks"] == [19]
    assert row["failed_ranks"] == [16, 17, 18, 20, 21, 22, 23]
    assert row["active_victims"] == [16, 23] and row["idle_victims"] == [17, 18, 20, 21, 22]
    assert row["cumulative_lost"] == 8 and row["lost_fraction"] == 8 / 24


def test_all_shrink_paths():
    cases = {
        64: (256, 9, {"A-11-w64": 8, "B-11-w64": 5}),
        128: (512, 17, {"A-11-w128": 16, "B-11-w128": 9}),
        256: (1024, 33, {"A-11": 32, "A-22": 32, "A-33": 32, "B-11": 18}),
    }
    for world, (gbs, rank, counts) in cases.items():
        frozen = routes(world)
        assert {key: len(rows) for key, rows in frozen["paths"].items()} == counts
        assert frozen["topology"] == dict(tp=4, pp=8, dp=world // 32, nodes_per_replica=4, gbs=gbs)
        name = next(iter(counts)) + ".json"
        assert first_fault(world) == dict(fault_rank=rank, offset=0.20239074186485384,
                                           sequence=name, sequence_sha256=frozen["sha256"][name])
        config = SimpleNamespace(world_size=world, batch_size=gbs, tp=4, pp=8)
        for key, rows in frozen["paths"].items():
            source = json.loads((FAULTS / (key + ".json")).read_bytes())
            assert source["world_size"] == world and source["sequence_id"] == key
            active = list(range(world))
            lost = set()
            terminal = world // 8 - 3
            for i, (event, row) in enumerate(zip(source["events"], rows, strict=True), 1):
                assert event.items() <= row.items()
                if i > terminal:
                    assert row == dict(event, status="not_run", feasible=None)
                    continue
                assert row["active_count_before"] == len(active)
                targets = map_fault(active, event["kind"], event["u"])
                assert targets == row["target_ranks"] == row["active_victims"]
                assert set(targets) <= set(active) and not lost.intersection(targets)
                lost.update(targets)
                assert row["cumulative_lost"] == len(lost)
                assert row["intact_nodes"] == world // 8 - i
                if i == terminal:
                    assert row["status"] == "infeasible" and row["dp"] == row["active_gpus"] == 0
                    assert row["active_nodes"] == row["active_ranks"] == []
                    continue
                active = survivors(config, lost)
                assert row["feasible"] and row["active_ranks"] == active
                assert row["active_nodes"] == [r // 8 for r in active[::8]]
                assert row["active_gpus"] == len(active) == 32 * row["dp"]
                assert gbs % row["dp"] == 0
