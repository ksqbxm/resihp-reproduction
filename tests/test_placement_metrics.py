"""DP changes are measured from placement evidence, not from per-replica totals."""

import pytest

from resihp.placement_metrics import replica_changes


def _placement():
    return dict(
        input_batches={"0": [0, 1], "4": [2, 3]},
        stages=[
            dict(replica_id=0, tp_degree=2, tp_members=[0, 1], layer_range=[0, 2]),
            dict(replica_id=0, tp_degree=2, tp_members=[2, 3], layer_range=[2, 4]),
            dict(replica_id=1, tp_degree=2, tp_members=[4, 5], layer_range=[0, 2]),
            dict(replica_id=1, tp_degree=2, tp_members=[6, 7], layer_range=[2, 4]),
        ],
    )


def test_tp_leader_and_boundary_changes_do_not_move_microbatches():
    before, after = _placement(), _placement()
    after["input_batches"]["1"] = after["input_batches"].pop("0")
    after["stages"][0].update(tp_degree=1, tp_members=[1], layer_range=[0, 1])
    after["stages"][1]["layer_range"] = [1, 4]
    after["stages"].reverse()
    assert replica_changes(before, after, 4) == [
        dict(replica_id=0, before_count=2, after_count=2, moved_in=0, moved_out=0,
             tp_degrees=[1, 2], layer_ranges=[[0, 1], [1, 4]]),
        dict(replica_id=1, before_count=2, after_count=2, moved_in=0, moved_out=0,
             tp_degrees=[2, 2], layer_ranges=[[0, 2], [2, 4]]),
    ]


def test_offsets_swap_even_when_counts_match():
    before, after = _placement(), _placement()
    after["input_batches"] = {"0": [0, 3], "4": [1, 2]}
    rows = replica_changes(before, after, 4)
    assert [(r["moved_in"], r["moved_out"]) for r in rows] == [(1, 1), (1, 1)]


def test_lost_replica_has_no_new_stages():
    before, after = _placement(), _placement()
    after["stages"] = after["stages"][2:]
    after["input_batches"] = {"4": list(range(4))}
    lost, survivor = replica_changes(before, after, 4)
    assert lost["moved_out"] == survivor["moved_in"] == 2
    assert lost["after_count"] == 0 and survivor["after_count"] == 4
    assert lost["tp_degrees"] == lost["layer_ranges"] == []


@pytest.mark.parametrize("inputs", [
    {"0": [0, 0, 1], "4": [2, 3]},
    {"0": [0, 1], "4": [1, 2, 3]},
    {"0": [0], "4": [2, 3]},
    {"0": [0, 1], "4": [2, 4]},
    {"0": [0, True], "4": [2, 3]},
    {"0": [0, 1, 2, 3]},
    {"0": [0, 1], "4": [2, 3], "6": []},
])
def test_reject_bad_offsets_and_missing_or_extra_leaders(inputs):
    good, bad = _placement(), _placement()
    bad["input_batches"] = inputs
    for pair in [(good, bad), (bad, good)]:
        with pytest.raises(ValueError):
            replica_changes(*pair, 4)
