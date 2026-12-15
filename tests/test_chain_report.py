"""Offline chain reconciliation, with real SOFT smoke replay when archived locally."""

from pathlib import Path

import pytest

from resihp.chain_report import replay_soft_smoke


def test_soft_smoke_e2b5d5c():
    archive = Path(__file__).resolve().parents[2] / "SOFT/exp/smoke_e2b5d5c/smoke.tar.gz"
    if not archive.is_file():
        pytest.skip("the external SOFT smoke archive is not checked into ResiHP")
    out = replay_soft_smoke(archive)
    assert (out["clock_rank"], len(out["steps"]), out["total_samples"]) == (1, 32, 8192)
    assert [f["iteration"] for f in out["faults"]] == [21, 27]
    assert [f["R_eq_s"] for f in out["faults"]] == [14.648391041904688, 16.616864652372897]
    assert [(f["active_count"], f["idle_count"]) for f in out["faults"]] == [(12, 3), (11, 3)]
    assert [f["prefix_plus_R_eq_s"] for f in out["faults"]] == [17.224150320980698, 24.479438533307984]
    assert out["faults"][1]["microbatch_deltas"] == [8, -18, 10]
