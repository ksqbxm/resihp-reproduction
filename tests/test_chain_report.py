"""Offline chain reconciliation, with real SOFT smoke replay when archived locally."""

from pathlib import Path

import pytest

from resihp.chain_report import _reconcile, replay_soft_smoke
from resihp.recovery_timing import PARTS, totals


def test_recovery_uses_independent_wall_and_keeps_shared_waits():
    parts = {key: 1. for group in PARTS.values() for key in group}
    parts.update(fault_log=2., injection_wait=7., commit_collective=9.)
    end = 5. + sum(parts.values())
    mark = dict(injection_s=5., exit_ready_s=6.)
    phases = totals(parts)
    timing = dict(breakdown_s=parts, controller_log_s=3., recovery_end_s=end, resume_setup_s=phases.pop("resume_setup_s"),
                  recovery_start_s=end-phases["recovery_step_wall_s"])
    audit = _reconcile(timing, mark, end, phases)
    assert audit["harness_local_s"] == 6.
    assert audit["controller_log_s"] == 3.
    with pytest.raises(ValueError, match="outside release wait"):
        _reconcile(dict(timing, controller_log_s=8.), mark, end, phases)
    assert audit["wall_excluding_local_harness_s"] == end-5.-6.
    with pytest.raises(ValueError, match="does not close"):
        _reconcile(timing, mark, end+0.01, phases)
    parts["model_rebuild"] += .01
    with pytest.raises(ValueError, match="state_transfer_s"):
        _reconcile(timing, mark, end, phases)
    del parts["model_rebuild"]
    with pytest.raises(ValueError, match="incomplete"):
        _reconcile(timing, mark, end, phases)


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
