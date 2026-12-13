"""Replay the bundled matrix with synthetic events, including invalid timing evidence."""

import hashlib
import json

import pytest

from resihp.eval import ROOT, main, read
from resihp.measurements import export
from scripts.report_recovery import ACCEPTED_32, measurement, report
from test_eval_atomic import shared_inputs
from test_eval_contract import fake_commits


def matrix(tmp_path, world):
    shared, out = tmp_path / "cache", tmp_path / f"{world}g"
    spec = read(ROOT / f"contracts/8b/{world}g/single_gpu.json")
    shared_inputs(shared / f"{world}g/8b", spec)
    main(["generate", "--world-size", str(world), "--shared-cache-root", str(shared),
          "--output-dir", str(out)])
    for case in ("no_fault", "single_gpu"):
        run = out / f"resihp-8b-{case}-r0"
        fake_commits(run, read(run / "configs/soft-spec.json"), prepared=True)
        yield run, export(run)


@pytest.mark.parametrize("world", [32, 64])
def test_recovery_clock_and_progress(tmp_path, world):
    for run, result in matrix(tmp_path, world):
        assert result["status"] == "ok", result["issues"]
        assert result["checkpoint_save_count"] == result["checkpoint_save_total_s"] == 0
        assert result["memory_budget_bytes"] == 36 << 30
        schedule = result["optimizer_schedule"]
        assert schedule["lr_decay_iters"] == 18 and schedule["lr_decay_steps"] == 18 * world
        assert schedule["wd_incr_steps"] == result["progress_highwater"] * world
        assert result["membership"]["method"] == "os_process_exit"
        assert result["membership"]["agent_poll_s"] == result["membership"]["controller_poll_s"] == 0.02
        assert result["membership"]["exit_confirmations"] == 1
        assert not result["gradient_sync"]["overlap_backward"]
        stage = result["stages"][-1]
        assert stage["commit_over_compute"] == 1.1
        assert result["t_iter_0_s"] == 5.5
        if result["case_id"] == "no_fault":
            assert stage["window_iterations"] == [3, 4, 5]
            continue
        assert result["steps"][2]["compute_s"] is None
        assert stage["window_iterations"] == [5, 6, 7] and stage["valid_steps"] == 4
        recovery, = result["recoveries"]
        assert recovery["return_wall_s"] == 9
        assert recovery["wall_s"] == 14.5 and recovery["net_s"] == 9
        assert recovery["recovery_credit_steps"] == 1 and recovery["checkpoint_fields_read"] == 0
        assert recovery["checkpoint_read_s"] == 0 and recovery["peer_fields"] > 0
        assert recovery["detection_s"] == 0.75
        assert recovery["comm_abort_s"] == 0.5 and recovery["comm_init_s"] == 1
        assert recovery["comm_rebuild_s"] == 1.5
        assert recovery["post_t_s"] == recovery["first_ordinary_step_s"] == recovery["recovery_step_s"] == 5.5
        assert sum(recovery[k] for k in ("detection_s", "decision_s", "comm_rebuild_s",
                                         "state_transfer_s", "recovery_step_s", "unattributed_s")) == 14.5
        assert recovery["moved_microbatches"] == 0
        replicas = recovery["replicas"]
        assert len(replicas) == world // 16 and all(r["after_count"] == 16 for r in replicas)
        assert replicas[0]["tp_degrees"] == [4, 4, 4, 2]
        assert replicas[0]["layer_ranges"] == [[0, 11], [11, 21], [21, 31], [31, 36]]


def test_incomplete_recovery_evidence(tmp_path):
    run, result = list(matrix(tmp_path, 32))[-1]
    assert result["status"] == "ok", result["issues"]
    path = run / "attempts/0/events/rank-0.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    for missing in ("comm_abort", "world_init", "fault_start", "recovery_entry"):
        path.write_text("\n".join(json.dumps(e) for e in rows
                                  if e.get("phase") != missing and e["event"] != missing))
        assert export(run)["status"] == "incomplete"
    next(e for e in rows if e["event"] == "recovery_return")["sources"]["checkpoint"] = 1
    path.write_text("\n".join(map(json.dumps, rows)))
    assert export(run)["status"] == "incomplete"


def test_matrix_report_rejects_invalid_or_mixed_data(tmp_path, capsys):
    list(matrix(tmp_path, 32))
    run, result = list(matrix(tmp_path, 64))[-1]
    capsys.readouterr()
    report(tmp_path)
    output = capsys.readouterr().out
    assert "合成事件" in output and "不同运行时" in output
    assert "111.71" in output and "4/4/4/2" in output and "16→16" in output
    assert "| 无故障稳态 | 5.5000 | 5.5000 | 2.10 |" in output
    path = run / "measurements/measurements.json"
    path.write_text(json.dumps(dict(result, resihp_commit="b" * 40)))
    with pytest.raises(ValueError, match="mixed revisions"):
        report(tmp_path)
    path.write_text(json.dumps(dict(result, checkpoint_save_count=1)))
    with pytest.raises(ValueError, match="unexpected checkpoint"):
        report(tmp_path)


def test_report_keeps_reviewed_32_revision_only_for_exact_files(tmp_path, monkeypatch, capsys):
    list(matrix(tmp_path, 32))
    list(matrix(tmp_path, 64))
    for case in ("no_fault", "single_gpu"):
        path = measurement(tmp_path, 32, case)
        path.write_text(json.dumps(dict(read(path), resihp_commit="a" * 40)), encoding="utf-8")
        monkeypatch.setitem(ACCEPTED_32, case, hashlib.sha256(path.read_bytes()).hexdigest())
    report(tmp_path)
    assert "32 卡 `" + "a" * 40 + "`，64 卡" in capsys.readouterr().out
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="mixed revisions"):
        report(tmp_path)
