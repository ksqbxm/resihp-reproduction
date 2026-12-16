"""A progress commit always has witnesses, even when no checkpoint is due."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from resihp.eval import ROOT, main, read
from resihp.measurements import export
from test_eval_atomic import shared_inputs
from test_eval_contract import FIXTURE, fake_commits


@pytest.mark.parametrize("period,expected", [(20, []), (2, [2, 4])])
def test_worker_separates_progress_from_saves(tmp_path, monkeypatch, period, expected):
    from resihp import qwen_state, qwen_worker

    cfg = SimpleNamespace(memory_budget_bytes=None, seq=4, vocab=8, batch_size=1,
                          iterations=5, checkpoint_interval=period, chain=False)
    state = SimpleNamespace(cursor=0, effective_tokens=0,
                            runtime=SimpleNamespace(optimizer=SimpleNamespace(completed=0)))
    saved = []

    def step():
        state.runtime.sample_witnesses = [[state.cursor, 3, "a" * 64]]
        state.cursor += 1
        state.runtime.optimizer.completed += 1
        return 1.0

    ctl = Mock(training_run=state, training_step=step, commit_checkpoint=lambda _: saved.append(state.cursor))
    ctl.observe.return_value = ()
    monkeypatch.setenv("RESIHP_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(qwen_worker.ControlPlane, "initialize", lambda **kw: ctl)
    monkeypatch.setattr(qwen_worker, "build_plan", lambda c, **kw: SimpleNamespace(config=c))
    monkeypatch.setattr(qwen_worker, "initial_run", lambda *args, **kw: state)
    monkeypatch.setattr(qwen_worker, "placement", lambda *args: None)
    monkeypatch.setattr(qwen_state, "gather", lambda value, group: [value])
    qwen_worker.train(SimpleNamespace(train=cfg, failures=[]), tmp_path / "index", SimpleNamespace(type="cpu"))
    records = (tmp_path / "attempts/0/events/rank-0.jsonl").read_text().splitlines()
    commits = [e for e in map(json.loads, records) if e["event"] == "commit"]
    assert saved == expected == [e["iteration"] for e in commits if e["checkpoint_saved"]]
    assert [e["consumed_samples"] for e in commits] == [1, 2, 3, 4, 5]
    assert [e["effective_tokens"] for e in commits] == [3, 6, 9, 12, 15]
    assert all(e["compute_only_s"] > 0 and (e["save_s"] > 0) == e["checkpoint_saved"] for e in commits)


def periodic_events(run, period):
    for path in (run / "attempts/0/events").glob("rank-*.jsonl"):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for e in rows:
            if e["event"] == "commit":
                saved = e["iteration"] % period == 0
                e.update(checkpoint_saved=saved, save_s=3.0 if saved else 0.0, compute_only_s=2.0)
            if e["event"] == "recovery_return":
                e.update(rollback_steps=2, replay_s=1.0, sources={"checkpoint": 1})
        path.write_text("\n".join(map(json.dumps, rows)))


def test_export_periodic_save_cost_is_per_save(tmp_path):
    fake_commits(tmp_path, read(FIXTURE))
    periodic_events(tmp_path, 4)
    result = export(tmp_path)
    assert result["status"] == "ok", result["issues"]
    assert result["checkpoint_interval"] == result["observed_checkpoint_interval"] == 4
    assert result["checkpoint_save_count"] == 3 and result["checkpoint_save_total_s"] == 9
    assert [s["save_s"] for s in result["stages"]] == [3, 3]
    recovery = result["recoveries"][0]
    assert recovery["checkpoint_fields_read"] == 63 and recovery["rollback_steps"] == 2
    assert recovery["replay_s"] == 1.0 and recovery["rollback_s"] == 0


def test_export_no_disk_and_reject_inconsistent_save_evidence(tmp_path):
    spec = read(ROOT / "contracts/8b/32g/no_fault.json")
    cache, out = tmp_path / "shared", tmp_path / "out"
    shared_inputs(cache / "32g/8b", spec)
    main(["generate", "--world-size", "32", "--case", "no_fault",
          "--shared-cache-root", str(cache), "--output-dir", str(out)])
    run = out / "resihp-8b-no_fault-r0"
    fake_commits(run, spec, prepared=True)
    periodic_events(run, 20)
    result = export(run)
    assert result["status"] == "ok", result["issues"]
    assert result["observed_checkpoint_interval"] == 20
    assert result["checkpoint_save_count"] == result["checkpoint_save_total_s"] == 0
    assert result["stages"][0]["save_s"] == 0 and result["stages"][0]["t_s"] == 5.5
    assert all(not s["checkpoint_saved"] and s["compute_only_s"] == 2 for s in result["steps"])
    path = run / "attempts/0/events/rank-1.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    commit = next(e for e in rows if e["event"] == "commit")
    for flag, cost in ((True, 0.1), (False, 0.1), (False, -0.1)):
        commit.update(checkpoint_saved=flag, save_s=cost)
        path.write_text("\n".join(map(json.dumps, rows)))
        assert export(run)["status"] == "incomplete"
