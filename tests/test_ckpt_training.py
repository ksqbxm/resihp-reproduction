"""Exercise the real worker loop without online recovery, including a fresh generation."""

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch

from resihp import ckpt_io, ckpt_training, qwen_worker
from resihp.config import FailureEvent
from resihp.eval import write
from resihp.qwen_state import Run, commit_progress
from test_qwen_e2e import cache
from test_qwen_rollback import group


def test_injection_requires_every_commit():
    calls = []
    class Stopped(BaseException):
        pass

    def get(key):
        raise Stopped

    ctl = SimpleNamespace(world_size=3, store=SimpleNamespace(
        set=lambda k, v: calls.append(k), wait=calls.append, get=get))
    event = FailureEvent(2, 13)
    for rank in (1, 2, 0):
        log = SimpleNamespace(rank=rank, write=lambda kind, **kw: calls.append(kind))
        with pytest.raises(Stopped):
            ckpt_training.inject(ctl, event, log)
    commits = ["experiment/0/committed/1", "experiment/0/committed/2"]
    assert calls == [*commits, commits, "fault_start", "experiment/0/request"]


def test_worker_full_stop_and_restart(tmp_path, monkeypatch, group):
    c = replace(cache(tmp_path), tp=1, initial_layer_ranges=[[0, 2]], dropout=.1,
                checkpoint_interval=1, iterations=4)
    path = tmp_path / "checkpoints/iter_0000002/index.json"
    device = torch.device("cpu")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("RESIHP_METHOD", "ckpt_restart")

    def forbidden(*args, **kwargs):
        pytest.fail("online recovery called during checkpoint baseline")

    for target in ("resihp.qwen_worker.build_plan", "resihp.qwen_state.restore",
                   "resihp.qwen_state.rank_work", "resihp.membership.boundary",
                   "resihp.control.ControlPlane.safe_point", "resihp.control.ControlPlane.observe",
                   "resihp.control.ControlPlane._recover_state", "resihp.plan.choose_tp",
                   "resihp.plan.repartition_pp", "resihp.plan.assign", "resihp.qwen_state._exchange"):
        monkeypatch.setattr(target, forbidden)
    calls = []
    monkeypatch.setattr(ckpt_io, "check_space", lambda cfg: calls.append(cfg) or {"remaining_bytes": 10**12})

    class Stopped(BaseException):
        pass

    def wait(key):
        if key == "experiment/0/terminated":
            raise Stopped
        assert key == "experiment/0/release"

    def generation(name, attempt, failures):
        ctl = SimpleNamespace(world_size=1, tp_group=group, world_group=group, executor_group=group,
                              gradient_groups={}, boundary_groups={}, store=SimpleNamespace(
                                  set=lambda *args: None, get=wait), shutdown=lambda: None,
                              build_training_groups=lambda p: None, observe=forbidden, safe_point=forbidden,
                              training_step=lambda: ctl.training_run.step(),
                              attach_run=lambda run, **kw: setattr(ctl, "training_run", run))
        monkeypatch.setattr(qwen_worker.ControlPlane, "initialize", lambda **kw: ctl)
        root = tmp_path / name
        write(root / "configs/soft-spec.json", dict(method="ckpt_restart"))
        monkeypatch.setenv("RESIHP_RUN_DIR", str(root))
        monkeypatch.setenv("RESIHP_ATTEMPT", str(attempt))
        qwen_worker.train(SimpleNamespace(train=c, failures=failures), path, device)
        return ctl.training_run

    ref = generation("no_fault", 0, [])
    assert not calls and not path.exists()
    fault = [FailureEvent(2, 13)]
    with pytest.raises(Stopped):
        generation("single", 0, fault)
    assert path.exists() and len(calls) == 1
    resumed = generation("single", 1, fault)
    assert len(calls) == 1
    assert resumed.cursor == ref.cursor == 4
    for key in ref.stage.shards:
        for field in ("param", "master", "exp_avg", "exp_avg_sq"):
            assert torch.equal(resumed.field(key, field), ref.field(key, field))
    rows = (tmp_path / "single/attempts/1/events/rank-0.jsonl").read_text().splitlines()
    assert [r["iteration"] for r in map(json.loads, rows) if r["event"] == "commit"] == [3, 4]


def test_nonzero_replay_before_next_commit(tmp_path, group):
    c = replace(cache(tmp_path), tp=1, initial_layer_ranges=[[0, 2]], dropout=.1)
    plan = ckpt_training.fixed_plan(c, 1, 0)
    ref = Run.build(plan, 0, group, group, {}, "cpu", gradient_groups={})
    path = tmp_path / "iter_0000001/index.json"
    for step in (1, 2):
        ref.step()
        assert commit_progress(ref, plan, group) == step
        if step == 1:
            ckpt_io.save(ref, path, plan, group, True)
    ctl = SimpleNamespace(tp_group=group, world_group=group, executor_group=group,
                          boundary_groups={}, gradient_groups={})
    rows = []
    log = SimpleNamespace(rank=0, write=lambda event, **kw: rows.append((event, kw)))
    run = ckpt_training.start_run(ctl, replace(plan, step=2), torch.device("cpu"), path, log, True)
    assert rows[-1][1]["rollback_steps"] == 1 and rows[-2][0] == "replay"
    assert run.step() == ref.step()
    assert run.runtime.sample_witnesses == ref.runtime.sample_witnesses
