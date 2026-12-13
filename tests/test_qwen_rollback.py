"""Exercise Qwen progress commits and full-model disk recovery on one CPU rank."""

import json
import weakref
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist

from resihp.control import ConsistentStop, ControlPlane
from resihp.plan import build_plan
from resihp.qwen_state import Run, commit_progress, restore, save
from resihp.qwen_transfer import FIELDS
from test_qwen_e2e import cache


@pytest.fixture
def group(tmp_path):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dist.init_process_group("gloo", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1)
        yield dist.group.WORLD
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        torch.set_num_threads(threads)


def check_progress(run, step):
    update = run.runtime.optimizer
    assert run.cursor == update.completed == step
    assert run.effective_tokens == step * 6  # Two samples, with two and four unmasked tokens.
    assert [row[0] for row in run.runtime.sample_witnesses] == [2 * step - 2, 2 * step - 1]
    for master in update.master.values():
        assert update.adam.state[master]["step"].item() == step


def test_progress_without_checkpoint_and_live_restore(tmp_path, group):
    c = replace(cache(tmp_path), tp=1, checkpoint_interval=20)
    plan = build_plan(c, step=0, version=0)
    run = Run.build(plan, 0, group, group, {}, "cpu", gradient_groups={})
    path = tmp_path / "checkpoints/index.json"
    for step in (1, 2):
        run.step()
        assert commit_progress(run, plan, group) == step
        check_progress(run, step)
    post = build_plan(c, step=2, version=1, previous=plan)
    live, _ = restore(run, post, plan, 0, path, group, group, group, {}, "cpu", gradient_groups={})
    assert not path.parent.exists()
    assert live.cursor == 2 and live.effective_tokens == 12
    assert not live.sources["checkpoint"]
    assert live.step() == run.step()
    old_optimizer = weakref.ref(run.runtime.optimizer)
    del run
    assert old_optimizer() is None


def test_disk_rollback_replays_from_older_checkpoint(tmp_path, group):
    c = replace(cache(tmp_path), tp=1, dropout=0.1)
    plan = build_plan(c, step=0, version=0)
    ref = Run.build(plan, 0, group, group, {}, "cpu", gradient_groups={})
    path = tmp_path / "checkpoints/index.json"
    ref.step()
    assert commit_progress(ref, plan, group) == 1
    save(ref, path, plan, group, True)
    check_progress(ref, 1)
    ref.step()
    assert commit_progress(ref, plan, group) == 2
    post = build_plan(c, step=2, version=1, previous=plan)
    replay, _ = restore(None, post, plan, 0, path, group, group, group, {}, "cpu", gradient_groups={})
    assert replay.rollback_steps == 1 and replay.sources["checkpoint"] > 0
    assert json.loads(path.read_text())["step"] == 1
    for step in (2, 3):
        if step == 3:
            assert replay.step() == ref.step()
            assert commit_progress(replay, post, group) == commit_progress(ref, plan, group) == step
        check_progress(replay, step)
        assert replay.runtime.sample_witnesses == ref.runtime.sample_witnesses
        assert replay.stage.shards.keys() == ref.stage.shards.keys()
        for name in ref.stage.shards:
            for field in FIELDS:
                assert torch.equal(replay.field(name, field), ref.field(name, field)), (step, name, field)


@pytest.mark.parametrize("corrupt", [False, True], ids=["missing", "invalid-index"])
def test_lost_replicas_require_usable_disk_checkpoint(tmp_path, group, corrupt):
    c = cache(tmp_path)
    plan = build_plan(c, step=0, version=0)
    path = tmp_path / "index.json"
    if corrupt:
        path.write_text('{"step": 2}')
    # Only rank 0 survives the TP2 loss, and no complete replica can supply it.
    store = dist.FileStore(str(tmp_path / "survivor-store"), 1)
    control = ControlPlane(0, plan.live_ranks, store, "gloo", vocab_size=c.vocab,
                           sequence_length=c.seq)
    control.world_group = group
    control.attach_run(None, checkpoint_path=path, device="cpu")
    with pytest.raises(ConsistentStop) as exc:
        control.safe_point(c, plan, (), (1,), next_step=2)
    assert exc.value.reason.code == "checkpoint_unusable"
    assert control.training_run is None
