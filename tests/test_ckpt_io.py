"""CPU/Gloo checks for ckpt_restart persistence, DP changes and reserve accounting."""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess

import pytest
import torch
import torch.distributed as dist

from resihp import ckpt_io, qwen_state
from resihp.checkpoint import CheckpointError
from resihp.ckpt_training import fixed_plan
from resihp.config import TrainConfig
from resihp.plan import build_plan
from resihp.qwen_state import Run, commit_progress
from resihp.qwen_transfer import FIELDS
from test_qwen_e2e import _groups, cache
import test_qwen_rollback


group = test_qwen_rollback.group


def test_reserve_in_bytes(monkeypatch):
    config = TrainConfig(4096, 36, 32, 32, 1, 1234, 4, 4, 2, 7, ffn=12288, groups=8, kv=128,
                         vocab=152064, dtype="bfloat16")
    available = 10**12
    calls = []

    def df(args, **kw):
        calls.append(args)
        assert kw["stdin"] == subprocess.DEVNULL
        return "disk report" if "-h" in args else f"Avail\n{available}\n"

    monkeypatch.setattr(subprocess, "check_output", df)
    space = ckpt_io.check_space(config)
    assert calls == [["df", "-h", ckpt_io.HOME], ["df", "-B1", "--output=avail", ckpt_io.HOME]]
    assert space["required_bytes"] > space["tensor_bytes"] == 114684975104
    available = space["required_bytes"] + 200_000_000_000
    assert ckpt_io.check_space(config)["remaining_bytes"] == 200_000_000_000
    available -= 1
    with pytest.raises(OSError, match="shortfall=1 bytes"):
        ckpt_io.check_space(config)
    available = "unknown"
    with pytest.raises(OSError, match="cannot confirm"):
        ckpt_io.check_space(config)


def _run(plan, group, initialize=True):
    return Run.build(plan, 0, group, group, {}, "cpu", gradient_groups={}, initialize=initialize)


def _same_state(a, b):
    assert (a.cursor, a.effective_tokens) == (b.cursor, b.effective_tokens)
    assert a.runtime.optimizer.completed == b.runtime.optimizer.completed == a.cursor
    for name in a.stage.shards:
        for field in FIELDS:
            assert torch.equal(a.field(name, field), b.field(name, field)), (name, field)
        assert a.field(name, "step").item() == b.field(name, "step").item() == a.cursor


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_save_without_readback_and_exact_resume(tmp_path, group, monkeypatch, dtype):
    plan = build_plan(replace(cache(tmp_path), tp=1, dropout=0.1, dtype=dtype), step=0, version=0)
    ref = _run(plan, group)
    path = tmp_path / "iter_0000002/index.json"
    for step in (1, 2):
        ref.step()
        assert commit_progress(ref, plan, group) == step

    operations = []
    original_open, fsync, publish = Path.open, os.fsync, os.replace

    def write_only(self, mode="r", **kwargs):
        assert mode == "xb" and self.suffix == ".tmp"
        operations.append("write")
        return original_open(self, mode, **kwargs)

    def flush(fd):
        operations.append("fsync")
        fsync(fd)

    def rename(tmp, final):
        operations.append(final.suffix)
        publish(tmp, final)

    with monkeypatch.context() as guard:
        guard.setattr(Path, "open", write_only)
        guard.setattr(hashlib, "sha256", lambda *a: pytest.fail("unexpected save hash"))
        guard.setattr(os, "fsync", flush)
        guard.setattr(os, "replace", rename)
        saved = ckpt_io.save(ref, path, plan, group, True)
    assert operations == ["write", "fsync", ".bin", "write", "fsync", ".json"]
    assert "checksum" not in json.loads(path.read_bytes())
    assert saved["bytes"] == sum(p.stat().st_size for p in path.parent.iterdir())
    assert saved["writer_active"] and saved["duration_s"] >= saved["shard_write_s"] > 0
    ckpt_io.verify(ref, path, plan)
    post = replace(plan, step=2)
    fresh = _run(post, group, False)
    loaded = ckpt_io.load(fresh, path, post, group, "cpu")
    for key in ("bytes", "tensor_bytes", "fields", "step"):
        assert loaded[key] == saved[key] > 0
    assert loaded["duration_s"] > 0
    _same_state(ref, fresh)
    assert ref.step() == fresh.step()
    assert commit_progress(ref, plan, group) == commit_progress(fresh, post, group) == 3
    assert ref.runtime.sample_witnesses == fresh.runtime.sample_witnesses
    _same_state(ref, fresh)
    with pytest.raises(CheckpointError, match="already in use"):
        ckpt_io.save(ref, path, plan, group, True)


def test_debug_readback_without_negative_nfs_lookup(tmp_path, group, monkeypatch):
    plan = build_plan(replace(cache(tmp_path), tp=1), step=0, version=0)
    run = _run(plan, group)
    run.step()
    commit_progress(run, plan, group)
    path = tmp_path / "iter_0000001/index.json"
    # A future reader may land on this same NFS client. Simulate a negative
    # lookup persisting even after another client publishes the index.
    stat, access = Path.stat, Path.open
    negative = set()

    def cached_stat(self, *args, **kwargs):
        try:
            return stat(self, *args, **kwargs)
        except FileNotFoundError:
            if self.parent == path.parent:
                negative.add(self)
            raise

    def cached_open(self, *args, **kwargs):
        if self in negative:
            raise FileNotFoundError(self)
        return access(self, *args, **kwargs)

    with monkeypatch.context() as mock:
        mock.setattr(Path, "stat", cached_stat)
        mock.setattr(Path, "open", cached_open)
        ckpt_io.save(run, path, plan, group, True)
        ckpt_io.verify(run, path, plan)
        assert not negative
    with path.with_name("step-1-rank-0.bin").open("r+b") as shard:
        first = shard.read(1)[0]
        shard.seek(0)
        shard.write(bytes([first ^ 1]))
    with pytest.raises(CheckpointError, match="state mismatch"):
        ckpt_io.verify(run, path, plan)


def test_incomplete_publication_is_retained(tmp_path, group, monkeypatch):
    plan = build_plan(replace(cache(tmp_path), tp=1), step=0, version=0)
    run = _run(plan, group)
    run.step()
    commit_progress(run, plan, group)
    path = tmp_path / "iter_0000001/index.json"
    publish = os.replace

    def interrupt(tmp, dest):
        if dest == path:
            raise OSError("publish failed")
        publish(tmp, dest)

    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(CheckpointError, match="publish failed"):
        ckpt_io.save(run, path, plan, group, True)
    assert not path.exists() and path.with_suffix(".json.tmp").is_file()
    assert path.with_name("step-1-rank-0.bin").is_file()


def test_earlier_legacy_snapshot_and_truncated_data(tmp_path, group):
    plan = build_plan(replace(cache(tmp_path), tp=1), step=0, version=0)
    ref = _run(plan, group)
    ref.step()
    commit_progress(ref, plan, group)
    path = tmp_path / "old/index.json"
    qwen_state.save(ref, path, plan, group, True)
    ref.step()
    commit_progress(ref, plan, group)
    post = replace(plan, step=2)
    replay = _run(post, group, False)
    assert ckpt_io.load(replay, path, post, group, "cpu")["step"] == 1
    replay.step()
    commit_progress(replay, post, group)
    _same_state(ref, replay)
    path.with_name("step-1-rank-0.bin").write_bytes(b"")
    with pytest.raises(CheckpointError, match="truncated"):
        ckpt_io.load(replay, path, post, group, "cpu")


def _dp_worker(rank, config, root):
    torch.set_num_threads(1)
    path = root / "iter_0000001/index.json"
    for attempt, dp in enumerate((config.dp, config.dp // 2)):
        if rank >= dp:
            return
        dist.init_process_group("gloo", init_method=(root / f"store-{attempt}").as_uri(),
                                rank=rank, world_size=dp)
        plan = fixed_plan(config, dp, attempt)
        ctl = _groups(plan, rank)
        run = Run.build(plan, rank, ctl.tp_group, ctl.executor_group, ctl.boundary_groups, "cpu",
                        gradient_groups=ctl.gradient_groups, initialize=attempt == 0)
        if not attempt:
            run.step()
            assert commit_progress(run, plan, dist.group.WORLD) == 1
            saved = ckpt_io.save(run, path, plan, dist.group.WORLD, rank == 0)
            assert saved["writer_active"] == (rank == 0) == (saved["bytes"] > 0)
        else:
            loaded = ckpt_io.load(run, path, plan, dist.group.WORLD, "cpu")
            assert loaded["step"] == 1 and loaded["bytes"] > 0
        loss = torch.tensor(run.step())
        dist.all_reduce(loss)
        assert commit_progress(run, plan, dist.group.WORLD) == 2
        assert run.effective_tokens == 24
        ids = [r[0] for r in run.runtime.sample_witnesses]
        assert ids == list(range(4 + rank * (4 // dp), 4 + (rank + 1) * (4 // dp)))
        if not attempt:
            expected_loss = loss
            expected_master = {name: run.field(name, "master").clone() for name in run.stage.shards}
        else:
            torch.testing.assert_close(loss, expected_loss)
            for name, expected in expected_master.items():
                torch.testing.assert_close(run.field(name, "master"), expected)
        ctl.shutdown()
        del run, ctl


@pytest.mark.parametrize("dp", [2, 4])
def test_change_dp_with_fixed_global_batch(tmp_path, dp):
    config = replace(cache(tmp_path), tp=1, dp=dp, batch_size=4, iterations=2,
                     dropout=0.1, initial_layer_ranges=[[0, 2]])
    torch.multiprocessing.spawn(_dp_worker, args=(config, tmp_path), nprocs=dp)
