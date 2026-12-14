"""Protocol checks for the checkpoint writers and startup metadata on NFSv3."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from resihp import ckpt_io, qwen_state, qwen_worker
from resihp.checkpoint import CheckpointError
from resihp.eval import write
from test_qwen_rollback import group


@pytest.mark.parametrize("spec", [None, {"method": "resihp"}])
def test_ckpt_cannot_fall_back_to_online_recovery(tmp_path, monkeypatch, spec):
    monkeypatch.setenv("RESIHP_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("RESIHP_METHOD", "ckpt_restart")
    monkeypatch.setenv("RANK", "0")
    if spec:
        write(tmp_path / "configs/soft-spec.json", spec)
    with pytest.raises(ValueError if spec else FileNotFoundError):
        qwen_worker.train(SimpleNamespace(train=None), None, torch.device("cpu"))


def test_non_head_writer_never_probes_index_before_publication(tmp_path, monkeypatch):
    # Simulate rank 8 on the second writing node, after commit_progress.
    run = SimpleNamespace(cursor=6, runtime=SimpleNamespace(rank=8, replica_id=0))
    path = tmp_path / "iter_0000006/index.json"
    path.parent.mkdir()
    calls = []

    def shard(run, config, stream, filename):
        stream.write(b"owned")
        return {}

    def no_lookup(*args, **kwargs):
        pytest.fail("must not probe the future index or shard on an NFS client")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "stat", no_lookup)
        patch.setattr(qwen_state, "write_shard", shard)
        patch.setattr(dist, "gather_object", lambda *a, **k: calls.append("shards"))
        patch.setattr(dist, "broadcast_object_list", lambda *a, **k: calls.append("published"))
        ckpt_io.save(run, path, SimpleNamespace(config=None), None, False, reserved=True)
    assert calls == ["shards", "published"]
    assert (path.parent / "step-6-rank-8.bin").read_bytes() == b"owned"


def test_existing_directory_is_never_reused(tmp_path, group):
    path = tmp_path / "iter_0000002/index.json"
    path.parent.mkdir()
    foreign = path.parent / "foreign"
    foreign.write_bytes(b"keep")
    with pytest.raises(CheckpointError, match="already in use"):
        ckpt_io.save(None, path, None, group, True)
    assert list(path.parent.iterdir()) == [foreign]
    assert foreign.read_bytes() == b"keep"
