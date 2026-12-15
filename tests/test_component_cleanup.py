"""A tiny on-disk M2 with the production file count, no model or cluster."""

import tarfile

import pytest

from resihp import component_run as trials, component_contract as cc
from resihp.eval import read, write
from resihp.sample_cache import file_hash
from scripts import ckpt14_handoff as cli, validate_ckpt_components


SHA = "1" * 40


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root = tmp_path / f"{trials.SERIES}64"
    monkeypatch.setattr(trials, "RUNS", tmp_path)
    monkeypatch.setattr(cli, "RUNS", tmp_path)
    monkeypatch.setattr(cli, "verify_checkout", lambda sha: None)
    monkeypatch.setenv("CK14_ROOT", root.name)
    monkeypatch.setenv("CK14_SHA", SHA)
    monkeypatch.setattr(trials, "free_bytes", iter([80, 290]).__next__)
    write(trials.measurement(root, "m5"), dict(stage="m5", commit=trials.BASELINE_COMMIT, **cc.routes(64)))
    run = root / "m2"
    folder = run / "checkpoints/iter_0000006"
    index = folder / "index.json"
    write(index, dict(version=4, step=6, cursor=1536, config_id="id", effective_tokens=88))
    ranks = []
    for rank in range(32):
        (folder / f"step-6-rank-{rank}.bin").write_bytes(b"owned")
        ranks.append(dict(rank=rank, writer_active=True, tensor_bytes=5, index_bytes=index.stat().st_size))
    writer = dict(step=6, rank=0, index_bytes=index.stat().st_size, directory_inode=folder.stat().st_ino,
                  written_files={p.name: [p.stat().st_ino, p.stat().st_size] for p in folder.iterdir()})
    write(run / "launch.json", dict(commit=SHA, stage="m2", initial_world_size=64, jobid="11"))
    raw = dict(source_run=str(run), commit=SHA, jobid="11", config_id="id",
               contract=dict(world_size=64, gbs=256), storage=dict(saves=[writer]))
    write(trials.measurement(root, "m2"), raw)
    write(root / "ckpt_components.json", dict(checkpoint_saves=[dict(index_sha256=file_hash(index), ranks=ranks)],
                                              checkpoint_training=[dict(effective_tokens=88)]))
    retry = "native_tp1_retry1/measurements/measurements.json"
    write(root / retry, dict(stage="native_tp1", commit=SHA))
    proof = dict(scope="full", commit=SHA, status="ok", included=["native_tp1", "m2"])
    write(root / "validation.json", proof)
    # Full measurement recomputation is exercised separately with all synthetic stages.
    monkeypatch.setattr(validate_ckpt_components, "verify", lambda path: read(path / "validation.json"))
    archive = root / "ckpt_components.tar.gz"
    with tarfile.open(archive, "x:gz") as tar:
        for name in ("ckpt_components.json", "validation.json", retry, "m2/measurements/measurements.json"):
            tar.add(root / name, arcname=name)
    (root / "ckpt_components.tar.gz.sha256").write_text(f"{file_hash(archive)}  {archive.name}\n")
    write(run / "checkpoints/iter_0000002/keep.json", {})
    write(root / "small-m5/keep.json", {})
    return root, folder


def test_cleanup_unlocks_next_scale(trial, capsys):
    root, folder = trial
    other = root.parent / f"{trials.SERIES}128"
    write(trials.measurement(other, "m5"), dict(stage="m5", commit=SHA, **cc.routes(128)))
    for name in (*trials.NATIVE, "m1"):
        write(trials.measurement(other, name), dict(stage=name, commit=SHA, source_run=str(other / name),
                                                   contract=dict(world_size=128)))
    with pytest.raises(FileNotFoundError):
        trials.check_order(other, "m2", SHA, 128)
    protected = {p: file_hash(p) for p in root.rglob("*") if p.is_file() and p.parent != folder}
    assert cli.main("cleanup-ckpt", 64)["files"] == 33
    assert "before_free_bytes=80 after_free_bytes=290" in capsys.readouterr().out
    assert not list(folder.iterdir())
    assert {p: file_hash(p) for p in protected} == protected
    trials.check_order(other, "m2", SHA, 128)
    with pytest.raises(FileNotFoundError):
        trials.check_order(other, "m3b", SHA, 128)
    with pytest.raises(ValueError, match="already retired"):
        cli.main("cleanup-ckpt", 64)


@pytest.mark.parametrize("damage", ["digest", "archive", "small", "launch", "extra", "hardlink", "swap", "index"])
def test_reject_before_first_unlink(trial, damage):
    root, folder = trial
    shard = folder / "step-6-rank-31.bin"
    if damage == "digest":
        (root / "ckpt_components.tar.gz.sha256").write_text("0"*64)
    elif damage == "archive":
        write(root / "ckpt_components.json", {})
    elif damage == "small":
        write(root / "validation.json", dict(scope="small", commit=SHA, status="ok"))
    elif damage == "launch":
        write(root / "m2/launch.json", dict(stage="m2", initial_world_size=64, jobid="11", commit="2"*40))
    elif damage == "extra":
        (folder / "foreign").write_bytes(b"keep")
    elif damage == "hardlink":
        (root / "other").hardlink_to(shard)
    elif damage == "swap":
        shard.rename(root / "original")
        shard.write_bytes(b"owned")
    else:
        write(folder / "index.json", dict(version=3))
    before = {p: file_hash(p) for p in folder.iterdir()}
    with pytest.raises((ValueError, OSError)):
        cli.main("cleanup-ckpt", 64)
    assert {p: file_hash(p) for p in folder.iterdir()} == before
    assert not (folder.parent / "cleanup.json").exists()
