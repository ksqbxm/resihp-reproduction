"""Retire only this trial's final M2 files after verifying the full portable result."""

import json
import os
import tarfile

from . import ckpt_io, component_run as trials
from .eval import compare, read
from .sample_cache import file_hash


def verified_archive(root, sha):
    from scripts.validate_ckpt_components import verify

    archive = root / "ckpt_components.tar.gz"
    checksum = root / "ckpt_components.tar.gz.sha256"
    for path in (archive, checksum, root / "validation.json", root / "ckpt_components.json"):
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError("unsafe result file")
    digest = file_hash(archive)
    compare("archive SHA-256", f"{digest}  {archive.name}\n", checksum.read_text(encoding="utf-8"))
    proof = verify(root)
    compare("full validation", ("full", "ok", sha), (proof["scope"], proof["status"], proof["commit"]))
    # A valid checksum for a different run must not authorize deletion.
    expected = {"validation.json", "ckpt_components.json"}
    expected.update(trials.measurement(root, stage).relative_to(root).as_posix() for stage in proof["included"])
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if member.name not in expected or not member.isfile():
                raise ValueError("unexpected archive member")
            expected.remove(member.name)
            path = root / member.name
            if (path.resolve(strict=True) != path or member.size != path.stat().st_size
                    or tar.extractfile(member).read() != path.read_bytes()):
                raise ValueError(f"archive differs from verified result: {member.name}")
    if expected:
        raise ValueError("incomplete archive")
    print("Verified full archive SHA-256", digest, flush=True)
    return digest


def cleanup(root, sha, world):
    run = root / "m2"
    folder = run / "checkpoints/iter_0000006"
    receipt = folder.parent / "cleanup.json"
    if (root != trials.RUNS / f"{trials.SERIES}{world}" or folder.resolve(strict=True) != folder
            or receipt.exists() or receipt.is_symlink()):
        raise ValueError("unsafe or already retired M2 directory")
    digest = verified_archive(root, sha)
    raw = read(trials.measurement(root, "m2"))
    launch = read(run / "launch.json")
    compare("M2 ownership", (str(run), sha, world, "m2", sha, world, raw["jobid"]),
            (raw["source_run"], raw["commit"], raw["contract"]["world_size"], launch["stage"],
             launch["commit"], launch["initial_world_size"], launch["jobid"]))
    packet = read(root / "ckpt_components.json")
    saves = packet["checkpoint_saves"]
    source = dict(saves=saves, steps=packet["checkpoint_training"])
    trials.snapshot(root, source, raw["config_id"], raw["contract"]["gbs"])
    writer, = (r for r in raw["storage"]["saves"] if r["step"] == 6 and r["rank"] == 0)
    sizes = {"index.json": writer["index_bytes"]}
    sizes.update({f"step-6-rank-{r['rank']}.bin": r["tensor_bytes"]
                  for r in saves[-1]["ranks"] if r["writer_active"]})
    compare("M2 writer count", 33, len(sizes))
    compare("M2 written files", sizes, {name: pair[1] for name, pair in writer["written_files"].items()})
    before = trials.free_bytes()
    print(f"[cleanup-ckpt] before_free_bytes={before} directory={folder}", flush=True)
    # Pin the directory on Linux. Never follow links, recurse, or unlink names from a manifest.
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW) if os.name == "posix" else None
    try:
        identity = os.fstat(fd) if fd is not None else folder.lstat()
        compare("M2 directory inode", writer["directory_inode"], identity.st_ino)
        compare("M2 directory listing", set(sizes), set(os.listdir(fd if fd is not None else folder)))

        def check(name):
            path = name if fd is not None else folder / name
            info = os.stat(path, dir_fd=fd, follow_symlinks=False)
            compare("M2 file identity", writer["written_files"][name], list(ckpt_io._file_identity(info)))
            return path

        for name in sizes:
            check(name)
        for name in sizes:
            os.unlink(check(name), dir_fd=fd)
    finally:
        if fd is not None:
            os.close(fd)
    if any(folder.iterdir()):
        raise OSError("M2 directory is not empty after cleanup")
    record = dict(root=str(root), commit=sha, files=len(sizes), archive_sha256=digest)
    with receipt.open("x", encoding="utf-8") as out:
        json.dump(record, out)
    after = trials.free_bytes()
    print(f"[cleanup-ckpt] removed_files={len(sizes)} before_free_bytes={before} after_free_bytes={after}",
          flush=True)
    return record
