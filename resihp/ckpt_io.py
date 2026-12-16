"""Synchronous checkpoint storage and restart for a new generation of Qwen workers."""

import json
import math
import os
from pathlib import Path
import stat
import subprocess
import time

from .qwen_layout import tiles, weights


HOME = "/public/home/qianyj1"
RESERVE_BYTES = 200_000_000_000
M2_CHECKPOINT_BYTES = 206_863_985_664  # TP4 × PP8, including the index and file block allowance
M2_RESERVE_BYTES = 60_000_000_000
M2_MIN_FREE = M2_CHECKPOINT_BYTES + M2_RESERVE_BYTES


def checkpoint_size(config):
    """One model copy, including the FP32 master and both FP32 moments."""
    elements = records = 0
    for _, shape, axis in weights(config):
        elements += math.prod(shape)
        records += 4 * sum(1 for _ in tiles(shape, axis, config.tp))
    tensor_bytes = elements * (14 if config.dtype == "bfloat16" else 16)
    # Upper bound for the JSON header and each (name, shard, offset, length)
    # record, plus one partially used block per file.
    required = tensor_bytes + 256 * records + 4096 * (config.tp * config.pp + 2)
    return tensor_bytes, required


def check_space(config, *, minimum_free_bytes=0, m2=False):
    tensor_bytes, required = checkpoint_size(config)
    try:
        human = subprocess.check_output(["df", "-h", HOME], stdin=subprocess.DEVNULL, text=True)
        available = int(subprocess.check_output(
            ["df", "-B1", "--output=avail", HOME], stdin=subprocess.DEVNULL, text=True
        ).splitlines()[-1])
    except (subprocess.SubprocessError, OSError, ValueError, IndexError) as exc:
        raise OSError(f"cannot confirm free space at {HOME}: {exc}") from exc
    remaining = available - required
    reserve = M2_RESERVE_BYTES if m2 else RESERVE_BYTES
    threshold = max(minimum_free_bytes, M2_MIN_FREE if m2 else 0, required + reserve)
    if available < threshold:
        raise OSError(
            f"{human}checkpoint blocked: available={available}, required={required}, "
            f"remaining={remaining}, reserve={reserve}, minimum_free={threshold}, "
            f"shortfall={threshold-available} bytes"
        )
    return dict(df_h=human, available_bytes=available, tensor_bytes=tensor_bytes,
                required_bytes=required, remaining_bytes=remaining, reserve_bytes=reserve,
                minimum_free_bytes=threshold)


def _file_identity(info):
    # Device IDs can differ across NFS clients. Inodes identify each writer's
    # own file on the shared filesystem, also after its atomic rename.
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not info.st_ino:
        raise OSError("unsafe checkpoint file")
    return info.st_ino, info.st_size


class _Slot:
    """Rank 0's in-memory ownership receipt for one freshly created M2 directory."""

    def __init__(self, directory, step):
        self.directory, self.step = directory, step
        self.identity = directory.stat()
        self.files = {}

    def retire(self):
        start = time.monotonic_ns()
        folder = self.directory
        if (self.step not in (4, 5) or not self.files
                or folder.name != f"iter_{self.step:07d}" or folder.resolve(strict=True) != folder
                or not os.path.samestat(self.identity, folder.lstat())):
            raise OSError("cannot retire an unowned, incomplete or retained checkpoint")
        # Validate the entire listing before removing even the index. Never walk
        # subdirectories or accept a path supplied by a checkpoint on disk.
        if set(os.listdir(folder)) != set(self.files):
            raise OSError("unexpected checkpoint directory contents")
        for name, identity in self.files.items():
            if _file_identity((folder / name).lstat()) != identity:
                raise OSError("checkpoint file changed after publication")
        for name in self.files:
            (folder / name).unlink()
        folder.rmdir()
        end = time.monotonic_ns()
        return dict(step=self.step, start_ns=start, end_ns=end, duration_s=(end - start) / 1e9,
                    bytes=sum(size for _, size in self.files.values()), files=len(self.files))


def reserve_slot(run, step):
    """Called on rank 0 before the existing commit_progress collective."""
    base = Path(HOME) / "harry/lxh/e2e_runs"
    run = Path(run)
    parent = run / "checkpoints"
    if (step not in (4, 5, 6) or run == base or not run.is_relative_to(base)
            or run.resolve(strict=True) != run or parent.is_symlink()
            or any(part in {"iter_0000002", "measurements", "atomic256-20261211-114034"}
                   for part in run.parts)):
        raise OSError("unsafe M2 checkpoint destination")
    folder = parent / f"iter_{step:07d}"
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    return _Slot(folder, step)


def save(run, path, plan, group, writer, *, slot=None, reserved=False):
    """Only replica 0 writes. Everyone waits for publication via the result of the write."""
    import torch.distributed as dist

    from .checkpoint import CheckpointError
    from .qwen_state import checkpoint_index, write_shard

    path = Path(path)
    # Production reserves a fresh directory on rank 0 before commit_progress.
    # Standalone callers without that collective need the same ownership gate.
    # Never probe the future index on other NFS clients: a miss may outlive
    # the atomic rename, including across a process restart on that host.
    if not reserved:
        status = [None]
        if writer and slot is None:
            try:
                path.parent.mkdir(mode=0o700, parents=True, exist_ok=False)
            except FileExistsError:
                status[0] = f"checkpoint destination already in use: {path.parent}"
            except OSError as exc:
                status[0] = str(exc)
        if dist.get_world_size(group) > 1:
            dist.broadcast_object_list(status, src=0, group=group)
        if status[0]:
            raise CheckpointError(status[0])
    active = run.runtime.replica_id == 0
    records = [None] * dist.get_world_size(group) if writer else None
    entries, issue = {}, None
    tensor_bytes = index_bytes = 0
    shard_identity = shard_end = published = published_unix = None
    started = time.monotonic_ns()
    try:
        if slot is not None and (not writer or slot.step != run.cursor or path != slot.directory / "index.json"):
            raise ValueError("checkpoint does not match reserved M2 directory")
        if active:
            shard = path.with_name(f"step-{run.cursor}-rank-{run.runtime.rank}.bin")
            tmp = shard.with_suffix(".bin.tmp")
            with tmp.open("xb") as stream:
                entries = write_shard(run, plan.config, stream, shard.name)
                tensor_bytes = stream.tell()
                if run.cursor in (4, 5, 6):
                    shard_identity = _file_identity(os.fstat(stream.fileno()))
            os.replace(tmp, shard)
            shard_end = time.monotonic_ns()
    except Exception as exc:
        issue = f"rank {run.runtime.rank}: {exc}"
    dist.gather_object((issue, entries, shard_identity), records, dst=0, group=group)
    outcome = [None]
    if writer:
        try:
            errors = [error for error, _, _ in records if error]
            if errors:
                raise CheckpointError("; ".join(errors))
            payload = checkpoint_index(run, plan, [r[:2] for r in records], version=4)
            tmp = path.with_suffix(".json.tmp")
            with tmp.open("xb") as stream:
                index_bytes = stream.write(json.dumps(payload).encode())
                stream.flush()
                os.fsync(stream.fileno())
                if slot is not None:
                    index_identity = _file_identity(os.fstat(stream.fileno()))
            os.replace(tmp, path)
            published = time.monotonic_ns()
            published_unix = time.time_ns()
        except Exception as exc:
            outcome[0] = f"checkpoint not published: {exc}"
    dist.broadcast_object_list(outcome, src=0, group=group)
    end = time.monotonic_ns()
    if outcome[0]:
        raise CheckpointError(outcome[0])
    ownership = {}
    if slot is not None:
        slot.files = {"index.json": index_identity}
        slot.files.update({f"step-{run.cursor}-rank-{r}.bin": identity
                           for r, (_, _, identity) in enumerate(records) if identity is not None})
        if slot.step == 6:
            ownership = dict(directory_inode=slot.identity.st_ino, written_files=slot.files)
    elapsed = (end - started) / 1e9
    return dict(duration_s=elapsed, bytes=tensor_bytes + index_bytes, tensor_bytes=tensor_bytes,
                writer_active=active, fields=len(entries), step=run.cursor,
                start_ns=started, shard_end_ns=shard_end, published_ns=published, end_ns=end,
                published_unix_ns=published_unix,
                blocking_s=elapsed, index_bytes=index_bytes, **ownership,
                shard_write_s=(shard_end - started) / 1e9 if active else 0.0)


def load(run, path, plan, group, device, *, spans=None):
    """Install only this worker's logical slices, using the saved optimizer/data cursor."""
    import torch

    from .checkpoint import CheckpointError
    from .observe import timed
    from .qwen_state import gather, parse_index, prepare_optimizer, read_shards

    path = Path(path)
    error = progress = None
    started_unix = time.time_ns()
    started = time.monotonic_ns()
    try:
        with timed(spans, "index_read_parse"):
            data = path.read_bytes()
            index, _ = parse_index(data, plan, plan, restart=True)
        with timed(spans, "adam_state_alloc"):
            prepare_optimizer(run, index["step"], index["effective_tokens"])
        with timed(spans, "shards_read_install"):
            fields, tensor_bytes = read_shards(run, plan.config, path, index)
        with timed(spans, "install_sync"):
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)
        end = time.monotonic_ns()
        progress = (run.cursor, run.effective_tokens)
    except Exception as exc:
        error = f"rank {run.runtime.rank}: {exc}"
    with timed(spans, "load_consensus"):
        reports = gather((error, progress), group)
        failures = [msg for msg, _ in reports if msg]
        if failures or len({state for _, state in reports}) != 1:
            raise CheckpointError("; ".join(failures) or "inconsistent restart progress")
    return dict(duration_s=(end - started) / 1e9, start_ns=started, end_ns=end, index_bytes=len(data),
                start_unix_ns=started_unix,
                bytes=tensor_bytes + len(data), tensor_bytes=tensor_bytes,
                fields=fields, step=run.cursor)


def verify(run, path, plan):
    """Optional untimed diagnostic. Compare every local field to the live post-save model."""
    from dataclasses import replace

    from .checkpoint import CheckpointError
    from .qwen_state import parse_index, read_shards

    path = Path(path)
    index, _ = parse_index(path.read_bytes(), replace(plan, step=run.cursor), plan, restart=True)
    if index["step"] != run.cursor or index["effective_tokens"] != run.effective_tokens:
        raise CheckpointError("checkpoint progress mismatch")
    read_shards(run, plan.config, path, index, verify=True)
