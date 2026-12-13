"""Synchronous checkpoint storage and restart for a new generation of Qwen workers."""

import json
import math
import os
from pathlib import Path
import subprocess
import time

from .qwen_layout import tiles, weights


HOME = "/public/home/qianyj1"
RESERVE_BYTES = 200_000_000_000


def check_space(config):
    """One model copy, including the FP32 master and both FP32 moments."""
    elements = records = 0
    for _, shape, axis in weights(config):
        elements += math.prod(shape)
        records += 4 * sum(1 for _ in tiles(shape, axis, config.tp))
    tensor_bytes = elements * (14 if config.dtype == "bfloat16" else 16)
    # Upper bound for the JSON header and each (name, shard, offset, length)
    # record, plus one partially used block per file in the 8B layout.
    required = tensor_bytes + 256 * records + 4096 * (config.tp * config.pp + 2)
    try:
        human = subprocess.check_output(["df", "-h", HOME], stdin=subprocess.DEVNULL, text=True)
        available = int(subprocess.check_output(
            ["df", "-B1", "--output=avail", HOME], stdin=subprocess.DEVNULL, text=True
        ).splitlines()[-1])
    except (subprocess.SubprocessError, OSError, ValueError, IndexError) as exc:
        raise OSError(f"cannot confirm free space at {HOME}: {exc}") from exc
    remaining = available - required
    if remaining < RESERVE_BYTES:
        raise OSError(
            f"{human}checkpoint blocked: available={available}, required={required}, "
            f"remaining={remaining}, reserve={RESERVE_BYTES}, shortfall={RESERVE_BYTES-remaining} bytes"
        )
    return dict(df_h=human, available_bytes=available, tensor_bytes=tensor_bytes,
                required_bytes=required, remaining_bytes=remaining, reserve_bytes=RESERVE_BYTES)


def save(run, path, plan, group, writer):
    """Only replica 0 writes. Everyone waits for publication via the result of the write."""
    import torch.distributed as dist

    from .checkpoint import CheckpointError
    from .qwen_state import checkpoint_index, write_shard

    path = Path(path)
    active = run.runtime.replica_id == 0
    records = [None] * dist.get_world_size(group) if writer else None
    entries, issue = {}, None
    tensor_bytes = index_bytes = 0
    started = time.monotonic()
    try:
        if active:
            path.parent.mkdir(parents=True, exist_ok=True)
            shard = path.with_name(f"step-{run.cursor}-rank-{run.runtime.rank}.bin")
            if shard.exists() or path.exists():
                raise FileExistsError(f"checkpoint destination already in use: {path.parent}")
            tmp = shard.with_suffix(".bin.tmp")
            with tmp.open("xb") as stream:
                entries = write_shard(run, plan.config, stream, shard.name)
                tensor_bytes = stream.tell()
            os.replace(tmp, shard)
    except Exception as exc:
        issue = f"rank {run.runtime.rank}: {exc}"
    write_s = time.monotonic() - started if active else 0.0
    dist.gather_object((issue, entries), records, dst=0, group=group)
    outcome = [None]
    if writer:
        try:
            errors = [error for error, _ in records if error]
            if errors:
                raise CheckpointError("; ".join(errors))
            payload = checkpoint_index(run, plan, records, version=4)
            tmp = path.with_suffix(".json.tmp")
            with tmp.open("xb") as stream:
                index_bytes = stream.write(json.dumps(payload).encode())
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, path)
        except Exception as exc:
            outcome[0] = f"checkpoint not published: {exc}"
    dist.broadcast_object_list(outcome, src=0, group=group)
    elapsed = time.monotonic() - started
    if outcome[0]:
        raise CheckpointError(outcome[0])
    return dict(duration_s=elapsed, bytes=tensor_bytes + index_bytes, tensor_bytes=tensor_bytes,
                writer_active=active, fields=len(entries), step=run.cursor, shard_write_s=write_s)


def _read_index(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        # Other writing nodes may still have a negative lookup from before publication.
        os.listdir(path.parent)
        return path.read_bytes()


def load(run, path, plan, group, device):
    """Install only this worker's logical slices, using the saved optimizer/data cursor."""
    import torch

    from .checkpoint import CheckpointError
    from .qwen_state import gather, parse_index, prepare_optimizer, read_shards

    path = Path(path)
    error = progress = None
    started = time.monotonic()
    try:
        data = _read_index(path)
        index, _ = parse_index(data, plan, plan, restart=True)
        prepare_optimizer(run, index["step"], index["effective_tokens"])
        fields, tensor_bytes = read_shards(run, plan.config, path, index)
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.monotonic() - started
        progress = (run.cursor, run.effective_tokens)
    except Exception as exc:
        error = f"rank {run.runtime.rank}: {exc}"
    reports = gather((error, progress), group)
    failures = [msg for msg, _ in reports if msg]
    if failures or len({state for _, state in reports}) != 1:
        raise CheckpointError("; ".join(failures) or "inconsistent restart progress")
    return dict(duration_s=elapsed, bytes=tensor_bytes + len(data), tensor_bytes=tensor_bytes,
                fields=fields, step=run.cursor)


def verify(run, path, plan):
    """Optional untimed diagnostic. Compare every local field to the live post-save model."""
    from dataclasses import replace

    from .checkpoint import CheckpointError
    from .qwen_state import parse_index, read_shards

    path = Path(path)
    index, _ = parse_index(_read_index(path), replace(plan, step=run.cursor), plan, restart=True)
    if index["step"] != run.cursor or index["effective_tokens"] != run.effective_tokens:
        raise CheckpointError("checkpoint progress mismatch")
    read_shards(run, plan.config, path, index, verify=True)
