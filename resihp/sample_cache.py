"""Reader for the read-only SOFT sample export. Rows follow SOFT consumption order."""

import hashlib
import json
from pathlib import Path

import numpy as np


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def witness(batch, row):
    """Hash original CPU row bytes in the same order used by SOFT."""
    h = hashlib.sha256()
    for key in ("tokens", "labels", "loss_mask"):
        value = batch[key][row]
        h.update(value.numpy().tobytes() if hasattr(value, "numpy") else value.tobytes())
    return [int(batch["sample_ids"][row]), int(batch["loss_mask"][row].sum()), h.hexdigest()]


def committed_batch(rows, step, gbs, seq, cycle_size=None):
    """Every logical sample must have exactly one input-stage witness."""
    # Fixed checkpoint replicas report contiguous slices in rank order. At the
    # wrap boundary, sorting by cache ID would move the tail behind the prefix.
    if cycle_size is None:
        rows = sorted(rows)
    start = (step - 1) * gbs
    if len(rows) != gbs or any(
        len(row) != 3
        or type(row[0]) is not int
        or row[0] != (i if cycle_size is None else i % cycle_size)
        or type(row[1]) is not int
        or not 0 <= row[1] <= seq
        or not isinstance(row[2], str)
        or len(row[2]) != 64
        for i, row in enumerate(rows, start)
    ):
        raise ValueError(f"invalid consumed batch at step {step}")
    return rows


def verify_source_batches(rows, step, hashes):
    """Check the committed batch against the signed 128-row cache blocks."""
    from .eval import digest

    if len(rows) not in (256, 512, 1024) or not hashes:
        raise ValueError("missing 14B sample witnesses or source batch hashes")
    blocks = len(rows) // 128
    for j in range(blocks):
        source = (blocks * (step - 1) + j) % len(hashes)
        if digest(rows[j * 128:(j + 1) * 128]) != hashes[source]:
            raise ValueError(f"source batch hash mismatch at step {step}, block {source}")


class Samples:
    def __init__(self, config, *, verify=False):
        root = Path(config.cache).parent
        self.manifest = m = json.loads(Path(config.cache).read_text(encoding="utf-8"))
        if (m["schema_version"], m["seq_length"], m["seed"], m["split"]) != (
            1,
            config.seq,
            config.seed,
            "98,1,1",
        ):
            raise ValueError("sample cache contract mismatch")
        self.arrays = {}
        for key in ("sample_ids", "tokens", "labels", "loss_mask", "position_ids"):
            path = root / m["arrays"][key]["file"]
            if verify and file_hash(path) != m["arrays"][key]["sha256"]:
                raise ValueError(f"sample cache hash mismatch: {key}")
            self.arrays[key] = np.load(path, mmap_mode="r", allow_pickle=False)
        n = len(self.arrays["sample_ids"])
        for key, a in self.arrays.items():
            if a.shape != ((n,) if key == "sample_ids" else (n, config.seq)):
                raise ValueError(f"sample cache shape mismatch: {key}")
            if key != "loss_mask" and a.dtype.kind not in "iu":
                raise ValueError(f"expected integer array: {key}")
        window = config.batch_size * config.iterations
        if config.sample_cycle_size is not None:
            if n != config.sample_cycle_size or n < config.batch_size:
                raise ValueError("sample cache cycle size mismatch")
            window = n
        elif n < window:
            raise ValueError("sample cache does not cover training window")
        if verify:
            for start in range(0, window, 4096):
                stop = min(start + 4096, window)
                if not np.array_equal(
                    self.arrays["sample_ids"][start:stop], np.arange(start, stop)
                ):
                    raise ValueError("sample order differs from SOFT shuffled dataset indices")
        self.config = config

    def batch(self, cursor):
        import torch

        c = self.config
        start = cursor * c.batch_size
        if c.sample_cycle_size is not None:
            start %= c.sample_cycle_size
        stop = start + c.batch_size
        if stop > len(self.arrays["sample_ids"]):
            if c.sample_cycle_size is None:
                raise ValueError("sample cache does not cover training window")
            # Advanced indexing already copies the wrapped batch off the mmap.
            indices = np.arange(start, stop) % c.sample_cycle_size
            rows = {k: v[indices] for k, v in self.arrays.items()}
        else:
            rows = {k: v[start:stop].copy() for k, v in self.arrays.items()}
        for key in ("labels", "tokens"):
            if ((rows[key] < 0) | (rows[key] >= c.vocab)).any():
                raise ValueError(f"{key} outside padded vocabulary")
        mask = rows["loss_mask"]
        if not ((mask == 0) | (mask == 1)).all():
            raise ValueError("invalid loss mask")
        if not (rows["position_ids"] == np.arange(c.seq)).all():
            raise ValueError("unsupported reset position IDs")
        return {k: torch.from_numpy(v) for k, v in rows.items()}
