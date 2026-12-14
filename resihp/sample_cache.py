"""Reader for the read-only SOFT sample export. Rows follow SOFT consumption order."""

import hashlib
import json
from pathlib import Path


def verify_batch(rows, step, gbs, hashes):
    """Verify SOFT's ordered 128-row witnesses, including a mid-batch cycle wrap."""
    from .chain_contract import digest

    if step < 1 or not hashes or gbs <= 0 or gbs % 128 or len(rows) != gbs:
        raise ValueError("invalid shared batch dimensions")
    for offset in range(0, gbs, 128):
        block = ((step - 1) * gbs + offset) // 128 % len(hashes)
        group = rows[offset:offset+128]
        if ([r[0] for r in group] != list(range(128 * block, 128 * (block + 1)))
                or digest(group) != hashes[block]):
            raise ValueError(f"shared sample mismatch at step {step}, block {block}")
    return digest(rows)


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


def committed_batch(rows, step, gbs, seq):
    """Every logical sample must have exactly one input-stage witness."""
    rows = sorted(rows)
    start = (step - 1) * gbs
    if len(rows) != gbs or any(
        len(row) != 3
        or type(row[0]) is not int
        or row[0] != i
        or type(row[1]) is not int
        or not 0 <= row[1] <= seq
        or not isinstance(row[2], str)
        or len(row[2]) != 64
        for i, row in enumerate(rows, start)
    ):
        raise ValueError(f"invalid consumed batch at step {step}")
    return rows


class Samples:
    def __init__(self, config, *, verify=False):
        import numpy as np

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
        if config.chain:
            window = n
            if n < config.batch_size or n % 128:
                raise ValueError("invalid shared sample cycle")
        if n < window:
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
        import numpy as np
        import torch

        c = self.config
        n = len(self.arrays["sample_ids"])
        start = cursor * c.batch_size
        if c.chain:
            start %= n
        stop = start + c.batch_size
        sl = np.arange(start, stop) % n if c.chain and stop > n else slice(start, stop)
        rows = {k: v[sl] for k, v in self.arrays.items()}
        for key in ("labels", "tokens"):
            if ((rows[key] < 0) | (rows[key] >= c.vocab)).any():
                raise ValueError(f"{key} outside padded vocabulary")
        mask = rows["loss_mask"]
        if not ((mask == 0) | (mask == 1)).all():
            raise ValueError("invalid loss mask")
        if not (rows["position_ids"] == np.arange(c.seq)).all():
            raise ValueError("unsupported reset position IDs")
        return {k: torch.from_numpy(np.array(v, copy=True)) for k, v in rows.items()}
