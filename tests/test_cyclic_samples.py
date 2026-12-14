"""The fixed 14B run wraps sample IDs, while the training cursor keeps increasing."""

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from resihp import qwen_state
from resihp.config import TrainConfig
from resihp.eval import digest
from resihp.sample_cache import Samples, committed_batch, file_hash, verify_source_batches, witness


@pytest.fixture
def cyclic(tmp_path):
    # Use the real row and batch counts with just two tokens per sample.
    ids = np.arange(192000, dtype=np.int64)
    tokens = np.stack((ids % 31, ids % 29), axis=1)
    arrays = dict(sample_ids=ids, tokens=tokens, labels=tokens + 1,
                  position_ids=np.tile([0, 1], (len(ids), 1)), loss_mask=np.ones(tokens.shape, np.float32))
    meta = {}
    for name, values in arrays.items():
        file = tmp_path / (name + ".npy")
        np.save(file, values)
        meta[name] = dict(file=file.name, sha256=file_hash(file))
    path = tmp_path / "samples.json"
    path.write_text(json.dumps(dict(schema_version=1, seed=1234, split="98,1,1", seq_length=2, arrays=meta)))
    return TrainConfig(12, 40, 4, 1024, 1, 1234, 4, 8, 8, 376, model_family="qwen3",
                       seq=2, vocab=32, cache=str(path), sample_cycle_size=192000)


def test_boundary_order_and_source_digests(cyclic):
    data = Samples(cyclic, verify=True)
    batch = data.batch(187)
    ids = list(range(191488, 192000)) + list(range(512))
    assert batch["sample_ids"].tolist() == ids
    assert data.batch(188)["sample_ids"].tolist() == list(range(512, 1536))
    assert data.batch(375)["sample_ids"].tolist() == list(range(1024))
    rows = [witness(batch, i) for i in range(1024)]
    assert committed_batch(rows, 188, 1024, 2, 192000) == [witness(data.arrays, i) for i in ids]
    hashes = [None] * 1500
    for block in (1496, 1497, 1498, 1499, 0, 1, 2, 3):
        hashes[block] = digest([witness(data.arrays, block * 128 + i) for i in range(128)])
    verify_source_batches(rows, 188, hashes)
    for bad in (rows[:-1], rows[:-1] + rows[:1], sorted(rows)):
        with pytest.raises(ValueError, match="invalid consumed batch"):
            committed_batch(bad, 188, 1024, 2, 192000)
    batch["tokens"][512, 0] = 31
    assert data.arrays["tokens"][0, 0] == 0
    rows[512] = witness(batch, 512)
    with pytest.raises(ValueError, match="block 0"):
        verify_source_batches(rows, 188, hashes)


def test_restore_cursor_and_committed_tokens(cyclic, monkeypatch):
    data = Samples(cyclic)
    assert data.batch(6)["sample_ids"].tolist() == list(range(6144, 7168))
    batch = data.batch(187)
    rows = [witness(batch, i) for i in range(1024)]
    for dp in (8, 4, 2, 1):
        width = 1024 // dp
        run = SimpleNamespace(cursor=188, runtime=SimpleNamespace(optimizer=SimpleNamespace(completed=188),
                              sample_witnesses=rows[:width]), effective_tokens=187*2048)
        records = [((188, 188, run.effective_tokens), rows[i:i+width]) for i in range(0, 1024, width)]
        monkeypatch.setattr(qwen_state, "gather", lambda value, group: records)
        plan = SimpleNamespace(config=replace(cyclic, dp=dp))
        assert qwen_state.commit_progress(run, plan, None) == 188
        assert run.effective_tokens == 188*2048


def test_finite_cache_stays_finite(cyclic):
    with pytest.raises(ValueError, match="cycle size"):
        Samples(replace(cyclic, sample_cycle_size=191488))
    with pytest.raises(ValueError, match="training window"):
        Samples(replace(cyclic, sample_cycle_size=None))
    finite = Samples(replace(cyclic, sample_cycle_size=None, iterations=187))
    assert len(finite.batch(186)["tokens"]) == 1024
    with pytest.raises(ValueError, match="training window"):
        finite.batch(187)
