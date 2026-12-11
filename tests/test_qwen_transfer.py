"""Count production Qwen recovery traffic without allocating model tensors."""

import math

import pytest

from resihp.config import TrainConfig
from resihp.plan import build_plan
from resihp.qwen_layout import owns, tiles, weights
from resihp.qwen_transfer import FIELDS, PACKET_BYTES, packets, rank_work


@pytest.mark.parametrize("world_size,installed", [(32, 69368), (64, 138904), (256, 556120)])
def test_8b_single_gpu_payload(world_size, installed):
    c = TrainConfig(
        model_dim=4096, num_layers=36, num_heads=32, batch_size=world_size, micro_batch_size=1,
        seed=1234, tp=4, pp=4, dp=world_size // 16, iterations=7, model_family="qwen3",
        ffn=12288, groups=8, kv=128, vocab=152064, seq=2048, dtype="bfloat16",
    )
    limits = dict(memory_budget=128 << 30, sequence_length=c.seq, vocab_size=c.vocab)
    old = build_plan(c, step=0, version=0, **limits)
    new = build_plan(c, step=2, version=1, previous=old, failed_ranks=[13], **limits)
    index = {}
    for name, shape, axis in weights(c):
        stride = 1 if axis is None else math.prod(shape) // shape[axis]
        for start, width in tiles(shape, axis, c.tp):
            for field in FIELDS:
                size = width * stride * (2 if field == "param" else 4)
                index[f"{name}/{start}/{field}"] = ("shard.bin", 0, size, "")

    reports = []
    for stage in old.stages:
        names = [name for name, _, _ in weights(c) if owns(
            name, range(*stage.layer_range), stage.stage_id == 0, stage.stage_id == c.pp - 1
        )]
        for slot, rank in enumerate(stage.tp_members):
            if rank in new.live_ranks:
                reports.append((rank, stage.tp_degree, slot, names))

    sends, receives = {}, {}
    count = 0
    for rank in new.live_ranks:
        direct, links = rank_work(new, rank, reports, index)
        assert not direct["checkpoint"]
        if rank >= 32:
            assert not links
        count += sum(map(len, direct.values()))
        for (donor, target), blocks in links.items():
            assert donor != target and rank in (donor, target)
            if rank == donor:
                sends[donor, target] = blocks
            else:
                receives[donor, target] = blocks
                count += len(blocks)
        if rank == 0:
            incoming = [b for (_, target), blocks in links.items() if target == 0 for b in blocks]
            assert (len(direct["local"]), len(direct["peer"]) + len(incoming)) == (2472, 416)
            assert sum(b.size for b in incoming) == 1_350_802_432

    assert count == installed
    assert sends == receives
    assert len(sends) == 26
    assert sum(map(len, sends.values())) == 13_896
    sizes = [size for blocks in sends.values() for batch, size in packets(blocks)]
    assert len(sizes) == 1434
    assert 0 < min(sizes) <= max(sizes) <= PACKET_BYTES == 32 << 20
    assert sum(sizes) == 46_541_358_080
