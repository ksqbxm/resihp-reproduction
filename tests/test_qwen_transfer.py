"""Count production Qwen recovery traffic without allocating model tensors."""

import math

import pytest

from resihp.config import TrainConfig
from resihp.memory import qwen_memory_budget
from resihp.plan import build_plan
from resihp.qwen_layout import owns, tiles, weights
from resihp.qwen_transfer import FIELDS, PACKET_BYTES, packets, rank_work


@pytest.mark.parametrize("world_size,installed", [(32, 69368), (64, 138904), (256, 556120)])
def test_8b_single_gpu_payload(world_size, installed):
    c = TrainConfig(
        model_dim=4096, num_layers=36, num_heads=32, batch_size=world_size, micro_batch_size=1,
        seed=1234, tp=4, pp=4, dp=world_size // 16, iterations=7, model_family="qwen3",
        ffn=12288, groups=8, kv=128, vocab=152064, seq=2048, dtype="bfloat16",
        initial_layer_ranges=[[0, 10], [10, 20], [20, 30], [30, 36]],
    )
    limits = dict(memory_budget=qwen_memory_budget(68_702_699_520, 36), sequence_length=c.seq, vocab_size=c.vocab)
    old = build_plan(c, step=0, version=0, **limits)
    new = build_plan(c, step=2, version=1, previous=old, failed_ranks=[13], **limits)
    assert [s.stage_layers for s in old.stages] == [10, 10, 10, 6] * c.dp
    assert [s.stage_layers for s in new.stages] == [11, 10, 10, 5] + [10, 10, 10, 6] * (c.dp - 1)
    assert [s.tp_degree for s in new.stages[:4]] == [4, 4, 4, 2]
    assert set(new.live_ranks) - set(new.active_ranks) == {15}
    for plan in (old, new):
        assert {p.micro_batch: p.replica_id for p in plan.placements if p.stage_id == 0} == {
            i: i // 16 for i in range(world_size)
        }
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
        direct, links = rank_work(new, rank, reports)
        for blocks in (*direct.values(), *links.values()):
            for block in blocks:
                assert block.size == index[f"{block.name}/{block.start}/{block.field}"][2]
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
            assert (len(direct["local"]), len(direct["peer"]) + len(incoming)) == (2680, 208)
            assert sum(b.size for b in incoming) == 675_401_216

    assert count == installed
    assert sends == receives
    assert len(sends) == 26
    assert sum(map(len, sends.values())) == 8_904
    sizes = [size for blocks in sends.values() for batch, size in packets(blocks)]
    assert len(sizes) == 938
    assert 0 < min(sizes) <= max(sizes) <= PACKET_BYTES == 32 << 20
    assert sum(sizes) == 30_331_728_896
