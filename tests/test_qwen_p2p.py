"""Exchange a real packed Qwen state packet in both directions."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from resihp import qwen_state
from resihp.qwen_transfer import Block, FIELDS


def _transfer(rank, store, backend):
    torch.set_num_threads(1)
    device = torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    group = dist.new_group([0, 1], backend=backend, timeout=timedelta(seconds=60))
    try:
        dist.all_reduce(torch.ones(1, device=device), group=group)
        name = "layers.0.mlp.down.weight"
        stage = SimpleNamespace(shards={name: None}, tp_rank=0)
        for donor in (0, 1):
            # A strided 3x3 slice places the first FP32 field at byte offset 18.
            src = {}
            blocks = []
            for i, field in enumerate(FIELDS):
                dtype = torch.bfloat16 if field == "param" else torch.float32
                values = torch.arange(15, device=device).reshape(3, 5) + 100 * donor + i * 16
                src[field] = values.to(dtype)
                blocks.append(Block(name, field, 1, 1, 3, 9 * src[field].element_size()))
            old = SimpleNamespace(stage=stage, field=lambda _, key: src[key])
            sending = rank == donor
            if sending:
                packet = torch.cat([qwen_state._source_bytes(old, b) for b in blocks])
            else:
                packet = torch.empty(sum(b.size for b in blocks), device=device, dtype=torch.uint8)
            qwen_state._exchange(packet, 1 - rank, sending, group)
            if not sending:
                dst = {f: torch.full_like(v, -1) for f, v in src.items()}
                new = SimpleNamespace(stage=stage, field=lambda _, key: dst[key])
                offset = 0
                for block in blocks:
                    qwen_state._install(new, block, packet.narrow(0, offset, block.size))
                    offset += block.size
                    expected = torch.full_like(src[block.field], -1)
                    expected[:, 1:4] = src[block.field][:, 1:4]
                    assert torch.equal(dst[block.field], expected), block.field
    finally:
        dist.destroy_process_group(group)
        dist.destroy_process_group()


@pytest.mark.parametrize("backend", [
    "gloo",
    pytest.param("nccl", marks=pytest.mark.skipif(
        not dist.is_nccl_available() or torch.cuda.device_count() < 2,
        reason="requires two CUDA/HIP devices and NCCL/RCCL",
    )),
])
def test_packed_state_exchange(tmp_path, backend):
    torch.multiprocessing.spawn(_transfer, args=((tmp_path / "store").as_uri(), backend), nprocs=2)
