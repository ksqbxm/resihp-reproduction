"""Two-job HIP preflight in the training containers, before the training store exists."""

from datetime import timedelta
import json
import math
import os
from pathlib import Path
import sys
import time

from . import membership, rendezvous

PAIR = [0, 8]
TIMEOUT = timedelta(seconds=120)


def summary(rows):
    if len(rows) != 16:
        raise ValueError("expected 16 GPU receipts")
    lines = []
    for name, members, expected in (("world", range(16), 136), ("subgroup", PAIR, 10)):
        times = []
        for rank in members:
            receipt = rows[rank][name]
            seconds = receipt["elapsed_s"]
            if receipt["sum"] != expected or not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f"bad {name} all_reduce on rank {rank}: {receipt}")
            times.append(seconds)
        lines.append(f"NCCL {name} all_reduce ({len(times)} ranks) sum={expected} max={max(times):.6f} s")
    return "\n".join(lines)


def worker(local, node, host, port):
    rank = 8 * node + local
    os.environ.update(RANK=str(rank), WORLD_SIZE="16", LOCAL_RANK=str(local))
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(local)
    store = membership.connect(host, port, TIMEOUT)
    dist.init_process_group("nccl", store=store, rank=rank, world_size=16, timeout=TIMEOUT)

    def reduce(group, expected):
        value = torch.tensor([rank + 1], device=f"cuda:{local}", dtype=torch.float32)
        torch.cuda.synchronize()
        start = time.perf_counter()
        dist.all_reduce(value, op=dist.ReduceOp.SUM, group=group)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        actual = value.item()
        if actual != expected:
            raise RuntimeError(f"rank {rank}: all_reduce returned {actual}, expected {expected}")
        return dict(sum=actual, elapsed_s=elapsed)

    try:
        row = dict(world=reduce(dist.group.WORLD, 136))
        subgroup = dist.new_group(ranks=PAIR, backend="nccl", timeout=TIMEOUT)
        if rank in PAIR:
            row["subgroup"] = reduce(subgroup, 10)
        store.set(f"result/{rank}", json.dumps(row))
        # Nonmembers must not tear down WORLD while the pair is still communicating.
        store.wait([f"result/{i}" for i in range(16)])
    finally:
        dist.destroy_process_group()


def probe(run, node, head, host):
    from torch.multiprocessing import spawn

    channel = run / "rdzv" / "gpu-smoke"
    if node == 1:
        host, port = rendezvous.receive(channel, head, 0)
        client = membership.connect(host, port, TIMEOUT)
        spawn(worker, args=(node, host, port), nprocs=8)
        client.set("peer_done", "1")
        client.wait(["proceed"])
        client.set("ack", "1")
        return

    server = membership.Supervisor(range(16), host=host)
    try:
        rendezvous.announce(channel, head, host, server.port, nodes=1)
        spawn(worker, args=(node, host, server.port), nprocs=8)
        server.store.wait(["peer_done"], TIMEOUT)
        rows = [json.loads(server.store.get(f"result/{i}")) for i in range(16)]
        print(summary(rows), flush=True)
        with (run / "cross_job_gpu.json").open("x") as fp:
            json.dump(rows, fp, indent=2, allow_nan=False)
        server.store.set("proceed", "1")
        server.store.wait(["ack"], TIMEOUT)
    finally:
        server.close()


if __name__ == "__main__":
    probe(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4])
