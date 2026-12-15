"""Two-job TCP probe on the hosts, then 16-rank NCCL checks in the training image."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import hashlib
import os
from pathlib import Path
import socket
import sys
import time

from . import rendezvous


TIMEOUT = 60
GPU_TIMEOUT = timedelta(seconds=120)
PAIR = (0, 8)


def smoke_node(directory: str, head: str, node: int):
    if node not in (0, 1):
        raise ValueError("expected global node 0 or 1")
    token = hashlib.sha256(directory.encode()).hexdigest()

    def message(index, port):
        return f"{token} {index} {port}\n".encode()

    def probe():
        host, port = rendezvous.receive(directory, head, node, timeout=TIMEOUT)
        if host != head:
            raise RuntimeError("unexpected smoke endpoint")
        request = message(node, port)
        with socket.create_connection((host, port), timeout=TIMEOUT) as conn, conn.makefile("rb") as reader:
            conn.sendall(request)
            if reader.readline(128) != b"OK " + request:
                raise RuntimeError("invalid smoke reply")
        return port

    if node == 0:
        with socket.socket() as listener, ThreadPoolExecutor(max_workers=1) as pool:
            listener.bind((head, 0))
            port = listener.getsockname()[1]
            listener.listen(2)
            listener.settimeout(TIMEOUT)
            local = pool.submit(probe)
            rendezvous.announce(directory, head, head, port, 2, timeout=TIMEOUT)
            pending = {message(i, port) for i in (0, 1)}
            while pending:
                with listener.accept()[0] as conn, conn.makefile("rb") as reader:
                    conn.settimeout(TIMEOUT)
                    request = reader.readline(128)
                    if request not in pending:
                        raise RuntimeError("unexpected or duplicate smoke node")
                    pending.remove(request)
                    conn.sendall(b"OK " + request)
            local.result()
    else:
        port = probe()
    print(f"[smoke] node={node} endpoint={head}:{port} OK", flush=True)


def gpu_worker(local, node, host, port, folder):
    import torch
    import torch.distributed as dist
    from .eval import write
    from .membership import connect

    rank = node * 8 + local
    torch.cuda.set_device(local)
    store = connect(host, port, GPU_TIMEOUT)
    dist.init_process_group("nccl", store=store, rank=rank, world_size=16, timeout=GPU_TIMEOUT)

    def reduce(group, expected):
        tensor = torch.tensor([rank + 1], device=f"cuda:{local}", dtype=torch.float32)
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
        torch.cuda.synchronize()
        elapsed = time.perf_counter_ns() - start
        value = tensor.item()
        if value != expected:
            raise RuntimeError(f"rank {rank} all_reduce expected {expected}, got {value}")
        return dict(value=value, ns=elapsed)

    try:
        world = reduce(dist.group.WORLD, 136)
        # All 16 ranks create the subgroup in order. Only its two members reduce.
        group = dist.new_group(ranks=list(PAIR), backend="nccl", timeout=GPU_TIMEOUT)
        pair = reduce(group, 10) if rank in PAIR else None
        write(folder / f"ranks/{rank}.json", dict(rank=rank, world=world, pair=pair))
        # Keep the world alive through the pair check without a third NCCL collective.
        if rank in PAIR:
            store.set(f"pair/{rank}", "ok")
        store.wait([f"pair/{r}" for r in PAIR], GPU_TIMEOUT)
    finally:
        dist.destroy_process_group()


def gpu_node(directory, head, store_ip, node):
    import torch.multiprocessing as mp
    from .eval import COMPONENT_ENV, compare
    from .membership import Supervisor, connect

    for key, value in COMPONENT_ENV.items():
        compare(key, value, os.environ.get(key))
    supervisor = Supervisor(range(16), host=store_ip, port=0) if node == 0 else None
    try:
        if supervisor:
            with ThreadPoolExecutor(max_workers=1) as pool:
                local = pool.submit(rendezvous.receive, directory, head, node)
                receipt = rendezvous.announce(directory, head, store_ip, supervisor.port, 2)
                host, port = local.result()
            rendezvous.publish(directory, host, port, **receipt)
        else:
            host, port = rendezvous.receive(directory, head, node)
        mp.spawn(gpu_worker, args=(node, host, port, directory.parent), nprocs=8, join=True)
        if supervisor:
            supervisor.store.wait(["smoke/peer_done"], GPU_TIMEOUT)
        else:
            connect(host, port, GPU_TIMEOUT).set("smoke/peer_done", "ok")
    finally:
        if supervisor:
            supervisor.close()


def verify_gpu(folder):
    """Read receipts only after both Slurm steps drained, never poll NFS."""
    from .eval import read

    rows = [read(folder / f"ranks/{r}.json") for r in range(16)]
    summary = dict(backend="nccl", ranks=rows)
    for name, ranks, expected in (("world", range(16), 136), ("pair", PAIR, 10)):
        for rank, row in enumerate(rows):
            data = row[name]
            if row["rank"] != rank or (rank in ranks) != (data is not None):
                raise ValueError(f"invalid {name} membership for rank {rank}")
            if data is not None and (data["value"] != expected or type(data["ns"]) is not int or data["ns"] <= 0):
                raise ValueError(f"invalid {name} all_reduce on rank {rank}: {data}")
        maximum = max(rows[r][name]["ns"] for r in ranks)
        summary[name] = dict(ranks=list(ranks), value=expected, max_ns=maximum)
        print(f"[smoke] NCCL {name} ranks={list(ranks)} all_reduce SUM={expected} "
              f"max_ms={maximum / 1e6:.6f} OK", flush=True)
    return summary


if __name__ == "__main__":
    gpu_node(Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]))
