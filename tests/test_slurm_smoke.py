"""Exercise the real cross-step bootstrap and echo on loopback."""

from concurrent.futures import ThreadPoolExecutor
import socket
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from resihp import slurm_smoke


HOST = "127.0.0.1"


def test_two_nodes_share_one_dynamic_port(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(slurm_smoke, "TIMEOUT", 5)
    directory = tmp_path / "not-created"
    with ThreadPoolExecutor(max_workers=2) as pool:
        workers = [pool.submit(slurm_smoke.smoke_node, str(directory), HOST, i) for i in (1, 0)]
        for worker in workers:
            worker.result(timeout=10)
    lines = sorted(capsys.readouterr().out.splitlines())
    port = int(lines[0].split(":")[-1].split()[0])
    assert 0 < port < 65536
    assert lines == [f"[smoke] node={i} endpoint={HOST}:{port} OK" for i in (0, 1)]
    assert not directory.exists()


def test_wrong_smoke_reply_fails(monkeypatch):
    with socket.socket() as server, ThreadPoolExecutor(max_workers=1) as pool:
        server.bind((HOST, 0))
        server.listen()
        server.settimeout(5)
        monkeypatch.setattr(slurm_smoke.rendezvous, "receive", lambda *a, **kw: server.getsockname())
        worker = pool.submit(slurm_smoke.smoke_node, "smoke", HOST, 1)
        with server.accept()[0] as conn:
            conn.settimeout(5)
            assert conn.recv(128)
            conn.sendall(b"wrong trial\n")
        with pytest.raises(RuntimeError, match="invalid smoke reply"):
            worker.result(timeout=5)


@pytest.mark.parametrize("bad", [None, "world", "pair"])
def test_gpu_reductions_and_receipts(tmp_path, monkeypatch, bad):
    from resihp import membership

    store = Mock()
    monkeypatch.setattr(membership, "connect", lambda *args: store)
    dist = Mock()
    torch = Mock(distributed=dist)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    calls = []

    def tensor(values, device, dtype):
        assert device == f"cuda:{rank % 8}" and values == [rank + 1] and dtype is torch.float32
        return SimpleNamespace()

    def reduce(tensor, *, op, group):
        name = "world" if group is dist.group.WORLD else "pair"
        assert op is dist.ReduceOp.SUM
        assert name == "world" or group is dist.new_group.return_value
        calls.append((name, rank))
        tensor.item = lambda: 0 if bad == name else (136 if name == "world" else 10)

    torch.tensor.side_effect = tensor
    dist.all_reduce.side_effect = reduce
    for rank in range(16):
        if bad:
            with pytest.raises(RuntimeError, match="rank 0 all_reduce expected"):
                slurm_smoke.gpu_worker(0, 0, HOST, 1234, tmp_path)
            dist.destroy_process_group.assert_called_once()
            assert not (tmp_path / "ranks/0.json").exists()
            return
        slurm_smoke.gpu_worker(rank % 8, rank // 8, HOST, 1234, tmp_path)
        torch.cuda.set_device.assert_called_with(rank % 8)
        dist.init_process_group.assert_called_with("nccl", store=store, rank=rank, world_size=16,
                                                   timeout=slurm_smoke.GPU_TIMEOUT)
        dist.new_group.assert_called_with(ranks=[0, 8], backend="nccl", timeout=slurm_smoke.GPU_TIMEOUT)
    assert dist.new_group.call_count == dist.destroy_process_group.call_count == 16
    assert torch.cuda.synchronize.call_count == 36
    assert [rank for name, rank in calls if name == "world"] == list(range(16))
    assert [rank for name, rank in calls if name == "pair"] == [0, 8]
    data = slurm_smoke.verify_gpu(tmp_path)
    assert data["world"]["value"] == 136 and data["pair"]["value"] == 10
    assert data["pair"]["max_ns"] == max(data["ranks"][r]["pair"]["ns"] for r in (0, 8))


def test_smoke_node_executes_container_only_after_tcp(monkeypatch):
    from resihp import slurm_steps

    monkeypatch.setenv("SLURM_JOB_ID", "101")
    monkeypatch.setenv("SLURM_STEP_ID", "7")
    monkeypatch.setenv("SLURMD_NODENAME", "z")
    events = []
    monkeypatch.setattr(slurm_smoke, "smoke_node", lambda *args: events.append(args))
    monkeypatch.setattr(slurm_steps.os, "execvp", lambda exe, cmd: events.append(cmd))
    slurm_steps.remote("token", "smoke", "rdzv/tcp", "a,z", "bash", "launcher")
    assert events == [("rdzv/tcp", "a", 1), ["bash", "launcher"]]
