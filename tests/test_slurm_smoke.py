"""Exercise the real cross-step bootstrap and echo on loopback."""

from concurrent.futures import ThreadPoolExecutor
import socket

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
