"""The control channel works even if all future pathnames are invisible."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import socket
import threading

import pytest

from resihp import rendezvous


HOST = "127.0.0.1"


@pytest.mark.parametrize("nodes", [32, 16])
def test_agents_before_controller_without_file_lookups(tmp_path, monkeypatch, nodes):
    key = tmp_path / "attempts" / str(nodes) / "rdzv"
    starting = threading.Barrier(nodes + 1)

    def worker(i):
        starting.wait(timeout=10)
        return rendezvous.receive(key, HOST, i, timeout=10)

    def forbidden(*args, **kwargs):
        raise AssertionError("NFS discovery is forbidden")

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=nodes) as pool:
        for name in ("stat", "open", "resolve"):
            patch.setattr(Path, name, forbidden)
        pending = [pool.submit(worker, i) for i in range(nodes)]
        starting.wait(timeout=10)
        receipt = rendezvous.announce(key, HOST, "10.0.0.7", 43210, nodes, timeout=10)
        assert all(f.result() == ("10.0.0.7", 43210) for f in pending)
        assert receipt["agents"] == nodes and receipt["transport"] == "tcp"
    assert not key.exists()


def test_occupied_bootstrap_and_unrelated_banner(tmp_path):
    key = tmp_path / "current"
    _, ports = rendezvous._channel(key)
    with socket.socket() as other, ThreadPoolExecutor(max_workers=2) as pool:
        other.bind((HOST, ports[0]))
        other.listen()
        other.settimeout(5)
        receipt = pool.submit(rendezvous.announce, key, HOST, HOST, 42100, 1, 5)
        client = pool.submit(rendezvous.receive, key, HOST, 0, 5)
        with other.accept()[0] as connection:
            connection.sendall(b"unrelated 127.0.0.1 12345\n")
            assert connection.recv(128) == b""
        assert client.result() == (HOST, 42100)
        assert receipt.result()["bootstrap_port"] != ports[0]


def test_stale_receipt_is_not_a_ready_signal(tmp_path):
    rendezvous.publish(tmp_path, HOST, 42001)
    with pytest.raises(TimeoutError, match="no live TCP bootstrap"):
        rendezvous.receive(tmp_path, HOST, 0, timeout=.1)
    with pytest.raises(TimeoutError, match="missing agents"):
        rendezvous.announce(tmp_path / "next", HOST, HOST, 42002, 2, timeout=.1)


def test_completed_step_can_be_audited_with_stale_directory_listing(tmp_path, monkeypatch):
    import json
    from resihp.measurements import events_by_kind

    folder = tmp_path / "attempts/0/events"
    folder.mkdir(parents=True)
    for rank in (0, "controller"):
        row = dict(run=tmp_path.name, event="ready", rank=rank, attempt=0, generation=0,
                   sequence=1, monotonic_ns=10)
        (folder / f"rank-{rank}.jsonl").write_text(json.dumps(row))
    monkeypatch.setattr(Path, "glob", lambda *_: iter(()))
    issues = []
    assert len(events_by_kind(tmp_path, [], issues, workers=1)["ready"]) == 2
    assert not issues
    events_by_kind(tmp_path, [], issues, workers=2)
    assert len(issues) == 1 and "rank-1.jsonl" in issues[0]
