"""Exercise the real supervisor listener and restart without a port reservation."""

import errno
import json
import os
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from resihp import cluster, rendezvous
from resihp.cluster import EXIT_KEY, KILL_KEY, RemoteProcess
from resihp.membership import HOST_ENV, PORT_ENV, Supervisor, connect
from resihp.rendezvous import verify_released

pytest.importorskip("torch.distributed")

HOST = "127.0.0.1"


def test_simultaneous_stores_publish_distinct_live_ports():
    with closing(Supervisor([0])) as first, closing(Supervisor([0], host=HOST, port=0)) as second:
        assert first.port != second.port
        for server in (first, second):
            assert 0 < server.port == server.store.port < 65536
            env = server.env()
            assert env == {HOST_ENV: HOST, PORT_ENV: str(server.port)}
            client = connect(env[HOST_ENV], env[PORT_ENV], timeout=timedelta(seconds=3))
            client.set("run", str(server.port))
            assert client.get("run") == str(server.port).encode()
            del client
        for server in (first, second):
            assert server.store.check(["run"])
            assert server.store.get("run") == str(server.port).encode()


def test_supervisor_timeout_releases_listener_for_immediate_restart():
    kill = KILL_KEY.format(rank=0)
    with closing(Supervisor([0], host=HOST, port=0)) as old:
        port = old.port
        old.register(0, RemoteProcess(old.store, 0))
        with pytest.raises(TimeoutError, match="boundary 1"):
            old.serve(timeout=0)
        assert old.store.check([kill])

    with closing(Supervisor([0], host=HOST, port=port)) as fresh:
        assert fresh.port == port
        assert not fresh.store.check([kill])
        assert not fresh.store.check(["boundary/1/arrivals"])
        fresh.register(0, RemoteProcess(fresh.store, 0))
        fresh.store.set(EXIT_KEY.format(rank=0), "0")
        assert fresh.serve(timeout=1) == {0: 0}
    verify_released(HOST, port, timeout=0)


def test_verify_released_rejects_a_live_listener():
    with closing(Supervisor([0])) as server:
        with pytest.raises(OSError) as caught:
            verify_released(HOST, server.port, timeout=0)
        # Winsock also reports access denied for an exclusive listener.
        assert caught.value.errno == errno.EADDRINUSE or (
            os.name == "nt" and caught.value.errno == errno.EACCES
        )
        assert server.store.add("still_live", 1) == 1


def test_controller_restart_after_store_callback_error():
    def fail(store):
        raise RuntimeError("clock failure")

    with pytest.raises(RuntimeError, match="clock failure"):
        with closing(Supervisor([0])) as old:
            port = old.port
            old.serve(timeout=1, clock=SimpleNamespace(poll=fail))
    verify_released(HOST, port, timeout=0)


def test_controller_publishes_only_current_attempt_after_failure(tmp_path, monkeypatch):
    config = SimpleNamespace(train=SimpleNamespace(world_size=1, model_family="tiny"), failures=[])
    monkeypatch.setattr(cluster, "load_config", lambda *_: config)
    opts = dict(host=HOST, config_path="train", failures_path="faults")
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    with pytest.raises(TimeoutError, match="missing agents"):
        cluster.controller(**opts, port=0, rendezvous_dir=old, timeout=0)
    assert not (old / "endpoint.json").exists()
    rendezvous.publish(old, HOST, 1)
    with pytest.raises(TimeoutError):
        rendezvous.receive(new, HOST, 0, timeout=0)
    with pytest.raises(FileExistsError):
        rendezvous.publish(old, HOST, 1)

    def bind(ranks, host, port):
        if port:
            raise OSError(errno.EADDRINUSE, "busy")
        return Supervisor(ranks, host=host, port=0)

    monkeypatch.setattr(cluster, "Supervisor", bind)
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(cluster.controller, **opts, port=29500, rendezvous_dir=new, timeout=5)
        seen = []
        monkeypatch.setattr(cluster, "agent", lambda **kwargs: seen.append(kwargs["port"]))
        cluster.main(["agent", "--host", HOST, "--config", "train", "--failures", "faults",
                      "--node-id", "0", "--ranks-per-node", "1", "--log-dir", str(tmp_path),
                      "--port", "29500", "--rendezvous-dir", str(new)])
        port, = seen
        client = connect(HOST, port, timeout=timedelta(seconds=3))
        assert not client.check([KILL_KEY.format(rank=0)])
        client.set(EXIT_KEY.format(rank=0), "0")
        del client
        assert result.result(timeout=6) == ({0: 0}, [])
    verify_released(HOST, port, timeout=0)
    receipt = json.loads((new / "endpoint.json").read_text())
    assert receipt["transport"] == "tcp" and receipt["agents"] == 1 and receipt["port"] == port


@pytest.mark.skipif(sys.platform != "linux" or not Path("/proc/self/fd").is_dir(),
                    reason="requires Linux procfs to inspect the libuv listener")
def test_libuv_listener_sets_reuseaddr():
    with closing(Supervisor([0])) as server:
        assert server.store.libuvBackend
        for fd in Path("/proc/self/fd").iterdir():
            if not fd.is_socket():
                continue
            with socket.socket(fileno=os.dup(int(fd.name))) as sock:
                if (sock.family in (socket.AF_INET, socket.AF_INET6)
                        and sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
                        and sock.getsockname()[1] == server.port):
                    assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR) == 1
                    return
        pytest.fail("TCPStore listening socket was not found")
