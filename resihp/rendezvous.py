"""Exchange live endpoints over TCP for chains, retaining legacy file rendezvous."""

import errno
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path


def _channel(directory):
    # All participants receive the same attempt-private argument from Slurm.
    # Do not resolve/stat the path. It is just an identifier for the exchange.
    token = hashlib.sha256(os.fsencode(directory)).hexdigest()
    first = int(token[:8], 16)
    return token, [16000 + (first + i * 3917) % 15000 for i in range(4)]


def announce(directory, head, host, port, nodes, timeout=120):
    """Hold the store live while all node agents (including head) collect its address."""
    token, candidates = _channel(directory)
    started = time.monotonic()
    missing = set(range(nodes))
    with socket.socket() as server:
        if os.name != "nt":
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        for candidate in candidates:
            if candidate == port:
                continue
            try:
                server.bind((head, candidate))
                break
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
        else:
            raise OSError(f"no free bootstrap listener at {head}: {candidates}")
        server.listen(nodes)
        while missing:
            left = timeout - (time.monotonic() - started)
            if left <= 0:
                break
            server.settimeout(left)
            try:
                conn, _ = server.accept()
            except socket.timeout:
                break
            with conn:
                conn.settimeout(min(left, 2))
                try:
                    conn.sendall(f"{token} {host} {port}\n".encode())
                    with conn.makefile("rb") as stream:
                        reply, node = stream.readline(128).split()
                    if reply == token.encode():
                        missing.discard(int(node))
                except (OSError, ValueError):
                    continue
        if missing:
            raise TimeoutError(f"TCP bootstrap at {head}:{candidate} missing agents {sorted(missing)}")
    return dict(transport="tcp", agents=nodes, bootstrap_port=candidate,
                exchange_s=time.monotonic() - started)


def receive(directory, head, node, timeout=120):
    """Never query a future NFS filename or send a request to an unverified listener."""
    token, candidates = _channel(directory)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for candidate in candidates:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            try:
                with socket.create_connection((head, candidate), timeout=min(.5, left)) as conn:
                    with conn.makefile("rb") as stream:
                        launch, host, port = stream.readline(256).split()
                    if launch != token.encode() or not 0 < int(port) <= 65535:
                        continue
                    conn.sendall(f"{token} {node}\n".encode())
                    return host.decode(), int(port)
            except (OSError, ValueError):
                continue
        time.sleep(.05)
    raise TimeoutError(f"agent {node}: no live TCP bootstrap at {head} for {directory}")


def publish(directory, host, port):
    # A fresh directory per launch prevents a restart reading an earlier port.
    endpoint = directory / "endpoint.json"
    if endpoint.exists():
        raise FileExistsError(endpoint)
    tmp = directory / "endpoint.tmp"
    with tmp.open("x", encoding="utf-8") as stream:
        json.dump(dict(host=host, port=port, pid=os.getpid()), stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(endpoint)
    if os.name != "nt":
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def wait_port(directory, host, timeout=120):
    deadline = time.monotonic() + timeout
    while True:
        try:
            # Refresh NFS directory entries after an earlier negative lookup.
            os.listdir(directory)
            data = json.loads((directory / "endpoint.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"no live TCPStore published in {directory}") from None
            time.sleep(0.1)
            continue
        port = data["port"]
        if data["host"] != host or type(port) is not int or not 0 < port < 65536:
            raise ValueError(f"invalid TCPStore endpoint in {directory}")
        return port


def verify_released(host, port, timeout=3):
    """Check local rebind after shutdown. Never signal another port owner."""
    deadline = time.monotonic() + timeout
    while True:
        with socket.socket() as probe:
            if os.name != "nt":
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((host, port))
                return
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE or time.monotonic() >= deadline:
                    raise
        time.sleep(0.05)


if __name__ == "__main__":
    # Run on the head host after Docker exits, even if the controller was killed.
    directory = Path(sys.argv[1])
    data = json.loads((directory / "endpoint.json").read_text(encoding="utf-8"))
    verify_released(data["host"], data["port"])
    (directory / "released.json").write_text(json.dumps(data), encoding="utf-8")
    print("TCPStore released", data["host"], data["port"], flush=True)
