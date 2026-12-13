"""Publish a live store endpoint in an attempt-private shared directory."""

import errno
import json
import os
import socket
import sys
import time
from pathlib import Path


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
