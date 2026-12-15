"""Two-node Slurm smoke check using the training bootstrap, without Torch or NFS."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import socket

from . import rendezvous


TIMEOUT = 60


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
