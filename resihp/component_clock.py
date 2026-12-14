"""M3 one-clock receipts on the victim's host, outside both training generations."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

START = "components/step-start"
DEATH = "components/agent-detected"
EARLY = "components/premature-exit"
PHASES = ("target_start", "injected", "detected", "supervisor", "restart",
          "worker_ready", "world_ready", "groups_ready", "load_start", "load_done",
          *(f"{kind}_{step}" for step in range(7, 15) for kind in ("step_start", "commit")))


def send(name, address=None, **extra):
    """The observer timestamps receipt. Sender stamps remain for diagnostics only."""
    source = time.monotonic_ns()
    host, port = (address or os.environ["RESIHP_CLOCK"]).split(":")
    with socket.create_connection((host, int(port)), timeout=5) as connection:
        data = dict(name=name, source=source, **extra)
        connection.sendall((json.dumps(data) + "\n").encode())


def mark(log, name, step=None, store=None):
    """Do not introduce worker collectives, store barriers or per-layer timers."""
    if not log.attempt:
        if name == "step_start" and step == 7 and log.rank == int(os.environ["RESIHP_FAULT_RANK"]):
            store.set(START, str(time.monotonic_ns()))
    elif log.rank == 0:
        send(name if step is None else f"{name}_{step}")


def clock_id():
    # Linux CLOCK_MONOTONIC has the same epoch across docker processes on
    # this host when they share the time namespace. Never trust a remote stamp.
    if sys.platform.startswith("linux"):
        return [Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                os.readlink("/proc/self/ns/time") if Path("/proc/self/ns/time").is_symlink() else None]
    return [socket.gethostname(), None]


def _publish(path, record):
    tmp = path.with_suffix(".tmp")
    with tmp.open("x") as f:
        json.dump(record, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def observe(run, address, timeout):
    """Preserve the same monotonic clock even when the victim node is excluded."""
    rank = int(os.environ["RESIHP_FAULT_RANK"])
    identity = clock_id()
    stages, sources = {}, {}
    result = dict(host=os.environ.get("SLURMD_NODENAME", socket.gethostname()), clock_id=identity,
                  fault_rank=rank, stages_ns=stages, sources_ns=sources)
    deadline = time.monotonic() + timeout
    with socket.socket() as listener:
        listener.bind((address, 0))
        listener.listen()
        _publish(run / "clock_endpoint.json", dict(host=address, port=listener.getsockname()[1]))
        for expected in ("probe", *PHASES[3:]):
            listener.settimeout(max(0.01, deadline - time.monotonic()))
            connection, _ = listener.accept()
            with connection, connection.makefile("rb") as stream:
                connection.settimeout(5)
                raw = stream.readline(2048)
                received = time.monotonic_ns()
            message = json.loads(raw)
            if message["name"] != expected:
                raise ValueError(f"expected clock receipt {expected}, got {message['name']}")
            if expected == "probe":
                continue
            if expected == "supervisor":
                # The victim's worker and its parent agent are on this same host.
                agent = message["agent"]
                if (agent["clock_id"] != identity or agent["fault_rank"] != rank
                        or agent["exit_code"] != -9):
                    raise ValueError("invalid agent or victim clock identity")
                result["exit_code"] = agent["exit_code"]
                stages.update({name: agent[name] for name in PHASES[:3]})
                sources.update(stages)
            stages[expected] = received
            sources[expected] = message["source"]
    timeline = list(stages.values())
    if any(b <= a for a, b in zip(timeline, timeline[1:])):
        raise ValueError("non-monotonic recovery timeline")
    _publish(run / "component_clock.json", result)


def endpoint(run, timeout):
    deadline = time.monotonic() + timeout
    while True:
        try:
            item = json.loads((run / "clock_endpoint.json").read_text())
            address = f"{item['host']}:{item['port']}"
            # Check login -> observer connectivity before reserving the training step.
            send("probe", address=address)
            return address
        except FileNotFoundError:
            if time.monotonic() >= deadline:
                raise TimeoutError("no M3 clock endpoint")
            os.listdir(run)
            time.sleep(0.1)


if __name__ == "__main__":
    operation, directory = sys.argv[1], Path(os.environ["RESIHP_RUN_DIR"])
    if operation == "observe":
        ip = subprocess.check_output(["ip", "-4", "-o", "addr", "show", sys.argv[2]],
                                     text=True, stdin=subprocess.DEVNULL)
        observe(directory, ip.split()[3].split("/")[0], 2 * int(sys.argv[3]) + 120)
    elif operation == "endpoint":
        print(endpoint(directory, 120))
    elif operation == "restart":
        send("restart")
    else:
        raise SystemExit("unknown M3 clock operation")
