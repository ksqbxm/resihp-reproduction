"""One Slurm task per DCU host, then a controller and/or agent inside Docker."""

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import uuid


SCRIPT = Path(__file__).resolve()
HOME = "/public/home/qianyj1"


def interrupt(signum, _frame):
    raise SystemExit(128 + signum)


def stop(children):
    for child in children:
        if child.poll() is None:
            child.terminate()
    for child in children:
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def container(run, node, count, head, store):
    import torch

    if not torch.version.hip or torch.cuda.device_count() != 8:
        raise RuntimeError("expected eight HIP devices")
    print(socket.gethostname(), node, torch.__version__, torch.version.hip, flush=True)
    common = ["--config", str(run / "config.json"), "--failures", str(run / "failures.json"),
              "--host", head, "--nodes", count, "--rendezvous-dir", str(run / "rdzv")]
    python = [sys.executable, "-uB", "-m", "resihp.cluster"]
    children = []
    try:
        if node == "0":
            case = json.loads((run / "spec.json").read_bytes())["case_id"]
            # This limit is for an entire chain, not individual collectives.
            timeout = "3600" if case in {"smoke", "t0"} else "18000"
            with (run / "controller.log").open("x") as log:
                children.append(subprocess.Popen(python + ["controller", *common, "--store-host", store,
                                                           "--timeout", timeout], stdout=log,
                                                 stderr=subprocess.STDOUT))
        children.append(subprocess.Popen(python + ["agent", *common, "--node-id", node,
                                                   "--ranks-per-node", "8", "--log-dir", str(run / "logs")]))
        while children:
            for child in children.copy():
                code = child.poll()
                if code:
                    raise subprocess.CalledProcessError(code, child.args)
                if code is not None:
                    children.remove(child)
            time.sleep(.1)
    finally:
        stop(children)


def host(run, nodelist, image, environment):
    nodes = nodelist.split(",")
    name = os.environ.get("SLURMD_NODENAME") or socket.gethostname().split(".")[0]
    node = str(nodes.index(name))
    head = socket.gethostbyname(nodes[0])
    env = json.loads(environment)
    store = ""
    if node == "0":
        address = subprocess.check_output(["ip", "-4", "-o", "addr", "show", env["GLOO_SOCKET_IFNAME"]],
                                          text=True)
        store = address.split()[3].split("/")[0]
    env.update(SLURM_NODEID=node, RESIHP_IMAGE=image, RESIHP_CHAIN_RUN=str(run),
               PYTHONDONTWRITEBYTECODE="1", XDG_CACHE_HOME="/tmp/resihp-cache",
               TORCH_EXTENSIONS_DIR="/tmp/resihp-extensions")
    owner = "resihp.owner=" + uuid.uuid4().hex
    logs = run / "nodes"
    cmd = ["docker", "run", "--rm", "--init", "--label", owner, "--shm-size=64G", "--ipc=host",
           "--network=host", "--ulimit", "memlock=-1:-1", "--device=/dev/kfd", "--device=/dev/mkfd",
           "--device=/dev/dri", "--cap-add=SYS_PTRACE", "--security-opt", "seccomp=unconfined",
           "--group-add", "video", "--group-add", "render", "--privileged", "-v", "/opt/hyhal:/opt/hyhal:ro",
           "-v", f"{HOME}:{HOME}:ro", "-v", f"{run}:{run}", "-w", str(SCRIPT.parents[1])]
    for key, value in env.items():
        cmd.extend(["-e", f"{key}={value}"])
    cmd.extend([image, "python3", "-uB", str(SCRIPT), "container", str(run), node, str(len(nodes)), head, store])

    def owned():
        return subprocess.check_output(["docker", "ps", "-aq", "--no-trunc", "--filter", "label=" + owner],
                                       text=True, timeout=15).split()

    children = []
    try:
        with (logs / f"{node}.image").open("x") as fp:
            subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}} {{json .RepoDigests}}", image],
                           stdout=fp, check=True)
        with (logs / f"{node}.log").open("x") as log:
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            children.append(child)
            code = child.wait()
            if code:
                raise SystemExit(code)
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
            signal.signal(sig, signal.SIG_IGN)
        stop(children)
        # The run label is unique to this invocation. Never remove a shared job or another container.
        ids = owned()
        if ids:
            subprocess.run(["docker", "rm", "-f", *ids], timeout=15)
            if owned():
                raise RuntimeError(f"{name}: owned container still present")
        with (logs / f"{node}.cleanup").open("x") as fp:
            print("removed" if ids else "absent", file=fp)


if __name__ == "__main__":
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, interrupt)
    {"host": host, "container": container}[sys.argv[1]](Path(sys.argv[2]), *sys.argv[3:])
