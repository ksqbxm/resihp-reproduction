"""Select and verify idle nodes for an atomic run."""

import getpass
import subprocess


IDLE_SCRIPT = "/public/home/qianyj1/harry/lxh/e2e_runs/check_idle.py"


def idle_command(job, hosts, count):
    return ["srun", "--overlap", f"--jobid={job}", "-w", hosts, "-N", str(count),
            "--ntasks-per-node=1", "python3", IDLE_SCRIPT]


def _output(argv):
    return subprocess.check_output(argv, stdin=subprocess.DEVNULL, text=True, timeout=120)


def select_nodes(required_nodes=32):
    queue = _output(["squeue", "-h", "-u", getpass.getuser(), "-t", "RUNNING", "-o", "%i %D %N"])
    eligible = [(int(size), int(job), hosts) for job, size, hosts in
                (line.split() for line in queue.splitlines() if line.strip())
                if job.isdecimal() and int(size) >= required_nodes]
    if not eligible:
        raise ValueError(f"no RUNNING allocation with at least {required_nodes} nodes")
    failures = []
    for size, job, hosts in sorted(eligible, reverse=True):
        try:
            nodes = _output(["scontrol", "show", "hostnames", hosts]).split()
            if len(nodes) != size or len(set(nodes)) != size:
                raise ValueError("allocation node count differs from %D")
            return _check_idle(job, hosts, nodes, required_nodes)
        except (ValueError, subprocess.SubprocessError) as exc:
            failures.append(f"job {job}: {exc}")
    raise ValueError("; ".join(failures))


def checkpoint_nodes(job, required_nodes, *, components=False):
    """Probe the entire allocation before selecting a full step of idle nodes."""
    queue = _output(["squeue", "-h", "-u", getpass.getuser(), "-t", "RUNNING", "-o", "%i %D %N"])
    rows = [row for row in map(str.split, queue.splitlines()) if row and row[0] == job]
    if len(rows) != 1 or not job.isdecimal():
        raise ValueError("ckpt_restart requires the specified running allocation")
    count = int(rows[0][1])
    if (not components and count != 8) or count < required_nodes:
        raise ValueError("ckpt_restart requires the specified running eight-node allocation"
                         if not components else "insufficient nodes for component measurement")
    hosts = rows[0][2]
    nodes = _output(["scontrol", "show", "hostnames", hosts]).split()
    if len(nodes) != count or len(set(nodes)) != count:
        raise ValueError("invalid eight-node allocation" if not components else "invalid allocation")
    return _check_idle(job, hosts, nodes, required_nodes)


def requested_nodes(job, hosts, required_nodes, *, dry_run=False):
    if "[" in hosts:
        nodes = _output(["scontrol", "show", "hostnames", hosts]).split()
    else:
        nodes = [name.strip() for name in hosts.split(",")]
    if not all(nodes) or len(nodes) != required_nodes or len(set(nodes)) != required_nodes:
        raise ValueError(f"--nodelist must specify exactly {required_nodes} distinct nodes")
    nodes.sort()
    return _check_idle(job, ",".join(nodes), nodes, required_nodes, dry_run=dry_run)


def _check_idle(job, hosts, nodes, required_nodes, *, dry_run=False):
    probe = idle_command(job, hosts, len(nodes))
    if dry_run:
        return str(job), nodes, probe
    states = {}
    for line in _output(probe).splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[0] in states:
            raise ValueError("invalid or duplicate check_idle.py record")
        states[parts[0]] = parts[1]
    if set(states) != set(nodes):
        raise ValueError("check_idle.py did not report the requested probe nodes")
    idle = sorted(n for n in nodes if states[n] == "TRUE_IDLE")
    if len(idle) < required_nodes:
        raise ValueError(f"only {len(idle)} eligible idle nodes; need {required_nodes}")
    return str(job), idle[:required_nodes], probe
