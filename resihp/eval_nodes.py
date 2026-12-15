"""Select and verify idle nodes for an atomic run."""

import getpass
import re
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
    if not job or not re.fullmatch("[1-9][0-9]*", job):
        raise ValueError("ckpt_restart requires the specified running allocation")
    queue = _output(["squeue", "-h", "-j", job, "-t", "RUNNING", "-o", "%i %D %N"])
    rows = [row for row in map(str.split, queue.splitlines()) if row and row[0] == job]
    if len(rows) != 1:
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
    idle = _idle_nodes(probe, nodes)
    if len(idle) < required_nodes:
        raise ValueError(f"only {len(idle)} eligible idle nodes; need {required_nodes}")
    return str(job), idle[:required_nodes], probe


def _idle_nodes(probe, nodes):
    states = {}
    for line in _output(probe).splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[0] in states:
            raise ValueError("invalid or duplicate check_idle.py record")
        states[parts[0]] = parts[1]
    if set(states) != set(nodes):
        raise ValueError("check_idle.py did not report the requested probe nodes")
    return sorted(n for n in nodes if states[n] == "TRUE_IDLE")


def _remaining_seconds(value):
    """squeue %L is [days-]hours:minutes:seconds or minutes:seconds."""
    if value == "UNLIMITED":
        return None
    match = re.fullmatch(r"(?:(?:(\d+)-)?(\d+):)?([0-5]?\d):([0-5]?\d)", value)
    if not match:
        raise ValueError(f"invalid time left: {value}")
    days, hours, minutes, seconds = map(int, match.groups("0"))
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds


def _allocation(job, minimum):
    if not re.fullmatch("[1-9][0-9]*", job):
        raise ValueError("invalid Slurm job ID")
    queue = _output(["squeue", "-h", "-j", job, "-o", "%i %T %L %D %N"])
    rows = [row for row in map(str.split, queue.splitlines()) if row and row[0] == job]
    if len(rows) != 1:
        raise ValueError(f"missing or ambiguous job {job}")
    _, state, left, count, *names = rows[0]
    print(f"[allocation] job={job} state={state} left={left}", flush=True)
    if state != "RUNNING":
        raise ValueError(f"job {job} is not RUNNING")
    hosts, = names
    seconds = _remaining_seconds(left)
    if seconds is not None and seconds < minimum:
        raise ValueError(f"job {job} has {seconds}s left; need at least {minimum}s")
    nodes = _output(["scontrol", "show", "hostnames", hosts]).split()
    if not nodes or len(nodes) != int(count) or len(set(nodes)) != len(nodes):
        raise ValueError(f"invalid allocation node count for job {job}")
    return seconds, nodes, hosts


def select_jobs(jobids, required, estimate_minutes, margin_minutes=30, *, preferred=(), smoke=False,
                exclude_nodes=None):
    """Select one global, host-sorted layout using only the explicit allocation list."""
    jobs = (jobids or "").split(",")
    if len(set(jobs)) != len(jobs) or not all(re.fullmatch("[1-9][0-9]*", j) for j in jobs):
        raise ValueError("expected distinct comma-separated numeric Slurm job IDs")
    if required <= 0 or estimate_minutes <= 0 or margin_minutes < 0:
        raise ValueError("invalid node count, duration estimate or time margin")
    if smoke and (len(jobs) != 2 or required != 2):
        raise ValueError("smoke requires exactly two jobs and two nodes")
    excluded = set(exclude_nodes.split(",")) if exclude_nodes is not None else set()
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) for name in excluded):
        raise ValueError("--exclude-nodes expects comma-separated exact Slurm hostnames")

    minimum = (estimate_minutes + margin_minutes) * 60
    print(f"[allocation] need={required} nodes, minimum_time_left={minimum}s", flush=True)
    preferred = set(preferred)
    available, remaining, probes = {}, {}, []
    for job in jobs:
        try:
            remaining[job], nodes, hosts = _allocation(job, minimum)
            probe = idle_command(job, hosts, len(nodes))
            probes.append(probe)
            idle = _idle_nodes(probe, nodes)
            skipped = sorted(excluded.intersection(nodes))
            if skipped:
                print(f"[allocation] job={job} excluded={','.join(skipped)}", flush=True)
            available[job] = sorted(set(idle) - excluded, key=lambda n: (n not in preferred, n))
            print(f"[allocation] job={job} idle={len(idle)}/{len(nodes)} eligible={len(available[job])}", flush=True)
        except (ValueError, subprocess.SubprocessError) as exc:
            print(f"[allocation] job={job} skipped: {exc}", flush=True)

    # Use a whole allocation when possible. Otherwise fill in job priority order.
    single = next((j for j, nodes in available.items() if len(nodes) >= required), None)
    owners = {}
    for job in ([single] if single and not smoke else jobs):
        for node in available.get(job, []):
            if node in owners or (smoke and job == jobs[0] and available.get(jobs[1]) == [node]):
                continue
            owners[node] = job
            if smoke or len(owners) == required:
                break
        if len(owners) == required:
            break
    if len(owners) != required:
        raise ValueError(f"only {len(owners)} eligible idle nodes; need {required}")
    owners = dict(sorted(owners.items()))
    for job in jobs:
        print(f"[allocation] job={job} selected_nodes={list(owners.values()).count(job)}", flush=True)
    for node, job in owners.items():
        print(f"[allocation] {node} -> {job}", flush=True)
    return dict(jobids=jobs, nodes=list(owners), owners=owners, remaining_s=remaining, probes=probes,
                estimate_minutes=estimate_minutes, margin_minutes=margin_minutes, excluded_nodes=sorted(excluded))


def refresh_jobs(plan):
    """Refresh selected allocations after preflight, without launching another GPU probe."""
    owners = plan["owners"]
    if set(owners).intersection(plan.get("excluded_nodes", ())):
        raise ValueError("excluded node in Slurm launch plan")
    if (not owners or sorted(owners) != plan["nodes"] or not set(owners.values()).issubset(plan["jobids"])
            or len(set(plan["jobids"])) != len(plan["jobids"])):
        raise ValueError("selected nodes or jobs outside the launch plan")
    minimum = (plan["estimate_minutes"] + plan["margin_minutes"]) * 60
    for job in plan["jobids"]:
        selected = {n for n, j in owners.items() if j == job}
        if selected:
            seconds, nodes, _ = _allocation(job, minimum)
            if not selected.issubset(nodes):
                raise ValueError(f"job {job} no longer owns {sorted(selected.difference(nodes))}")
            plan["remaining_s"][job] = seconds
    return plan
