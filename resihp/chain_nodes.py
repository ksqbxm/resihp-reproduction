"""Choose training hosts exclusively from explicitly named Slurm allocations."""

import getpass
import os
import re
import subprocess
import time

from .eval_nodes import idle_command


def step_env():
    # Keep site configuration (e.g. SLURM_CONF), not a surrounding allocation's step geometry.
    env = os.environ.copy()
    for key in ("SLURM_JOB_ID", "SLURM_JOBID", "SLURM_STEP_ID", "SLURM_STEPID", "SLURM_NTASKS",
                "SLURM_NPROCS", "SLURM_NTASKS_PER_NODE", "SLURM_NODELIST", "SLURM_JOB_NODELIST",
                "SLURM_NNODES", "SLURM_JOB_NUM_NODES", "SLURM_TASKS_PER_NODE",
                "SLURM_STEP_NUM_TASKS", "SLURM_STEP_NODELIST", "SLURM_STEP_TASKS_PER_NODE",
                "SLURM_LABELIO", "SLURM_UNBUFFEREDIO", "SLURMD_NODENAME"):
        env.pop(key, None)
    return env


def _output(argv):
    return subprocess.check_output(argv, stdin=subprocess.DEVNULL, text=True, timeout=120, env=step_env())


def _seconds(left):
    if left == "UNLIMITED":
        return None
    clock = re.fullmatch(r"(?:(?:(\d+)-)?(\d+):)?([0-5]?\d):([0-5]\d)", left)
    if clock is None:
        raise ValueError(f"invalid Slurm time left {left!r}")
    days, hours, minutes, seconds = map(int, clock.groups("0"))
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def _probe(job, size, hosts, commands):
    nodes = _output(["scontrol", "show", "hostnames", hosts]).split()
    if len(nodes) != size or len(set(nodes)) != size:
        raise ValueError("allocation node count differs from %D")
    probe = idle_command(job, hosts, size)
    probe.insert(1, f"--ntasks={size}")
    commands.append(probe)
    states = {}
    for line in _output(probe).splitlines():
        fields = line.split()
        if len(fields) < 2 or fields[0] in states:
            raise ValueError("invalid or duplicate check_idle.py record")
        states[fields[0]] = fields[1]
    if set(states) != set(nodes):
        raise ValueError("check_idle.py did not report exactly the allocation nodes")
    # This host reports TRUE_IDLE but its damaged Docker network cannot start a container.
    return sorted(n for n in nodes if states[n] == "TRUE_IDLE" and n != "a14r4n15")


def select(jobids, count, min_seconds, preferred, *, split_smoke=False):
    """Return a hostname-ordered job map, available seconds, and idle probe commands."""
    if (not jobids or len(set(jobids)) != len(jobids)
            or not all(re.fullmatch("[1-9][0-9]*", job) for job in jobids)):
        raise ValueError("expected distinct positive numeric Slurm job IDs")
    if split_smoke and (count != 2 or len(jobids) != 2):
        raise ValueError("split smoke requires two jobs and two nodes")
    commands, idle, times = [], {}, {}
    for job in jobids:
        try:
            start = time.monotonic()
            queue = _output(["squeue", "-h", "-j", job, "-u", getpass.getuser(), "-o", "%i %T %L %D %N"])
            rows = [fields for fields in map(str.split, queue.splitlines()) if fields[:1] == [job]]
            if len(rows) != 1:
                raise ValueError("no unique matching job in squeue")
            _, state, left, *allocation = rows[0]
            print(f"job {job}: {state}, remaining {left}", flush=True)
            if state != "RUNNING":
                continue
            seconds = _seconds(left)
            if seconds is not None and seconds < min_seconds:
                raise ValueError(f"need at least {min_seconds}s remaining")
            size, hosts = allocation
            idle[job] = _probe(job, int(size), hosts, commands)
            times[job] = (seconds, start)
        except (ValueError, subprocess.SubprocessError) as exc:
            print(f"Skipping job {job}: {exc}", flush=True)

    # Earlier probes can be several minutes old by the time the last one returns.
    remaining = {}
    now = time.monotonic()
    for job, (seconds, start) in times.items():
        left = None if seconds is None else seconds - int(now - start)
        if left is not None and left < min_seconds:
            print(f"Skipping job {job}: only {left}s left after probes", flush=True)
            continue
        remaining[job] = left

    previous = {name: i for i, name in enumerate(preferred)}
    if split_smoke:
        pairs = [(a, b) for a in idle.get(jobids[0], []) for b in idle.get(jobids[1], []) if a != b]
        if len(remaining) != 2 or not pairs:
            raise ValueError("split smoke needs one distinct idle node from each job")
        best = max(pairs, key=lambda pair: len(previous.keys() & set(pair)))
        chosen = dict(zip(best, jobids))
    else:
        # Retain available hosts across chains. Fill any gaps in job priority order.
        candidates = {}
        for job in remaining:
            for host in idle[job]:
                candidates.setdefault(host, job)
        order = sorted(candidates, key=lambda host: previous.get(host, len(previous)))
        if len(order) < count:
            raise ValueError(f"only {len(order)} eligible idle nodes; need {count}")
        chosen = {host: candidates[host] for host in order[:count]}
    for job in jobids:
        print(f"job {job}: selected {list(chosen.values()).count(job)} nodes", flush=True)
    return dict(sorted(chosen.items())), remaining, commands
