"""Concurrent, attempt-scoped Slurm steps. All nodes share the same global rank map."""

import json
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import threading
import time

from .chain_nodes import step_env


SCRIPT = Path(__file__).resolve().with_name("chain_launch.py")


def command(run, placement, job, token, local, *, image=None, environment=None):
    cmd = ["srun", "--overlap", "--export=ALL", f"--jobid={job}", "--nodelist=" + ",".join(local),
           f"--nodes={len(local)}", f"--ntasks={len(local)}", "--ntasks-per-node=1"]
    if image:
        cmd.append("--kill-on-bad-exit=1")
    cmd.extend(["python3", "-uB", str(SCRIPT), "host", str(run), ",".join(placement), token, job])
    if image:
        cmd.extend([image, json.dumps(environment)])
    return cmd


def _watch(job, child, messages):
    with child.stdout:
        for line in child.stdout:
            messages.put((job, line))
    child.wait()
    messages.put((job, None))


def _cancel(children, steps, log):
    # Try node handlers first, then normal step cancellation. Never pass a bare allocation.
    for options, grace in [(["--signal=USR1"], 50), ([], 20)]:
        targets = []
        for job, child in children.items():
            if child.poll() is not None:
                continue
            target = f"{job}.{steps.get(job, '')}"
            if re.fullmatch(r"[1-9][0-9]*\.[0-9]+", target):
                targets.append(target)
            else:
                # Still pending without a verified step ID. Stop only our own srun.
                child.terminate()
        if targets:
            print("Stopping own steps", *targets, flush=True)
            try:
                subprocess.run(["scancel", *options, *targets], stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT, timeout=10, check=True)
            except (OSError, subprocess.SubprocessError) as exc:
                print("scancel failed", exc, file=log, flush=True)
        deadline = time.monotonic() + grace
        for child in children.values():
            try:
                child.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
    for child in children.values():
        if child.poll() is None:
            child.kill()
            child.wait()


def launch(commands, placement, token, log, ready):
    """Consume node receipts from each srun pipe and fail fast on any bad exit."""
    messages = Queue()
    children = {}
    steps = {}
    missing = set(placement)
    deadline = time.monotonic() + 180
    try:
        for job, cmd in commands.items():
            child = subprocess.Popen(cmd, cwd=SCRIPT.parents[1], stdin=subprocess.DEVNULL, env=step_env(),
                                     stdout=subprocess.PIPE, stderr=log, start_new_session=True,
                                     text=True, encoding="utf-8", errors="replace")
            children[job] = child
            threading.Thread(target=_watch, args=(job, child, messages), daemon=True).start()
        live = set(children)
        while live:
            try:
                job, line = messages.get(timeout=max(0, deadline - time.monotonic()) if missing else None)
            except Empty:
                raise TimeoutError(f"missing Slurm step receipts: {sorted(missing)}") from None
            if line is None:
                live.remove(job)
                if children[job].returncode:
                    raise subprocess.CalledProcessError(children[job].returncode, commands[job])
                if any(placement[n]["jobid"] == job for n in missing):
                    raise RuntimeError(f"job {job} exited without all step receipts")
                continue
            print(line, end="", file=log, flush=True)
            if not line.startswith("RESIHP_STEP "):
                continue
            _, attempt, reported_job, step, host = line.split()
            if (attempt != token or reported_job != job or host not in missing
                    or placement[host]["jobid"] != job or not re.fullmatch("[0-9]+", step)
                    or steps.get(job, step) != step):
                raise RuntimeError(f"unexpected step receipt from job {job}: {line!r}")
            steps[job] = step
            missing.remove(host)
            placement[host]["step_id"] = step
            if not missing:
                ready()
    except BaseException:
        _cancel(children, steps, log)
        raise


def recover_cleanup(run, placement, token, log):
    """After all launchers drain, retry only nodes without a cleanup receipt."""
    receipts = set(p.name for p in (run / "nodes").iterdir())
    for job in sorted({row["jobid"] for row in placement.values()}):
        local = [n for i, (n, row) in enumerate(placement.items())
                 if row["jobid"] == job and f"{i}.cleanup" not in receipts]
        if local:
            cmd = command(run, placement, job, token, local)
            print("Retrying container cleanup", job, local, flush=True)
            try:
                subprocess.run(cmd, stdin=subprocess.DEVNULL, env=step_env(), stdout=log,
                               stderr=subprocess.STDOUT, timeout=90, check=True)
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"Cleanup not confirmed for {job} {local}: {exc}", flush=True)
