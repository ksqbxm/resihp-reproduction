"""Run one global ckpt layout across explicitly selected Slurm allocations."""

import os
from pathlib import Path
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time

from . import component_clock
from .eval_nodes import refresh_jobs


def remote(token, role, *command):
    """Report actual Slurm identity through this srun's stdout, never via NFS polling."""
    host = os.environ.get("SLURMD_NODENAME") or socket.gethostname().split(".")[0]
    job = os.environ.get("SLURM_JOB_ID") or os.environ["SLURM_JOBID"]
    step = os.environ.get("SLURM_STEP_ID") or os.environ["SLURM_STEPID"]
    # Send the entire line together even with unbuffered output from many tasks.
    sys.stdout.write(f"{token} {job} {step} {host}\n")
    sys.stdout.flush()
    if role == "smoke":
        from .slurm_smoke import smoke_node

        directory, ordered, *command = command
        hosts = ordered.split(",")
        smoke_node(directory, hosts[0], hosts.index(host))
    os.execvp(command[0], command)


class Step:
    def __init__(self, job, hosts, role, command, env, wake):
        from .eval import ROOT

        self.job, self.hosts, self.role = job, hosts, role
        self.token = secrets.token_hex(16)
        self.step = self.error = self.address = None
        self.reported = set()
        self.started = time.monotonic()
        argv = ["srun", f"--jobid={job}", "--nodelist=" + ",".join(hosts),
                "--overlap", "--export=ALL", "--kill-on-bad-exit=1", "-N", str(len(hosts)),
                "--ntasks-per-node=1", "--ntasks", str(len(hosts))]
        if role == "observer":
            argv.append("--gres=none")
        argv += ["python3", "-uB", "-m", "resihp.slurm_steps", "node", self.token, role, *command]
        self.proc = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, text=True, errors="replace", start_new_session=True)
        self.reader = threading.Thread(target=self._read, args=(wake,), daemon=True)
        self.reader.start()

    def _read(self, wake):
        try:
            with self.proc.stdout as stream:
                for line in stream:
                    if line.startswith(self.token + " "):
                        _, job, step, host = line.split()
                        if (job != self.job or host not in self.hosts or host in self.reported
                                or not re.fullmatch("[0-9]+", step) or self.step not in (None, step)):
                            raise ValueError(f"invalid {self.role} Slurm identity for {self.job}")
                        self.step = step
                        self.reported.add(host)
                        print(f"[{self.role}] {host} -> {job}.{step}", flush=True)
                    elif self.role == "observer" and re.fullmatch(r"[0-9.]+:[0-9]+", line.strip()):
                        self.address = line.strip()
                        wake.set()
                    else:
                        print(line, end="", flush=True)
        except Exception as exc:
            self.error = exc
        finally:
            wake.set()

    def check(self):
        code = self.proc.poll()
        if code is not None:
            self.reader.join(timeout=2)
        if self.error:
            raise self.error
        if code:
            raise RuntimeError(f"{self.role} {self.job}.{self.step} exited {code}")
        if self.reported != set(self.hosts) and (code is not None or time.monotonic() - self.started > 120):
            raise RuntimeError(f"missing step identity on {set(self.hosts) - self.reported}")
        return code is not None


def cancel(steps):
    """Only signal live steps whose own srun reported a verified numeric ID."""
    live = [s for s in steps if s.proc.poll() is None]
    for s in live:
        if (re.fullmatch("[1-9][0-9]*", s.job) and re.fullmatch("[0-9]+", s.step or "")
                and s.proc.poll() is None):
            target = f"{s.job}.{s.step}"
            print("Cancelling owned step", target, flush=True)
            try:
                subprocess.run(["scancel", target], stdin=subprocess.DEVNULL, timeout=10, check=True)
                continue
            except (OSError, subprocess.SubprocessError) as exc:
                print("step cancellation failed", exc, flush=True)
        # A pending srun may not yet have a step ID. Never guess one.
        if s.proc.poll() is None:
            s.proc.terminate()
    for s in live:
        try:
            s.proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            s.proc.kill()
            s.proc.wait()


def cleanup_issues(folder, hosts):
    """Only check receipts after draining every step of this attempt."""
    from .eval import compare, read

    issues = []
    try:
        rdzv = folder / "rdzv"
        compare("released store", read(rdzv / "endpoint.json"), read(rdzv / "released.json"))
    except (OSError, ValueError) as exc:
        issues.append(f"{hosts[0]} TCPStore release unconfirmed: {exc}")
    for i, host in enumerate(hosts):
        try:
            state = (folder / f"nodes/{i}.cleanup").read_text().strip()
        except OSError:
            state = "missing"
        if state not in ("absent", "removed"):
            issues.append(f"{host} container cleanup: {state}")
    return issues


def launch(run, plan, *, smoke=False, timeout=1800):
    from .ckpt_launch import restart_nodes
    from .eval import ROOT, read, write

    refresh_jobs(plan)
    hosts = plan["nodes"]
    owners = plan["owners"]
    env = dict(os.environ, RESIHP_RUN_DIR=str(run), RESIHP_ATOMIC="1")
    stage = "smoke" if smoke else env["RESIHP_COMPONENT_STAGE"]
    if smoke:
        from .eval import COMPONENT_ENV, IMAGE
        from .eval_contract import RUN_ENV
        from .slurm_smoke import verify_gpu

        if len(hosts) != 2 or len(set(owners.values())) != 2:
            raise ValueError("GPU smoke requires two hosts from distinct jobs")
        env.update(COMPONENT_ENV, **RUN_ENV, RESIHP_METHOD="ckpt_restart", RESIHP_COMPONENT_STAGE=stage,
                   REPO_DIR=str(ROOT), RESIHP_IMAGE=IMAGE, RESIHP_IFACE="eno1", PYTHONDONTWRITEBYTECODE="1")
        env.pop("NCCL_DEBUG_SUBSYS", None)
        timeout = plan["estimate_minutes"] * 60
    record = dict(plan=plan, checked_at_ns=time.time_ns(), steps=[])
    steps, wake = [], threading.Event()
    current = None
    interrupted = []

    def stop(signum, frame):
        interrupted.append(signum)

    def submit(job, nodes, role, command, attempt):
        if interrupted:
            raise InterruptedError(f"launcher signal {interrupted[0]}")
        if job not in plan["jobids"] or not re.fullmatch("[1-9][0-9]*", job):
            raise ValueError("unlisted Slurm job")
        step = Step(job, nodes, role, command, env, wake)
        steps.append(step)
        record["steps"].append(dict(role=role, attempt=attempt, jobid=job, nodes=nodes,
                                    remaining_s=plan["remaining_s"][job]))
        return step

    def wait(group, *, address=False):
        deadline = time.monotonic() + (120 if address else timeout + 180)
        while True:
            wake.clear()
            if interrupted:
                raise InterruptedError(f"launcher signal {interrupted[0]}")
            done = [s for s in steps if s.check()]
            if observer in done and (address or env.get("RESIHP_ATTEMPT") == "0"):
                raise RuntimeError("observer exited before restart")
            if address and group[0].address:
                return group[0].address
            if all(s in done for s in group):
                return
            if time.monotonic() > deadline:
                raise TimeoutError("Slurm step timeout")
            wake.wait(.05)

    signals = (signal.SIGINT, signal.SIGTERM) + ((signal.SIGUSR1,) if hasattr(signal, "SIGUSR1") else ())
    previous = {sig: signal.signal(sig, stop) for sig in signals}
    try:
        observer = None
        if stage in ("m3a", "m3b"):
            victim = read(run / "configs/soft-spec.json")["fault_rank"]
            target = hosts[victim // 8]
            env["RESIHP_FAULT_RANK"] = str(victim)
            observer = submit(owners[target], [target], "observer",
                              ["python3", "-uB", "-m", "resihp.component_clock", "observe",
                               env.get("RESIHP_IFACE", "eno1"), str(timeout)], None)
            env["RESIHP_CLOCK"] = wait([observer], address=True)
            component_clock.send("probe", env["RESIHP_CLOCK"])

        for attempt in range(2):
            env["RESIHP_ATTEMPT"] = str(attempt)
            folder = run / "attempts" / str(attempt)
            rdzv = folder / "rdzv"
            (run / "checkpoints").mkdir(exist_ok=True)
            folder.mkdir(parents=True)
            for name in ("nodes", "events", "ranks", "rdzv"):
                (folder / name).mkdir()
            (folder / "nodelist.txt").write_text("\n".join(hosts) + "\n")
            script = str(ROOT / "scripts/launch_dcu.sh")
            command = ["bash", script, "--phase", "node", "--scale", str(8 * len(hosts)),
                       "--nodes", str(len(hosts)), "--ranks-per-node", "8", "--port", "0",
                       "--rendezvous-dir", str(rdzv), "--timeout", str(timeout),
                       "--run-dir", str(run), "--script", script]
            if smoke:
                command = [str(rdzv / "tcp"), ",".join(hosts), *command]
            if attempt:
                restart = component_clock.send("restart", env["RESIHP_CLOCK"])
                record["restart_timing"] = dict(cleanup_check_ns=[drained, checked],
                                                prepare_ns=[checked, restart],
                                                notify_ns=[restart, time.monotonic_ns()])
            current = (folder, hosts)
            group = []
            for job in plan["jobids"]:
                subset = [h for h in hosts if owners[h] == job]
                if subset:
                    group.append(submit(job, subset, "smoke" if smoke else "train", command, attempt))
            wait(group)
            drained = time.monotonic_ns()
            issues = cleanup_issues(*current)
            checked = time.monotonic_ns()
            current = None
            if issues:
                record["cleanup_issues"] = issues
                raise RuntimeError(issues)
            if smoke:
                record["gpu"] = verify_gpu(folder)
                break
            if attempt or not observer:
                break
            hosts = restart_nodes(run)
            if not hosts or not set(hosts).issubset(owners):
                raise RuntimeError("invalid restart placement")
        if observer:
            wait([observer])
        record["status"] = "finished"
    finally:
        try:
            if "status" not in record:
                record["status"] = "failed"
                cancel(steps)
                if current:
                    record["cleanup_issues"] = cleanup_issues(*current)
                    for issue in record["cleanup_issues"]:
                        print("WARNING", issue, flush=True)
            for step, row in zip(steps, record["steps"]):
                row.update(step_id=step.step, exit_code=step.proc.poll())
            write(run / "slurm.json", record)
            if not smoke:
                write(run / "status.json", dict(status=record["status"], exit_code=int(record["status"] != "finished")))
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


if __name__ == "__main__":
    if sys.argv[1] == "node":
        remote(*sys.argv[2:])
    elif sys.argv[1] == "launch":
        from .eval import compare, read

        directory = Path(sys.argv[2])
        info = read(directory / "launch.json")
        allocation = info["allocation"]
        compare("Slurm allowlist", sys.argv[3].split(","), allocation["jobids"])
        compare("selected hosts", sys.argv[4].split(","), allocation["nodes"])
        compare("global rank layout", info["ordered_nodes"], allocation["nodes"])
        launch(directory, allocation, timeout=int(sys.argv[5]))
    else:
        raise SystemExit("expected node or launch")
