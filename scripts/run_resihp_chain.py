"""Run ResiHP smoke, T0 and segmented 14B chains in an existing Slurm allocation."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from resihp import chain_contract, chain_report
from resihp.eval_nodes import requested_nodes, select_nodes
from resihp.sample_cache import file_hash


RUNS = chain_contract.CACHE.parent
DEFAULT = "A-11,B-11"


def checkout(expected):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, stdin=subprocess.DEVNULL, text=True).strip()
    if git("rev-parse", "HEAD") != expected or git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("require clean checkout including untracked files at " + expected)


def space(root):
    subprocess.run(["df", "-h", "/public/home/qianyj1"], check=True, stdin=subprocess.DEVNULL)
    if shutil.disk_usage(root).free < 200 * 10**9:
        raise OSError(f"need at least 200 GB available at {root}")


def write(path, record):
    with path.open("x", encoding="utf-8") as fp:
        json.dump(record, fp, indent=2)


def archive(run, suffix=""):
    space(run)
    path = run.parent / (run.name + suffix + ".tar.gz")

    def evidence(item):
        file = Path(item.name)
        if item.isdir():
            return item if file.name in {run.name, "logs", "measurements", "nodes", "online"} else None
        if (item.isfile() and "authkey" not in file.name
                and file.suffix in {".json", ".jsonl", ".md", ".csv", ".log", ".out", ".image", ".cleanup"}):
            return item

    with tarfile.open(path, "x:gz") as tar:
        tar.add(run, arcname=run.name, filter=evidence)
    sha = file_hash(path)
    with Path(str(path) + ".sha256").open("x", encoding="utf-8", newline="\n") as fp:
        print(f"{sha}  {path.name}", file=fp)
    subprocess.run(["sha256sum", "-c", path.name + ".sha256"], cwd=run.parent,
                   stdin=subprocess.DEVNULL, check=True)
    print("Archive ready", path, sha, flush=True)
    return dict(archive=path.name, sha256=sha)


def launch(cmd, log):
    with subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                          stderr=subprocess.STDOUT, start_new_session=True) as child:
        try:
            return child.wait()
        except KeyboardInterrupt:
            # Forward to this step's node handlers only. The allocation may be shared.
            if child.poll() is None:
                try:
                    child.send_signal(signal.SIGUSR1)
                except ProcessLookupError:
                    pass
            child.wait()
            raise


def collect(run, count):
    # Read only after srun has drained. Refresh NFS directory entries before opening receipts.
    meta = run / "measurements"
    for _ in range(4):
        files = set(os.listdir(meta))
        nodes = set(os.listdir(run / "nodes"))
        if (all(f"{i}.cleanup" in nodes for i in range(count))
                and all(f"rank_{rank}.jsonl" in files for rank in range(8 * count))):
            break
        time.sleep(1)
    with (meta / "events.jsonl").open("xb") as out:
        for rank in range(8 * count):
            name = f"rank_{rank}.jsonl"
            if name in files:
                with (meta / name).open("rb") as source:
                    shutil.copyfileobj(source, out)
    result = chain_report.report(run)
    for i in range(count):
        receipt = run / "nodes" / f"{i}.cleanup"
        if receipt.name not in nodes or receipt.read_text().strip() not in {"absent", "removed"}:
            raise RuntimeError(f"missing node cleanup confirmation: {receipt}")
    if result["status"] != "ok":
        raise RuntimeError(result.get("failure_reason", result["status"]))


def execute(run, case, sha, jobid, allocation):
    for name in ("nodes", "logs", "rdzv", "measurements"):
        (run / name).mkdir()
    spec = chain_contract.prepare(run, case, chain_contract.CACHE)
    count = spec["world_size"] // 8
    last = max((f.stat().st_mtime for f in run.parent.glob("*/status.json")), default=0)
    if allocation is not None or run.name != case:
        # An interrupted attempt may have died before recording its end time.
        time.sleep(15)
    elif last:
        time.sleep(max(0, min(15, 15 - (time.time() - last))))
    checkout(sha)
    space(run)
    if allocation is None:
        job, nodes, probe = select_nodes(required_nodes=count, jobid=jobid)
    else:
        job, nodes, probe = requested_nodes(allocation[0], ",".join(allocation[1]), count)
    hosts = ",".join(nodes)
    cmd = ["srun", "--kill-on-bad-exit=1", f"--jobid={job}", "--overlap", "--export=ALL",
           "-w", hosts, "-N", str(count), "--ntasks-per-node=1", "python3", "-uB",
           str(ROOT / "resihp/chain_launch.py"), "host", str(run), hosts, chain_contract.IMAGE,
           json.dumps(chain_contract.ENV)]
    write(run / "provenance.json", dict(case=case, source=dict(commit=sha, dirty=False),
          jobid=job, ordered_nodes=nodes, argv=cmd, preflight_argv=probe,
          **{k: spec[k] for k in ("config_id", "soft_commit", "image", "cache_sha256",
                                  "sha256sums_sha256", "sequence_sha256", "calibration_sha256")}))
    print(case, "job", job, "nodes", hosts, "launcher log", run / "launcher.log", flush=True)
    with (run / "launcher.log").open("x", encoding="utf-8") as log:
        try:
            code = launch(cmd, log)
        finally:
            collect(run, count)
    if code:
        raise subprocess.CalledProcessError(code, cmd)
    checkout(sha)
    return job, nodes


def completed(root, case, sha):
    marker = json.loads((root / f"{case}.complete.json").read_bytes())
    name = marker["run"]
    if marker["commit"] != sha or not re.fullmatch(re.escape(case) + r"(?:\.retry-[0-9]+)?", name):
        raise ValueError(f"inconsistent {case} completion marker")
    run = root / name
    if (run.is_symlink() or file_hash(run / "chain_summary.json") != marker["summary_sha256"]
            or file_hash(root / marker["archive"]) != marker["sha256"]):
        raise ValueError(f"changed {case} artifacts in {root}")
    return run


def record(run, case, sha, suffix=""):
    marker = dict(commit=sha, run=run.name, summary_sha256=file_hash(run / "chain_summary.json"),
                  **archive(run, suffix))
    tmp = run.parent / f"{run.name}{suffix}.complete.tmp"
    write(tmp, marker)
    tmp.replace(run.parent / f"{case}.complete.json")


def run_cases(args, root):
    sha = args.expected_commit
    cases = args.only.split(",")
    if cases[0] in chain_contract.SEQUENCES:
        completed(root, "smoke", sha)
        t0 = completed(root, "t0", sha)
        summary = json.loads((t0 / "chain_summary.json").read_bytes())
        if summary.get("t0_gate", {}).get("status") != "ok":
            raise ValueError("verify T0 with --only t0 --resume --soft-m1 and --soft-commits first")
    allocation = None
    for case in cases:
        run = root / case
        if (root / f"{case}.complete.json").exists():
            if not args.resume:
                raise FileExistsError(f"{case} already completed, use --resume to skip it")
            run = completed(root, case, sha)
            print("Verified completed", run, flush=True)
        else:
            if args.resume:
                retry = 0
                while run.exists():
                    retry += 1
                    run = root / f"{case}.retry-{retry}"
            if not args.jobid:
                args.jobid = input("Enter your existing Slurm job ID: ").strip()
            if not args.jobid.isdecimal():
                raise ValueError("expected a numeric Slurm job ID")
            run.mkdir(mode=0o700)
            try:
                allocation = execute(run, case, sha, args.jobid, allocation)
            except (Exception, SystemExit, KeyboardInterrupt) as exc:
                write(run / "status.json", dict(status="failed", error=repr(exc)))
                archive(run, "-FAILED")
                raise
            write(run / "status.json", dict(status="ok"))
            record(run, case, sha)
        if case == "smoke":
            print("SMOKE OK", flush=True)
        if case == "t0":
            summary = json.loads((run / "chain_summary.json").read_bytes())
            if summary.get("t0_gate", {}).get("status") == "ok":
                print("T0 gate already verified")
            elif args.soft_m1:
                chain_report.t0_gate(run, args.soft_m1, args.soft_commits, args.explanation)
                record(run, case, sha, "-verified")
            else:
                print("T0 collected, awaiting SOFT m1.json and original events.jsonl before chains.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--jobid", default=os.environ.get("SLURM_JOB_ID"),
                        help="your existing RUNNING allocation (prompted outside a job)")
    parser.add_argument("--only", choices=("smoke", "t0", DEFAULT, "A-22,A-33", *chain_contract.SEQUENCES),
                        default=DEFAULT, metavar="CASE",
                        help="smoke, t0, A-11,B-11 (default), A-22,A-33 or a single sequence")
    parser.add_argument("--resume", action="store_true", help="skip verified cases and restart interrupted chains")
    parser.add_argument("--soft-m1", type=Path)
    parser.add_argument("--soft-commits", type=Path)
    parser.add_argument("--explanation", default="")
    args = parser.parse_args(argv)
    if not re.fullmatch("[a-f0-9]{40}", args.expected_commit):
        parser.error("expected a full 40-character Git SHA")
    if (bool(args.soft_m1) != bool(args.soft_commits) or args.soft_m1 and args.only != "t0"
            or args.explanation and not args.soft_m1):
        parser.error("for --only t0 provide both --soft-m1 and --soft-commits, optionally --explanation")
    root = args.output_root.resolve()
    if not ROOT.is_relative_to("/public/home/qianyj1"):
        parser.error("the checkout must be under the container mount /public/home/qianyj1")
    if (root.parent != RUNS or root != args.output_root.absolute() or root.is_relative_to(ROOT)
            or root.name in {"atomic256-20261211-114034", "iter_0000002", "measurements"}
            or root == chain_contract.CACHE):
        parser.error(f"use a dedicated direct subdirectory of {RUNS} outside the repository without symlinks")
    checkout(args.expected_commit)
    if not root.exists():
        if args.resume or args.only not in {"smoke", "t0"}:
            parser.error("first create the experiment with --only smoke or --only t0")
        root.mkdir(mode=0o700)
        write(root / "resihp-chain.json", dict(commit=args.expected_commit))
    import fcntl
    with (root / "resihp-chain.json").open("r+", encoding="utf-8") as manifest:
        fcntl.flock(manifest, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if json.load(manifest) != dict(commit=args.expected_commit):
            raise ValueError("different checkout for this experiment")
        print("Login PID", os.getpid(), flush=True)
        run_cases(args, root)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.default_int_handler)
    main()
