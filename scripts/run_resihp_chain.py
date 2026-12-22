"""Run ResiHP smoke, T0 and segmented Qwen3 chains in specified Slurm allocations."""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from resihp import chain_capacity, chain_contract, chain_gpu_smoke, chain_nodes, chain_report, chain_steps
from resihp.sample_cache import file_hash

RUNS = chain_contract.CACHE.parent


def checkout(expected):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, stdin=subprocess.DEVNULL, text=True).strip()
    if git("rev-parse", "HEAD") != expected or git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("require clean checkout including untracked files at " + expected)


def space(root):
    subprocess.run(["df", "-h", "/public/home/qianyj1"], check=True, stdin=subprocess.DEVNULL)
    if shutil.disk_usage(root).free < 30 * 10**9:
        raise OSError(f"need at least 30 GB available at {root}")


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


def references(root, world, sha):
    """Compare against t0 (or first successful case) and the latest run even across sessions."""
    history = {}
    for path in sorted(root.glob("*.complete.json"), key=lambda p: p.stat().st_mtime_ns):
        marker = json.loads(path.read_bytes())
        nodes = marker["ordered_nodes"]
        if marker["commit"] == sha and len(nodes) * 8 == world:
            history[marker["run"]] = nodes
    if not history:
        return {}
    base = next((k for k in history if k.split(".")[0] == "t0"), next(iter(history)))
    last = next(reversed(history))
    return {base: history[base], last: history[last]}


def report_nodes(run, nodes, refs):
    with (run / "report.md").open("a", encoding="utf-8") as fp:
        print("\n## 节点组合\n", file=fp)
        print("按全局 rank 顺序排列的主机为 " + ", ".join(nodes) + "。", file=fp)
        for case, old in refs.items():
            if nodes == old:
                print(f"与 {case} 的节点组合相同。", file=fp)
            else:
                removed = ", ".join(sorted(set(old) - set(nodes)))
                added = ", ".join(sorted(set(nodes) - set(old)))
                print(f"**节点组合变化**，相对 {case} 移出 {removed}，加入 {added}。", file=fp)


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


def execute(run, case, args):
    sha = args.expected_commit
    for name in ("nodes", "logs", "rdzv", "measurements"):
        (run / name).mkdir()
    model = getattr(args, "model", "14b")
    prefix, library = getattr(args, "prefix_events", None), getattr(args, "library", None)
    if case == chain_contract.SEQUENCES[args.world_size][0]:
        checks = chain_capacity.preflight(args.world_size, model, prefix_events=prefix, library=library)
        write(run / "cpu_preflight.json", checks)
        if not checks["gate_ok"]:
            raise ValueError(f"CPU gate failed at fault {checks['first_infeasible']}: {checks['detail']}")
        print("CPU preflight OK", model, "steady margin GiB", checks["steady_margin_gib"],
              checks.get("warning", ""), flush=True)
    spec = chain_contract.prepare(run, case, chain_contract.CACHE, world_size=args.world_size,
                                  model_name=model, prefix_events=prefix, library=library)
    if spec["faults"]:
        print(case, "SOFT v2 SHA-256", spec["sequence_sha256"], flush=True)
    count = spec["world_size"] // 8
    last = max((f.stat().st_mtime for pattern in ("*/status.json", "w*/*/status.json")
                for f in args.output_root.glob(pattern)), default=0)
    if run.name != case or case != args.only.split(",")[0]:
        # An interrupted attempt may have died before recording its end time.
        time.sleep(15)
    elif last:
        time.sleep(max(0, min(15, 15 - (time.time() - last))))
    checkout(sha)
    space(run)
    refs = references(run.parent, spec["world_size"], sha)
    preferred = list(dict.fromkeys(n for group in refs.values() for n in group))
    smoke_minutes = 22 if args.split_smoke else 20
    estimate = args.estimate_minutes or (smoke_minutes if case == "smoke" else 30 + 6 * len(spec["faults"]))
    print(f"{case}: {count} nodes, estimate {estimate} min + margin {args.margin_minutes} min", flush=True)
    selected, remaining, probes = chain_nodes.select(
        args.jobids, count, (estimate + args.margin_minutes) * 60, preferred, split_smoke=args.split_smoke)
    nodes = list(selected)
    placement = {}
    for i, (node, job) in enumerate(selected.items()):
        placement[node] = dict(jobid=job, step_id=None, remaining_s=remaining[job], node_index=i)
        print(f"{node} -> job {job}, ranks {8*i}-{8*i+7}", flush=True)
    token = uuid.uuid4().hex
    commands = {}
    environment = dict(spec["env"])
    if args.split_smoke:
        environment["RESIHP_CROSS_JOB_SMOKE"] = "1"
        print("Checking 16-GPU NCCL world and subgroup [0, 8] before training. See nodes/0.log.", flush=True)
    for job in args.jobids:
        local = [n for n in nodes if selected[n] == job]
        if local:
            commands[job] = chain_steps.command(run, placement, job, token, local,
                                                image=chain_contract.IMAGE, environment=environment)
    info = dict(
        case=case, source=dict(commit=sha, dirty=False), split_smoke=args.split_smoke,
        jobid=next(iter(commands)) if len(commands) == 1 else None, jobids=list(commands),
        ordered_nodes=nodes, placement=placement, argv=commands, preflight_argv=probes,
        estimate_minutes=estimate, margin_minutes=args.margin_minutes, remaining_s=remaining,
        reference_nodes=refs, nodes_changed={k: v != nodes for k, v in refs.items()},
        **{k: spec[k] for k in ("world_size", "stream_source", "config_id", "soft_commit", "image", "cache_sha256",
                                "sha256sums_sha256", "sequence_sha256", "calibration_sha256")})

    def save():
        tmp = run / "provenance.tmp"
        tmp.write_text(json.dumps(info, indent=2), encoding="utf-8")
        tmp.replace(run / "provenance.json")

    save()
    print(case, "launcher log", run / "launcher.log", flush=True)
    with (run / "launcher.log").open("x", encoding="utf-8") as log:
        try:
            chain_steps.launch(commands, placement, token, log, save)
        except BaseException:
            chain_steps.recover_cleanup(run, placement, token, log)
            save()
            try:
                collect(run, count)
            except Exception as exc:
                print("Incomplete run:", exc, flush=True)
            raise
    collect(run, count)
    if args.split_smoke:
        verify_gpu(run)
    report_nodes(run, nodes, refs)
    checkout(sha)
    return nodes


def verify_gpu(run):
    info = json.loads((run / "provenance.json").read_bytes())
    if not info.get("split_smoke") or len(set(info["jobids"])) != 2:
        raise ValueError("expected a cross-job smoke with two distinct allocations")
    print(chain_gpu_smoke.summary(json.loads((run / "cross_job_gpu.json").read_bytes())), flush=True)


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


def record(run, case, sha, nodes):
    marker = dict(commit=sha, run=run.name, ordered_nodes=nodes, summary_sha256=file_hash(run / "chain_summary.json"),
                  **archive(run))
    tmp = run.parent / f"{run.name}.complete.tmp"
    write(tmp, marker)
    tmp.replace(run.parent / f"{case}.complete.json")


def run_cases(args, root):
    sha = args.expected_commit
    if args.only != "smoke" and args.world_size != 256:
        root = root / f"w{args.world_size}"
        if root.is_symlink():
            raise ValueError(f"expected a real directory at {root}")
        root.mkdir(mode=0o700, exist_ok=True)
    for case in args.only.split(","):
        run = root / case
        if (root / f"{case}.complete.json").exists():
            if not args.resume:
                raise FileExistsError(f"{case} already completed, use --resume to skip it")
            run = completed(root, case, sha)
            if args.split_smoke:
                verify_gpu(run)
            print("Verified completed", run, flush=True)
        else:
            if args.resume:
                retry = 0
                while run.exists():
                    retry += 1
                    run = root / f"{case}.retry-{retry}"
            run.mkdir(mode=0o700)
            try:
                nodes = execute(run, case, args)
            except (Exception, SystemExit, KeyboardInterrupt) as exc:
                write(run / "status.json", dict(status="failed", error=repr(exc)))
                archive(run, "-FAILED")
                raise
            write(run / "status.json", dict(status="ok"))
            record(run, case, sha, nodes)
        if case == "smoke":
            if args.split_smoke:
                print("Verified cross-job smoke", flush=True)
            print("SMOKE OK", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    jobs = parser.add_mutually_exclusive_group()
    jobs.add_argument("--jobid", help="one existing RUNNING allocation")
    jobs.add_argument("--jobids", help="comma-separated allocation IDs in priority order")
    parser.add_argument("--split-smoke", action="store_true", help="test NCCL on one node from each of two jobs")
    parser.add_argument("--estimate-minutes", type=int, help="override estimated duration per case")
    parser.add_argument("--margin-minutes", type=int, default=30, help="extra time required per job")
    parser.add_argument("--world-size", type=int, choices=tuple(chain_contract.SEQUENCES), default=256)
    parser.add_argument("--model", choices=chain_contract.MODELS, default="14b")
    parser.add_argument("--library", type=Path, help="absolute sync27b/library path for custom 27b")
    parser.add_argument("--prefix-events", type=int, help="measure only the first N A-11 faults")
    parser.add_argument("--only", metavar="CASE",
                        help="smoke (16 GPUs), t0, a single sequence, a pair, or t0 plus the first pair. "
                             "Defaults to t0 and both chains on 64/128 GPUs, A-11,B-11 on 256 GPUs.")
    parser.add_argument("--resume", action="store_true", help="skip verified cases and restart interrupted chains")
    args = parser.parse_args(argv)
    if not re.fullmatch("[a-f0-9]{40}", args.expected_commit):
        parser.error("expected a full 40-character Git SHA")
    sequences = chain_contract.SEQUENCES[args.world_size]
    pair = ",".join(sequences[:2])
    first = "t0," + pair
    choices = ("smoke", "t0", *sequences, pair, first)
    if args.world_size == 256:
        choices += ("A-22,A-33",)
    if args.only is None:
        args.only = pair if args.world_size == 256 else first
    if args.only not in choices:
        parser.error(f"--world-size {args.world_size} expects --only from {choices}")
    if args.model != "14b" and args.only not in ("t0", sequences[0]):
        parser.error("model controls require --only t0 or the scale's A-11 sequence")
    if args.prefix_events is not None and (args.only != sequences[0] or not 0 < args.prefix_events < args.world_size//8):
        parser.error("prefix requires a strict nonempty A-11 prefix")
    if (args.model == "27b") != bool(args.library):
        parser.error("--library /absolute/path/to/sync27b/library is required only for 27b")
    if args.margin_minutes < 0 or (args.estimate_minutes is not None and args.estimate_minutes <= 0):
        parser.error("expected a positive estimate and nonnegative margin in minutes")
    if args.jobids is None and args.jobid is None:
        args.jobids = input("Enter existing Slurm job ID(s), comma-separated in priority order: ").strip()
    if args.jobid is not None and not re.fullmatch("[1-9][0-9]*", args.jobid):
        parser.error("expected one positive numeric --jobid")
    args.jobids = [args.jobid] if args.jobid else args.jobids.split(",")
    if (len(set(args.jobids)) != len(args.jobids)
            or not all(re.fullmatch("[1-9][0-9]*", job) for job in args.jobids)):
        parser.error("expected distinct positive numeric job IDs")
    if args.split_smoke and (args.only != "smoke" or len(args.jobids) != 2):
        parser.error("--split-smoke requires --only smoke and exactly two job IDs")
    root = args.output_root.resolve()
    if not ROOT.is_relative_to("/public/home/qianyj1"):
        parser.error("the checkout must be under the container mount /public/home/qianyj1")
    if (root.parent != RUNS or root != args.output_root.absolute() or root.is_relative_to(ROOT)
            or root.name in {"atomic256-20261211-114034", "iter_0000002", "measurements"}
            or root == chain_contract.CACHE):
        parser.error(f"use a dedicated direct subdirectory of {RUNS} outside the repository without symlinks")
    checkout(args.expected_commit)
    space(RUNS)
    identity = dict(commit=args.expected_commit)
    if args.model != "14b" or args.prefix_events is not None:
        identity.update(model=args.model, prefix_events=args.prefix_events,
                        calibration_sha256=file_hash(chain_contract.calibration_path(args.model, args.library)))
    if not root.exists():
        if args.resume:
            parser.error("--resume requires an existing experiment")
        root.mkdir(mode=0o700)
        write(root / "resihp-chain.json", identity)
    import fcntl
    with (root / "resihp-chain.json").open("r+", encoding="utf-8") as manifest:
        fcntl.flock(manifest, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if json.load(manifest) != identity:
            raise ValueError("different checkout, model, calibration or prefix for this experiment")
        print("Login PID", os.getpid(), flush=True)
        run_cases(args, root)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.default_int_handler)
    main()
