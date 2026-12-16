"""Prepare the frozen 14B component trials, independently of the 8B v4 matrix."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import subprocess
import time

from . import ckpt_io, component_contract
from .eval import ROOT, check_allocator, check_environment, compare, external, read, write
from .eval_contract import RUN_ENV
from .eval_nodes import select_jobs
from .native_components import NATIVE, native_inputs, unpack_native
from .sample_cache import file_hash
from scripts.run_ckpt_matrix import RUNS, verify_checkout


BASELINE_COMMIT = "731d83ddc7b918071187bdd6aa04f4dd9159fdae"
DISK_COMMIT = "dd6b0a1ea1db0f1c49207a51a0352cc71fd46dc3"
REFERENCE_COMMITS = (
    "2eb75132b175ec77a88021f28cf3506c07229bcd",
    "82e1a2d8cab3827a8627e59d6f9b4daae435c2cd",
    "46cbee1855a68d6b4eb339f41ad35f36a458c36a",
    "d78bcbc70d5e078a0c90f2a144e338e042c1ebc2",
)
RETRYABLE = (*NATIVE, "m1")
SERIES = "ckpt14-scale-731d83dd-w"
ESTIMATES = dict(smoke=5, native_tp4=18, native_tp1=30, m1=15, m2=20, m3a=25, m3b=30,
                 m4dp4=12, m4dp2=18, m4dp1=25)


def allocation_args(parser):
    jobs = parser.add_mutually_exclusive_group()
    jobs.add_argument("--jobid", help="one running Slurm job")
    jobs.add_argument("--jobids", help="comma-separated running Slurm jobs in priority order")
    parser.add_argument("--exclude-nodes", default=os.getenv("CK14_EXCLUDE_NODES"),
                        help="comma-separated exact Slurm hostnames to skip (default CK14_EXCLUDE_NODES)")
    parser.add_argument("--estimate-minutes", type=int, help="expected duration per independent stage")
    parser.add_argument("--margin-minutes", type=int, default=30)


def preferred_nodes(root, count):
    existing = {p.name for p in root.iterdir()}
    for name in ("m1", *NATIVE, "m2", "m3a", "m3b", "m4dp4", "m4dp2", "m4dp1"):
        if not any(n == name or n.startswith(name + "_retry") for n in existing):
            continue
        path = measurement(root, name)
        if path.is_file():
            for attempt in read(path)["attempts"]:
                if len(attempt["nodes"]) == count:
                    return attempt["nodes"]
    return []


def check_source_commit(stage, expected, actual):
    if stage in ("m5", "m1") and actual in (BASELINE_COMMIT, DISK_COMMIT):
        return
    if stage in ("m5", "m1", *NATIVE) and actual in REFERENCE_COMMITS:
        return
    compare(f"{stage} source commit", expected, actual)


def check_routes(receipt, sha, world_size=256):
    check_source_commit("m5", sha, receipt["commit"])
    compare("M5 sequence receipt", dict(stage="m5", commit=receipt["commit"],
                                        **component_contract.routes(world_size)), receipt)
    return receipt["commit"]


def _stage_runs(root, stage):
    for run in root.glob(stage + "*"):
        match = re.fullmatch(stage + r"(?:_retry([1-9][0-9]*))?", run.name)
        if match:
            if run.is_symlink() or not run.is_dir():
                raise ValueError(f"unsafe {stage} run: {run}")
            yield int(match[1] or 0), run


def _new_trial(root, stage):
    # Never write into a prior attempt, even when it stopped before launch.json.
    number = 0
    for i, old in _stage_runs(root, stage):
        status = old / "status.json"
        if ((old / "measurements/measurements.json").exists()
                or status.is_file() and read(status).get("status") == "finished"):
            raise RuntimeError(f"{stage} already finished: {old}")
        number = max(number, i + 1)
    run = root / (f"{stage}_retry{number}" if number else stage)
    run.mkdir(mode=0o700)
    return run


def measurement(root, stage):
    if stage in RETRYABLE:
        results = [run / "measurements/measurements.json" for _, run in _stage_runs(root, stage)]
        found = [p for p in results if p.is_file()]
        if len(found) > 1 or (found and found[0].resolve() != found[0]):
            raise ValueError(f"ambiguous or linked {stage} measurements")
        if found:
            return found[0]
    return root / stage / "measurements/measurements.json"


def free_bytes():
    home = ckpt_io.HOME
    subprocess.run(["df", "-h", home], check=True, stdin=subprocess.DEVNULL)
    return int(subprocess.check_output(["df", "-B1", "--output=avail", home],
                                       stdin=subprocess.DEVNULL, text=True).splitlines()[-1])


def check_disk(stage):
    if stage in ("prepare", "smoke", "m5", "m1", *NATIVE, "pack-small", "pack"):
        minimum = 30_000_000_000
    else:
        minimum = ckpt_io.M2_MIN_FREE if stage == "m2" else ckpt_io.M2_RESERVE_BYTES
    free = free_bytes()
    print(f"[{stage}] minimum_free_bytes={minimum} available_bytes={free}", flush=True)
    if free < minimum:
        raise OSError(f"{stage} insufficient free space: shortfall={minimum-free} bytes")


def previous(root, name, sha, config_id):
    from .component_results import audit
    path = measurement(root, name)
    data = read(path)
    compare("source stage", name, data["stage"])
    check_source_commit(name, sha, data["commit"])
    compare("source training identity", config_id, data["config_id"])
    return audit(data)


def check_order(root, stage, sha, world):
    """The three approved roots share one disk slot. Never probe a future index."""
    compare("experiment root", RUNS / f"{SERIES}{world}", root)
    if stage == "m2":
        if world > 64:
            prior = RUNS / f"{SERIES}{world // 2}"
            receipt = prior / "m2/checkpoints/cleanup.json"
            if receipt.resolve(strict=True) != receipt:
                raise ValueError("unsafe previous cleanup receipt")
            compare("previous scale cleanup", dict(root=str(prior), commit=sha, files=33,
                    archive_sha256=file_hash(prior / "ckpt_components.tar.gz")), read(receipt))
            if any((receipt.parent / "iter_0000006").iterdir()):
                raise ValueError("previous scale still holds checkpoint files")
        check_routes(read(measurement(root, "m5")), sha, world)
        required = (*NATIVE, "m1") if world < 256 else ("m1",)
    else:
        order = list(component_contract.stages(world))
        required = (order[order.index(stage)-1],)
    for name in required:
        path = measurement(root, name)
        data = read(path)
        check_source_commit(name, sha, data["commit"])
        compare("previous stage", (name, str(path.parent.parent), world),
                (data["stage"], data["source_run"], data["contract"]["world_size"]))


def snapshot(root, source, config_id, gbs):
    # Check only the published index and file lengths, without pre-reading tensor data.
    folder = root / "m2/checkpoints/iter_0000006"
    path = folder / "index.json"
    if path.resolve() != path:
        raise ValueError("checkpoint path contains a symbolic link")
    meta = read(path)
    last = source["saves"][-1]
    if (meta["version"] != 4 or meta["step"] != 6 or meta["cursor"] != 6 * gbs
            or meta["config_id"] != config_id or meta["effective_tokens"] != source["steps"][-1]["effective_tokens"]
            or file_hash(path) != last["index_sha256"]
            or path.stat().st_size != last["ranks"][0]["index_bytes"]):
        raise ValueError("invalid M2 step-6 snapshot")
    for r in last["ranks"]:
        if r["writer_active"]:
            shard = folder / f"step-6-rank-{r['rank']}.bin"
            if shard.is_symlink() or not shard.is_file() or shard.stat().st_size != r["tensor_bytes"]:
                raise ValueError(f"missing or truncated M2 shard: {shard}")
    return str(path)


def inputs(root, stage, cache, expected_cache, sha, *, world_size=256, dry_run=False):
    if stage in NATIVE:
        c, spec, evidence = native_inputs(world_size, stage, cache, verify_sources=not dry_run)
    else:
        c, spec, evidence = component_contract.build(stage, cache, world_size=world_size, verify_sources=not dry_run)
    check_environment(spec)
    check_allocator(os.environ)
    compare("trusted shared cache.json SHA-256", expected_cache, evidence["cache_sha256"])
    faults = []
    if stage in ("m3a", "m3b"):
        faults = [dict(event_id=0, after_iteration=6, failed_ranks=[spec["fault_rank"]])]
        if not dry_run:
            check_routes(read(measurement(root, "m5")), sha, world_size)
            m1 = previous(root, "m1", sha, c.config_id)
            m2 = previous(root, "m2", sha, c.config_id)
            spec.update(checkpoint_path=snapshot(root, m2, c.config_id, c.batch_size),
                        reference_step_s=m1["windows"]["steady"]["median_s"],
                        sources={s: file_hash(measurement(root, s)) for s in ("m1", "m2")})
    return c, spec, evidence, {"events": faults}


def validate_inputs(run, train, faults, world):
    """Revalidate the submitted documents inside launch_dcu before the first srun."""
    info = read(run / "launch.json")
    stage = info["stage"]
    retry = stage in RETRYABLE and re.fullmatch(stage + r"_retry[1-9][0-9]*", run.name)
    if (not run.is_relative_to(RUNS.resolve()) or (run.name != stage and not retry)
            or os.environ.get("RESIHP_METHOD") != "ckpt_restart"):
        raise ValueError("invalid component launch")
    verify_checkout(info["commit"])
    c, spec, evidence, events = inputs(run.parent, stage, Path(info["cache_dir"]),
                                      info["cache_sha256"], info["commit"], world_size=info["initial_world_size"])
    compare("world", world, c.world_size)
    if "allocation" in info:
        compare("allocated workers", world, 8 * len(info["ordered_nodes"]))
    compare("worker contract", spec, read(run / "configs/soft-spec.json"))
    compare("worker configuration", asdict(c), read(train))
    compare("faults", events, read(faults))
    compare("shared input evidence", evidence, info["evidence_identity"])


def failure_excerpt(run):
    """Surface a rank error (especially a final disk recheck) without shipping logs."""
    for attempt in sorted((run / "attempts").glob("[01]"), reverse=True):
        for path in sorted((attempt / "events").glob("rank-*.jsonl")):
            with path.open(encoding="utf-8", errors="replace") as events:
                for line in events:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if row.get("event") == "error":
                        log = attempt / f"ranks/rank_{row['rank']}.out"
                        return f"{log} ({row['phase']}): {row['error'][:2000]}"
    return f"inspect {run / 'launcher.log'} and attempts/*/ranks"


def run_stage(root, stage, args):
    from .component_results import export
    sha = args.expected_commit
    verify_checkout(sha)
    if not args.dry_run:
        check_disk(stage)
        if stage not in ("m5", "m1", *NATIVE):
            check_order(root, stage, sha, args.world_size)
    if stage == "m5":
        data = component_contract.routes(args.world_size)
        if not args.dry_run:
            root.mkdir(mode=0o700, parents=True)
            write(measurement(root, stage), dict(stage=stage, commit=sha, **data))
        for name, rows in data["paths"].items():
            print(name, "DP", [r.get("dp", "not_run") for r in rows], flush=True)
        return
    cache = args.shared_cache_dir.resolve(strict=True)
    c, spec, evidence, faults = inputs(root, stage, cache, args.cache_sha256, sha,
                                       world_size=args.world_size, dry_run=args.dry_run)
    if args.dry_run:
        print(stage, "world", c.world_size, "steps", c.iterations, "training identity", c.config_id)
        return
    check_routes(read(measurement(root, "m5")), sha, args.world_size)
    # Select before creating the stage so insufficient capacity leaves no stale run.
    last = max((p.stat().st_mtime for p in root.glob("*/status.json")), default=0)
    if last:
        time.sleep(max(0, min(15, 15 - (time.time() - last))))
    count = c.world_size // 8
    preferred = preferred_nodes(root, count)
    estimate = ESTIMATES[stage] if args.estimate_minutes is None else args.estimate_minutes
    allocation = select_jobs(args.jobids or args.jobid, count, estimate, args.margin_minutes,
                             preferred=preferred, exclude_nodes=args.exclude_nodes)
    nodes = allocation["nodes"]
    job = allocation["owners"][nodes[0]]
    if preferred and preferred != nodes:
        print(f"WARNING node combination changed: {preferred} -> {nodes}", flush=True)
    if stage in RETRYABLE:
        run = _new_trial(root, stage)
        print(f"[{stage}] output={run}", flush=True)
        if stage in NATIVE:
            unpack_native(run)
    else:
        run = root / stage
        run.mkdir(mode=0o700)
    write(run / "configs/soft-spec.json", spec)
    write(run / "configs/train.json", asdict(c))
    write(run / "configs/faults.json", faults)
    if stage == "m2":
        space = ckpt_io.check_space(c, m2=True)
        print(f"[m2 prelaunch] minimum_free_bytes={space['minimum_free_bytes']} "
              f"available_bytes={space['available_bytes']}", flush=True)
    print(stage, "head job", job, "nodes", nodes, "output", run, flush=True)
    cmd = ["bash", str(ROOT / "scripts/launch_dcu.sh"), "--world-size", str(c.world_size),
           "--config", str(run / "configs/train.json"), "--faults", str(run / "configs/faults.json"),
           "--output-dir", str(run), "--jobids", ",".join(allocation["jobids"]), "--nodelist", ",".join(nodes),
           "--port", "0", "--timeout", "1800"]
    env = {**os.environ, **spec["env"], **RUN_ENV, "RESIHP_METHOD": "ckpt_restart",
           "REPO_DIR": str(ROOT), "RESIHP_IMAGE": spec["image"], "RESIHP_IFACE": "eno1",
           "PYTHONDONTWRITEBYTECODE": "1"}
    for key in ("RESIHP_ATTEMPT", "SOFT_REPO", "RESIHP_VERIFY_CHECKPOINT", "NCCL_DEBUG_SUBSYS"):
        env.pop(key, None)
    write(run / "launch.json", dict(stage=stage, initial_world_size=args.world_size, commit=sha,
          argv=cmd, ordered_nodes=nodes, jobid=job,
          allocation=allocation, preflight_argv=allocation["probes"], evidence_identity=evidence,
          cache_dir=str(cache), cache_sha256=args.cache_sha256))
    with (run / "launcher.log").open("x", encoding="utf-8") as log:
        with subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, env=env, stdout=log,
                              stderr=subprocess.STDOUT, start_new_session=True) as child:
            try:
                code = child.wait()
            except KeyboardInterrupt:
                import signal
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGUSR1)
                child.wait()
                raise
    if stage in NATIVE:
        head = run / "attempts/0/ranks/rank_0.out"
        if head.is_file():
            with head.open(encoding="utf-8", errors="replace") as stream:
                for line in stream:
                    if line.startswith("[native-import]"):
                        print(line.rstrip(), flush=True)
    if code:
        raise RuntimeError(f"{stage} failed ({code}), {failure_excerpt(run)}")
    verify_checkout(sha)
    export(run)
    print("Verified", run / "measurements/measurements.json", flush=True)


def run(args):
    root = external(args.output_root)
    if not re.fullmatch("[0-9a-f]{40}", args.expected_commit):
        raise ValueError("a lowercase published SHA-40 is required")
    if not args.dry_run and (root.parent != RUNS.resolve() or root.name in
                             ("atomic256-20261211-114034", "iter_0000002", "measurements")
                             or root != args.output_root.absolute()):
        raise ValueError("use a new direct subdirectory of e2e_runs without symlinks")
    if args.stage != "m5":
        if (not args.shared_cache_dir or not re.fullmatch("[0-9a-f]{64}", args.cache_sha256 or "")
                or not args.dry_run and not (args.jobids or (args.jobid or "").isdecimal())):
            raise ValueError("provide --shared-cache-dir, --cache-sha256 and --jobid or --jobids")
        if root.is_relative_to(args.shared_cache_dir.resolve()) or args.shared_cache_dir.resolve().is_relative_to(root):
            raise ValueError("the shared cache must be independent of the experiment root")
    stages = ([s for s in component_contract.stages(args.world_size) if s.startswith("m4dp")]
              if args.stage == "m4" else (args.stage,))
    for stage in stages:
        run_stage(root, stage, args)
