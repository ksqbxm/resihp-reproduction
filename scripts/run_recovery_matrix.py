"""Launch the four bundled 8B runs, one case, or the ordered 64-card pair."""

import argparse
from contextlib import nullcontext
from functools import partial
import getpass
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
from resihp.eval import digest, prepare
from resihp.sample_cache import file_hash


MATRIX = {32: ("no_fault", "single_gpu"), 64: ("no_fault", "single_gpu")}
CASES = {"nofault32": (32, "no_fault"), "single32": (32, "single_gpu"),
         "nofault64": (64, "no_fault"), "single64": (64, "single_gpu")}
PAIR = "nofault64,single64"
# ws4-20261211-v2 shared_cache, input hashes + first eight samples + effective model.
CACHE_SIGNATURES = {
    32: "13677d9a376910255654dfa1068060e72dfc289320d91f612f2dbc58bcd4ced6",
    64: "24abd5214f92fb8f5bdc39ad6fb74aed29ce21ac717d047f65c70f61a5a03848",
}


def check_checkout(expected):
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if head != expected:
        raise SystemExit(f"expected commit {expected}, found HEAD {head}")
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT):
        raise SystemExit("a clean checkout is required, including untracked files")


def evaluate(*args, log=None):
    cmd = [sys.executable, "-B", "-m", "resihp.eval", *args]
    if log is None or os.name != "posix":
        subprocess.run(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log, check=True)
        return
    # Only this invocation's descendants share the new process group. USR1
    # reaches the node traps via srun, while the login wrappers wait for cleanup.
    with subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                          stderr=subprocess.STDOUT, start_new_session=True) as child:
        try:
            code = child.wait()
        except KeyboardInterrupt:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGUSR1)
                except ProcessLookupError:
                    pass
            child.wait()
            raise SystemExit(130)
        if code:
            raise subprocess.CalledProcessError(code, cmd)


def require_cache(folder):
    files = [folder / name for name in ("cache.json", "effective.json", "samples.json")]
    samples = files[-1]
    if samples.is_file():
        arrays = json.loads(samples.read_text(encoding="utf-8"))["arrays"]
        files.extend(folder / item["file"] for item in arrays.values())
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise SystemExit("Missing shared cache files\n" + "\n".join(missing))


def allocation(job, hosts, count):
    def query(*argv):
        return subprocess.check_output(argv, text=True, stdin=subprocess.DEVNULL, timeout=120)

    queue = query("squeue", "-h", "-u", getpass.getuser(), "-t", "RUNNING", "-o", "%i %D %N")
    matches = [row for row in map(str.split, queue.splitlines()) if row and row[0] == job]
    if len(matches) != 1:
        raise SystemExit(f"expected one RUNNING job {job}")
    _, size, hostlist = matches[0]
    available = set(query("scontrol", "show", "hostnames", hostlist).split())
    nodes = sorted(query("scontrol", "show", "hostnames", hosts).split())
    if (len(available) != int(size) or len(nodes) != count or len(set(nodes)) != count
            or not set(nodes) <= available):
        raise SystemExit(f"select exactly {count} distinct nodes in job {job}")
    return ["--jobid", job, "--nodelist", ",".join(nodes)]


def archive(out, name, ok, log_path):
    def include(item):
        leaf = Path(item.name).name
        if item.issym() or leaf.startswith(("checkpoints", "tmp-")) or "authkey" in leaf:
            return None
        return item

    world, case = CASES[name]
    directory = out / f"{world}g"
    path = out / (name + (".tar.gz" if ok else "-FAILED.tar.gz"))
    with tarfile.open(path, "x:gz") as tar:
        tar.add(log_path, arcname=log_path.name, filter=include)
        for item in (directory / "manifest.json", directory / f"resihp-8b-{case}-r0"):
            if item.exists():
                tar.add(item, arcname=item.relative_to(out).as_posix(), filter=include)
    checksum = file_hash(path)
    with Path(str(path) + ".sha256").open("x", encoding="utf-8") as fp:
        print(f"{checksum}  {path.name}", file=fp)
    print("Archive ready", path, checksum, "OK" if ok else "FAILED", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-cache-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True, help="new directory outside this checkout")
    parser.add_argument("--expected-commit", required=True, help="full ResiHP Git SHA")
    parser.add_argument("--dry-run", action="store_true", help="generate and verify offline only")
    parser.add_argument("--only", choices=[*CASES, PAIR], help="one case or nofault64,single64 in that order")
    parser.add_argument("--jobid", help="your RUNNING Slurm job for --only")
    parser.add_argument("--nodes", help="exact Slurm hostlist for --only (4 or 8 nodes)")
    args = parser.parse_args(argv)
    if not args.only and (args.jobid or args.nodes):
        parser.error("--jobid and --nodes are only available with --only")
    if args.only and not args.dry_run and not (args.jobid and args.jobid.isdecimal() and args.nodes):
        parser.error("submission with --only requires --jobid and --nodes")
    expected = args.expected_commit.lower()
    if not re.fullmatch("[0-9a-f]{40}", expected):
        parser.error("--expected-commit must be a full 40-character SHA")
    out = args.output_root.resolve()
    if out.is_relative_to(ROOT) or args.output_root.is_symlink() or out.exists():
        parser.error("--output-root must be a new directory outside the repository")
    check_checkout(expected)
    out.mkdir(parents=True, mode=0o700 if args.only else 0o777)
    if args.only:
        return selected(args, out, expected)

    runs = []
    for world, cases in MATRIX.items():
        directory = out / f"{world}g"
        generate(evaluate, args, directory, world)
        runs.extend(directory / f"resihp-8b-{case}-r0" for case in cases)
    for run in runs:
        evaluate("run", "--run-dir", str(run), "--dry-run")
    if args.dry_run:
        return

    for index, run in enumerate(runs):
        if index:
            time.sleep(15)
        check_checkout(expected)
        submit(evaluate, run, expected)


def generate(launch, args, directory, world, case=None):
    launch("generate", "--model", "8b", "--world-size", str(world),
           "--shared-cache-root", str(args.shared_cache_root.resolve()), "--output-dir", str(directory),
           *(["--case", case] if case else []))


def submit(launch, run, expected, selection=()):
    launch("run", "--run-dir", str(run), *selection)
    path = run / "measurements/measurements.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    if (result.get("status") != "ok" or result.get("resihp_commit") != expected
            or result.get("dirty") is not False):
        raise SystemExit(f"invalid measurement status or checkout identity in {path}")


def selected(args, out, expected):
    paired = args.only == PAIR
    previous = None
    if not args.dry_run:
        print("Login PID", os.getpid(), flush=True)
    for index, name in enumerate(args.only.split(",")):
        world, case = CASES[name]
        directory = out / f"{world}g"
        run = directory / f"resihp-8b-{case}-r0"
        log_path = out / (f"{name}.launcher.log" if paired else "launcher.log")
        if not args.dry_run:
            if index:
                time.sleep(15)
            print("Launcher log", log_path, flush=True)
        with nullcontext() if args.dry_run else log_path.open("x", encoding="utf-8") as log:
            launch = partial(evaluate, log=log) if log else evaluate
            try:
                if not args.dry_run and shutil.disk_usage(out).free < 200 * 10**9:
                    raise SystemExit("need at least 200 GB free")
                require_cache(args.shared_cache_root.resolve() / f"{world}g/8b")
                # Generate siblings once so single_gpu sees its verified no_fault baseline.
                if not index:
                    generate(launch, args, directory, world, None if paired else case)
                launch("run", "--run-dir", str(run), "--dry-run")
                if args.dry_run:
                    continue
                check_checkout(expected)
                config, _, _, evidence = prepare(run, True)
                signature = digest({k: evidence[k] for k in ("input_sha256", "sample_anchors", "effective_model")})
                if (signature != CACHE_SIGNATURES[world] or config.lr_decay_iters != 18
                        or config.checkpoint_interval != 20):
                    raise SystemExit(f"wrong cache signature or schedule for {world}g: {signature}")
                selection = allocation(args.jobid, args.nodes, world // 8)
                if index and selection != previous:
                    raise SystemExit("selected nodes changed between 64-card cases")
                previous = selection
                print("Cache verified", name, signature, *selection, file=log, flush=True)
                submit(launch, run, expected, selection)
                check_checkout(expected)
            except (Exception, SystemExit, KeyboardInterrupt) as exc:
                if log:
                    print("FAILED", repr(exc), file=log, flush=True)
                    archive(out, name, False, log_path)
                raise
        archive(out, name, True, log_path)


if __name__ == "__main__":
    main()
