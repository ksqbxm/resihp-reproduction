"""Launch an isolated 8B checkpoint matrix within an existing eight-node allocation."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_recovery_matrix import CACHE_SIGNATURES, CASES, check_checkout, evaluate, require_cache
from resihp.ckpt_io import check_space
from resihp.eval import digest, prepare, read
from resihp.sample_cache import file_hash


RUNS = Path("/public/home/qianyj1/harry/lxh/e2e_runs")
PORT_FIX = "52f868be95d775ba2cedfa4b5a39bd67795e99fc"
REMOTE_REF = "refs/remotes/origin/codex/ckpt-restart-v1"


def verify_checkout(sha):
    check_checkout(sha)
    if subprocess.run(["git", "merge-base", "--is-ancestor", PORT_FIX, sha], cwd=ROOT).returncode:
        raise SystemExit(f"missing TCPStore port fix {PORT_FIX}")
    ref = subprocess.run(["git", "rev-parse", "--verify", REMOTE_REF], cwd=ROOT,
                         capture_output=True, text=True)
    if ref.returncode or ref.stdout.strip() != sha:
        raise SystemExit(f"fetch {REMOTE_REF} and verify the published SHA before launch")


def archive(out, run, name, ok):
    # Keep large shards in place. A measurement package contains only evidence.
    def include(item):
        leaf = Path(item.name).name
        if (not (item.isfile() or item.isdir()) or leaf.startswith("tmp-")
                or "authkey" in leaf or leaf.endswith((".bin", ".tmp", ".bundle"))):
            return None
        return item

    path = out / (name + (".tar.gz" if ok else "-FAILED.tar.gz"))
    with tarfile.open(path, "x:gz") as tar:
        tar.add(run, arcname=run.relative_to(out).as_posix(), filter=include)
    checksum = file_hash(path)
    with Path(str(path) + ".sha256").open("x", encoding="utf-8") as f:
        print(f"{checksum}  {path.name}", file=f)
    print("Archive ready", path, checksum, flush=True)


def submit(run, name, args):
    world, case = CASES[name]
    verify_checkout(args.expected_commit)
    config, _, _, evidence = prepare(run, True)
    signature = digest({k: evidence[k] for k in ("input_sha256", "sample_anchors", "effective_model")})
    if signature != CACHE_SIGNATURES[world]:
        raise SystemExit(f"unexpected signed cache for {world}g: {signature}")
    if case == "single_gpu":
        print(json.dumps(check_space(config)), flush=True)
    with (run / "launcher.log").open("x", encoding="utf-8") as log:
        print("Cache verified", name, signature, file=log, flush=True)
        try:
            evaluate("run", "--run-dir", str(run), "--jobid", args.jobid, log=log)
        except subprocess.CalledProcessError:
            path = run / "measurements/measurements.json"
            if path.is_file():
                for error in read(path)["errors"]:
                    if error["phase"] == "disk_space":
                        raise SystemExit(f"{name} stopped before save: {error['error']}") from None
            raise
    m = read(run / "measurements/measurements.json")
    if (m["status"] != "ok" or m["method"] != "ckpt_restart" or m["dirty"]
            or m["resihp_commit"] != args.expected_commit
            or m["checkpoint_save_count"] != int(case == "single_gpu")):
        raise SystemExit(f"unverified measurement for {name}: {m.get('issues')}")
    verify_checkout(args.expected_commit)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-cache-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--expected-commit", required=True, help="published ckpt-restart-v1 SHA-40")
    parser.add_argument("--only", choices=CASES)
    parser.add_argument("--jobid", help="running eight-node Slurm job")
    parser.add_argument("--dry-run", action="store_true", help="validate offline without Slurm or checkpoints")
    args = parser.parse_args(argv)
    if not re.fullmatch("[0-9a-f]{40}", args.expected_commit):
        parser.error("expected a full lowercase SHA-40")
    if not args.dry_run and not (args.jobid and args.jobid.isdecimal()):
        parser.error("real launches require --jobid")
    out = args.output_root.resolve()
    if (out.is_relative_to(ROOT) or out.exists() or args.output_root.is_symlink()
            or (not args.dry_run and (not out.is_relative_to(RUNS.resolve())
                or out == RUNS.resolve() or "atomic256-20261211-114034" in out.parts))):
        parser.error("use a new output directory under e2e_runs, outside the checkout")
    verify_checkout(args.expected_commit)
    cache = args.shared_cache_root.resolve()
    names = [args.only] if args.only else list(CASES)
    worlds = sorted({CASES[name][0] for name in names})
    for world in worlds:
        require_cache(cache / f"{world}g/8b")
    out.mkdir(mode=0o700, parents=True)
    for world in worlds:
        selection = ["--case", CASES[args.only][1]] if args.only else []
        evaluate("generate", "--method", "ckpt_restart", "--model", "8b", "--world-size", str(world),
                 "--shared-cache-root", str(cache), "--output-dir", str(out / f"{world}g"), *selection)
    runs = {}
    for name in names:
        world, case = CASES[name]
        run = runs[name] = out / f"{world}g/ckpt_restart-8b-{case}-r0"
        evaluate("run", "--run-dir", str(run), "--dry-run")
    if args.dry_run:
        return
    for i, (name, run) in enumerate(runs.items()):
        if i:
            time.sleep(15)
        print("Launching", name, run, flush=True)
        ok = False
        try:
            submit(run, name, args)
            ok = True
        finally:
            archive(out, run, name, ok)


if __name__ == "__main__":
    main()
