"""Validate all three bundled 8B runs before submitting the first Slurm step."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
MATRIX = {32: ("no_fault", "single_gpu"), 64: ("single_gpu",)}


def check_checkout(expected):
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if head != expected:
        raise SystemExit(f"expected commit {expected}, found HEAD {head}")
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT):
        raise SystemExit("a clean checkout is required, including untracked files")


def evaluate(*args):
    subprocess.run([sys.executable, "-B", "-m", "resihp.eval", *args],
                   cwd=ROOT, stdin=subprocess.DEVNULL, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-cache-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True, help="new directory outside this checkout")
    parser.add_argument("--expected-commit", required=True, help="full ResiHP Git SHA")
    parser.add_argument("--dry-run", action="store_true", help="generate and verify offline only")
    args = parser.parse_args(argv)
    expected = args.expected_commit.lower()
    if not re.fullmatch("[0-9a-f]{40}", expected):
        parser.error("--expected-commit must be a full 40-character SHA")
    out = args.output_root.resolve()
    if out.is_relative_to(ROOT) or args.output_root.is_symlink() or out.exists():
        parser.error("--output-root must be a new directory outside the repository")
    check_checkout(expected)
    out.mkdir(parents=True)
    runs = []
    for world, cases in MATRIX.items():
        directory = out / f"{world}g"
        evaluate("generate", "--model", "8b", "--world-size", str(world),
                 "--shared-cache-root", str(args.shared_cache_root.resolve()), "--output-dir", str(directory))
        runs.extend(directory / f"resihp-8b-{case}-r0" for case in cases)
    for run in runs:
        evaluate("run", "--run-dir", str(run), "--dry-run")
    if args.dry_run:
        return

    for index, run in enumerate(runs):
        if index:
            time.sleep(15)
        check_checkout(expected)
        evaluate("run", "--run-dir", str(run))
        path = run / "measurements/measurements.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        if (result.get("status") != "ok" or result.get("resihp_commit") != expected
                or result.get("dirty") is not False):
            raise SystemExit(f"invalid measurement status or checkout identity in {path}")


if __name__ == "__main__":
    main()
