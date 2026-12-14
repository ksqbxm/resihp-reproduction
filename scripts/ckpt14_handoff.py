"""Resume the published 14B experiment without rewriting the M1/M5 receipts."""

import argparse
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from resihp.component_results import audit
from resihp.component_run import RUNS, check_routes, check_source_commit, measurement, run, verify_checkout
from resihp.eval import compare, read
from resihp.sample_cache import file_hash


CACHE = RUNS / "soft_samples_14b_s1234_n192000_v1"
PIN = "5c28ae97ac8bf63256b82b6b42c1e42cea077f61414d31083e8b523b01e9a064"
SUMS = "58edbe72621edfe326393524939bdda1e2e88db2e330dc6749f0844694822a13"
GENERATOR = "802b46c593d0e05c087e4d5462f6e2a329569555"


def check_m1(root, sha, batches):
    raw = read(measurement(root, "m1"))
    check_source_commit("m1", sha, raw["commit"])
    compare("M1 identity", ("m1", PIN, str(root / "m1")),
            (raw["stage"], raw["evidence"]["cache_sha256"], raw["source_run"]))
    m = audit(raw)
    compare("M1 batches", batches[:20], [s["samples_sha256"] for s in m["steps"]])
    ns = median(s["end_ns"] - s["interval_start_ns"] for s in m["steps"][1:])
    peak = max(m["peak_bytes_by_rank"]) / 2**30
    print(f"M1 steps 2-20 = {ns/1e9:.9f} s | SOFT 2.540 s | {(ns/2540000000-1)*100:+.8f}%")
    print(f"Max allocated = {peak:.3f} GiB | SOFT 10.38 GiB | {peak-10.38:+.3f} GiB")
    if not 2413000000 <= ns <= 2667000000:
        raise SystemExit("STOP: M1 differs by more than 5%. Report the output and M1 measurements.")
    print("M1 PASS", flush=True)


def main(stage):
    sha = os.environ["CK14_SHA"]
    root = RUNS / os.environ["CK14_ROOT"]
    if root.parent != RUNS or root.resolve() != root or root == CACHE:
        raise SystemExit("expected one experiment root directly under e2e_runs")
    verify_checkout(sha)
    if stage != "m5":
        check_routes(read(measurement(root, "m5")), sha)
        compare("handoff", dict(cache_dir=str(CACHE), cache_sha256=PIN, generator=GENERATOR, sample_count=192000),
                read(Path(str(CACHE) + "_build_r3/ckpt_handoff.json")))
        compare("cache.json", PIN, file_hash(CACHE / "cache.json"))
        compare("SHA256SUMS", SUMS, file_hash(CACHE / "SHA256SUMS"))
        batches = read(CACHE / "cache.json")["batch_sha256"]
        if stage != "m1":
            check_m1(root, sha, batches)
        subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=CACHE,
                       check=True, stdin=subprocess.DEVNULL)
        diff = read(CACHE / "t0_diff.json")
        print("Historical t0 samples:", {k: diff.get(k) for k in ("status", "checked", "different", "origin")})
    run(argparse.Namespace(stage=stage, expected_commit=sha, output_root=root, jobid=os.getenv("CK14_JOB"),
                           shared_cache_dir=CACHE, cache_sha256=PIN, dry_run=False))
    if stage == "m1":
        check_m1(root, sha, batches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["m5", "m1", "m2", "m3a", "m3b", "m4", "m4dp4", "m4dp2", "m4dp1"])
    main(parser.parse_args().stage)
