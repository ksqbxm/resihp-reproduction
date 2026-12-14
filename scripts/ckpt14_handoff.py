"""Run the TP4/PP8/GBS1024 component trials using the signed r3 sample export."""

import argparse
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from resihp.component_contract import GENERATOR
from resihp.component_results import audit
from resihp.component_run import RUNS, check_disk, check_routes, check_source_commit, measurement, run, verify_checkout
from resihp.eval import compare, read
from resihp.sample_cache import file_hash


CACHE = RUNS / "soft_samples_14b_s1234_n192000_v1"
PIN = "5c28ae97ac8bf63256b82b6b42c1e42cea077f61414d31083e8b523b01e9a064"
SUMS = "58edbe72621edfe326393524939bdda1e2e88db2e330dc6749f0844694822a13"


def reference(value):
    if value is None:
        return None
    try:
        seconds = Decimal(str(value))
    except InvalidOperation:
        raise SystemExit("SOFT t0 must be a positive number in seconds") from None
    if not seconds.is_finite() or seconds <= 0:
        raise SystemExit("SOFT t0 must be finite and positive")
    return seconds


def check_m1(root, sha, batches, soft_t0_s=None):
    target = reference(soft_t0_s)
    raw = read(measurement(root, "m1"))
    check_source_commit("m1", sha, raw["commit"])
    compare("M1 identity", ("m1", PIN, str(root / "m1")),
            (raw["stage"], raw["evidence"]["cache_sha256"], raw["source_run"]))
    m = audit(raw)
    if batches is not None:
        compare("M1 source batch digests", batches, raw["evidence"]["batch_sha256"])
    ns = median(s["end_ns"] - s["interval_start_ns"] for s in m["steps"][1:])
    result = dict(status="pending", commit=sha, comparison_window=[2, 20], median_s=ns/1e9,
                  windows=m["windows"], max_allocated_gib=max(m["peak_bytes_by_rank"])/2**30)
    if target is not None:
        delta = Decimal(ns) / 10**9 - target
        result.update(soft_t0_s=float(target), relative_difference=float(delta/target),
                      status="pass" if abs(delta) <= target * Decimal("0.05") else "fail")
    print(json.dumps(result, allow_nan=False), flush=True)
    if result["status"] == "fail":
        raise SystemExit("STOP: M1 differs by more than 5%. Report the output and M1 measurements.")
    print("M1 REFERENCE_PENDING" if target is None else "M1 PASS", flush=True)
    return result


def main(stage, soft_t0_s=None):
    target = reference(soft_t0_s)
    sha = os.environ["CK14_SHA"]
    root = RUNS / os.environ["CK14_ROOT"]
    if (root.parent != RUNS or root.resolve() != root or root == CACHE
            or root.name in ("atomic256-20261211-114034", "iter_0000002", "measurements")):
        raise SystemExit("expected one experiment root directly under e2e_runs")
    verify_checkout(sha)
    if stage in ("check-m1", "pack"):
        result = check_m1(root, sha, None, target)
        if stage == "pack":
            from scripts.validate_ckpt_components import verify

            check_disk(stage)
            check_routes(read(measurement(root, "m5")), sha)
            verify(root, publish=True)
            print(json.dumps(verify(root)))
            subprocess.run(["sha256sum", "-c", "ckpt_components.tar.gz.sha256"],
                           check=True, cwd=root, stdin=subprocess.DEVNULL)
            print("Bundle ready", root / "ckpt_components.tar.gz")
        return result
    if stage != "m5":
        check_routes(read(measurement(root, "m5")), sha)
        compare("handoff", dict(cache_dir=str(CACHE), cache_sha256=PIN, generator=GENERATOR, sample_count=192000),
                read(Path(str(CACHE) + "_build_r3/ckpt_handoff.json")))
        compare("cache.json", PIN, file_hash(CACHE / "cache.json"))
        compare("SHA256SUMS", SUMS, file_hash(CACHE / "SHA256SUMS"))
        batches = read(CACHE / "cache.json")["batch_sha256"]
        if stage != "m1":
            check_m1(root, sha, batches, target)
        subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=CACHE,
                       check=True, stdin=subprocess.DEVNULL)
    run(argparse.Namespace(stage=stage, expected_commit=sha, output_root=root, jobid=os.getenv("CK14_JOB"),
                           shared_cache_dir=CACHE, cache_sha256=PIN, dry_run=False))
    if stage == "m1":
        return check_m1(root, sha, batches, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["m5", "m1", "check-m1", "m2", "m3a", "m3b",
                                          "m4", "m4dp4", "m4dp2", "m4dp1", "pack"])
    parser.add_argument("--soft-t0-s", default=os.getenv("CK14_SOFT_T0_S"),
                        help="SOFT TP4/PP8 DP8 GBS1024 median seconds for steps 2-20")
    args = parser.parse_args()
    main(args.stage, args.soft_t0_s)
