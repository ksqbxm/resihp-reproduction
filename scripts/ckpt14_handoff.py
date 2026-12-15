"""Run the three-scale 14B component trials using the signed r3 sample export."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from resihp.component_contract import GENERATOR, SCALES, STAGES
from resihp.native_components import NATIVE
from resihp.component_run import (ESTIMATES, RUNS, allocation_args, check_disk, check_routes,
                                  check_source_commit, measurement, run, verify_checkout)
from resihp.eval import compare, read
from resihp.sample_cache import file_hash


CACHE = RUNS / "soft_samples_14b_s1234_n192000_v1"
PIN = "5c28ae97ac8bf63256b82b6b42c1e42cea077f61414d31083e8b523b01e9a064"
SUMS = "58edbe72621edfe326393524939bdda1e2e88db2e330dc6749f0844694822a13"


def main(stage, world_size=256, jobid=None, jobids=None, estimate_minutes=None, margin_minutes=30,
         exclude_nodes=None):
    sha = os.environ["CK14_SHA"]
    if jobid is None and jobids is None:
        jobids = os.getenv("CK14_JOBS")
        jobid = None if jobids is not None else os.getenv("CK14_JOB")
    if stage == "smoke":
        from resihp.eval_nodes import select_jobs
        from resihp.slurm_steps import launch

        verify_checkout(sha)
        check_disk("smoke")
        estimate = ESTIMATES[stage] if estimate_minutes is None else estimate_minutes
        plan = select_jobs(jobids, 2, estimate, margin_minutes, smoke=True, exclude_nodes=exclude_nodes)
        root = Path(tempfile.mkdtemp(prefix="ckpt14-slurm-smoke-", dir=RUNS))
        print("Smoke output", root, flush=True)
        launch(root, plan, smoke=True)
        print("Verified cross-job smoke", root / "slurm.json", flush=True)
        return
    root = RUNS / os.environ["CK14_ROOT"]
    if (root.parent != RUNS or root.resolve() != root or root == CACHE
            or root.name in ("atomic256-20261211-114034", "iter_0000002", "measurements")):
        raise SystemExit("expected one experiment root directly under e2e_runs")
    verify_checkout(sha)
    if stage != "m5":
        check_routes(read(measurement(root, "m5")), sha, world_size)
    if stage == "pack-small":
        for name in NATIVE:
            path = measurement(root, name)
            if path.is_file():
                check_source_commit(name, sha, read(path)["commit"])
    if stage in ("pack", "cleanup-ckpt"):
        check_source_commit("m2", sha, read(measurement(root, "m2"))["commit"])
    if stage == "cleanup-ckpt":
        from resihp.component_cleanup import cleanup
        return cleanup(root, sha, world_size)
    if stage in ("pack-small", "pack"):
        from resihp.component_results import print_cv
        from scripts.validate_ckpt_components import archive_dir, verify

        check_disk(stage)
        proof = verify(root, publish=True, small=stage == "pack-small")
        output = archive_dir(root, proof)
        packet = read(output / "ckpt_components.json")
        for change in packet["provenance"].get("node_changes", []):
            print("WARNING node combination changed", change, flush=True)
        for trial in [*packet["native_references"].values(), packet.get("baseline"),
                      *packet.get("scaled_training", {}).values()]:
            if trial:
                print_cv(trial)
        print(json.dumps(proof), flush=True)
        subprocess.run(["sha256sum", "-c", "ckpt_components.tar.gz.sha256"],
                       check=True, cwd=output, stdin=subprocess.DEVNULL)
        print("Bundle ready", output / "ckpt_components.tar.gz")
        return proof
    if stage != "m5":
        compare("handoff", dict(cache_dir=str(CACHE), cache_sha256=PIN, generator=GENERATOR, sample_count=192000),
                read(Path(str(CACHE) + "_build_r3/ckpt_handoff.json")))
        compare("cache.json", PIN, file_hash(CACHE / "cache.json"))
        compare("SHA256SUMS", SUMS, file_hash(CACHE / "SHA256SUMS"))
        subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=CACHE,
                       check=True, stdin=subprocess.DEVNULL)
    run(argparse.Namespace(stage=stage, world_size=world_size, expected_commit=sha, output_root=root,
                           jobid=jobid, jobids=jobids, exclude_nodes=exclude_nodes,
                           estimate_minutes=estimate_minutes, margin_minutes=margin_minutes,
                           shared_cache_dir=CACHE, cache_sha256=PIN, dry_run=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "m5", *NATIVE, *STAGES, "m4", "pack-small", "pack", "cleanup-ckpt"])
    allocation_args(parser)
    parser.add_argument("--world-size", type=int, choices=SCALES, default=256)
    args = parser.parse_args()
    main(**vars(args))
