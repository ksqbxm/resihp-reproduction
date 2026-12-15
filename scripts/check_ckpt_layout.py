"""Compare actual ckpt plans to the pinned SOFT v2 layout on CPU only."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from resihp.ckpt_launch import survivors
from resihp.ckpt_training import fixed_plan
from resihp.component_contract import SOFT_COMMIT, first_fault, stages, train_config
from resihp.component_layout import check_plan_layout, layout_fields


def compare_layouts(root, world_size=256):
    # Read the immutable, standard-library config directly. No checkout or import in SOFT.
    source = "experiments/e2e_eval/config.py"
    data = subprocess.check_output(["git", "-C", str(root), "--no-replace-objects", "show",
                                    SOFT_COMMIT + ":" + source])
    soft = dict(__file__=str(root / source), __name__="soft_layout_config")
    exec(compile(data, source, "exec"), soft)
    model = dict(soft["MODELS"]["14b"], tp=4, pp=8)
    results = []
    for stage in ("m1", *(s for s in stages(world_size) if s.startswith("m4")), "m3b"):
        config = train_config(stage, Path("."), world_size)
        restart = stage == "m3b"
        physical = (survivors(config, (first_fault(world_size)["fault_rank"],)) if restart
                    else list(range(config.world_size)))
        world = len(physical)
        plan = fixed_plan(config, world, 6 if restart else 0)
        actual = check_plan_layout(plan, physical)
        expected = soft["layout"](model, world, gbs=config.batch_size)
        fields = layout_fields(plan.config.dp, config.batch_size)
        mapping = [None] * world
        for replica in expected["replicas"]:
            for p, segment in enumerate(replica["stages"]):
                for t, rank in enumerate(segment["ranks"]):
                    mapping[rank] = [replica["replica_id"], p, t]
        if expected != actual or fields.pop("rank_map") != mapping:
            raise ValueError(f"SOFT layout v2 mismatch for {stage}")
        results.append(dict(stage=stage, world=world, matched_ranks=len(mapping), stages=len(plan.stages),
                            physical_nodes=[r // 8 for r in physical[::8]],
                            microbatches_per_replica=actual["replicas"][0]["num_microbatches"], **fields))
    return dict(status="PASS", soft_commit=SOFT_COMMIT, gbs=config.batch_size, tp=4, pp=8, comparisons=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soft-root", type=Path, required=True)
    parser.add_argument("--world-size", type=int, choices=(64, 128, 256), default=256)
    args = parser.parse_args()
    print(json.dumps(compare_layouts(args.soft_root, args.world_size), indent=2))
