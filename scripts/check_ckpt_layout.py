"""Compare actual ckpt plans to the pinned SOFT v2 layout on CPU only."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from resihp.ckpt_launch import survivors
from resihp.ckpt_training import fixed_plan
from resihp.component_contract import train_config
from resihp.component_layout import check_plan_layout, layout_fields


SOFT_LAYOUT_COMMIT = "9a53d5105d27f7830f8cf1782029de133b1f6e94"


def compare_layouts(root):
    # Read the immutable, standard-library config directly. No checkout or import in SOFT.
    source = "experiments/e2e_eval/config.py"
    data = subprocess.check_output(["git", "-C", str(root), "--no-replace-objects", "show",
                                    SOFT_LAYOUT_COMMIT + ":" + source])
    soft = dict(__file__=str(root / source), __name__="soft_layout_config")
    exec(compile(data, source, "exec"), soft)
    model = dict(soft["MODELS"]["14b"], tp=4, pp=8)
    results = []
    for stage in ("m1", "m4dp4", "m4dp2", "m4dp1", "m3b"):
        config = train_config(stage, Path("."))
        restart = stage == "m3b"
        physical = survivors(config, (34,)) if restart else list(range(config.world_size))
        world = len(physical)
        plan = fixed_plan(config, world, 6 if restart else 0)
        actual = check_plan_layout(plan, physical)
        expected = soft["layout"](model, world, gbs=1024)
        fields = layout_fields(plan.config.dp)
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
    return dict(status="PASS", soft_commit=SOFT_LAYOUT_COMMIT, gbs=1024, tp=4, pp=8, comparisons=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soft-root", type=Path, required=True)
    print(json.dumps(compare_layouts(parser.parse_args().soft_root), indent=2))
