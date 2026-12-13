"""Offline 8B inputs from SOFT fa70f21, experiments/e2e_eval/config.py."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "contracts" / "8b"
SOFT_COMMIT = "fa70f2121fca946d99a55fdbb85ef320b0060de8"
# Keep shell diagnostic overrides from deferring group setup to the resumed step.
RUN_ENV = {"RESIHP_GROUP_WARMUP": "1", "RESIHP_PG_DEVICE_ID": "0", "RESIHP_SKIP_CONTAINER_CHECK": "0"}


def local_manifest(world, method="resihp"):
    """Resolve only the checked-in runs, independent of cwd and external repositories."""
    if world not in (32, 64):
        raise ValueError("the local 8b contract supports only 32 or 64 ranks")
    directory = ROOT / f"{world}g"
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("soft_commit") != SOFT_COMMIT:
        raise ValueError("unexpected SOFT contract revision")
    names = ["no_fault.json", "single_gpu.json"] if world == 32 else ["single_gpu.json"]
    if manifest["world_size"] != world or manifest["runs"] != names:
        raise ValueError("unexpected local 8b matrix")
    if method == "ckpt_restart" and world == 64:
        names.insert(0, "no_fault.json")
    manifest["runs"] = [str(directory / name) for name in names]
    return manifest


def checkpoint_spec(source):
    """Keep the SOFT workload fingerprint and give the new producer its own config ID."""
    spec = dict(source, method="ckpt_restart", runtime="resihp",
                run_id=source["run_id"].replace("soft-", "ckpt_restart-", 1))
    del spec["config_id"]
    spec["config_id"] = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    return spec


def local_layout(spec):
    """Verify the run's frozen spec and every physical PP/TP placement."""
    world = spec["world_size"]
    paths = [Path(p) for p in local_manifest(world, spec.get("method"))["runs"]]
    path = next((p for p in paths if p.stem == spec["case_id"]), None)
    source = json.loads(path.read_text(encoding="utf-8")) if path else None
    if source and spec.get("method") == "ckpt_restart":
        source = checkpoint_spec(source)
    if spec != source:
        raise ValueError("run differs from the local 8b contract")
    layout = json.loads(path.with_name("layout.json").read_text(encoding="utf-8"))
    layout.pop("_source")
    model, ranges = spec["model"], spec["initial_layer_ranges"]
    tp, pp = model["tp"], model["pp"]
    dp = world // (tp * pp)
    if (len(ranges) != pp or ranges[-1][1] != model["layers"]
            or any(lo != (ranges[i - 1][1] if i else 0) or lo >= hi
                   for i, (lo, hi) in enumerate(ranges))):
        raise ValueError("invalid initial layer ranges")
    if layout["version"] != 2 or len(layout["replicas"]) != dp:
        raise ValueError("invalid initial layout version or DP size")
    for d, replica in enumerate(layout["replicas"]):
        if (replica["replica_id"] != d or replica["num_microbatches"] * dp != spec["gbs"]
                or len(replica["stages"]) != pp):
            raise ValueError("invalid initial DP replica or microbatch count")
        for i, stage in enumerate(replica["stages"]):
            start = (d * pp + i) * tp
            if (stage["layers"] != ranges[i] or stage["tp_size"] != tp
                    or stage["ranks"] != list(range(start, start + tp))):
                raise ValueError("invalid initial PP range or TP placement")
    return layout


def schedule(spec):
    """Megatron training/training.py counts scheduler increments in consumed samples."""
    contract = spec["contract"]
    wd = contract["optimizer"]["weight_decay"]
    return dict(
        lr_decay_iters=contract["lr_decay_iters"],
        lr_decay_style=contract["optimizer"]["decay"],
        lr_warmup_iters=contract["optimizer"]["warmup_iters"],
        lr_decay_steps=contract["lr_decay_iters"] * spec["gbs"],
        wd_incr_steps=spec["train_iters"] * spec["gbs"],
        wd_incr_style="constant",
        start_wd=wd,
        end_wd=wd,
    )
