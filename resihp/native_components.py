"""Uniform HCU Megatron reference inputs and receipts, portable without a SOFT checkout."""

from dataclasses import replace
import hashlib
import io
import json
from itertools import accumulate
import os
import tarfile
from pathlib import Path

from . import component_contract as cc
from .ckpt_measurements import one
from .eval import compare
from .native_reference import HOOKS, LAYERS, train_argv

NATIVE = ("native_tp4", "native_tp1")
ARCHIVE_SHA256 = "b0caa3734ff43625ed73facc75ff4185724639031f92c87f660c8eec25b41c5e"


def unpack_native(run):
    # Verify the exact bytes used for extraction. Megatron can build its dataset
    # helper in this private copy without ever writing to the shared inputs.
    data = Path(os.environ["CK14_NATIVE_ARCHIVE"]).read_bytes()
    compare("Megatron source archive", ARCHIVE_SHA256, hashlib.sha256(data).hexdigest())
    dest = run / "native_src"
    dest.mkdir(mode=0o700)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for item in archive:
            if not item.isfile() or not (dest / item.name).resolve().is_relative_to(dest):
                raise ValueError(f"unexpected source path {item.name}")
            archive.extract(item, dest)


def native_contract(world_size, stage):
    if world_size not in (64, 128) or stage not in NATIVE:
        raise ValueError("native reference requires 64/128 GPUs and native_tp4/native_tp1")
    work = cc.contract(world_size)
    pp = len(LAYERS[stage])
    tp = 32 // pp
    boundaries = list(accumulate(LAYERS[stage], initial=0))
    if tp == 1:
        ranks = [[r // 32, r % 32, 0] for r in range(world_size)]
        work.pop("layout_v2_sha256")
        rank_hash = hashlib.sha256(json.dumps(ranks, separators=(",", ":")).encode()).hexdigest()
        work.update(rank_map=ranks, rank_map_sha256=rank_hash,
                    pp_boundaries=dict(in_node=28*work["dp"], cross_node=3*work["dp"]))
    work.update(tp=tp, pp=pp, initial_layer_ranges=[list(x) for x in zip(boundaries, boundaries[1:])],
                make_vocab_size_divisible_by=1024 // tp, stage_end_steps={stage: 20},
                optimizer_impl="Megatron Adam", implementation=dict(
                    runtime="HCU Megatron", entrypoint="pretrain_gpt.py", source_commit=cc.SOFT_COMMIT,
                    archive_sha256=ARCHIVE_SHA256, hooks=HOOKS, save=False, recovery=False,
                    data="read-only SOFT row cache", argv=train_argv(world_size, stage)))
    return work


def native_inputs(world_size, stage, cache, verify_sources):
    work = native_contract(world_size, stage)
    c, spec, evidence = cc.build("m1", cache, verify_sources=verify_sources, world_size=world_size)
    c = replace(c, tp=work["tp"], pp=work["pp"], initial_layer_ranges=work["initial_layer_ranges"],
                config_id=cc.identity(work, evidence))
    # The agent needs the worker count, while Megatron takes the actual training argv.
    spec.update(stage=stage, runtime="HCU Megatron", contract=work, config_id=c.config_id,
                model=dict(work["model"], tp=c.tp, pp=c.pp), initial_layer_ranges=c.initial_layer_ranges,
                argv=work["implementation"]["argv"], cache_dir=str(cache), checkpoint_interval=None)
    return c, spec, evidence


def native_attempt(events, spec, nodes, endpoint):
    """Only count actual commits from all workers, including the rank-0 input stage."""
    size = spec["world_size"]
    ranks = list(range(size))
    if events["error"] or events["checkpoint_save"] or events["checkpoint_load"]:
        raise ValueError("unexpected native error or checkpoint")
    compare("native completion", ranks, sorted(e["rank"] for e in events["finished"] if e["iteration"] == 20))
    runtime = sorted(events["native_runtime"], key=lambda e: e["rank"])
    compare("native runtime coverage", ranks, [e["rank"] for e in runtime])
    compare("Megatron layout", spec["contract"]["rank_map"], [e["rank_location"] for e in runtime])
    if any(e["local_rank"] != e["rank"] % 8 or not e["hip"] for e in runtime):
        raise ValueError("native rank binding or HIP missing")
    steps = {i: [] for i in range(1, 21)}
    for row in events["native_commit"]:
        steps[row["iteration"]].append(row)
    record = dict(physical=ranks, nodes=nodes, endpoint=endpoint, codes=one(events, "exit_codes")["codes"],
                  initial_step=0, loads=[], restored=[], runtime=dict(hip=runtime[0]["hip"],
                  torch=runtime[0]["torch"], image=spec["image"], ranks=runtime))
    observations = [dict(iteration=i, workers=sorted(rows, key=lambda w: w["rank"])) for i, rows in steps.items()]
    return record, observations, dict(saves=[], disk=[], cleanup=[])
