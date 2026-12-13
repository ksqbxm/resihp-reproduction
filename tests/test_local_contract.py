"""Frozen SOFT fa70f21 workloads and the corresponding ResiHP optimizer updates."""

import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from resihp import eval_contract, qwen
from resihp.atomic_traces import projection_traces
from resihp.eval import digest, read, workload
from resihp.eval_contract import local_layout, local_manifest, schedule


# Workload IDs emitted by experiments/e2e_eval/config.py at SOFT fa70f21.
@pytest.mark.parametrize("world,case,lr_steps,wd_steps,workload_id", [
    (32, "no_fault", 576, 160, "5f52f34a3db7cc5ef4fe02fc4fce74dc8e95914e3e0a213e277762514d468540"),
    (32, "single_gpu", 576, 224, "a1eca50788b53237a9953c06012b1f222e109593152c16be76f0a50bddf2068d"),
    (64, "no_fault", 1152, 320, "47e4f205e794ea01a31f57bd95cba4f4e8236f658e957761ad1dfe2eec960633"),
    (64, "single_gpu", 1152, 448, "d06a44af51b57d7137aecad0589c3d87aa5b339920e7e4b4165bf6ef65efac62"),
])
def test_frozen_contract(monkeypatch, world, case, lr_steps, wd_steps, workload_id):
    manifest = local_manifest(world)
    spec = read(next(path for path in manifest["runs"] if Path(path).stem == case))
    assert digest(workload(spec)) == spec["workload_id"] == workload_id
    assert digest({k: v for k, v in spec.items() if k != "config_id"}) == spec["config_id"]
    assert len(projection_traces(spec, manifest)["weak_scaling"]) == world // 32
    assert len(local_layout(spec)["replicas"]) == world // 16
    assert spec["initial_layer_ranges"] == [[0, 10], [10, 20], [20, 30], [30, 36]]
    assert schedule(spec) == dict(lr_decay_iters=18, lr_decay_style="cosine", lr_warmup_iters=0,
                                  lr_decay_steps=lr_steps, wd_incr_steps=wd_steps,
                                  wd_incr_style="constant", start_wd=0.01, end_wd=0.01)

    # Use the actual AdamW update on tiny tensors, with just one gradient owner.
    config = SimpleNamespace(iterations=spec["train_iters"], lr_decay_iters=spec["contract"]["lr_decay_iters"])
    stage = SimpleNamespace(config=config, tp_rank=0, shards={
        "weight": (torch.nn.Parameter(torch.ones(2, 2)), 0),
        "norm": (torch.nn.Parameter(torch.ones(2)), None),
    })
    stage.parameters = lambda: (value for value, _ in stage.shards.values())
    monkeypatch.setattr(qwen, "gradient_partitions", lambda plan: [(key, ((0,),)) for key in stage.shards])
    monkeypatch.setattr(qwen.dist, "all_reduce", lambda *args, **kwargs: None)
    update = qwen.QwenUpdate(stage, None, None, 0, {})
    # Exercise the entire scheduler including its endpoint on the tiny model.
    for i in range(19):
        update.step()
        ratio = i * spec["gbs"] / lr_steps
        lr = 1e-6 + 0.5 * (1e-5 - 1e-6) * (1 + math.cos(math.pi * ratio))
        assert [g["lr"] for g in update.adam.param_groups] == pytest.approx([lr, lr], abs=1e-18)
        assert [g["weight_decay"] for g in update.adam.param_groups] == [0.01, 0.0]


def test_out_of_scope_or_modified_spec():
    with pytest.raises(ValueError, match="32 or 64"):
        local_manifest(128)
    spec = read(local_manifest(64)["runs"][0])
    with pytest.raises(ValueError, match="local 8b contract"):
        local_layout(dict(spec, case_id="single_gpu"))
    spec["contract"]["lr_decay_iters"] = 576
    with pytest.raises(ValueError, match="local 8b contract"):
        local_layout(spec)


@pytest.mark.parametrize("field,value", [
    ("layers", [10, 19]), ("tp_size", 2), ("ranks", [4, 5, 6, 7]),
])
def test_layout_checks_every_replica(tmp_path, monkeypatch, field, value):
    shutil.copytree(eval_contract.ROOT / "32g", tmp_path / "32g")
    monkeypatch.setattr(eval_contract, "ROOT", tmp_path)
    path = tmp_path / "32g/layout.json"
    layout = read(path)
    layout["replicas"][1]["stages"][1][field] = value
    path.write_text(json.dumps(layout), encoding="utf-8")
    with pytest.raises(ValueError, match="TP placement"):
        local_layout(read(local_manifest(32)["runs"][0]))
