"""Offline 14B contract, sample evidence and immutable fault traces."""

from pathlib import Path
import shutil

import numpy as np
import pytest

from resihp import component_contract as cc
from resihp.config import TrainConfig
from resihp.eval import DATA, effective_model, read, write
from resihp.sample_cache import file_hash, witness


def cache(root):
    """Five arrays with a full component horizon and synthetic source hashes."""
    root.mkdir(parents=True, exist_ok=True)
    n = 2560
    arrays = dict(sample_ids=np.arange(n), tokens=np.zeros((n, 2048), dtype=np.uint8),
                  labels=np.ones((n, 2048), dtype=np.uint8), loss_mask=np.ones((n, 2048), dtype=np.uint8),
                  position_ids=np.broadcast_to(np.arange(2048, dtype=np.int16), (n, 2048)))
    files = {}
    for key, values in arrays.items():
        path = root / (key + ".npy")
        np.save(path, values)
        files[key] = file_hash(path)
    c = TrainConfig(5120, 40, 40, 128, 1, 1234, 8, 4, 8, 20, ffn=17408, groups=8, kv=128,
                    vocab=152576, recompute=True)
    sources = {name: "f"*64 for name in (Path(DATA+".bin").name, Path(DATA+".idx").name, "tokenizer.json")}
    ev = dict(effective_model=effective_model(c, False), input_sha256=sources,
              sample_anchors={str(i): witness(arrays, i)[2] for i in range(8)})
    write(root / "samples.json", dict(
        schema_version=1, seq_length=2048, seed=1234, split="98,1,1", eod_mask_loss=False,
        generator_version="synthetic", input_sha256=sources,
        arrays={k: dict(file=k+".npy", sha256=v) for k, v in files.items()}))
    write(root / "effective.json", dict(
        sample_arrays_sha256=files, main_grads_dtype="fp32", main_params_dtype="fp32",
        exp_avg_dtype="fp32", exp_avg_sq_dtype="fp32", adam_beta1=.9, adam_beta2=.999, adam_eps=1e-8,
        weight_decay=.01, decoupled_weight_decay=True, apply_wd_to_qk_layernorm=False, lr=1e-5,
        min_lr=1e-6, lr_decay_style="cosine", lr_warmup_iters=0, lr_decay_iters=18,
        clip_grad=1, init_method_std=.02, reset_position_ids=False, reset_attention_mask=False,
        calculate_per_token_loss=False, scaled_init=True, eod_mask_loss=False))
    write(root / "cache.json", dict(
        reference_contract=cc.contract(), count=n, files=files, seq=2048,
        generator_argv=["fixture", "--eval-iters", "0", "--eval-interval", "100000"],
        optimizer=dict(optimizer="adam", use_distributed_optimizer=False),
        metadata_sha256={f: file_hash(root / f) for f in ("samples.json", "effective.json")},
        evidence_identity=ev, lr_decay_iters=18, per_token=False))
    return root


def test_shared_training_and_checkpoint_identity(tmp_path):
    root = cache(tmp_path / "14b")
    before = {p: file_hash(p) for p in root.iterdir()}
    ids = set()
    for stage, (dp, steps) in cc.STAGES.items():
        c, spec, evidence = cc.build(stage, root, verify_sources=False)
        ids.add(c.config_id)
        assert c.config_id == cc.identity(spec["contract"], evidence)
        assert (c.tp, c.pp, c.dp, c.world_size, c.iterations) == (8, 4, dp, dp*32, steps)
        assert c.recompute and c.vocab == 152576 and c.batch_size == 128 and c.lr_decay_iters == 18
        assert c.initial_layer_ranges == [[0, 10], [10, 20], [20, 30], [30, 40]]
        assert spec["env"]["TORCH_COMPILE_DISABLE"] == "1"
        if stage in ("m3a", "m3b"):
            assert spec["fault_rank"] == 34 and spec["offset"] == 0.20239074186485384
            assert spec["sequence_sha256"] == cc.routes()["sha256"]["A-11.json"]
    assert len(ids) == 1
    assert before == {p: file_hash(p) for p in root.iterdir()}


def test_cache_rejects_wrong_inputs(tmp_path):
    root = cache(tmp_path)
    path = root / "cache.json"
    original = read(path)

    def reject(error):
        with pytest.raises(ValueError, match=error):
            cc.build("m2", root, verify_sources=False)

    write(path, dict(original, count=2304))
    reject("at least 2560")
    write(path, dict(original, optimizer=dict(use_distributed_optimizer=True)))
    reject("use_distributed_optimizer")
    original["evidence_identity"]["effective_model"]["padded_vocab_size"] = "152064"
    write(path, original)
    reject("padded_vocab_size")
    original["evidence_identity"]["effective_model"]["padded_vocab_size"] = "152576"
    write(path, original)
    with (root / "tokens.npy").open("ab") as stream:
        stream.write(b"x")
    reject("hash mismatch: tokens")
    write(root / "effective.json", {})
    reject("metadata hashes")


def test_routes_retain_physical_ids_and_idle_hits():
    result = cc.routes()
    assert len(result["sha256"]) == 7
    assert result["sha256"]["A-11.json"] == "85cfaa0fc6391c7920617654ee622b657624a300e36fa38712138ce6b0c7b347"
    paths = result["paths"]
    assert sum(map(len, paths.values())) == 114
    for name, (first_dp2, intact) in {"A-11": (21, 9), "A-22": (20, 8), "A-33": (24, 11),
                                      "B-11": (None, 19)}.items():
        rows = paths[name]
        assert rows[0]["dp"] == 4 and rows[-1]["intact_nodes"] == intact
        assert next((r["fault_index"] for r in rows if r["dp"] == 2), None) == first_dp2
        for r in rows:
            assert 128 % r["dp"] == 0 and len(r["active_nodes"]) * 8 == r["active_gpus"] == r["dp"]*32
            assert not set(r["active_nodes"]).intersection(r["damaged_nodes"])
    assert paths["A-11"][1]["repeated_node_hit"] and paths["A-11"][1]["idle_hit"]
    assert paths["A-11"][7]["failed_ranks"] == [7]
    assert [r["fault_index"] for r in paths["B-11"] if r["kind"] == "node_failure"] == [3, 17]


def test_reject_modified_frozen_files(tmp_path, monkeypatch):
    folder = tmp_path / "faults"
    shutil.copytree(cc.FAULTS, folder)
    monkeypatch.setattr(cc, "FAULTS", folder)
    with (folder / "A-11.json").open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError, match="A-11.json"):
        cc.routes()
    with (folder / "SHA256SUMS").open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError, match="manifest"):
        cc.routes()
