"""CPU checks for matched Qwen3 sizes, signed A-11 prefixes and model-specific calibration."""

import json
from dataclasses import asdict

import pytest

from resihp import chain_contract as contract
from resihp.chain_capacity import preflight
from resihp.config import load_config


@pytest.mark.parametrize("world", (64, 128, 256))
def test_size_changes_preserve_schedule_and_placement(world):
    case = contract.SEQUENCES[world][0]
    ref = contract._spec(case, world)
    assert ref == contract._spec(case, world, model_name="14b")
    for name, layers, width in (("8b", 36, 5), ("32b", 64, 8)):
        spec = contract._spec(case, world, model_name=name)
        for key in ("env", "sequence_sha256", "faults", "gbs", "mtti_s", "overlap_grad_reduce",
                    "checkpoint_interval", "recompute", "train_iters", "cache_sha256"):
            assert spec[key] == ref[key]
        for key in ("rank_mapping", "optimizer", "lr_decay_iters", "padded_vocab_size", "seq_length"):
            assert spec["contract"][key] == ref["contract"][key]
        assert spec["initial_layer_ranges"] == [[i*width, min((i+1)*width, layers)] for i in range(8)]
        assert spec["calibration_sha256"] != ref["calibration_sha256"]
        assert spec["config_id"] != ref["config_id"]


def test_native_gate_and_prefix(tmp_path, monkeypatch):
    full = preflight(64, "32b")
    assert not full["gate_ok"] and full["first_infeasible"] == 7
    assert "steady memory" in full["detail"]
    short = preflight(64, "32b", 4)
    assert short["gate_ok"] and short["events"] == full["events"][:4]
    assert short["sequence_sha256"] == full["sequence_sha256"]
    monkeypatch.setattr(contract, "verify_cache", lambda *_: {})
    spec = contract.prepare(tmp_path, "A-11-w64", world_size=64, model_name="32b", prefix_events=4)
    assert (spec["prefix_events"], spec["full_stream_events"]) == (4, 8)
    assert spec["train_iters"] == spec["contract"]["lr_decay_iters"] == 92
    assert spec["faults"] == json.loads((tmp_path / "fault_sequence.json").read_bytes())["events"][:4]
    for n in (0, -1, 8, 9):
        with pytest.raises(ValueError, match="strict nonempty"):
            contract._spec("A-11-w64", 64, prefix_events=n)


def test_custom_size_requires_matching_library(tmp_path):
    with pytest.raises(ValueError, match="requires --library"):
        preflight(64, "27b")
    file = tmp_path / "calibration_fixture.json"
    # Unit-test synthetic history only. The runtime never substitutes a 32B library.
    data = json.loads(contract.calibration_path("32b").read_bytes())
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="matching measured"):
        preflight(64, "27b", library=tmp_path)
    data.update(model_name="27b", image=contract.IMAGE, model_fingerprint="c643d800663c69e9",
                workload=dict(num_layers=64, hidden_size=5120, ffn_hidden_size=20480,
                              num_attention_heads=64, num_query_groups=8, kv_channels=128,
                              padded_vocab_size=152576, seq_length=2048, micro_batch_size=1, bf16=True,
                              overlap_grad_reduce=False, recompute_granularity="full"),
                provenance=dict(compute="measured_27b", cross_layout_sync="prior"))
    data["sync_probe"] = dict(base_digest=contract.digest(data), model="27b")
    data["provenance"]["cross_layout_sync"] = "measured_27b_dp2"
    file.write_text(json.dumps(data))
    c = contract.train_config("A-11-w64", world_size=64, model_name="27b", library=tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(asdict(c)))
    (tmp_path / "failures.json").write_text(json.dumps(dict(events=contract.events("A-11-w64", 64))))
    assert load_config(tmp_path / "config.json", tmp_path / "failures.json").train == c
    assert c.ffn == 20480
    assert preflight(64, "27b", library=tmp_path)["gate_ok"]
    data["workload"]["ffn_hidden_size"] = 19968
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="matching measured"):
        preflight(64, "27b", library=tmp_path)
