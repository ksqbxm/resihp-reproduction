"""Validate the shared 8B cache with no reference output directory or repository."""

import pytest

from resihp.eval import ROOT, read, topology, translate, write
from resihp.eval_inputs import shared_inputs
from resihp.sample_cache import file_hash
from test_eval_atomic import shared_inputs as write_shared_inputs


@pytest.fixture
def cache(tmp_path):
    spec = read(ROOT / "contracts/8b/32g/single_gpu.json")
    root = tmp_path / "32g/8b"
    write_shared_inputs(root, spec)
    return spec, root / "samples.json"


def test_cache_input_identity_and_training_options(cache):
    spec, path = cache
    evidence, effective = shared_inputs(spec, path)
    assert "runtime" not in evidence
    assert evidence["sample_anchors"] == read(path.with_name("cache.json"))["evidence_identity"]["sample_anchors"]
    config, _, _ = translate(spec, path, evidence, effective, topology(spec))
    assert config.vocab == 152064 and config.rms_eps == 1e-5
    assert config.scaled_init and not config.per_token_loss and config.lr_decay_iters == 18


def test_cache_uses_observed_sources_and_matching_model_metadata(cache):
    spec, path = cache
    provenance = path.with_name("cache.json")
    data = read(provenance)
    model = data.pop("evidence_identity")["effective_model"]
    write(provenance, data)
    with pytest.raises(ValueError, match="incomplete effective_model"):
        shared_inputs(spec, path)
    # This export was shared between the two test cases.
    data["reference_contract"] = read(ROOT / "contracts/8b/32g/no_fault.json")["contract"]
    write(provenance, data)
    evidence, _ = shared_inputs(spec, path)
    assert evidence == dict(effective_model=model, input_sha256=read(path)["input_sha256"])
    data["reference_contract"]["gbs"] = 64
    write(provenance, data)
    with pytest.raises(ValueError, match="gbs"):
        shared_inputs(spec, path)


@pytest.mark.parametrize("key,value", [
    ("calculate_per_token_loss", True), ("scaled_init", False), ("eod_mask_loss", True),
    ("padded_vocab_size", "151936"), ("layernorm_epsilon", "1e-06"),
    ("per_token", True), ("lr_decay_iters", 7), ("count", 224),
])
def test_reject_changed_8b_cache_options(cache, key, value):
    spec, path = cache
    eff = key in ("calculate_per_token_loss", "scaled_init", "eod_mask_loss")
    source = path.with_name("effective.json" if eff else "cache.json")
    data = read(source)
    if key in ("padded_vocab_size", "layernorm_epsilon"):
        data["evidence_identity"]["effective_model"][key] = value
    else:
        data[key] = value
    write(source, data)
    with pytest.raises(ValueError, match=key):
        shared_inputs(spec, path)


def test_reject_unverified_cache_metadata(cache):
    spec, path = cache
    provenance = path.with_name("cache.json")
    data = read(provenance)
    data["metadata_sha256"] = {p.name: file_hash(p) for p in (path, path.with_name("effective.json"))}
    write(provenance, data)
    shared_inputs(spec, path)
    write(path, dict(read(path), generator_version="changed"))
    with pytest.raises(ValueError, match="metadata hashes"):
        shared_inputs(spec, path)
