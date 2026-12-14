"""Read the shared cache without a reference training run.

SOFT fa70f21: experiments/e2e_eval/{config,entrypoint}.py,
Megatron-LM/megatron/core/transformer/transformer_config.py,
Megatron-LM/megatron/training/arguments.py and docs/soft_eval_v2_calibration.md.
"""

from pathlib import Path
from types import SimpleNamespace

from .sample_cache import file_hash


PADDED_VOCAB_SIZE = 152064
LAYERNORM_EPSILON = 1e-5
TRAINING_FLAGS = dict(calculate_per_token_loss=False, scaled_init=True, eod_mask_loss=False)


def shared_inputs(spec, cache, *, padded_vocab=PADDED_VOCAB_SIZE):
    """Return model/data evidence and effective options. Workers report the runtime."""
    from .eval import compare, effective_model, read

    cache = Path(cache)
    samples = read(cache)
    effective = read(cache.with_name("effective.json"))
    exported = read(cache.with_name("cache.json"))
    if "metadata_sha256" in exported:
        compare("cache metadata hashes", exported["metadata_sha256"],
                {p.name: file_hash(p) for p in (cache, cache.with_name("effective.json"))})
    for key, expected in TRAINING_FLAGS.items():
        if effective.get(key) is not expected:
            raise ValueError(f"shared cache {key} must be {expected}")
    if samples["eod_mask_loss"] is not TRAINING_FLAGS["eod_mask_loss"]:
        raise ValueError("samples.json eod_mask_loss differs from training")

    contract = spec["contract"]
    # A no-fault run and a fault run share data, not fault traces or steady windows.
    origin = exported.get("reference_contract")
    if origin is not None:
        for key in ("model", "model_name", "world_size", "gbs", "mbs", "seq_length", "seed",
                    "split", "dtype", "recompute", "optimizer", "lr_decay_iters", "dataset_iters"):
            compare(f"shared cache {key}", contract[key], origin.get(key))
    for key, expected in (
        ("per_token", effective["calculate_per_token_loss"]),
        ("lr_decay_iters", contract["lr_decay_iters"]),
        ("count", contract["dataset_iters"] * contract["gbs"]),
        ("seq", contract["seq_length"]),
        ("files", effective["sample_arrays_sha256"]),
    ):
        if key in exported:
            compare(f"shared cache {key}", expected, exported[key])
    if "optimizer" in exported:
        for key, value in exported["optimizer"].items():
            if key == "optimizer":
                compare(key, contract["optimizer"]["name"], value)
            elif key == "use_distributed_optimizer":
                compare(key, False, value)
            else:
                compare(key, effective[key], value)

    identity = exported.get("evidence_identity", {})
    sources = samples["input_sha256"]
    if not sources:
        raise ValueError("missing sample source hashes")
    if "input_sha256" in identity:
        compare("shared cache input_sha256", sources, identity["input_sha256"])
    m = contract["model"]
    model = effective_model(SimpleNamespace(
        num_layers=m["layers"], model_dim=m["hidden"], ffn=m["ffn"], num_heads=m["heads"],
        groups=m["groups"], kv=m["kv"], recompute=spec["recompute"], vocab=padded_vocab,
        rms_eps=LAYERNORM_EPSILON, dropout=contract["optimizer"]["hidden_dropout"],
        batch_size=contract["gbs"], seed=contract["seed"],
    ), effective["eod_mask_loss"])
    observed = identity.get("effective_model", {})
    if origin is None and observed.keys() != model.keys():
        raise ValueError("incomplete effective_model without a cache reference_contract")
    for key, value in observed.items():
        compare(f"shared cache effective_model {key}", model[key], value)
    evidence = dict(input_sha256=sources, effective_model=model)
    if "sample_anchors" in identity:
        evidence["sample_anchors"] = identity["sample_anchors"]
    return evidence, effective
