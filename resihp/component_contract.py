"""Frozen 14B training identity and CPU-only paths for checkpoint component trials."""

from dataclasses import asdict, replace
from pathlib import Path
import re

from .component_faults import SOFT_COMMIT, first_fault, routes
from .component_layout import layout_fields
from .config import TrainConfig, _parse_train
from .eval import COMPONENT_ENV, DATA, IMAGE, TOKENIZER, check_environment, compare, digest, effective_model, read
from .eval_inputs import LAYERNORM_EPSILON, shared_inputs
from .sample_cache import Samples, file_hash, witness


GENERATOR = "802b46c593d0e05c087e4d5462f6e2a329569555"
EXPORT_GBS, SAMPLE_COUNT = 128, 192000
# Initial world size -> (MTTI seconds, LR decay in committed steps).
SCALES = {64: (2400, 92), 128: (1200, 164), 256: (600, 308)}


def stages(world_size=256):
    if world_size not in SCALES:
        raise ValueError(f"unsupported checkpoint world size {world_size}")
    dp = world_size // 32
    return {"m1": (dp, 20), "m2": (dp, 6), "m3a": (dp, 14), "m3b": (dp, 14),
            **{f"m4dp{d}": (d, 8) for d in (4, 2, 1) if d < dp}}


STAGES = stages()


def contract(world_size=256):
    """The measured workload, independent of the historical cache export layout."""
    trials = stages(world_size)
    dp = world_size // 32
    gbs = 128 * dp
    mtti_s, decay = SCALES[world_size]
    return dict(
        faults_commit=SOFT_COMMIT, model_name="14b", world_size=world_size, mtti_s=mtti_s,
        model=dict(layers=40, hidden=5120, ffn=17408, heads=40, groups=8, kv=128),
        tp=4, pp=8, dp=dp, initial_layer_ranges=[[5*p, 5*p+5] for p in range(8)],
        **layout_fields(dp, gbs), gbs=gbs, mbs=1, seq_length=2048, dtype="bf16", padded_vocab_size=152576,
        vocab_policy="explicit", make_vocab_size_divisible_by=256,
        sampling=dict(generator=GENERATOR, export_gbs=EXPORT_GBS, cycle_size=SAMPLE_COUNT,
                      sample_id="(committed_steps * gbs + global_batch_offset) % cycle_size"),
        seed=1234, tokenizer=TOKENIZER, data_path=DATA, split="98,1,1",
        recompute=dict(granularity="full", method="uniform", num_layers=1),
        architecture=dict(position="rope", rotary_base=1000000, attention="GQA",
                          activation="swiglu", normalization="RMSNorm", qk_layernorm=True,
                          bias_linear=False, tied_embeddings=False, attention_softmax_in_fp32=True),
        optimizer=dict(name="adam", lr=1e-5, min_lr=1e-6, betas=[0.9, 0.999], eps=1e-8,
                       weight_decay=0.01, clip_grad=1, decay="cosine", warmup_iters=0,
                       init_std=0.02, hidden_dropout=0.1, attention_dropout=0.1),
        use_distributed_optimizer=False, optimizer_impl="torch.optim.AdamW", decoupled_weight_decay=True,
        main_params_dtype="fp32", main_grads_dtype="fp32", exp_avg_dtype="fp32", exp_avg_sq_dtype="fp32",
        lr_decay_iters=decay, lr_after_decay="min_lr", stage_end_steps={k: v[1] for k, v in trials.items()},
        implementation=dict(runtime="resihp", comparison_runtime="SOFT Megatron",
                            pipeline="fixed 1F1B", loss="gathered logits", gradient_sync="post-backward",
                            optimizer="torch.optim.AdamW with FP32 masters", lr_horizon=f"fixed {decay} updates",
                            data="read-only SOFT row cache", recovery="full process restart"),
        overlap_grad_reduce=False, timing_log_level=0, nonuniform_parallel_profile_timers=False,
        TORCH_COMPILE_DISABLE="1", NCCL_DEBUG=COMPONENT_ENV["NCCL_DEBUG"], image=IMAGE,
    )


def identity(contract, evidence):
    """Both restart variants restore the same M2 snapshot independently of output paths."""
    fields = ("input_sha256", "sample_anchors", "effective_model", "sample_arrays_sha256",
              "cache_sha256", "metadata_sha256", "sample_cycle_size", "batch_sha256", "export_effective_model")
    return digest([contract, {key: evidence[key] for key in fields}])


def _cache(spec, c, verify_sources):
    cache = Path(c.cache)
    exported = read(cache.with_name("cache.json"))
    count = exported["count"]
    if type(count) is not int or count != SAMPLE_COUNT:
        raise ValueError(f"require exactly {SAMPLE_COUNT} published samples")
    batches = exported["batch_sha256"]
    if len(batches) != count // EXPORT_GBS or any(not re.fullmatch("[0-9a-f]{64}", h) for h in batches):
        raise ValueError("invalid published GBS128 batch digests")
    # The signed r3 metadata pins the producer's scale and original scheduler.
    origin = dict(spec["contract"], world_size=256, gbs=EXPORT_GBS, lr_decay_iters=18,
                  dataset_iters=count // EXPORT_GBS)
    evidence, effective = shared_inputs(dict(spec, contract=origin), cache, padded_vocab=c.vocab)
    compare("shared architecture", origin["architecture"], exported["reference_contract"]["architecture"])
    for key in ("tokenizer", "data_path", "padded_vocab_size"):
        compare(key, origin[key], exported["reference_contract"][key])
    compare("distributed optimizer", False, exported["optimizer"]["use_distributed_optimizer"])
    fixed = dict(main_grads_dtype="fp32", main_params_dtype="fp32", exp_avg_dtype="fp32",
                 exp_avg_sq_dtype="fp32", adam_beta1=0.9, adam_beta2=0.999, adam_eps=1e-8,
                 weight_decay=0.01, decoupled_weight_decay=True, apply_wd_to_qk_layernorm=False,
                 lr=1e-5, min_lr=1e-6, lr_decay_style="cosine", lr_warmup_iters=0, clip_grad=1.,
                 init_method_std=0.02, reset_position_ids=False, reset_attention_mask=False,
                 lr_decay_iters=origin["lr_decay_iters"])
    for key, expected in fixed.items():
        compare(key, expected, effective[key])
    args = exported["generator_argv"]
    for flag, value in (("--eval-iters", "0"), ("--eval-interval", "100000")):
        compare(flag, [value], [v for k, v in zip(args, args[1:]) if k == flag])
    data = Samples(c, verify=True)
    compare("sample count", count, len(data.arrays["sample_ids"]))
    compare("generator version", (GENERATOR, GENERATOR),
            (data.manifest["generator_version"], exported["source_commit"]))
    arrays = {k: data.manifest["arrays"][k]["sha256"] for k in data.arrays}
    compare("sample array checksums", arrays, effective["sample_arrays_sha256"])
    compare("shared model", evidence["effective_model"], exported["evidence_identity"]["effective_model"])
    evidence.update(export_effective_model=evidence["effective_model"], effective_model=effective_model(c, False),
                    sample_cycle_size=count, batch_sha256=batches)
    anchors = {str(i): witness(data.arrays, i)[2] for i in range(8)}
    compare("sample anchors", anchors, evidence["sample_anchors"])
    sources = evidence["input_sha256"]
    files = {Path(DATA + suffix).name: Path(DATA + suffix) for suffix in (".bin", ".idx")}
    if not files.keys() < sources.keys():
        raise ValueError("missing data or tokenizer source checksums")
    for name in sources:
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError("invalid input source name")
        files.setdefault(name, Path(TOKENIZER) / name)
    if verify_sources:
        compare("actual source checksums", sources, {name: file_hash(path) for name, path in files.items()})
    # shared_inputs verified both metadata hashes against their raw files.
    evidence.update(cache_sha256=file_hash(cache.with_name("cache.json")),
                    metadata_sha256=exported["metadata_sha256"], sample_arrays_sha256=arrays)
    return evidence


def train_config(stage, cache_dir, world_size=256):
    """Build the exact layout for CPU comparison without opening the sample cache."""
    trials = stages(world_size)
    if stage not in trials:
        raise ValueError(f"unknown checkpoint stage {stage} for world size {world_size}")
    dp, steps = trials[stage]
    work = contract(world_size)
    model = work["model"]
    return TrainConfig(model["hidden"], model["layers"], model["heads"], work["gbs"], work["mbs"],
                    work["seed"], work["tp"], work["pp"], dp, steps, model_family="qwen3",
                    ffn=model["ffn"], groups=model["groups"], kv=model["kv"], vocab=work["padded_vocab_size"],
                    seq=work["seq_length"], rms_eps=LAYERNORM_EPSILON, dtype="bfloat16", recompute=True,
                    lr_decay_iters=work["lr_decay_iters"], cache=str(Path(cache_dir).resolve() / "samples.json"),
                    initial_layer_ranges=work["initial_layer_ranges"], checkpoint_interval=20,
                    sample_cycle_size=SAMPLE_COUNT)


def build(stage, cache_dir, verify_sources=True, world_size=256):
    """Verify exported arrays even offline. Real launches also hash all source files."""
    c = train_config(stage, cache_dir, world_size)
    work = contract(world_size)
    spec = dict(mode="ckpt_components", method="ckpt_restart", runtime="resihp", stage=stage,
                world_size=c.world_size, dp=c.dp, model_name="14b", model=dict(work["model"], tp=c.tp, pp=c.pp),
                train_iters=c.iterations, gbs=c.batch_size, seed=c.seed, recompute=True, contract=work,
                initial_layer_ranges=c.initial_layer_ranges, checkpoint_interval=c.checkpoint_interval,
                _source=dict(commit=SOFT_COMMIT), image=IMAGE, env=dict(COMPONENT_ENV))
    check_environment(spec)
    if stage in ("m3a", "m3b"):
        spec.update(first_fault(world_size))
    evidence = _cache(spec, c, verify_sources)
    spec["config_id"] = identity(work, evidence)
    c = replace(c, config_id=spec["config_id"])
    _parse_train(asdict(c))
    return c, spec, evidence
