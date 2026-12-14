"""Frozen 14B training identity and CPU-only paths for checkpoint component trials."""

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import re

from .component_layout import layout_fields
from .config import TrainConfig, _parse_train
from .eval import COMPONENT_ENV, DATA, IMAGE, ROOT, TOKENIZER, check_environment, compare, digest, effective_model, read
from .eval_inputs import LAYERNORM_EPSILON, shared_inputs
from .sample_cache import Samples, file_hash, witness


SOFT_COMMIT = "75c136c733e0a659442d044837e0457e4e921e1e"
GENERATOR = "802b46c593d0e05c087e4d5462f6e2a329569555"
GBS, EXPORT_GBS, SAMPLE_COUNT = 1024, 128, 192000
FAULTS = ROOT / "contracts/ckpt_components/faults"
SUMS_SHA256 = "2eed744377899dec917d4099c1db0948f7a21ba6be6bf1b204be5191dd5039fb"
STAGES = {"m1": (8, 20), "m2": (8, 6), "m3a": (8, 14), "m3b": (8, 14),
          "m4dp4": (4, 8), "m4dp2": (2, 8), "m4dp1": (1, 8)}


def routes():
    """Keep original physical IDs. The first complete nodes form dense DP replicas."""
    manifest = (FAULTS / "SHA256SUMS").read_bytes()
    compare("SOFT frozen manifest", SUMS_SHA256, hashlib.sha256(manifest).hexdigest())
    hashes, paths = {}, {}
    for line in manifest.decode().splitlines():
        expected, name = line.split()
        raw = (FAULTS / name).read_bytes()
        compare(name, expected, hashlib.sha256(raw).hexdigest())
        hashes[name] = expected
        if name not in ("A-11.json", "A-22.json", "A-33.json", "B-11.json"):
            continue
        sequence = json.loads(raw)
        rows = paths[sequence["sequence_id"]] = []
        active = list(range(32))
        damaged = set()
        for event in sequence["events"]:
            hit = {rank // 8 for rank in event["failed_ranks"]}
            idle = hit.isdisjoint(active)
            repeated = hit <= damaged
            damaged.update(hit)
            intact = sorted(set(range(32)) - damaged)
            dp = max(d for d in range(1, 9) if 4*d <= len(intact) and GBS % d == 0)
            active = intact[:4*dp]
            rows.append(dict(event, damaged_nodes=sorted(damaged), intact_nodes=len(intact),
                             dp=dp, active_gpus=32*dp, active_nodes=active,
                             idle_hit=idle, repeated_node_hit=repeated))
    return dict(schema_version=2, soft_commit=SOFT_COMMIT, sha256=hashes, paths=paths,
                topology=dict(tp=4, pp=8, dp=8, nodes_per_replica=4, gbs=GBS))


def contract():
    """The measured workload, independent of the historical cache export layout."""
    return dict(
        faults_commit=SOFT_COMMIT, model_name="14b", world_size=256,
        model=dict(layers=40, hidden=5120, ffn=17408, heads=40, groups=8, kv=128),
        tp=4, pp=8, dp=8, initial_layer_ranges=[[5*p, 5*p+5] for p in range(8)],
        **layout_fields(), gbs=GBS, mbs=1, seq_length=2048, dtype="bf16", padded_vocab_size=152576,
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
        lr_decay_iters=18, lr_after_decay="min_lr", stage_end_steps={k: v[1] for k, v in STAGES.items()},
        implementation=dict(runtime="resihp", comparison_runtime="SOFT Megatron",
                            pipeline="fixed 1F1B", loss="gathered logits", gradient_sync="post-backward",
                            optimizer="torch.optim.AdamW with FP32 masters", lr_horizon="fixed 18 updates",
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
    # The r3 export describes the producer, including its original GBS128.
    # Do not round a half-full GBS1024 batch down or rewrite signed metadata.
    origin = dict(spec["contract"], gbs=EXPORT_GBS, dataset_iters=count // EXPORT_GBS)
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
                 lr_decay_iters=c.lr_decay_iters)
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


def train_config(stage, cache_dir):
    """Build the exact layout for CPU comparison without opening the sample cache."""
    if stage not in STAGES:
        raise ValueError(f"unknown checkpoint stage {stage}")
    dp, steps = STAGES[stage]
    work = contract()
    model = work["model"]
    return TrainConfig(model["hidden"], model["layers"], model["heads"], work["gbs"], work["mbs"],
                    work["seed"], work["tp"], work["pp"], dp, steps, model_family="qwen3",
                    ffn=model["ffn"], groups=model["groups"], kv=model["kv"], vocab=work["padded_vocab_size"],
                    seq=work["seq_length"], rms_eps=LAYERNORM_EPSILON, dtype="bfloat16", recompute=True,
                    lr_decay_iters=work["lr_decay_iters"], cache=str(Path(cache_dir).resolve() / "samples.json"),
                    initial_layer_ranges=work["initial_layer_ranges"], checkpoint_interval=20,
                    sample_cycle_size=SAMPLE_COUNT)


def build(stage, cache_dir, verify_sources=True):
    """Verify exported arrays even offline. Real launches also hash all source files."""
    c = train_config(stage, cache_dir)
    work = contract()
    spec = dict(mode="ckpt_components", method="ckpt_restart", runtime="resihp", stage=stage,
                world_size=c.world_size, dp=c.dp, model_name="14b", model=dict(work["model"], tp=c.tp, pp=c.pp),
                train_iters=c.iterations, gbs=c.batch_size, seed=c.seed, recompute=True, contract=work,
                initial_layer_ranges=c.initial_layer_ranges, checkpoint_interval=c.checkpoint_interval,
                _source=dict(commit=SOFT_COMMIT), image=IMAGE, env=dict(COMPONENT_ENV))
    check_environment(spec)
    if stage in ("m3a", "m3b"):
        frozen = routes()
        event = frozen["paths"]["A-11"][0]
        spec.update(fault_rank=event["failed_ranks"][0], offset=event["offset"],
                    sequence="A-11.json", sequence_sha256=frozen["sha256"]["A-11.json"])
    evidence = _cache(spec, c, verify_sources)
    spec["config_id"] = identity(work, evidence)
    c = replace(c, config_id=spec["config_id"])
    _parse_train(asdict(c))
    return c, spec, evidence
