"""Generate, launch and export ResiHP measurements paired with a SOFT matrix."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from .config import TrainConfig, _parse_failures, _parse_train
from .qwen_layout import weights

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 3
ATOMIC = "atomic256"
ATOMIC_VERSION = 4
SOFT_CLUSTER = "/public/home/qianyj1/harry/lxh/SOFT"
ATOMIC_ENV = dict(RCCL_DELAY_UNLINK_SHM="1", NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT",
                  NU_PREALLOC_VRAM_GB="36", NU_RECOVERY_WAVE_MB="32", NU_RECOVERY_SYNC_WAVES="1")
MODELS = {
    "8b": (36, 4096, 12288, 32, 4),
    "14b": (40, 5120, 17408, 40, 4),
    "32b": (64, 5120, 25600, 64, 8),
}
DATA = "/public/home/qianyj1/yuhui/data/qwen-alpaca/alpaca_text_document"
TOKENIZER = "/public/home/qianyj1/yuhui/models/Qwen3-8B"
IMAGE = "42.228.13.241:5000/jenkins/model_test_env/megatron:0.19.2-ubuntu22.04-dtk2610-py3.12-sf_b075-20261204-1146"

ENV = dict(
    PYTHONUNBUFFERED="1",
    LAUNCH_BACKEND="torchrun",
    NU_DISABLE_SPLIT_GROUP="1",
    CUDA_DEVICE_MAX_CONNECTIONS="1",
    HSA_FORCE_FINE_GRAIN_PCIE="1",
    OMP_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false",
    NCCL_IB_HCA="shca_0:1,shca_1:1,shca_2:1,shca_3:1",
    NCCL_PXN_DISABLE="0",
    NCCL_PLUGIN_P2P="ib",
    NCCL_SOCKET_IFNAME="eno1",
    GLOO_SOCKET_IFNAME="eno1",
    NCCL_NET_PLUGIN="shca",
    RCCL_PXN_GPU_BALANCE="1",
    SHCA_DEBUG_MASK="0",
    SHCA_CMR_LOG_LEVEL="1",
    UCX_IB_NUM_PATHS="1",
)


def check_environment(spec):
    env = spec["env"]
    for key, value in ENV.items():
        compare(key, value, env.get(key))
    if spec["mode"] == ATOMIC:
        compare("atomic environment", {**ENV, **ATOMIC_ENV}, env)
    else:
        required = set(ENV) | {"NU_RECOVERY_WAVE_MB", "NU_RECOVERY_SYNC_WAVES"}
        if not required <= env.keys() or env.keys() - required - ATOMIC_ENV.keys():
            raise ValueError("unexpected environment keys")
        if env.get("RCCL_DELAY_UNLINK_SHM", "1") != "1":
            raise ValueError("RCCL_DELAY_UNLINK_SHM must be 1")
    if int(env["NU_RECOVERY_WAVE_MB"]) < 1 or env["NU_RECOVERY_SYNC_WAVES"] not in ("0", "1"):
        raise ValueError("invalid wave settings")


def check_allocator(env):
    for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF"):
        if "expandable_segments:true" in env.get(key, "").replace(" ", "").lower():
            raise ValueError(f"unsupported allocator setting in {key}")
    if env.get("NCCL_SHM_DISABLE") == "1":
        raise ValueError("NCCL_SHM_DISABLE=1 conflicts with atomic256")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def external(path):
    path = Path(path)
    if not path.is_absolute() or path.resolve().is_relative_to(ROOT):
        raise ValueError("output path must resolve outside the repository and be absolute")
    return path.resolve()


def compare(label, expected, actual):
    if expected != actual:
        raise ValueError(f"{label}: expected {expected!r}, got {actual!r}")


def workload(spec):
    atomic = spec["mode"] == ATOMIC
    compare("SOFT schema version", ATOMIC_VERSION if atomic else SCHEMA_VERSION, spec["schema_version"])
    name, world = spec["model_name"], spec["world_size"]
    l, h, f, a, tp = MODELS[name]
    tp, pp = {"8b": (8, 4), "14b": (4, 8), "32b": (8, 8)}[name] if world == 256 else (tp, 4)
    case = spec["case_id"]
    if atomic:
        compare("atomic world", 256, world)
        compare("atomic repeat", 0, spec["repeat_id"])
        if case not in ("single_gpu", "no_fault") and name != "14b":
            raise ValueError("invalid atomic scenario")
        if name == "8b":
            tp, pp = 4, 4
    m = dict(layers=l, hidden=h, ffn=f, heads=a, groups=8, kv=128)
    compare("initial model layout", dict(m, tp=tp, pp=pp), spec["model"])
    gbs = 16 * world // (tp * pp)
    contract = dict(
        model=m,
        model_name=name,
        world_size=world,
        gbs=gbs,
        mbs=1,
        seq_length=2048,
        dtype="bf16",
        seed=spec["seed"],
        tokenizer=TOKENIZER,
        data_path=DATA,
        split="98,1,1",
        recompute=dict(granularity="full",method="uniform",num_layers=1) if name!="8b" else None,
        steady_window=dict(skip=2,take_last=5,minimum=3) if spec["mode"]=="formal" else None,
        fault_trace_hash=digest(spec["faults"]),
        architecture=dict(
            position="rope",
            rotary_base=1000000,
            attention="GQA",
            activation="swiglu",
            normalization="RMSNorm",
            qk_layernorm=True,
            bias_linear=False,
            tied_embeddings=False,
            attention_softmax_in_fp32=True,
        ),
        optimizer=dict(
            name="adam",
            lr=1e-5,
            min_lr=1e-6,
            betas=[0.9, 0.999],
            eps=1e-8,
            weight_decay=0.01,
            clip_grad=1,
            decay="cosine",
            warmup_iters=0,
            init_std=0.02,
            hidden_dropout=0.1,
            attention_dropout=0.1,
        ),
        measurement_semantics="compact-committed-batch-v3",
    )
    if atomic:
        compare("training seed", 1234, spec["seed"])
        compare("fault seed", 1234, spec["fault_seed"])
        continuous_ranks = {"8b": [15, 19, 32, 50], "14b": [22, 39, 64, 101], "32b": [57, 120, 142, 192]}
        trace = [dict(event_id=i, iteration=n-1, inject_step=n, kill_ranks=[rank])
                 for i, (n, rank) in enumerate(zip((3, 7, 11, 15), continuous_ranks[name]))]
        windows = ([[3, 4, 5]] if case == "no_fault" else
                   [[], [5, 6], [9, 10], [13, 14], [17, 18]] if case == "continuous4" else
                   [[], [5, 6, 7]])
        contract.update(measurement_semantics=ATOMIC, lr_decay_iters=18, dataset_iters=18,
                        projection_checkpoint_interval=20, mtbf_s=[600, 1800, 3600, 7200, 30960, 78480],
                        steady_window=windows, continuous_trace=trace)
    compare("contract fields", contract.keys(), spec["contract"].keys())
    for k in contract:
        compare(k, contract.get(k), spec["contract"].get(k))
    compare("gbs", gbs, spec["gbs"])
    compare("image", IMAGE, spec["image"])
    if spec["recompute"] is not (name != "8b"):
        raise ValueError("unexpected recompute")
    compare("method", "soft", spec["method"])
    if world not in (64, 128, 256):
        raise ValueError("unexpected world size")
    fixed = {
        "single_gpu": [13],
        "same_node_double": [12, 13],
        "cross_node_double": [13, 29],
        "node_failure": list(range(8, 16)),
    }
    case, faults = spec["case_id"], spec["faults"]
    if case not in ("no_fault", "continuous4", *fixed) or (
        case in set(fixed) - {"single_gpu"} and name != "14b"
    ):
        raise ValueError("invalid scenario")
    times = [6, 14, 22, 30] if spec["mode"] == "formal" else [3, 7, 11, 15]
    if atomic:
        times = [2, 6, 10, 14]  # completed commits before injection
    expected_times = times if case == "continuous4" else [] if case == "no_fault" else times[:1]
    compare("fault boundaries", expected_times, [e["iteration"] for e in faults])
    if spec["mode"] not in ("formal", "smoke", ATOMIC):
        raise ValueError("unknown run mode")
    formal = spec["mode"] == "formal"
    compare("reference checkpoint interval", 20 if atomic else 4 if formal else 2, spec["checkpoint_interval"])
    horizon = expected_times[-1] + (6 if formal else 11) if faults else (8 if formal else 20)
    if atomic:
        horizon = 18 if case == "continuous4" else 7 if faults else 5
        compare("inject steps", [i + 1 for i in expected_times], [f["inject_step"] for f in faults])
        if case == "continuous4":
            compare("continuous physical faults", contract["continuous_trace"], faults)
        compare("workload fingerprint", digest(contract), spec["workload_id"])
    compare("training horizon", horizon, spec["train_iters"])
    used = set()
    for i, e in enumerate(faults):
        ranks = e["kill_ranks"]
        compare("event_id", i, e["event_id"])
        if case in fixed:
            compare("physical failures", fixed[case], ranks)
        elif len(ranks) != 1:
            raise ValueError("continuous events require one physical target")
        if any(type(r) is not int or not 8 <= r < world or r in used for r in ranks):
            raise ValueError("invalid physical rank")
        used.update(ranks)
    return contract


def effective_model(c, eod_mask_loss):
    fields = dict(
        num_layers=c.num_layers,
        recompute_granularity="full" if c.recompute else None,
        recompute_method="uniform" if c.recompute else None,
        recompute_num_layers=1 if c.recompute else None,
        hidden_size=c.model_dim,
        ffn_hidden_size=c.ffn,
        num_attention_heads=c.num_heads,
        num_query_groups=c.groups,
        kv_channels=c.kv,
        padded_vocab_size=c.vocab,
        layernorm_epsilon=c.rms_eps,
        attention_dropout=c.dropout,
        hidden_dropout=c.dropout,
        global_batch_size=c.batch_size,
        seed=c.seed,
        eod_mask_loss=eod_mask_loss,
        reset_position_ids=False,
        reset_attention_mask=False,
        init_method_std=0.02,
        fp16=False,
        bf16=True,
        accumulate_allreduce_grads_in_fp32=True,
        main_params_dtype="torch.float32",
        main_grads_dtype="torch.float32",
        exp_avg_dtype="torch.float32",
        exp_avg_sq_dtype="torch.float32",
    )
    return {k: str(v) for k, v in fields.items()}


def translate(spec, cache, evidence, effective, layout):
    contract = workload(spec)
    l, h, f, a, _ = MODELS[spec["model_name"]]
    compare("parallel identity", topology(spec, layout["tp"], layout["pp"]), layout)
    gbs = contract["gbs"]
    em = evidence["effective_model"]
    fixed = dict(
        main_grads_dtype="fp32",
        main_params_dtype="fp32",
        exp_avg_dtype="fp32",
        exp_avg_sq_dtype="fp32",
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_eps=1e-8,
        weight_decay=0.01,
        decoupled_weight_decay=True,
        apply_wd_to_qk_layernorm=False,
        lr=1e-5,
        min_lr=1e-6,
        lr_decay_style="cosine",
        lr_warmup_iters=0,
        clip_grad=1.0,
        init_method_std=0.02,
        reset_position_ids=False,
        reset_attention_mask=False,
        lr_decay_iters=contract.get("lr_decay_iters", spec["train_iters"]),
    )
    for key, value in fixed.items():
        compare(key, value, effective[key])
    c = TrainConfig(
        h,
        l,
        a,
        gbs,
        1,
        spec["seed"],
        layout["tp"],
        layout["pp"],
        layout["dp"],
        spec["train_iters"],
        model_family="qwen3",
        ffn=f,
        groups=8,
        kv=128,
        vocab=int(em["padded_vocab_size"]),
        seq=2048,
        rms_eps=float(em["layernorm_epsilon"]),
        dtype="bfloat16",
        recompute=spec["recompute"],
        lr_decay_iters=effective["lr_decay_iters"],
        cache=str(cache),
        per_token_loss=effective["calculate_per_token_loss"],
        scaled_init=effective["scaled_init"],
        config_id=digest([contract, effective, evidence, layout]),
    )
    _parse_train(asdict(c))
    compare("effective_model", effective_model(c, effective["eod_mask_loss"]), em)
    failures = dict(
        events=[
            dict(
                event_id=e["event_id"], after_iteration=e["iteration"], failed_ranks=e["kill_ranks"]
            )
            for e in spec["faults"]
        ]
    )
    _parse_failures(failures, c)
    for e in failures["events"]:
        if min(e["failed_ranks"]) < 8 or e["after_iteration"] >= c.iterations:
            raise ValueError("protected rank or fault outside training window")
    return c, contract, failures


def generate(args):
    out = external(args.output_dir)
    manifest_path = Path(args.soft_manifest).resolve()
    manifest = read(manifest_path)
    mode = args.mode or (ATOMIC if manifest.get("mode") == ATOMIC else "formal")
    version = ATOMIC_VERSION if mode == ATOMIC else SCHEMA_VERSION
    compare("SOFT schema version", version, manifest["schema_version"])
    compare("world_size", args.world_size, manifest["world_size"])
    if (out / "manifest.json").exists():
        raise FileExistsError(out / "manifest.json")
    if args.shared_cache_root and (args.cache or args.effective):
        raise ValueError("choose --shared-cache-root or the individual cache/effective paths")
    runs = []
    selected = []
    for path in manifest["runs"]:
        spec = read(path)
        compare("world_size", args.world_size, spec["world_size"])
        if spec["method"] != "soft" or any(
            value and spec[key] != value
            for key, value in (
                ("mode", mode),
                ("model_name", args.model),
                ("case_id", args.case),
            )
        ):
            continue
        workload(spec)
        check_environment(spec)
        if mode == ATOMIC:
            compare("spec fingerprint", digest({k: v for k, v in spec.items() if k != "config_id"}),
                    spec["config_id"])
        selected.append((path, spec))
    if mode == ATOMIC:
        expected = [(model, case) for model in MODELS for case in
                    ("no_fault", "single_gpu", "same_node_double", "cross_node_double", "node_failure", "continuous4")
                    if (model == "14b" or case in ("no_fault", "single_gpu"))
                    and (not args.model or model == args.model) and (not args.case or case == args.case)]
        compare("atomic matrix", sorted(expected), sorted((s["model_name"], s["case_id"]) for _, s in selected))
    for path, spec in selected:
        stem = f"resihp-{spec['model_name']}-{spec['case_id']}-r{int(spec['repeat_id'])}"
        layout = topology(spec, args.tp, args.pp)
        if (layout["tp"], layout["pp"]) != (spec["model"]["tp"], spec["model"]["pp"]):
            stem += f"-tp{layout['tp']}-pp{layout['pp']}"
        run = external(out / stem)
        if run.parent != out or run.exists():
            raise FileExistsError(run)
        run.mkdir(parents=True)
        d = run / "configs"
        write(d / "soft-spec.json", spec)
        cache, effective = args.cache, args.effective
        if args.shared_cache_root:
            shared = Path(args.shared_cache_root) / spec["model_name"]
            cache, effective = shared / "samples.json", shared / "effective.json"
        write(
            run / "manifest.json",
            dict(
                schema_version=version,
                run_id=stem,
                method="resihp",
                reference=str(Path(path).resolve()),
                reference_hash=digest(spec),
                reference_dir=spec["output_dir"],
                parallel_identity=layout,
                cache=str(Path(cache).resolve()) if cache else None,
                effective=str(Path(effective).resolve()) if effective else None,
            ),
        )
        try:
            materialize(run, verify=False)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            write(run / "status.json", dict(status="blocked", error=str(exc)))
        runs.append(str(run))
    if not runs:
        raise ValueError("no matching SOFT runs")
    write(
        out / "manifest.json",
        dict(schema_version=version, world_size=args.world_size, runs=runs),
    )
    print(out / "manifest.json")


def topology(spec, tp=None, pp=None):
    c = spec["model"]
    tp = c["tp"] if tp is None else tp
    pp = c["pp"] if pp is None else pp
    if spec["mode"] == ATOMIC:
        compare("atomic TP/PP", (c["tp"], c["pp"]), (tp, pp))
    world = spec["world_size"]
    if (
        min(tp, pp) < 1
        or tp & (tp - 1)
        or c["groups"] % tp
        or c["ffn"] % tp
        or c["heads"] % tp
        or pp > c["layers"]
        or world % (tp * pp)
    ):
        raise ValueError("infeasible initial topology")
    dp = world // (tp * pp)
    if spec["gbs"] % dp:
        raise ValueError("initial DP does not divide the reference GBS")
    return dict(tp=tp, pp=pp, dp=dp, recompute=spec["recompute"])


def prepare(run, verify):
    meta = read(run / "manifest.json")
    spec = read(run / "configs/soft-spec.json")
    compare("SOFT reference", meta["reference_hash"], digest(spec))
    ref = Path(meta["reference_dir"])
    cache = Path(meta["cache"]) if meta["cache"] else ref / "data_cache/samples.json"
    ev = read(ref / "evidence.json")
    effective = read(meta["effective"] or ref / "effective.json")
    c, contract, failures = translate(spec, cache, ev, effective, meta["parallel_identity"])
    from .sample_cache import Samples, file_hash, witness

    data = Samples(c, verify=verify)
    compare("source hashes", ev["input_sha256"], data.manifest["input_sha256"])
    compare(
        "sample arrays",
        effective["sample_arrays_sha256"],
        {k: v["sha256"] for k, v in data.manifest["arrays"].items()},
    )
    if not ev["input_sha256"] or not data.manifest.get("generator_version"):
        raise ValueError("missing data provenance")
    if verify:
        src = {Path(DATA + s).name: Path(DATA + s) for s in (".idx", ".bin")}
        for key in ev["input_sha256"]:
            if Path(key).name != key:
                raise ValueError("invalid source name")
            src.setdefault(key, Path(TOKENIZER) / key)
        compare(
            "actual input hashes", ev["input_sha256"], {k: file_hash(p) for k, p in src.items()}
        )
    # The common runtime is checked on every device inside the actual container.
    compare("cache loss masking", effective["eod_mask_loss"], data.manifest["eod_mask_loss"])
    actual = dict(ev)
    actual["sample_anchors"] = {str(i): witness(data.arrays, i)[2] for i in range(8)}
    if "sample_anchors" in ev:
        compare("shared sample anchors", ev["sample_anchors"], actual["sample_anchors"])
    if spec["mode"] == ATOMIC:
        names = set(ev["input_sha256"])
        dataset_files = {Path(DATA + ext).name for ext in (".bin", ".idx")}
        if not dataset_files <= names or not names - dataset_files:
            raise ValueError("missing dataset/tokenizer source hashes")
        provenance = cache.with_name("cache.json")
        exported = read(provenance) if provenance.exists() else effective
        argv = exported["generator_argv"]
        for flag, wanted in (("--eval-interval", "100000"), ("--eval-iters", "0")):
            compare(f"exported {flag}", [wanted], [v for k, v in zip(argv, argv[1:]) if k == flag])
        if "evidence_identity" in exported:
            compare("exported sample anchors", exported["evidence_identity"]["sample_anchors"], actual["sample_anchors"])
    reference_result = ref / "measurements/measurements.json"
    if reference_result.exists():
        measured = read(reference_result)
        compare("reference measurement schema", spec["schema_version"], measured["schema_version"])
        if measured["status"] in ("ok", "aborted"):
            compare("measured reference identity", measured["evidence_identity"], actual)
    return c, contract, failures, actual


def materialize(run, verify):
    c, contract, failures, evidence = prepare(run, verify)
    write(run / "configs/train.json", asdict(c))
    write(run / "configs/faults.json", failures)
    info = dict(
        config_id=c.config_id,
        contract=contract,
        evidence_identity=evidence,
        parameter_count=sum(math.prod(s) for _, s, _ in weights(c)),
        commit=subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        dirty=bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"])),
    )
    write(run / "launch.json", info)
    return info


def launch(args):
    run = external(args.run_dir)
    spec = read(run / "configs/soft-spec.json")
    workload(spec)
    check_environment(spec)
    compare("reference fingerprint", read(run / "manifest.json")["reference_hash"], digest(spec))
    atomic = spec["mode"] == ATOMIC
    probe_argv = None
    job, hosts = args.jobid, args.nodelist
    prepared = {}
    if not args.dry_run:
        if (run / "attempts").exists() or ((run / "status.json").exists()
                and read(run / "status.json")["status"] != "blocked"):
            raise FileExistsError("run already attempted")
        try:
            prepared = materialize(run, verify=False)
        except (KeyError, OSError, ValueError, TypeError) as exc:
            write(run / "status.json", dict(status="blocked", error=str(exc)))
            raise
    if atomic:
        from .eval_nodes import idle_command, select_nodes
        check_allocator(os.environ)
        if job or hosts:
            raise ValueError("atomic256 automatically selects the RUNNING allocation and idle nodes")
        if args.dry_run:
            job = "<selected-job>"
            nodes = [f"node{i:02}" for i in range(32)]
            probe_argv = idle_command(job, "<allocation-hosts>", "<allocation-node-count>")
        else:
            try:
                job, nodes, probe_argv = select_nodes()
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                write(run / "status.json", dict(status="blocked", error=str(exc)))
                raise
        hosts = ",".join(nodes)
    elif not job or not hosts:
        raise ValueError("jobid and nodelist required")
    script = ROOT / "scripts/launch_dcu.sh"
    cmd = [
        "bash",
        str(script),
        "--world-size",
        str(spec["world_size"]),
        "--config",
        str(run / "configs/train.json"),
        "--faults",
        str(run / "configs/faults.json"),
        "--output-dir",
        str(run),
        "--jobid",
        job,
        "--nodelist",
        hosts,
        "--port",
        str(args.port),
        "--timeout",
        str(args.timeout),
    ]
    env = {**os.environ, **spec["env"]}
    if atomic:
        env["SOFT_REPO"] = SOFT_CLUSTER
    env.update(REPO_DIR=str(ROOT), RESIHP_IMAGE=spec["image"], RESIHP_IFACE="eno1")
    info = dict(
        argv=cmd,
        environment=spec["env"],
        image=spec["image"],
        nodes=spec["world_size"] // 8,
        ranks_per_node=8,
        mounts=["/opt/hyhal:ro", "/public/home/qianyj1"],
        checkpoint_interval=1,
    )
    if atomic:
        info.update(preflight_argv=probe_argv, jobid=job, ordered_nodes=nodes,
                    soft_repo=env["SOFT_REPO"], train_iters=spec["train_iters"])
    if args.dry_run and not atomic:
        probe = Path(env.get("SOFT_REPO", ROOT.parent / "SOFT")) / "experiments/e2e_eval/preflight.py"
        preview = subprocess.check_output(
            [sys.executable, str(probe), args.jobid, args.nodelist, str(info["nodes"]), str(run), "--dry-run"],
            text=True,
        )
        info["preflight_argv"] = json.loads(preview)
    if args.dry_run:
        info["faults"] = spec["faults"]
        info["contract"] = spec["contract"]
        info["input_status"] = (
            read(run / "status.json") if (run / "status.json").exists() else "prepared"
        )
        if atomic:
            from .sample_cache import Samples
            c, _, failures, _ = prepare(run, verify=False)
            Samples(c, verify=True)
            compare("prepared training config", asdict(c), read(run / "configs/train.json"))
            compare("prepared physical trace", failures, read(run / "configs/faults.json"))
            info["input_status"] = "verified shared cache and worker configs"
        print(json.dumps(info))
        return
    info.update(prepared)
    write(run / "launch.json", info)
    write(run / "status.json", dict(status="incomplete"))
    try:
        result = subprocess.run(cmd, env=env)
    except OSError as exc:
        write(run / "status.json", dict(status="blocked", error=str(exc)))
        raise
    if read(run / "status.json").get("status") != "blocked":
        write(
            run / "status.json",
            dict(
                status="finished" if not result.returncode else "failed",
                exit_code=result.returncode,
            ),
        )
    from .measurements import export

    export(run)
    if result.returncode:
        raise SystemExit(result.returncode)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("--world-size", type=int, choices=(64, 128, 256), default=128)
    gen.add_argument("--soft-manifest", required=True)
    gen.add_argument("--output-dir", required=True)
    gen.add_argument("--model", choices=MODELS)
    gen.add_argument("--case")
    gen.add_argument("--mode", choices=("formal", "smoke", ATOMIC))
    gen.add_argument("--cache")
    gen.add_argument("--effective")
    gen.add_argument("--shared-cache-root", help="Per-model shared exports: ROOT/{8b,14b,32b}/")
    gen.add_argument("--tp", type=int)
    gen.add_argument("--pp", type=int)
    start = commands.add_parser("run")
    start.add_argument("--run-dir", required=True)
    start.add_argument("--jobid")
    start.add_argument("--nodelist")
    start.add_argument("--port", type=int, default=29500)
    start.add_argument("--timeout", type=int, default=86400)
    start.add_argument("--dry-run", action="store_true")
    exp = commands.add_parser("export")
    exp.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    if args.command == "generate":
        generate(args)
    elif args.command == "run":
        launch(args)
    else:
        from .measurements import export

        print(export(external(args.run_dir))["status"])


if __name__ == "__main__":
    main()
