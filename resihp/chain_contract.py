"""SOFT v2 chains and fixed burst-v2 experiments. Login-node code uses the standard library only."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from .config import TrainConfig, load_config
from .eval import ENV as BASE_ENV
from .eval import IMAGE, MODELS
from .eval_contract import RUN_ENV

ROOT = Path(__file__).resolve().parents[1] / "contracts/resihp_chain"
SOFT_COMMIT = "5358fc663b423f0dee5a85ab2128abdc1b8bc2c0"
STREAMS = ROOT / "faults/v2"
BURST_PATH = ROOT.parent / "burst_v2.json"
BURST_SHA = "bf979c56c70a57901f44a4284173369f3a4de90086f9146075d28984e05bfa39"
BURST_CASE = {64: "S8", 128: "S16", 256: "S32"}
MANIFEST_SHA = "8a90f0139163813411803946bd1e142ebf857c821c43aed772b740186016ff89"
CACHE = Path("/public/home/qianyj1/harry/lxh/e2e_runs/soft_samples_14b_s1234_n192000_v1")
CACHE_SHA = "5c28ae97ac8bf63256b82b6b42c1e42cea077f61414d31083e8b523b01e9a064"
SUMS_SHA = "58edbe72621edfe326393524939bdda1e2e88db2e330dc6749f0844694822a13"
ENV = dict(BASE_ENV, **RUN_ENV, TORCH_COMPILE_DISABLE="1", NCCL_DEBUG="WARN",
           NU_PREALLOC_VRAM_GB="36", NU_RECOVERY_WAVE_MB="64", NU_RECOVERY_SYNC_WAVES="0",
           RCCL_DELAY_UNLINK_SHM="1")
WORKLOAD = json.loads((ROOT / "workload.json").read_bytes())
SEQUENCES = {
    64: ("A-11-w64", "B-11-w64"),
    128: ("A-11-w128", "B-11-w128"),
    256: ("A-11", "B-11", "A-22", "A-33"),
}
LR_DECAY_ITERS = {64: 92, 128: 164, 256: 308}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def map_fault(active_ranks, kind: str, u: float) -> list[int]:
    """Return the full physical target using the last committed training layout."""
    if not 0 <= u < 1:
        raise ValueError("invalid selection value")
    active = set(active_ranks)
    if kind == "single_gpu":
        candidates = sorted(active - {0})
    elif kind == "node_failure":
        candidates = sorted({r // 8 for r in active} - {0})
    else:
        raise ValueError("unknown fault kind")
    if not candidates:
        raise ValueError("no eligible fault target")
    selected = candidates[int(u * len(candidates))]
    if kind == "single_gpu":
        return [selected]
    return list(range(selected * 8, selected * 8 + 8))


def resolve_fault(active_ranks, failed, kind, u, target_ranks=None):
    active = set(active_ranks)
    prior = set(failed)
    if active & prior:
        raise ValueError("committed layout contains failed ranks")
    if target_ranks is None:
        targets = map_fault(active, kind, u)
    else:
        targets = list(target_ranks)
        if u is not None or targets != sorted(set(targets)) or 0 in targets or not targets or not set(targets) <= active:
            raise ValueError("fixed burst target was not active at the last commit")
    new = set(targets) - prior
    return dict(target_ranks=targets, failed_ranks=sorted(new),
                previously_failed_ranks=sorted(prior.intersection(targets)), active_count_before=len(active),
                active_victims=sorted(new & active), idle_victims=sorted(new - active),
                cumulative_lost=len(prior | new))


def stream_bytes(case):
    if case in BURST_CASE.values():
        raw = BURST_PATH.read_bytes()
        if hashlib.sha256(raw).hexdigest() != BURST_SHA:
            raise ValueError("burst-v2 SHA-256 mismatch")
        return raw
    manifest = (STREAMS / "SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA:
        raise ValueError("SOFT v2 manifest differs from " + SOFT_COMMIT)
    sums = {name: sha for sha, name in (line.split() for line in manifest.decode("ascii").splitlines())}
    name = case + ".json"
    if name not in sums:
        raise ValueError(f"unknown SOFT v2 stream: {case}")
    raw = (STREAMS / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sums[name]:
        raise ValueError(f"SOFT v2 SHA-256 mismatch: {case}")
    return raw


def events(case, world_size=256):
    if case in BURST_CASE.values():
        if BURST_CASE.get(world_size) != case:
            raise ValueError(f"unsupported {world_size}-card burst: {case}")
        return json.loads(stream_bytes(case))["cases"][case]
    if case == "t0":
        return []
    if case == "smoke":
        world_size = 16
    elif case not in SEQUENCES[world_size]:
        raise ValueError(f"unsupported {world_size}-card chain: {case}")
    stream = json.loads(stream_bytes(case))
    if (stream["schema_version"] != 2 or stream["sequence_id"] != case
            or stream["world_size"] != world_size or stream["gpus_per_node"] != 8 or stream["repair"]):
        raise ValueError(f"wrong SOFT v2 stream for {world_size} ranks: {case}")
    return stream["events"]


def rank_mapping(layout, world_size):
    slots = [None] * world_size
    for rep in layout["replicas"]:
        for p, stage in enumerate(rep["stages"]):
            if len(stage["ranks"]) != stage["tp_size"]:
                raise ValueError("wrong TP width")
            for t, r in enumerate(stage["ranks"]):
                if not 0 <= r < world_size or slots[r] is not None:
                    raise ValueError("invalid physical rank")
                slots[r] = [rep["replica_id"], p, t]
    return slots


def plan_layout(plan):
    # SOFT v2 indexes the remaining physical stages in execution order.
    c = plan.config
    replicas = []
    for d in range(c.dp):
        stages = [s for s in plan.stages if s.replica_id == d]
        count = sum(p.replica_id == d and p.stage_id == stages[0].stage_id for p in plan.placements)
        replicas.append(dict(replica_id=d, num_microbatches=count, stages=[
            dict(layers=list(s.layer_range), tp_size=s.tp_degree, ranks=list(s.tp_members)) for s in stages]))
    return dict(version=2, replicas=replicas)


def calibration_path(model):
    return ROOT / ("calibration.json" if model == "14b" else f"calibration_{model}.json")


def _spec(case, world_size=256, *, model_name="14b"):
    smoke = case == "smoke"
    if not smoke and world_size not in SEQUENCES:
        raise ValueError(f"unsupported world size: {world_size}")
    seq = events(case, world_size)
    tp, pp, dp = (4, 2, 2) if smoke else (4, 8, world_size // 32)
    gbs = dp * 128
    burst = case in BURST_CASE.values()
    if model_name not in MODELS or (not burst and model_name != "14b"):
        raise ValueError("model controls require a signed burst case")
    layers, hidden, ffn, heads, _ = MODELS[model_name]
    model = dict(WORKLOAD["model"], layers=8 if smoke else layers, hidden=hidden, ffn=ffn, heads=heads)
    if burst:
        stream = json.loads(stream_bytes(case))
        scale = stream["scales"][str(world_size)]
        if (scale != dict(gbs=gbs, mtti_s=600*256//world_size, lr_decay_iters=LR_DECAY_ITERS[world_size], cases=[case])
                or model_name not in stream["models"]
                or any(stream[key] != WORKLOAD[key] for key in ("seed", "mbs", "seq_length", "padded_vocab_size"))):
            raise ValueError("burst workload differs from the signed contract")
    width = (model["layers"] + pp - 1) // pp
    ranges = [[i * width, min((i+1) * width, model["layers"])] for i in range(pp)]
    world = tp * pp * dp
    env = ENV.copy()
    if world == 256:
        # Match SOFT's RCCL cap to stay within the DCU XDP buffer limit.
        env["NCCL_MAX_NCHANNELS"] = "16"
    layout = dict(version=2, replicas=[
        dict(replica_id=d, num_microbatches=gbs//dp, stages=[
            dict(layers=ranges[p], tp_size=tp, ranks=list(range((d*pp+p)*tp, (d*pp+p+1)*tp)))
            for p in range(pp)]) for d in range(dp)])
    work = dict(WORKLOAD, model=model, model_name=model_name, world_size=world, gbs=gbs, fault_trace_hash=digest(seq),
                lr_decay_iters=38 if smoke else LR_DECAY_ITERS[world],
                steady_window=dict(skip=3, minimum=3, maximum=6, cv_limit=.03) if seq else None)
    contract = dict(work, rank_mapping=rank_mapping(layout, world), initial_layout=layout)
    spec = dict(case_id=case, method="resihp", mode="chain" if seq else "t0-14b",
                model_name=model_name, model=dict(model, tp=tp, pp=pp), seed=work["seed"],
                initial_layer_ranges=ranges, initial_layout=layout, world_size=world, gbs=gbs,
                mtti_s=600 if smoke else 600*256//world, budget_gib=30.6,
                recovery_limit_gib=62.98, train_iters=20+9*len(seq),
                checkpoint_interval=0, overlap_grad_reduce=False, diagnostic=False, recompute=True,
                image=IMAGE, env=env, faults=seq, soft_commit=SOFT_COMMIT, contract=contract,
                workload_id=digest(work), execution_contract_digest=digest(contract),
                stream_source="SOFT" if seq else "none",
                sequence_sha256=hashlib.sha256(stream_bytes(case)).hexdigest() if seq else None,
                cache_sha256=CACHE_SHA, sha256sums_sha256=SUMS_SHA,
                calibration_sha256=_sha(calibration_path(model_name)),
                injection=dict(active="timer_signal_then_communication_safe_point_exit",
                               mid_collective_kill=False))
    if burst:
        spec.update(fault_stream_version=stream["schema_version"], sequence_id=case, soft_commit=None)
    spec["config_id"] = digest(spec)
    return spec


def train_config(case, cache_dir=CACHE, *, world_size=256, model_name="14b"):
    spec = _spec(case, world_size, model_name=model_name)
    work, model = spec["contract"], spec["model"]
    return TrainConfig(
        model["hidden"], model["layers"], model["heads"], spec["gbs"], work["mbs"], spec["seed"],
        model["tp"], model["pp"], spec["world_size"] // model["tp"] // model["pp"], spec["train_iters"],
        memory_budget_bytes=int(spec["budget_gib"] * 2**30), model_family="qwen3",
        ffn=model["ffn"], groups=model["groups"], kv=model["kv"], vocab=work["padded_vocab_size"],
        seq=work["seq_length"], dtype="bfloat16", recompute=True, cache=str(Path(cache_dir) / "samples.json"),
        config_id=spec["config_id"], lr_decay_iters=work["lr_decay_iters"], checkpoint_interval=0,
        initial_layer_ranges=spec["initial_layer_ranges"], chain=True)


def verify_cache(root):
    """Check the signed metadata and payloads once on the login node."""
    root = Path(root)
    names = {"tokens.npy", "labels.npy", "position_ids.npy", "loss_mask.npy", "sample_ids.npy",
             "samples.json", "effective.json", "cache.json", "manifest.json", "t0_diff.json"}
    missing = sorted(name for name in names | {"SHA256SUMS"} if not (root / name).is_file())
    if missing:
        raise FileNotFoundError(f"missing in {root}: {missing}")
    if _sha(root / "SHA256SUMS") != SUMS_SHA or _sha(root / "cache.json") != CACHE_SHA:
        raise ValueError("14B cache.json or SHA256SUMS signature mismatch")
    sums = {name: h for h, name in (s.split() for s in (root / "SHA256SUMS").read_text().splitlines())}
    if set(sums) != names:
        raise ValueError("incomplete signed payload list")
    for name, sha in sums.items():
        if (root / name).is_symlink() or _sha(root / name) != sha:
            raise ValueError(f"invalid shared cache payload: {name}")
    data = json.loads((root / "cache.json").read_bytes())
    hashes = data["batch_sha256"]
    if data["count"] != WORKLOAD["sample_cycle"] or data["seq"] != 2048 or len(hashes) != 1500:
        raise ValueError("unexpected 14B cache dimensions")
    return dict(directory=str(root), cache_sha256=CACHE_SHA, sha256sums_sha256=SUMS_SHA, batch_sha256=hashes)


def prepare(run, case, cache_dir=CACHE, *, world_size=256, model_name="14b"):
    run = Path(run)
    spec = _spec(case, world_size, model_name=model_name)
    c = train_config(case, cache_dir, world_size=world_size, model_name=model_name)
    receipt = verify_cache(cache_dir)
    (run / "measurements").mkdir(exist_ok=True)
    for name, value in (("config.json", asdict(c)), ("spec.json", spec), ("layout.json", spec["initial_layout"]),
                        ("failures.json", dict(events=spec["faults"])), ("measurements/shared_samples.json", receipt)):
        with (run / name).open("x", encoding="utf-8") as f:
            json.dump(value, f, indent=2)
    if spec["faults"]:
        (run / "fault_sequence.json").write_bytes(stream_bytes(case))
    if load_config(run / "config.json", run / "failures.json").train != c:
        raise ValueError("runtime contract mismatch")
    return spec
