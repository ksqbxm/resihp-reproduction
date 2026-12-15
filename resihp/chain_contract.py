"""SOFT e2b5d5c segmented 14B workload. Login-node code uses the standard library only."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

from .config import TrainConfig, load_config
from .eval import ENV as BASE_ENV, IMAGE
from .eval_contract import RUN_ENV

ROOT = Path(__file__).resolve().parents[1] / "contracts/resihp_chain"
SOFT_COMMIT = "e2b5d5c13300ecad29f33488787b66666c2d9b23"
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


def map_fault(active_ranks, kind, u):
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


def resolve_fault(active_ranks, failed, kind, u):
    active = set(active_ranks)
    prior = set(failed)
    if active & prior:
        raise ValueError("committed layout contains failed ranks")
    targets = map_fault(active, kind, u)
    new = set(targets) - prior
    return dict(target_ranks=targets, failed_ranks=sorted(new),
                active_victims=sorted(new & active), idle_victims=sorted(new - active),
                cumulative_lost=len(prior | new))


def events(case, world_size=256):
    if case == "t0":
        return []
    if case == "smoke":
        # Keep the two-node smoke cuts at physical ranks 7 and 10.
        return [dict(fault_index=i, u=u, offset=f, kind="single_gpu")
                for i, u, f in ((1, .425, .25), (2, .55, .6))]
    if case not in SEQUENCES[world_size]:
        raise ValueError(f"unsupported {world_size}-card chain: {case}")
    # Temporary development streams. Draw exactly once per field, before any
    # layout is known. Never derive a target from the historical physical traces.
    rng = random.Random(case)
    mixed = case.startswith("B-")
    node_events = ({3, 17} if world_size == 256 else {3}) if mixed else set()
    singles = world_size // (16 if mixed else 8)
    return [dict(fault_index=i, kind="node_failure" if i in node_events else "single_gpu",
                 u=rng.random(), offset=rng.random())
            for i in range(1, singles + len(node_events) + 1)]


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


def _spec(case, world_size=256):
    smoke = case == "smoke"
    if not smoke and world_size not in SEQUENCES:
        raise ValueError(f"unsupported world size: {world_size}")
    seq = events(case, world_size)
    tp, pp, dp = (4, 2, 2) if smoke else (4, 8, world_size // 32)
    gbs = dp * 128
    model = dict(WORKLOAD["model"], layers=8 if smoke else WORKLOAD["model"]["layers"])
    width = model["layers"] // pp
    ranges = [[i * width, (i+1) * width] for i in range(pp)]
    world = tp * pp * dp
    layout = dict(version=2, replicas=[
        dict(replica_id=d, num_microbatches=gbs//dp, stages=[
            dict(layers=ranges[p], tp_size=tp, ranks=list(range((d*pp+p)*tp, (d*pp+p+1)*tp)))
            for p in range(pp)]) for d in range(dp)])
    work = dict(WORKLOAD, model=model, world_size=world, gbs=gbs, fault_trace_hash=digest(seq),
                lr_decay_iters=38 if smoke else LR_DECAY_ITERS[world],
                steady_window=dict(skip=3, minimum=3, maximum=6, cv_limit=.03) if seq else None)
    contract = dict(work, rank_mapping=rank_mapping(layout, world), initial_layout=layout)
    spec = dict(case_id=case, method="resihp", mode="chain" if seq else "t0-14b",
                model_name="14b", model=dict(model, tp=tp, pp=pp), seed=work["seed"],
                initial_layer_ranges=ranges, initial_layout=layout, world_size=world, gbs=gbs,
                mtti_s=600 if smoke else 600*256//world, budget_gib=30.6,
                recovery_limit_gib=62.98, train_iters=20+9*len(seq),
                checkpoint_interval=0, overlap_grad_reduce=False, diagnostic=False, recompute=True,
                image=IMAGE, env=ENV, faults=seq, soft_commit=SOFT_COMMIT, contract=contract,
                workload_id=digest(work), execution_contract_digest=digest(contract),
                stream_source="smoke" if smoke else "synthetic" if seq else "none",
                sequence_sha256=digest(seq),
                cache_sha256=CACHE_SHA, sha256sums_sha256=SUMS_SHA,
                calibration_sha256=_sha(ROOT / "calibration.json"),
                injection=dict(active="timer_signal_then_communication_safe_point_exit",
                               mid_collective_kill=False))
    spec["config_id"] = digest(spec)
    return spec


def train_config(case, cache_dir=CACHE, *, world_size=256):
    spec = _spec(case, world_size)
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


def prepare(run, case, cache_dir=CACHE, *, world_size=256):
    run = Path(run)
    spec = _spec(case, world_size)
    c = train_config(case, cache_dir, world_size=world_size)
    receipt = verify_cache(cache_dir)
    (run / "measurements").mkdir(exist_ok=True)
    for name, value in (("config.json", asdict(c)), ("spec.json", spec), ("layout.json", spec["initial_layout"]),
                        ("failures.json", dict(events=spec["faults"])), ("measurements/shared_samples.json", receipt)):
        with (run / name).open("x", encoding="utf-8") as f:
            json.dump(value, f, indent=2)
    if spec["faults"]:
        (run / "fault_sequence.json").write_bytes(json.dumps(spec["faults"], sort_keys=True).encode())
    if load_config(run / "config.json", run / "failures.json").train != c:
        raise ValueError("runtime contract mismatch")
    return spec
