"""SOFT v2 frozen draws, resolved against ckpt's latest physical training layout."""

import hashlib
import json
from pathlib import Path


SOFT_COMMIT = "5358fc663b423f0dee5a85ab2128abdc1b8bc2c0"
FAULTS = Path(__file__).resolve().parents[1] / "contracts/ckpt_components/faults/v2"
SUMS_SHA256 = "8a90f0139163813411803946bd1e142ebf857c821c43aed772b740186016ff89"
SEQUENCES = {
    64: ("A-11-w64", "B-11-w64"),
    128: ("A-11-w128", "B-11-w128"),
    256: ("A-11", "A-22", "A-33", "B-11"),
}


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


def resolve_event(event, active, alive, world_size):
    """Point failures remove one physical GPU even when ckpt evacuates the whole node."""
    targets = map_fault(active, event["kind"], event["u"])
    failed = [r for r in targets if r in alive]
    lost = world_size - len(alive) + len(failed)
    return dict(event, target_ranks=targets, failed_ranks=failed,
                previously_failed_ranks=sorted(set(targets) - alive), active_count_before=len(active),
                positions=[dict(node_index=r // 8, local_gpu=r % 8) for r in failed],
                active_victims=sorted(set(failed) & set(active)), idle_victims=sorted(set(failed) - set(active)),
                cumulative_lost=lost, lost_fraction=lost / world_size)


def _replay(events, world_size, gbs):
    nodes = set(range(world_size // 8))
    active = list(range(world_size))
    alive = set(active)
    damaged = set()
    rows = []
    for event in events:
        if not active:
            rows.append(dict(event, status="not_run", feasible=None))
            continue
        row = resolve_event(event, active, alive, world_size)
        alive.difference_update(row["failed_ranks"])
        damaged.update(r // 8 for r in row["failed_ranks"])
        intact = sorted(nodes - damaged)
        dp = max((d for d in range(1, len(intact) // 4 + 1) if gbs % d == 0), default=0)
        selected = intact[:4 * dp]
        active = [8 * node + local for node in selected for local in range(8)]
        row.update(damaged_nodes=sorted(damaged), intact_nodes=len(intact), dp=dp,
                   active_nodes=selected, active_gpus=len(active), active_ranks=active,
                   feasible=bool(dp), status="ok" if dp else "infeasible")
        if not dp:
            row["stop_reason"] = "no_complete_replica"
        rows.append(row)
    return rows


def routes(world_size=256):
    """Check the full signed-off directory, then replay only the requested scale's runs."""
    if world_size not in SEQUENCES:
        raise ValueError("expected 64, 128 or 256 cards")
    manifest = (FAULTS / "SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != SUMS_SHA256:
        raise ValueError("SOFT v2 manifest mismatch")
    dp = world_size // 32
    gbs = dp * 128
    hashes, paths = {}, {}
    for line in manifest.decode().splitlines():
        expected, name = line.split()
        raw = (FAULTS / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"SOFT v2 checksum mismatch for {name}")
        hashes[name] = expected
        key = Path(name).stem
        if key in SEQUENCES[world_size]:
            sequence = json.loads(raw)
            paths[key] = _replay(sequence["events"], world_size, gbs)
    return dict(schema_version=2, fault_stream_version=2, soft_commit=SOFT_COMMIT,
                manifest_sha256=SUMS_SHA256, sha256=hashes, paths=paths, world_size=world_size,
                topology=dict(tp=4, pp=8, dp=dp, nodes_per_replica=4, gbs=gbs))


def first_fault(world_size):
    """M3a and M3b share the first A-11 draw at the original scale."""
    frozen = routes(world_size)
    key = SEQUENCES[world_size][0]
    event = frozen["paths"][key][0]
    name = key + ".json"
    return dict(fault_rank=event["failed_ranks"][0], offset=event["offset"],
                sequence=name, sequence_sha256=frozen["sha256"][name])
