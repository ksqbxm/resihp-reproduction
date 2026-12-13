"""Describe local work and incident state transfers for one physical rank."""

import math
from collections import defaultdict
from typing import NamedTuple

from .qwen_layout import owns, tiles, weights

FIELDS = ("param", "master", "exp_avg", "exp_avg_sq")
PACKET_BYTES = 32 << 20


class Block(NamedTuple):
    name: str
    field: str
    axis: int | None
    start: int
    width: int
    size: int


def _donor(route, options, available, name, axis, start, length):
    # Slots of a single degree may come from different surviving replicas.
    for degree in dict.fromkeys((route.donor_degree, *sorted(options))):
        owners = options.get(degree, {})
        if owners and (axis is None or len(owners) == degree):
            slot = min(owners) if axis is None else start * degree // length
            if degree == route.donor_degree:
                preferred = route.donor_ranks[slot]
                if name in available.get(preferred, ()):
                    return preferred
            return owners[slot]
    return None


def rank_work(plan, rank, reports):
    """Return fields installed without a send and payloads touching this rank."""
    inventory = {}
    available = {}
    for owner, degree, slot, names in reports:
        available[owner] = set(names)
        for name in names:
            inventory.setdefault(name, {}).setdefault(degree, {}).setdefault(slot, owner)
    routes = defaultdict(list)
    for route in plan.state_routes:
        routes[route.boundary or route.layer].append(route)
    stage = next((s for s in plan.stages if rank in s.tp_members), None)
    if stage:
        stages = [s for s in plan.stages if s.replica_id == stage.replica_id]
        slot = stage.tp_members.index(rank)

    direct = {"local": [], "peer": [], "checkpoint": []}
    links = defaultdict(list)
    for name, shape, axis in weights(plan.config):
        if name.startswith("layers."):
            key = int(name.split(".")[1])
        else:
            key = "embedding" if name == "token_embedding.weight" else "head"
        moved = routes.get(key, ())
        kept = (
            stage is not None
            and owns(name, range(*stage.layer_range), stage == stages[0], stage == stages[-1])
            and all(route.replica_id != stage.replica_id for route in moved)
        )
        if not kept and not moved:
            continue
        length = shape[axis] if axis is not None else 1
        stride = math.prod(shape) // length if axis is not None else 1
        for start, width in tiles(shape, axis, plan.config.tp):
            work = []
            if kept and (axis is None or slot == start * stage.tp_degree // length):
                work.append(direct["local" if name in available[rank] else "checkpoint"])
            for route in moved:
                donor = _donor(route, inventory.get(name, {}), available, name, axis, start, length)
                targets = route.target_ranks
                if axis is not None:
                    targets = (targets[start * route.target_degree // length],)
                for target in targets:
                    if rank != target and rank != donor:
                        continue
                    if donor is None:
                        work.append(direct["checkpoint"])
                    elif donor == target:
                        work.append(direct["peer"])
                    else:
                        work.append(links[donor, target])
            if work:
                for field in FIELDS:
                    itemsize = 2 if field == "param" and plan.config.dtype == "bfloat16" else 4
                    block = Block(name, field, axis, start, width, stride * width * itemsize)
                    for items in work:
                        items.append(block)
    return direct, links


def packets(items):
    """Greedily pack whole fields in their canonical order."""
    begin = size = 0
    for i, block in enumerate(items):
        if block.size > PACKET_BYTES:
            raise ValueError(f"field exceeds packet size: {block.name}/{block.start}/{block.field}")
        if size + block.size > PACKET_BYTES:
            yield items[begin:i], size
            begin, size = i, 0
        size += block.size
    if size:
        yield items[begin:], size
