"""Count changes in DP ownership of input microbatch offsets between two layouts."""


def _replicas(layout, gbs):
    stages, batches = {}, {}
    inputs = layout["input_batches"]
    leaders, seen = set(), set()
    for stage in layout["stages"]:
        replica = stage["replica_id"]
        members = stage["tp_members"]
        if type(replica) is not int or replica < 0 or not members or len(members) != stage["tp_degree"]:
            raise ValueError("invalid replica or TP placement")
        stages.setdefault(replica, []).append(stage)
        if stage["layer_range"][0] != 0:
            continue
        leader = str(members[0])
        if replica in batches or leader in leaders or leader not in inputs:
            raise ValueError("missing or duplicate input leader")
        leaders.add(leader)
        batches[replica] = set()
        for offset in inputs[leader]:
            if type(offset) is not int or not 0 <= offset < gbs or offset in seen:
                raise ValueError("invalid or duplicate microbatch offset")
            seen.add(offset)
            batches[replica].add(offset)
    if set(inputs) != leaders or batches.keys() != stages.keys() or len(seen) != gbs:
        raise ValueError("incomplete microbatch placement")
    return stages, batches


def replica_changes(before, after, gbs):
    """Count MBS=1 offsets once per replica, independent of PP depth and TP leader changes."""
    if type(gbs) is not int or gbs <= 0:
        raise ValueError("invalid global batch size")
    try:
        _, old = _replicas(before, gbs)
        stages, new = _replicas(after, gbs)
        rows = []
        for replica in sorted(old.keys() | new.keys()):
            prior, current = old.get(replica, set()), new.get(replica, set())
            pipeline = sorted(stages.get(replica, ()), key=lambda s: s["layer_range"][0])
            rows.append(dict(
                replica_id=replica,
                before_count=len(prior),
                after_count=len(current),
                moved_in=len(current - prior),
                moved_out=len(prior - current),
                tp_degrees=[s["tp_degree"] for s in pipeline],
                layer_ranges=[list(s["layer_range"]) for s in pipeline],
            ))
        return rows
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("invalid replica placement evidence") from exc
