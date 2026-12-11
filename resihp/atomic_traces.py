"""Physical rank traces shared by atomic and weak-scaling v4 workloads."""

import json
import random
import subprocess
import sys


WORLDS = (32, 64, 128, 256)
REFERENCE_MTBF = (600, 1800, 3600, 7200, 30960, 78480)


def intervals(world):
    return [d * (256 // world) for d in REFERENCE_MTBF]


def published_weak_trace(soft_repo, spec):
    """Read SOFT's rank-only wall-clock trajectory when it is published as an API."""
    directory = soft_repo / "experiments/e2e_eval"
    if not (directory / "weak_scaling.py").is_file():
        return None
    query = ("import json, sys; from weak_scaling import fault_ranks; "
             "print(json.dumps(fault_ranks(int(sys.argv[1]))))")
    ranks = json.loads(subprocess.check_output(
        [sys.executable, "-B", "-c", query, str(spec["world_size"])], cwd=directory, text=True))
    trace = [dict(event_id=i, kill_ranks=[rank]) for i, rank in enumerate(ranks)]
    return projection_traces(spec, {"weak_scaling_trace": trace})["weak_scaling"]


def continuous4_trace(spec):
    """The frozen continuous4 contract samples in successive physical replicas."""
    world = spec["world_size"]
    width = spec["model"]["tp"] * spec["model"]["pp"]
    rng = random.Random(spec["fault_seed"])
    used, trace = set(), []
    for i, step in enumerate((3, 7, 11, 15)):
        first = (i % (world // width)) * width
        rank = rng.choice([r for r in range(first, first + width) if r >= 8 and r not in used])
        used.add(rank)
        trace.append(dict(event_id=i, iteration=step-1, inject_step=step, kill_ranks=[rank]))
    return trace


def projection_traces(spec, manifest=None):
    """Bind declared traces without changing the event objects used for SOFT's digest."""
    world = spec["world_size"]
    four_events = continuous4_trace(spec)
    candidates = [r for r in range(8, world) if r != 13]
    weak = [13, *random.Random(spec["fault_seed"]).sample(candidates, world // 32 - 1)]
    traces = {}

    def bind(name, trace):
        if name == "continuous4":
            if trace != four_events:
                raise ValueError("continuous_trace differs from the continuous4 contract")
        elif name == "weak_scaling":
            if (not isinstance(trace, list) or len(trace) != len(weak)
                    or spec["model_name"] != "8b" or spec["fault_seed"] != 1234):
                raise ValueError("invalid weak_scaling trace length, model or seed")
            previous = -1
            for i, (event, rank) in enumerate(zip(trace, weak)):
                if (not isinstance(event, dict) or type(event.get("event_id")) is not int or event["event_id"] != i
                        or event.get("kill_ranks") != [rank] or type(event["kill_ranks"][0]) is not int):
                    raise ValueError("invalid weak_scaling physical trace for seed 1234")
                if "iteration" in event or "inject_step" in event:
                    step = event.get("iteration")
                    if type(step) is not int or step <= previous or event.get("inject_step", step+1) != step+1:
                        raise ValueError("invalid weak_scaling event boundary")
                    previous = step
        else:
            raise ValueError(f"unknown projection trace: {name}")
        if traces.setdefault(name, trace) != trace:
            raise ValueError(f"conflicting {name} traces in spec/manifest")

    for source in (spec["contract"], spec, manifest or {}):
        if "continuous_trace" in source:
            trace = source["continuous_trace"]
            if trace != four_events and spec["model_name"] != "8b":
                raise ValueError("continuous_trace differs from the continuous4 contract")
            bind("continuous4" if trace == four_events else "weak_scaling", trace)
        if "weak_scaling_trace" in source:
            bind("weak_scaling", source["weak_scaling_trace"])
        if "continuous_traces" in source:
            entries = source["continuous_traces"]
            if isinstance(entries, dict):
                for name, trace in entries.items():
                    bind(name, trace)
            elif isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, list):
                        bind("continuous4" if entry == four_events else "weak_scaling", entry)
                    elif isinstance(entry, dict) and {"name", "events"} <= entry.keys():
                        bind(entry["name"], entry["events"])
                    else:
                        raise ValueError("invalid entry in continuous_traces")
            else:
                raise ValueError("invalid continuous_traces collection")
    return traces
