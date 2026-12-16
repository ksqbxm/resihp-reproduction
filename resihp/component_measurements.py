"""Extract compact per-rank evidence from the actual M1–M4 generations."""

from .ckpt_launch import survivors
from .ckpt_measurements import one
from .ckpt_training import fixed_plan
from .component_layout import check_plan_layout
from .config import load_config
from .eval import compare, read
from .measurements import events_by_kind
from .memory import common_device_runtime, qwen_memory_budget
from .native_components import NATIVE, native_attempt
from .sample_cache import Samples, file_hash, witness


def _attempt(run, spec, config, attempt, physical, hosts, data, issues):
    folder = run / "attempts" / str(attempt)
    events = events_by_kind(run, [], issues, attempt, len(physical))
    m3 = spec["stage"] in ("m3a", "m3b")
    failed = m3 and not attempt
    initial = 6 if m3 else 0
    ranks = list(range(len(physical)))
    nodes = [hosts[i // 8] for i in physical[::8]]
    compare("physical node order", nodes, (folder / "nodelist.txt").read_text().splitlines())
    endpoint = read(folder / "rdzv/endpoint.json")
    compare("released TCPStore", endpoint, read(folder / "rdzv/released.json"))
    for index in range(len(nodes)):
        if (folder / f"nodes/{index}.cleanup").read_text().strip() not in ("removed", "absent"):
            raise ValueError("missing container cleanup evidence")
    if issues or any(e["generation"] != attempt for group in events.values() for e in group):
        raise ValueError(f"invalid generation or log: {issues}")
    if spec["stage"] in NATIVE:
        return native_attempt(events, spec, nodes, endpoint)
    exit_event = one(events, "exit_codes", attempt)
    codes = exit_event["codes"]
    plan = fixed_plan(config, len(ranks), initial)
    check_plan_layout(plan, physical)
    layout_hash = plan.digest
    for kind in ("placement", "runtime", "train_ready"):
        compare(kind, ranks, sorted(e["rank"] for e in events[kind]))
    for e in events["placement"]:
        compare("static layout", layout_hash, e["layout_hash"])
        compare("active ranks", ranks, e["active"])
    runtime = common_device_runtime([e["reference_runtime"] for e in events["runtime"]], spec["image"])
    budget = qwen_memory_budget(runtime["memory_bytes"], int(spec["env"]["NU_PREALLOC_VRAM_GB"]),
                                config.memory_budget_bytes)
    if any(e["local_rank"] != e["rank"] % 8 or not e["runtime"].get("hip")
           or e["memory_budget_bytes"] != budget for e in events["runtime"]):
        raise ValueError("runtime, device binding or memory budget mismatch")
    if any(e["iteration"] != initial for e in events["train_ready"]):
        raise ValueError("worker did not start at the requested cursor")
    record = dict(physical=physical, nodes=nodes, endpoint=endpoint, codes=codes, runtime=runtime,
                  budget_bytes=budget, initial_step=initial, layout_hash=layout_hash,
                  loads=events["checkpoint_load"], restored=events["restored"])
    if events["replay"] or events["recovery_phase"]:
        raise ValueError("unexpected online recovery or replay")
    if m3:
        compare("restored ranks", ranks, sorted(e["rank"] for e in record["restored"]))
    elif record["loads"] or record["restored"]:
        raise ValueError("unexpected checkpoint load")
    if failed:
        victim = spec["fault_rank"]
        compare("detected victim", [victim], one(events, "failure_detected", 0, iteration=6)["targets"])
        compare("detection count", 1, len(events["failure_detected"]))
        one(events, "step_start", 0, victim, iteration=7)
        if events["commit"] or events["finished"] or events["checkpoint_save"]:
            raise ValueError("missed the requested in-step failure")
        record["agent"] = read(folder / f"ranks/exit-{victim}.json")
        if "reap_timing" in exit_event:
            record["reap_timing"] = exit_event["reap_timing"]
        record["peer_errors"] = events["error"]
        return record, [], {}
    if m3 and events.get("restart_timing"):
        record["restart_timing"] = sorted(events["restart_timing"], key=lambda e: e["rank"])
    if events["error"] or events["failure_detected"]:
        raise ValueError(f"unexpected worker error: {events['error'][:1]}")
    compare("finished ranks", ranks, sorted(e["rank"] for e in events["finished"]
                                            if e["iteration"] == config.iterations))
    starts = {(e["iteration"], e["rank"]): e["monotonic_ns"] for e in events["step_start"]}
    if len(starts) != len(events["step_start"]) or len(starts) != len(events["commit"]):
        raise ValueError("unpaired step starts and commits")
    steps = {i: [] for i in range(initial + 1, config.iterations + 1)}
    for e in events["commit"]:
        i, r = e["iteration"], e["rank"]
        if not e["role_active"] or any(row != witness(data.arrays, row[0]) for row in e["samples"]):
            raise ValueError("inactive worker or sample differs from verified input")
        worker = {key: e[key] for key in ("rank", "optimizer_step", "lr", "commit_wall_ns", "consumed_samples", "effective_tokens",
                  "samples", "loss", "peak_bytes", "checkpoint_saved", "save_s", "compute_only_s")}
        worker.update(start_ns=starts.pop((i, r)), end_ns=e["monotonic_ns"])
        steps[i].append(worker)
    observations = [dict(iteration=i, workers=sorted(group, key=lambda w: w["rank"]))
                    for i, group in steps.items()]
    return record, observations, dict(saves=events["checkpoint_save"], disk=events["disk_space"],
                                       cleanup=events["checkpoint_cleanup"])


def collect(run):
    info = read(run / "launch.json")
    spec = read(run / "configs/soft-spec.json")
    status = read(run / "status.json")
    if status["status"] != "finished" or status["exit_code"] != 0:
        raise ValueError("launcher did not finish successfully")
    config = load_config(run / "configs/train.json", run / "configs/faults.json").train
    data = None if spec["stage"] in NATIVE else Samples(config, verify=True)
    hosts = info["ordered_nodes"]
    mappings = [list(range(config.world_size))]
    if spec["stage"] in ("m3a", "m3b"):
        mappings.append(mappings[0] if spec["stage"] == "m3a" else survivors(config, (spec["fault_rank"],)))
    attempts = []
    for number, mapping in enumerate(mappings):
        attempt, steps, storage = _attempt(run, spec, config, number, mapping, hosts, data, [])
        attempts.append(attempt)
    if spec["stage"] == "m2":
        storage["index_sha256"] = file_hash(run / "checkpoints/iter_0000006/index.json")
    result = dict(schema_version=2, stage=spec["stage"], commit=info["commit"], config_id=config.config_id,
                  source_run=str(run), contract=spec["contract"], evidence=info["evidence_identity"],
                  attempts=attempts, steps=steps, storage=storage, jobid=info["jobid"])
    if "allocation" in info:
        result["slurm"] = read(run / "slurm.json")
        for key, value in info["allocation"].items():
            if key != "remaining_s":  # The launcher refreshes time left after preflight.
                compare("Slurm " + key, value, result["slurm"]["plan"][key])
    if len(attempts) == 2:
        result.update(clock=read(run / "component_clock.json"),
                      **{key: spec[key] for key in ("checkpoint_path", "reference_step_s", "sources",
                                                     "sequence", "sequence_sha256", "fault_rank", "offset")})
        if "timing_version" in result["clock"]:
            for i, attempt in enumerate(attempts):
                keys = ["probe_start_ns", "probe_end_ns"] if i else ["exit_receipts_ns"]
                attempt["node_timing_ns"] = []
                for node in range(len(attempt["nodes"])):
                    lines = (run / f"attempts/{i}/nodes/{node}.log").read_text().splitlines()
                    rows = [line.split() for line in lines if line.startswith(tuple(keys))]
                    compare("node timing markers", keys, [row[0] for row in rows])
                    attempt["node_timing_ns"].append([int(t) for row in rows for t in row[1:]])
    return result
