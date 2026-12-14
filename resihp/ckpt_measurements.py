"""Validate multi-process generations and export immutable checkpoint observations."""

from collections import defaultdict
import math
from statistics import median

from .ckpt_launch import survivors
from .ckpt_training import fixed_plan
from .config import _parse_train
from .eval import compare, read
from .eval_contract import SOFT_COMMIT
from .measurements import events_by_kind, measured_stages, steps_from_commits, write_measurements
from .membership import POLL_SECONDS
from .memory import common_device_runtime, qwen_memory_budget


def one(events, kind, attempt=0, rank="controller", **match):
    rows = [r for r in events[kind] if r["attempt"] == attempt and r["rank"] == rank
            and all(r[k] == v for k, v in match.items())]
    if len(rows) != 1:
        raise ValueError(f"expected one {kind} for attempt {attempt}, rank {rank}: {match}")
    return rows[0]


def io_summary(records, physical, nodes, step):
    """Local monotonic durations, never absolute timestamps from different nodes."""
    if sorted(e["rank"] for e in records) != list(range(len(physical))):
        raise ValueError("missing or duplicate I/O rank")
    rows = []
    for e in sorted(records, key=lambda r: r["rank"]):
        rank = physical[e["rank"]]
        if (e["step"] != step or not math.isfinite(e["duration_s"]) or e["duration_s"] <= 0
                or not 0 <= e["tensor_bytes"] <= e["bytes"] or e["fields"] < 0):
            raise ValueError("invalid checkpoint I/O evidence")
        rows.append(dict(rank=rank, logical_rank=e["rank"], node=nodes[rank // 8],
                         **{k: e[k] for k in ("duration_s", "bytes", "tensor_bytes", "fields",
                                              "writer_active", "shard_write_s") if k in e}))
    times = sorted(r["duration_s"] for r in rows)
    total = sum(r["bytes"] for r in rows)
    if not total:
        raise ValueError("no checkpoint bytes transferred")
    return dict(ranks=rows, bytes=total, duration_s=times[-1], bytes_per_s=total / times[-1],
                tensor_bytes=sum(r["tensor_bytes"] for r in rows),
                min_s=times[0], p50_s=median(times), p95_s=times[math.ceil(.95 * len(times)) - 1],
                max_s=times[-1], slowest_rank=max(rows, key=lambda r: r["duration_s"])["rank"])


def attempt_evidence(run, events, config, number, physical, nodes, stopped):
    folder = run / "attempts" / str(number)
    expected = [nodes[r // 8] for r in physical[::8]]
    compare("attempt node order", expected, (folder / "nodelist.txt").read_text().splitlines())
    endpoint = read(folder / "rdzv/endpoint.json")
    compare("released TCPStore", endpoint, read(folder / "rdzv/released.json"))
    if not 0 < endpoint["port"] <= 65535:
        raise ValueError("invalid TCPStore port")
    for i in range(len(expected)):
        if (folder / f"nodes/{i}.cleanup").read_text().strip() not in ("removed", "absent"):
            raise ValueError("unverified container shutdown")
    ranks = list(range(len(physical)))
    compare("exit codes", {str(r): -9 if stopped else 0 for r in ranks},
            one(events, "exit_codes", number)["codes"])
    plan = fixed_plan(config, len(ranks), 2 if number else 0)
    for kind in ("placement", "runtime", "train_ready"):
        compare(kind, ranks, sorted(e["rank"] for e in events[kind] if e["attempt"] == number))
    layout = one(events, "placement", number, 0)
    for e in events["placement"]:
        if e["attempt"] == number:
            compare("static training layout", plan.digest, e["layout_hash"])
            compare("dense active ranks", ranks, e["active"])
            compare("dense workers", ranks, e["surviving"])
    return dict(layout, physical_ranks=physical), endpoint


def recovery(run, events, steps, rec, post, io):
    for kind in ("injection", "failure_detected"):
        record = one(events, kind, iteration=2, event_id=0)
        compare("kill target", [13], record["targets"])
    compare("physical exit", [13], [r["rank"] for r in events["victim"]])
    one(events, "victim", 0, 13, iteration=2, event_id=0)
    compare("injection count", 1, len(events["injection"]))
    compare("save duration", steps[1]["save_s"], io["save"]["duration_s"])
    for r in io["save"]["ranks"]:
        compare("rank save duration", r["duration_s"],
                one(events, "commit", 0, r["rank"], iteration=2)["save_s"])
    restored_steps = set()
    for r in io["load"]["ranks"]:
        restored = one(events, "restored", 1, r["logical_rank"], iteration=2)
        compare("effective tokens", steps[1]["effective_tokens"], restored["effective_tokens"])
        restored_steps.add(restored["rollback_steps"])
    if restored_steps != {0}:
        raise ValueError("unexpected rollback after step-2 checkpoint")
    # All of these processes run on the same physical head, including both controllers.
    def stamp(*args, **kwargs):
        return one(events, *args, **kwargs)["monotonic_ns"]

    committed = stamp("commit", 0, 0, iteration=2)
    start = stamp("fault_start", 0, 0, iteration=2)
    injected = stamp("injection")
    detected = stamp("failure_detected")
    stopped = stamp("exit_codes")
    launch = int((run / "attempts/1/nodes/launch_ns").read_text())
    comm = stamp("comm_start", 1, 0)
    model = stamp("model_start", 1, 0)
    loading = stamp("load_start", 1, 0)
    resumed = stamp("step_start", 1, 0, iteration=3)
    end = stamp("commit", 1, 0, iteration=3)
    if not committed <= start <= injected <= detected <= stopped <= launch <= comm <= model <= loading < resumed < end:
        raise ValueError("invalid cross-generation head timeline")
    wall = (end - start) / 1e9
    first = (end - resumed) / 1e9
    load = io["load"]["duration_s"]
    peak = steps[2]["peak_bytes"]
    if not peak or steps[2]["compute_s"] is not None or steps[3]["compute_s"] is None:
        raise ValueError("missing verified recovery step")
    # Rank-local load intervals can start at slightly different times. Do not
    # silently change the global maximum or add a barrier to make them coincide.
    residual = (launch - stopped + resumed - loading) / 1e9 - load
    rec.update(wall_s=wall, recovery_credit_steps=1, net_s=max(0., wall - post),
               detection_s=(detected - start) / 1e9, teardown_s=(stopped - detected) / 1e9,
               restart_init_s=(loading - launch) / 1e9, process_container_s=(comm - launch) / 1e9,
               comm_init_s=(model - comm) / 1e9, model_optimizer_s=(loading - model) / 1e9,
               load_s=load, recovery_step_s=first, warmup_s=max(0., first - post),
               first_ordinary_step_s=steps[3]["commit_interval_s"], post_t_s=post,
               recovery_peak_bytes=peak, unattributed_s=max(0., residual), overlap_s=max(0., -residual),
               phases_disjoint=residual >= 0, checkpoint_read_s=load, peer_fields=0,
               checkpoint_fields_read=sum(r["fields"] for r in io["load"]["ranks"]),
               decision_s=None, comm_rebuild_s=None, state_transfer_s=None, rollback_s=0.,
               rollback_steps=restored_steps.pop(), rollback_representative=False, no_active_target=False)


def verified(run, spec, result, events):
    config = _parse_train(read(run / "configs/train.json"))
    info = read(run / "launch.json")
    compare("SOFT contract", SOFT_COMMIT, info["soft_commit"])
    compare("train identity", info["config_id"], config.config_id)
    compare("workload", spec["contract"], info["contract"])
    compare("clean checkout", False, info["dirty"])
    nodes = info["ordered_nodes"]
    compare("nodes", config.world_size // 8, len(set(nodes)))
    mappings = [list(range(config.world_size))]
    if spec["faults"]:
        mappings.append(survivors(config))
    last = len(mappings) - 1
    layouts, endpoints = {}, []
    for i, physical in enumerate(mappings):
        layout, endpoint = attempt_evidence(run, events, config, i, physical, nodes, i < last)
        layouts[i] = layout
        endpoints.append(endpoint)
    if len({e["host"] for e in endpoints}) != 1:
        raise ValueError("head changed between attempts")
    compare("finished ranks", list(range(len(mappings[-1]))),
            sorted(e["rank"] for e in events["finished"]
                   if e["attempt"] == last and e["iteration"] == config.iterations))
    runtime = common_device_runtime([e["reference_runtime"] for e in events["runtime"]], spec["image"])
    budgets = []
    for i in layouts:
        workers = [e for e in events["runtime"] if e["attempt"] == i]
        capacity = min(e["reference_runtime"]["memory_bytes"] for e in workers)
        budget = qwen_memory_budget(capacity, int(spec["env"]["NU_PREALLOC_VRAM_GB"]),
                                    config.memory_budget_bytes)
        if any(e["local_rank"] != e["rank"] % 8 or not e["runtime"].get("hip")
               or e["memory_budget_bytes"] != budget for e in workers):
            raise ValueError("invalid runtime, device binding or memory budget")
        budgets.append(budget)
    evidence = dict(info["evidence_identity"], runtime=runtime)
    issues = result["issues"]
    steps = steps_from_commits(run, spec, events, layouts, evidence["sample_anchors"], issues)
    compare("terminal progress", config.iterations, len(steps))
    recs = []
    if last:
        active = mappings[-1]
        dp = len(active) // (config.tp * config.pp)
        recs.append(dict(event_id=0, iteration=2, inject_step=3, failed_ranks=[13], active_ranks=active,
                         idle_ranks=sorted(set(mappings[0]) - set(active) - {13}),
                         dp=dp, microbatches=config.batch_size // (dp * config.micro_batch_size)))
    stages = measured_stages(spec, steps, recs, events, issues)
    if issues:
        raise ValueError("invalid checkpoint training events")
    io = {}
    if last:
        space = one(events, "disk_space", 0, 0, iteration=2)
        if space["available_bytes"] - space["required_bytes"] < 200_000_000_000:
            raise ValueError("storage reserve violated")
        for i, op in enumerate(("save", "load")):
            rows = events["checkpoint_" + op]
            if any(r["attempt"] != i for r in rows):
                raise ValueError("unexpected I/O generation")
            io[op] = io_summary(rows, mappings[i], nodes, 2)
        compare("logical checkpoint bytes", space["tensor_bytes"], io["save"]["tensor_bytes"])
        for r in io["save"]["ranks"]:
            active = r["rank"] < config.tp * config.pp
            compare("replica 0 writer", active, r["writer_active"])
            compare("shard written", active, r["tensor_bytes"] > 0 and r["fields"] > 0)
        if any(not r["fields"] or not r["tensor_bytes"] for r in io["load"]["ranks"]):
            raise ValueError("missing installed checkpoint fields")
        recovery(run, events, steps, recs[0], stages[-1]["t_s"], io)
    elif any(events[k] for k in ("checkpoint_save", "checkpoint_load", "injection", "victim", "disk_space")):
        raise ValueError("no_fault must not save or restart")
    begin = one(events, "controller_start")["monotonic_ns"]
    ready = one(events, "observed_train_ready")["monotonic_ns"]
    done = one(events, "observed_last_commit", last)["monotonic_ns"]
    end = one(events, "exit_codes", last)["monotonic_ns"]
    if not begin <= ready < done <= end:
        raise ValueError("invalid launch lifecycle")
    result.update(status="ok", ports=[e["port"] for e in endpoints], endpoints=endpoints, layouts=list(layouts.values()),
                  steps=steps, stages=stages, recoveries=recs, evidence_identity=evidence,
                  memory_budget_bytes=min(budgets), attempt_memory_budget_bytes=budgets, progress_highwater=len(steps),
                  checkpoint_save_count=last, checkpoint_save_total_s=stages[0]["save_s"] or 0.,
                  checkpoint_io=io, elapsed_s=(end - begin) / 1e9,
                  lifecycle=dict(init_s=(ready - begin) / 1e9, teardown_s=(end - done) / 1e9,
                                 source="retained head, controller monotonic clock"))


def export_restart(run, spec):
    info = read(run / "launch.json")
    outcome = read(run / "status.json")
    events, issues = defaultdict(list), []
    for i in range(1 + len(spec["faults"])):
        workers = None
        if outcome["status"] == "finished":
            workers = len(survivors(_parse_train(read(run / "configs/train.json")))) if i else spec["world_size"]
        for kind, group in events_by_kind(run, spec["faults"], issues, i, workers).items():
            if any(e["generation"] != i for e in group):
                issues.append(f"incorrect generation in attempt {i}")
            events[kind].extend(group)
    result = {k: spec[k] for k in ("schema_version", "method", "runtime", "world_size", "contract",
              "mode", "repeat_id", "case_id", "model_name", "initial_layer_ranges", "workload_id",
              "checkpoint_interval")}
    result.update(producer="resihp", kind="atomic", run_id=run.name, source_run=str(run),
                  resihp_commit=info["commit"], soft_commit=info["soft_commit"], dirty=info["dirty"],
                  config_id=info["config_id"], optimizer_schedule=info["optimizer_schedule"],
                  parallel_identity=read(run / "manifest.json")["parallel_identity"],
                  fault_steps=[f["inject_step"] for f in spec["faults"]], launch_status=outcome,
                  checkpoint_cost_source=f"{spec['world_size']}g/ckpt_restart-8b-single_gpu-r0 step 2",
                  observed_checkpoint_interval=None, membership=dict(method="os_process_exit",
                      agent_poll_s=POLL_SECONDS, controller_poll_s=POLL_SECONDS, exit_confirmations=1),
                  gradient_sync=dict(accumulation="fp32", method="blocking all_reduce by logical slice",
                                     overlap_backward=False),
                  timing_source="retained head monotonic clock from fault request to commit, max local I/O durations",
                  status="incomplete", steps=[], recoveries=[], stages=[], issues=issues, errors=events["error"],
                  lifecycle=dict(init_s=None, teardown_s=None, source=None), progress_highwater=0,
                  evidence_identity=info["evidence_identity"])
    if outcome["status"] != "finished" or events["error"]:
        statuses = {e["status"] for e in events["error"]} | {outcome["status"]}
        result["status"] = next((s for s in ("oom", "blocked") if s in statuses), "failed")
        for error in events["error"]:
            if error["status"] == "oom":
                result["error_evidence"] = dict(device=error["rank"], stage=error["phase"],
                    log=str(run / f"attempts/{error['attempt']}/events/rank-{error['rank']}.jsonl"))
    else:
        try:
            verified(run, spec, result, events)
        except (KeyError, ValueError, IndexError, TypeError, OSError) as exc:
            issues.append(str(exc))
    return write_measurements(run, result, result["steps"], events)
