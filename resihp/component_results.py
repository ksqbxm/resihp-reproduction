"""Recompute measured costs on CPU. No projections, cache reads or device imports."""

import math
import re
from statistics import mean, median, pstdev

from . import component_contract as cc
from .ckpt_io import M2_CHECKPOINT_BYTES, M2_MIN_FREE, RESERVE_BYTES
from .ckpt_measurements import io_summary
from .component_clock import PHASES
from .component_layout import layout_fields
from .eval import compare, digest, read, write
from .sample_cache import committed_batch, file_hash, verify_source_batches


def require(condition, message):
    if not condition:
        raise ValueError(message)


def window(steps, gbs):
    times = [step["duration_s"] for step in steps]
    mid, average, std = median(times), mean(times), pstdev(times)
    return dict(n=len(times), iterations=[s["iteration"] for s in steps], median_s=mid, mean_s=average,
                std_s=std, cv=std / average, samples_per_s=gbs / mid, window_samples_per_s=gbs / average)


def verified_steps(raw, initial, size, tokens):
    """Require all physical work, but count each batch and each final TP contribution once."""
    stage = raw["stage"]
    contract, evidence = raw["contract"], raw["evidence"]
    gbs, tp, decay = contract["gbs"], contract["tp"], contract["lr_decay_iters"]
    lr, minimum = contract["optimizer"]["lr"], contract["optimizer"]["min_lr"]
    width = tp * contract["pp"]
    per_dp = gbs // (size // width)
    cycle, batches = evidence["sample_cycle_size"], evidence["batch_sha256"]
    require(cycle == cc.SAMPLE_COUNT == len(batches) * cc.EXPORT_GBS, "wrong source batch count")
    compare("committed steps", list(range(initial + 1, cc.STAGES[stage][1] + 1)),
            [s["iteration"] for s in raw["steps"]])
    result, last = [], {}
    for step in raw["steps"]:
        i, workers = step["iteration"], step["workers"]
        compare("logical workers", list(range(size)), [w["rank"] for w in workers])
        rows = committed_batch([row for w in workers for row in w["samples"]], i, gbs,
                               contract["seq_length"], cycle_size=cycle)
        verify_source_batches(rows, i, batches)
        count = sum(r[1] for r in rows)
        require(count > 0, "empty batch")
        tokens += count
        if i == 1:
            compare("first eight sample anchors", raw["evidence"]["sample_anchors"],
                    {str(k): h for k, _, h in rows[:8]})
        expected_lr = minimum + (lr - minimum) / 2 * (1 + math.cos(math.pi * min(i - 1, decay) / decay))
        saving = stage == "m2" and i >= 4
        for w in workers:
            r = w["rank"]
            start = gbs * (i - 1) + (r // width) * per_dp
            ids = [j % cycle for j in range(start, start + per_dp)] if r % width == 0 else []
            compare("input TP leader rows", ids, [s[0] for s in w["samples"]])
            require(w["consumed_samples"] == gbs*i and w["effective_tokens"] == tokens
                    and w["optimizer_step"] == i and math.isclose(w["lr"], expected_lr, rel_tol=1e-10),
                    f"wrong sample count, optimizer step or LR at {i} rank {r}")
            require(last.get(r, 0) < w["start_ns"] < w["end_ns"] and w["peak_bytes"] > 0
                    and 0 < w["compute_only_s"] <= (w["end_ns"] - w["start_ns"])/1e9,
                    f"invalid timing or peak at {i} rank {r}")
            require(w["checkpoint_saved"] is saving and (w["save_s"] > 0 if saving else w["save_s"] == 0),
                    "unexpected save")
            if r % width >= width - tp:
                require(w["loss"] is not None and math.isfinite(w["loss"]), "missing final-stage loss")
            else:
                require(w["loss"] is None, "unexpected loss before final stage")
        head = workers[0]
        begin = last.get(0, head["start_ns"])
        elapsed = (head["end_ns"] - begin) / 1e9
        result.append(dict(iteration=i, start_ns=head["start_ns"], end_ns=head["end_ns"],
                           interval_start_ns=begin, duration_s=elapsed, samples_per_s=gbs/elapsed,
                           train_step_s=(head["end_ns"] - head["start_ns"])/1e9,
                           lr=head["lr"], consumed_samples=gbs*i, effective_tokens=tokens,
                           loss=sum(w["loss"] for w in workers[width-tp::width]), samples_sha256=digest(rows),
                           peak_bytes_by_rank=[w["peak_bytes"] for w in workers]))
        last = {w["rank"]: w["end_ns"] for w in workers}
    return result


def io_details(records, attempt, hosts, step, contract, *, saving=False):
    width = contract["tp"] * contract["pp"]
    result = io_summary(records, attempt["physical"], hosts, step)
    for row, e in zip(result["ranks"], sorted(records, key=lambda x: x["rank"])):
        r = e["rank"]
        require(e["duration_s"] == (e["end_ns"] - e["start_ns"])/1e9
                and e["bytes"] == e["tensor_bytes"] + e["index_bytes"], "invalid per-rank I/O")
        row.update(start_ns=e["start_ns"], end_ns=e["end_ns"], index_bytes=e["index_bytes"],
                   bytes_per_s=e["bytes"]/e["duration_s"])
        if saving:
            active = r < width
            require(e["writer_active"] is active and e["blocking_s"] == e["duration_s"]
                    and (e["index_bytes"] > 0) == (r == 0)
                    and (e["tensor_bytes"] > 0) == active, "invalid DP writer")
            if active:
                require(e["start_ns"] < e["shard_end_ns"] <= e["end_ns"], "bad shard time")
            row.update(blocking_s=e["blocking_s"], shard_end_ns=e["shard_end_ns"])
            if not r:
                require(e["shard_end_ns"] < e["published_ns"] <= e["end_ns"]
                        and e["published_unix_ns"] > 0, "bad index publication")
                result.update(published_ns=e["published_ns"], published_unix_ns=e["published_unix_ns"],
                              publish_from_start_s=(e["published_ns"]-e["start_ns"])/1e9)
        else:
            require(e["fields"] > 0 and e["index_bytes"] > 0 and e["tensor_bytes"] > 0
                    and e["start_unix_ns"] > 0,
                    "empty checkpoint load")
            row["start_unix_ns"] = e["start_unix_ns"]
    if not saving:
        # Each DP copy reads its own TP slices plus all TP-replicated norms.
        model = contract["model"]
        norm_elements = model["hidden"] + model["layers"] * 2 * (model["hidden"] + model["kv"])
        per_replica = 206_848_051_200 + norm_elements * (contract["tp"] - 1) * 14
        for start in range(0, len(records), width):
            compare("14B load bytes per replica", per_replica,
                    sum(r["tensor_bytes"] for r in result["ranks"][start:start+width]))
    result.update(step=step, effective_gb_s=result["bytes_per_s"]/1e9,
                  effective_gib_s=result["bytes_per_s"]/2**30)
    return result


def saves(raw):
    store = raw["storage"]
    expected = [4, 5, 6] if raw["stage"] == "m2" else []
    compare("disk checks", expected, [r["iteration"] for r in store["disk"]])
    compare("retired slots", expected[:-1], [r["step"] for r in store["cleanup"]])
    compare("saved steps", expected, sorted({e["step"] for e in store["saves"]}))
    attempt = raw["attempts"][0]
    results = []
    for step, space in zip(expected, store["disk"]):
        require(space["available_bytes"] >= M2_MIN_FREE and space["df_h"]
                and space["required_bytes"] == M2_CHECKPOINT_BYTES
                and space["available_bytes"] - space["required_bytes"] == space["remaining_bytes"]
                and space["remaining_bytes"] >= RESERVE_BYTES, "disk reserve violated")
        group = [e for e in store["saves"] if e["step"] == step]
        report = io_details(group, attempt, attempt["nodes"], step, raw["contract"], saving=True)
        compare("step blocking times", [w["save_s"] for w in raw["steps"][step-1]["workers"]],
                [r["blocking_s"] for r in report["ranks"]])
        require(report["tensor_bytes"] == space["tensor_bytes"] == 206_848_051_200
                and report["bytes"] <= space["required_bytes"], "wrong 14B checkpoint size")
        report.update(save_s=report["max_s"], total_write_s=report["max_s"],
                      blocking_s=max(r["blocking_s"] for r in report["ranks"]),
                      disk_space=space, retained=step == 6)
        if step == 6:
            require(re.fullmatch("[0-9a-f]{64}", store["index_sha256"]), "missing M2 index digest")
            report["index_sha256"] = store["index_sha256"]
        else:
            cleanup = store["cleanup"][step-4]
            require(cleanup["start_ns"] >= report["ranks"][0]["end_ns"]
                    and cleanup["duration_s"] == (cleanup["end_ns"] - cleanup["start_ns"])/1e9
                    and cleanup["duration_s"] > 0 and cleanup["bytes"] == report["bytes"]
                    and cleanup["files"] == 33, "invalid M2 retirement proof")
            report["cleanup"] = cleanup
        results.append(report)
    return results


def restart(raw, steps):
    clock = raw["clock"]
    timeline = clock["stages_ns"]
    event = cc.routes()
    fault = event["paths"]["A-11"][0]
    compare("frozen sequence", event["sha256"]["A-11.json"], raw["sequence_sha256"])
    first = raw["attempts"][0]
    require(raw["sequence"] == "A-11.json" and raw["offset"] == fault["offset"]
            and raw["fault_rank"] == clock["fault_rank"] == first["agent"]["rank"] == 34
            and first["agent"]["code"] == clock["exit_code"] == -9
            and first["nodes"][4] == clock["host"] and clock["clock_id"], "wrong fault or timebase")
    compare("victim timebase", clock["clock_id"], first["agent"]["clock_id"])
    for name in PHASES[:3]:
        compare("agent timestamps", first["agent"][name], timeline[name])
        compare("local timestamps", clock["sources_ns"][name], timeline[name])
    require(set(PHASES) == set(timeline) == set(clock["sources_ns"])
            and all(type(t[k]) is int and t[k] > 0 for t in (timeline, clock["sources_ns"]) for k in PHASES)
            and all(timeline[a] < timeline[b] for a,b in zip(PHASES, PHASES[1:])),
            "non-monotonic or incomplete recovery timeline")
    names = ["detection", "notification", "cleanup", "process_launch", "world_init",
             "groups_init", "model_optimizer_init", "load", "ready_after_load"]
    for i in range(7, 15):
        names.append(f"step_{i}")
        if i < 14:
            names.append(f"between_{i}_{i+1}")
    spans = {key: timeline[end]-timeline[start] for key, start, end in zip(names, PHASES[1:], PHASES[2:])}
    total = timeline["commit_14"] - timeline["injected"]
    compare("additive wall-clock decomposition", total, sum(spans.values()))
    reference = raw["reference_step_s"]
    actual = (timeline["injected"]-timeline["target_start"])/1e9
    require(0 < actual < reference and timeline["injected"]-timeline["target_start"]
            >= round(reference*fault["offset"]*1e9), "injection outside reference step")
    steady = window(steps[3:], raw["contract"]["gbs"])
    warmup = [dict(iteration=s["iteration"], duration_s=s["duration_s"],
                   excess_s=s["duration_s"]-steady["median_s"]) for s in steps[:3]]
    return dict(clock=clock, phase_ns=spans, phases_s={k: v/1e9 for k,v in spans.items()},
                wall_s=total/1e9, detection_s=spans["detection"]/1e9, cleanup_s=spans["cleanup"]/1e9,
                restart_init_s=sum(spans[k] for k in names[3:7])/1e9,
                time_to_first_commit_s=(timeline["commit_7"]-timeline["injected"])/1e9,
                fault_rank=34, sequence="A-11.json", sequence_sha256=raw["sequence_sha256"],
                reference_step_s=reference, target_fraction=fault["offset"], actual_fraction=actual/reference,
                offset_error_s=actual-fault["offset"]*reference, steady=steady, warmup=warmup,
                same_node_replacement=raw["stage"] == "m3a", checkpoint_path=raw["checkpoint_path"])


def audit(raw):
    """Validate the portable measurements and derive a stage without the cluster cache."""
    stage = raw["stage"]
    dp, end = cc.STAGES[stage]
    m3 = stage in ("m3a", "m3b")
    require(raw["schema_version"] == 2 and re.fullmatch("[0-9a-f]{40}", raw["commit"])
            and raw["source_run"] and str(raw["jobid"]).isdecimal(), "invalid provenance")
    compare("frozen contract", cc.contract(), raw["contract"])
    contract = raw["contract"]
    gbs, width = contract["gbs"], contract["tp"] * contract["pp"]
    compare("training fingerprint", cc.identity(raw["contract"], raw["evidence"]), raw["config_id"])
    compare("generation count", 1 + int(m3), len(raw["attempts"]))
    hosts = raw["attempts"][0]["nodes"]
    require(len(hosts) == len(set(hosts)) == 4*dp, "invalid training node count")
    attempts, loads, tokens = [], [], set()
    for n, a in enumerate(raw["attempts"]):
        physical = list(range(dp*width))
        if stage == "m3b" and n:
            physical = [r for r in physical if r//8 != 4][:128]
        compare("physical placement", physical, a["physical"])
        compare("node placement", [hosts[r//8] for r in physical[::8]], a["nodes"])
        size = len(physical)
        codes = a["codes"]
        require(set(codes) == set(map(str, range(size))) and all(type(v) is int for v in codes.values()),
                "incomplete worker exits")
        if m3 and not n:
            require(codes["34"] == -9 and all(codes.values()), "generation did not fully stop")
        else:
            require(not any(codes.values()), "abnormal worker termination")
        endpoint = a["endpoint"]
        require(endpoint.get("transport") == "tcp" and endpoint["agents"] == len(a["nodes"])
                and 0 < endpoint["bootstrap_port"] <= 65535 and 0 <= endpoint["exchange_s"] <= 120,
                "incomplete TCP bootstrap evidence")
        require(0 < endpoint["port"] <= 65535 and a["runtime"]["hip"]
                and a["runtime"]["image"] == raw["contract"]["image"] and a["budget_bytes"] > 0,
                "missing launch evidence")
        compare("initial cursor", 6 if m3 else 0, a["initial_step"])
        if m3:
            compare("restore coverage", list(range(size)), sorted(r["rank"] for r in a["restored"]))
            for r in a["restored"]:
                require(r["iteration"] == 6 and r["rollback_steps"] == 0 and r["effective_tokens"] > 0,
                        "invalid restored progress")
                tokens.add(r["effective_tokens"])
            loads.append(io_details(a["loads"], a, hosts, 6, contract))
        elif a["loads"] or a["restored"]:
            raise ValueError("unplanned checkpoint load")
        live_dp = size // width
        attempts.append(dict(nodes=a["nodes"], dp=live_dp, microbatches=gbs//(live_dp * contract["mbs"]),
                             physical_ranks=physical, endpoint=a["endpoint"], runtime=a["runtime"],
                             memory_budget_bytes=a["budget_bytes"], **layout_fields(live_dp)))
    require(len(tokens) == int(m3), "disagreement on restored tokens")
    initial = 6 if m3 else 0
    steps = verified_steps(raw, initial, size, next(iter(tokens), 0))
    summary = dict(stage=stage, attempts=attempts, steps=steps, completed_updates=end-initial,
                   new_samples=(end-initial)*gbs, consumed_samples=end*gbs,
                   peak_bytes_by_rank=[max(col) for col in zip(*(s["peak_bytes_by_rank"] for s in steps))])
    saves_measured = saves(raw)
    if m3:
        summary.update(restart(raw, steps), preload=loads[0], load=loads[1],
                       load_s=loads[1]["duration_s"], initial_effective_tokens=next(iter(tokens)))
    elif stage == "m2":
        summary.update(saves=saves_measured)
    else:
        windows = {f"all_{end}": window(steps, gbs), "steady": window(steps[3:], gbs)}
        if stage == "m1":
            windows["from_2"] = window(steps[1:], gbs)
            summary["t0_all_20_s"] = windows["all_20"]["median_s"]
        summary.update(windows=windows, t0_s=windows["steady"]["median_s"])
    return summary


def export(run):
    from .component_measurements import collect
    raw = collect(run)
    # Show the writer's actual pre-save checks after the step drains, outside training.
    for space in raw["storage"]["disk"]:
        print(f"[m2 step={space['iteration']}] minimum_free_bytes={space['minimum_free_bytes']} "
              f"available_bytes={space['available_bytes']}", flush=True)
    audit(raw)
    # Metadata only. Never include model shards or raw launcher logs in a result.
    write(run / "measurements/measurements.json", raw)


def attribute_load(summary, m2):
    saved = m2["saves"][-1]
    writers = sorted({r["node"] for r in saved["ranks"] if r["writer_active"]})
    preloaded = set(summary["attempts"][0]["nodes"])
    for kind in ("preload", "load"):
        io = summary[kind]
        for r in io["ranks"]:
            require(r["index_bytes"] == saved["ranks"][0]["index_bytes"],
                    "read index size differs from M2")
            r.update(node_wrote_checkpoint=r["node"] in writers,
                     node_preloaded=kind == "load" and r["node"] in preloaded,
                     approximate_age_s=(r["start_unix_ns"]-saved["published_unix_ns"])/1e9)
        io["logical_bytes_per_s"] = saved["tensor_bytes"]/io["duration_s"]
        io["by_writer_node"] = {}
        for active, key in ((True, "writer"), (False, "non_writer")):
            rows = [r for r in io["ranks"] if r["node_wrote_checkpoint"] == active]
            times = [r["duration_s"] for r in rows]
            io["by_writer_node"][key] = dict(count=len(rows), bytes=sum(r["bytes"] for r in rows),
                median_s=median(times) if times else None, min_s=min(times, default=None), max_s=max(times, default=None))
    return dict(writer_nodes=writers, preloaded_nodes=sorted(preloaded))


def assemble(root):
    from .component_run import check_routes, check_source_commit, measurement
    raw, summaries, sources = {}, {}, {}
    for stage in ("m5", *cc.STAGES):
        path = measurement(root, stage)
        data = read(path)
        compare("stage", stage, data["stage"])
        sources[stage] = dict(file=path.relative_to(root).as_posix(), sha256=file_hash(path),
                              run=data.get("source_run", "CPU"), commit=data["commit"])
        if stage == "m5":
            routes = data
            continue
        raw[stage] = data
        summaries[stage] = audit(data)
    base, m2 = summaries["m1"], summaries["m2"]
    commit = raw["m2"]["commit"]
    config_id = raw["m1"]["config_id"]
    check_routes(routes, commit)
    all_samples = {s["iteration"]: s["samples_sha256"] for s in base["steps"]}
    for stage, data in raw.items():
        check_source_commit(stage, commit, data["commit"])
        compare("same training identity", config_id, data["config_id"])
        for step in summaries[stage]["steps"]:
            compare("same global sample order", all_samples[step["iteration"]], step["samples_sha256"])
    effects = {}
    for stage in ("m3a", "m3b"):
        s = summaries[stage]
        compare("M3 reference interval", base["windows"]["steady"]["median_s"], s["reference_step_s"])
        compare("M2 restored tokens", m2["steps"][-1]["effective_tokens"], s["initial_effective_tokens"])
        compare("M3 dependencies", {n: sources[n]["sha256"] for n in ("m1","m2")}, raw[stage]["sources"])
        compare("M2 snapshot", raw["m2"]["source_run"] + "/checkpoints/iter_0000006/index.json",
                s["checkpoint_path"])
        effects[stage] = attribute_load(s, m2)
    return dict(schema_version=2, method="ckpt_restart", runtime="resihp",
                provenance=dict(commit=commit, sources=sources, soft_commit=cc.SOFT_COMMIT,
                                faults_sha256=routes["sha256"], evidence=raw["m1"]["evidence"]),
                training_contract=cc.contract(), training_fingerprint=config_id,
                baseline=base, checkpoint_saves=m2["saves"], checkpoint_training=m2["steps"],
                checkpoint_attempt=m2["attempts"][0],
                restarts={k:summaries[k] for k in ("m3a","m3b")},
                cache_effects=dict(stages=effects, note="两个变体复用 M2 最近写出的 checkpoint，且故障前已预读。"
                                   "节点页缓存或共享文件系统缓存可能使加载偏快，偏差对 checkpoint 基线有利。"
                                   "有效带宽按累计应用读取字节计，不能代表底层物理流量。"),
                scaled_training={k:summaries[k] for k in ("m4dp4","m4dp2","m4dp1")},
                shrink_paths=routes["paths"], validation=dict(status="ok", events=114, stages=8))
