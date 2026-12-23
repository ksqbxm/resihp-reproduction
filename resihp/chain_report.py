"""Reduce chain evidence offline, using SOFT's commit clock and recovery credit."""

import csv
import hashlib
import json
import math
import statistics
import tarfile
from collections import defaultdict
from pathlib import Path

from .chain_contract import events, rank_mapping, resolve_fault, stream_bytes
from .placement_metrics import replica_changes
from .recovery_timing import HARNESS, totals
from .sample_cache import verify_batch


PHASES = ("detect_s", "abort_s", "decide_s", "world_rebuild_s", "group_build_s",
          "state_transfer_s", "barrier_s", "recovery_step_wall_s")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _reconcile(timing, mark, end, phases):
    """Check contiguous intervals against independent signal and commit timestamps."""
    wall = end - mark["injection_s"]
    if "breakdown_s" not in timing and "resume_setup_s" not in timing:
        return {}  # Historical ResiHP and SOFT evidence has only the eight parents.
    parts = timing["breakdown_s"]
    phases["resume_setup_s"] = timing["resume_setup_s"]
    for name, value in totals(parts).items():
        _check(abs(value - phases[name]) <= 1e-6, f"recovery children disagree with {name}")
    _check(abs(end - timing["recovery_end_s"]) <= 1e-6
           and abs(end - timing["recovery_start_s"] - phases["recovery_step_wall_s"]) <= 1e-6
           and abs(mark["exit_ready_s"] - mark["injection_s"] - parts["prefix_drain"]) <= 1e-6
           and abs(wall - math.fsum(parts.values())) <= 1e-6
           and abs(wall - math.fsum(phases.values())) <= 1e-6, "recovery clock does not close")
    local = math.fsum(parts[key] for key in HARNESS)
    controller_log = timing["controller_log_s"]
    _check(0 <= controller_log <= parts["injection_wait"] + 1e-6, "controller log outside release wait")
    return dict(breakdown_s=parts, harness_local_s=local, injection_wait_s=parts["injection_wait"],
                controller_log_s=controller_log, wall_excluding_local_harness_s=wall-local)


def _windows(steps, gbs):
    times = [s["duration_s"] for s in steps]
    result = {"raw_steps_s": times}
    for name, skip in (("all", 0), ("from_2", 1), ("from_4", 3)):
        window = times[skip:]
        median = statistics.median(window)
        result[name] = dict(n=len(window), median_s=median, samples_per_s=gbs / median,
                            cv=statistics.pstdev(window) / statistics.mean(window))
    return result


def _cost(steps, gbs, injection):
    _check(6 <= len(steps) <= 9, "expected 6..9 committed steps per fault")
    for stop in range(6, 10):
        _check(stop <= len(steps), "missing CV extension")
        windows = _windows(steps[:stop], gbs)
        cv = windows["from_4"]["cv"]
        if cv <= .03:
            break
    _check(stop == len(steps), "unnecessary CV extension")
    tk = windows["from_4"]["median_s"]
    wall = steps[0]["end_s"] - injection
    credit = steps[0]["samples"]
    q = gbs / tk
    base = max(0., wall - credit / q)
    after = windows["raw_steps_s"][1:3]
    excess = [max(0., t - tk) for t in after]
    return dict(windows=windows, t_k=windows["raw_steps_s"][3:], observed_step_s=tk,
                cv_extended=stop > 6, high_cv=cv > .03, G_rec=credit, Q_post=q, R_wall_s=wall,
                R_eq_base_s=base, aftershock_s=after, aftershock_excess_s=excess,
                R_eq_s=base + sum(excess))


def _peaks(groups, idle_groups):
    by_rank = {}

    def include(rows):
        for group in rows:
            for rank, row in group.items():
                peak = by_rank.setdefault(str(rank), dict(allocated_bytes=0, reserved_bytes=0))
                for key in peak:
                    peak[key] = max(peak[key], row["peak_" + key])

    include(groups)
    result = dict(by_rank=by_rank)
    for field in ("allocated", "reserved"):
        key = field + "_bytes"
        rank = max(sorted(by_rank, key=int), key=lambda r: by_rank[r][key])
        result[field + "_rank"] = int(rank)
        result["max_" + key] = by_rank[rank][key]
    # SOFT's aggregate peaks cover committing ranks. Preserve idle measurements separately by rank.
    include(idle_groups)
    return result


def _placement(layout, layers, gbs):
    """Translate the verified v2 replica order into global MBS=1 offsets."""
    stages, inputs, ids = [], {}, set()
    cursor = 0
    _check(layout["version"] == 2, "expected v2 layout")
    for replica in layout["replicas"]:
        rid, count = replica["replica_id"], replica["num_microbatches"]
        _check(rid not in ids and count > 0, "invalid replica allocation")
        ids.add(rid)
        end = 0
        for stage in replica["stages"]:
            lo, hi = stage["layers"]
            _check(lo == end < hi and stage["tp_size"] == len(stage["ranks"]) > 0, "invalid PP or TP")
            if lo == 0:
                inputs[str(stage["ranks"][0])] = range(cursor, cursor + count)
            stages.append(dict(replica_id=rid, layer_range=[lo, hi], tp_members=stage["ranks"],
                               tp_degree=stage["tp_size"]))
            end = hi
        _check(end == layers, "incomplete layer coverage")
        cursor += count
    _check(cursor == gbs, "incomplete global batch")
    return dict(stages=stages, input_batches=inputs)


def _step(i, group, layout, mapping, gbs, hashes, clock, recovery, vocab, capacity=None, previous_tokens=0):
    _check(group.keys() == {r for r, loc in enumerate(mapping) if loc is not None},
           f"wrong commit membership at step {i}")
    samples, losses = [], {}
    for replica in layout["replicas"]:
        leader = replica["stages"][0]["ranks"][0]
        for stage in replica["stages"]:
            for rank in stage["ranks"]:
                row = group[rank]
                _check(row["rank_location"] == mapping[rank] and row["padded_vocab_size"] == vocab
                       and row["consumed_samples"] == i * gbs and row["recovery"] == recovery
                       and not row["skipped"], f"invalid commit at step {i}, rank {rank}")
                if capacity is not None:
                    _check(0 < row["peak_allocated_bytes"] <= row["peak_reserved_bytes"] <= capacity[str(rank)],
                           f"invalid memory peak at step {i}, rank {rank}")
                _check(len(row["samples"]) == (replica["num_microbatches"] if rank == leader else 0),
                       f"wrong input witness count at step {i}, rank {rank}")
                samples.extend(row["samples"])
                if row["loss"] is not None:
                    losses[str(rank)] = row["loss"]
    primary = group[clock]
    start, end = primary["interval_start_s"], primary["interval_end_s"]
    duration = primary["commit_interval_s"]
    _check(math.isfinite(duration) and duration > 0 and math.isclose(end - start, duration, abs_tol=1e-6),
           f"invalid commit interval at step {i}")
    checksum = verify_batch(samples, i, gbs, hashes)
    step = dict(iteration=i, start_s=start, end_s=end, duration_s=duration, samples=gbs,
                sample_start=(i - 1) * gbs, cache_start=(i - 1) * gbs % 192000,
                batch_sha256=checksum, batch_verified=True)
    _check(losses and all(map(math.isfinite, losses.values())), f"missing or nonfinite loss at step {i}")
    loss_rank = min(map(int, losses))
    step.update(loss=losses[str(loss_rank)], loss_rank=loss_rank,
                loss_by_rank=losses, loss_agrees=len(set(losses.values())) == 1)
    if "adam_step" in primary:
        tokens = previous_tokens + sum(sample[1] for sample in samples)
        _check(all(row["adam_step"] == i and row["effective_tokens"] == tokens
                   and row["batch_verified"] and row["batch_sha256"] == checksum
                   and row["sample_start"] == (i - 1) * gbs for row in group.values()),
               f"invalid Adam, tokens or batch evidence at step {i}")
        step.update(adam_step=i, effective_tokens=tokens)
    return step


def _read(lines, clock):
    commits, clocks, capacities = defaultdict(dict), {}, {}
    idle_memory = defaultdict(dict)
    waits = defaultdict(dict)
    marks, timings, layouts, verified, memory = {}, {}, {}, {}, {}
    keyed = {"chain_fault": marks, "chain_recovery": timings, "chain_layout": layouts, "memory_plan": memory}
    for line in lines:
        row = json.loads(line)
        rank, event = row["rank"], row["event"]
        _check(row["attempt"] == 0 and row["clock_id"] and clocks.setdefault(rank, row["clock_id"]) == row["clock_id"],
               "attempt or rank clock changed")
        if event == "error":
            raise ValueError(f"rank {rank} {row.get('status', '')} {row.get('message', row.get('error_type'))}")
        if event in ("commit", "idle_memory"):
            group = (commits if event == "commit" else idle_memory)[row["iteration"]]
            _check(rank not in group, f"duplicate {event}")
            group[rank] = row
        elif event == "runtime":
            _check(str(rank) not in capacities, "duplicate runtime record")
            _check(row["memory_bytes"] is not None or row.get("runtime", {}).get("device") == "cpu",
                   "missing device memory capacity")
            capacities[str(rank)] = row["memory_bytes"]
        elif event == "recovery_diagnostic_span" and row["name"] == "donor_grad_sync":
            group = waits[row["iteration"]]
            _check(rank not in group and row["gpu_wait_ms"] >= 0, "invalid donor timing")
            group[rank] = row["gpu_wait_ms"] / 1000
        elif rank == clock and event == "chain_t0_verified":
            _check(not verified, "duplicate T0 verification")
            verified = row
        elif rank == clock and event in keyed:
            k = row["fault_index"]
            _check(k not in keyed[event], f"duplicate {event} at fault {k}")
            keyed[event][k] = row
    return commits, clocks, capacities, marks, timings, layouts, verified, waits, memory, idle_memory


def _reduce(out, spec, receipt, lines, soft_table=None):
    case, world, gbs = spec["case_id"], spec["world_size"], spec["gbs"]
    planned = events(case, world_size=world) if soft_table is None else soft_table["events"]
    clock = 0 if soft_table is None else min(soft_table["events"][-1]["active_ranks"])
    layers = spec["model"]["layers"]
    layout = spec["initial_layout"]
    placement = _placement(layout, layers, gbs)
    mapping = rank_mapping(layout, world)
    alive = active = set(range(world))
    _check(None not in mapping and len(mapping) == world, "incomplete initial placement")
    vocab = spec["contract"]["padded_vocab_size"]
    out.update(schema_version=1, system="resihp" if soft_table is None else "soft", sequence_id=case,
               world_size=world, initial_layout=layout, rank_mapping=mapping, model=spec["model"],
               budget_gib=spec["budget_gib"], mtti_s=spec["mtti_s"], planned_faults=len(planned),
               gbs=gbs, padded_vocab_size=vocab, sample_cycle=192000, clock_rank=clock,
               cache_sha256=receipt["cache_sha256"])
    if "injection" in spec:
        out["fault_injection"] = spec["injection"]
    for key in ("config_id", "workload_id", "execution_contract_digest", "soft_commit",
                "sequence_sha256", "calibration_sha256", "recovery_limit_gib", "overlap_grad_reduce",
                "stream_source", "fault_stream_version", "model_name"):
        if key in spec:
            out[key] = spec[key]
    _check(spec.get("cache_sha256", receipt["cache_sha256"]) == receipt["cache_sha256"],
           "receipt does not match signed cache")
    commits, clocks, capacity, marks, timings, layouts, verified, waits, memory, idle_memory = _read(lines, clock)
    if soft_table is not None:
        layouts = {e["fault_index"]: e for e in soft_table["events"]}
    out.update(clock_id=clocks[clock], capacity_bytes=capacity)
    _check(len(receipt["cache_sha256"]) == 64 and capacity.keys() == set(map(str, active)),
           "missing runtime capacity or sample receipt")
    cpu = all(size is None for size in capacity.values())
    steps = out["steps"]

    def collect(begin, end, recovering):
        for i in range(begin, end):
            step = _step(i, commits[i], layout, mapping, gbs, receipt["batch_sha256"], clock,
                         recovering and i == begin, vocab, None if cpu else capacity,
                         steps[-1].get("effective_tokens", 0) if steps else 0)
            if soft_table is None:
                lr = commits[i][clock]["learning_rate"]
                _check(math.isfinite(lr) and lr > 0 and all(
                    row["active_count"] == len(active) and row["idle_count"] == len(alive-active)
                    and row["learning_rate"] == lr for row in commits[i].values()),
                    f"invalid learning rate or rank counts at step {i}")
                step.update(learning_rate=lr, active_count=len(active), idle_count=len(alive-active))
                if not cpu:
                    _check(idle_memory[i].keys() == alive-active and all(
                        0 <= row["peak_allocated_bytes"] <= row["peak_reserved_bytes"] <= capacity[str(rank)]
                        for rank, row in idle_memory[i].items()), f"invalid idle memory at step {i}")
            _check(not steps or steps[-1]["end_s"] == step["start_s"], f"clock gap at step {i}")
            steps.append(step)
        return steps[begin-1:end-1]

    def peak(begin, end):
        if cpu:
            return dict(by_rank={}, max_allocated_bytes=None, max_reserved_bytes=None,
                        allocated_rank=None, reserved_rank=None)
        return _peaks((commits[i] for i in range(begin, end)), (idle_memory[i] for i in range(begin, end)))

    initial = collect(1, 21, False)
    _check(verified.get("steps") == 20 and verified.get("samples") == 20 * gbs, "missing T0 verification")
    out["t0"] = dict(batch_verified=True, windows=_windows(initial, gbs), peak=peak(1, 21))
    if soft_table is None:
        out["t0"].update(first_batch_sha256=initial[0]["batch_sha256"],
                         steps_2_20_s=[step["duration_s"] for step in initial[1:]])
    reference = out["t0"]["windows"]["from_4"]["median_s"]
    for frozen in planned:
        k = out["failed_fault_index"] = frozen["fault_index"]
        _check(k in marks and k in layouts, f"missing fault or layout {k}")
        mark, plan = marks[k], layouts[k]
        start = mark["iteration"]
        stop = marks[k+1]["iteration"] if k+1 in marks else max(commits)+1
        _check(start == len(steps)+1 and stop > start, f"bad boundary at fault {k}")
        if soft_table is None:
            # Reconstruct the physical cut from the last committed layout, before applying the next one.
            mapped = resolve_fault(active, set(range(world)) - alive, frozen["kind"], frozen.get("u"),
                                   frozen.get("target_ranks"))
            _check(plan["kind"] == frozen["kind"] and plan["u"] == frozen.get("u")
                   and all(plan[field] == value for field, value in mapped.items()),
                   f"fault {k} differs from mapped stream")
            _check(math.isfinite(plan["predicted_step_s"]) and plan["predicted_step_s"] > 0,
                   f"invalid prediction at fault {k}")
        else:
            # The archived SOFT smoke predates random streams and carries its own physical targets.
            original = spec["faults"][k-1]
            _check(original["kill_ranks"] == plan["failed_ranks"] and original["offset"] == frozen["offset"],
                   f"SOFT smoke fault {k} differs from its trace")
        if spec.get("fault_stream_version") == 3:
            _check(k == 1 and start == 21 and mark["target_ranks"] == frozen["target_ranks"],
                   "expected one signed burst at step 21")
        failed = set(plan["failed_ranks"])
        victims = failed & active
        _check(victims and failed <= alive and mark["requested_offset"] == frozen["offset"]
               and 0 <= frozen["offset"] < 1, f"invalid fault {k}")
        alive = alive - failed
        before = placement
        layout = plan["layout"]
        placement = _placement(layout, layers, gbs)
        mapping = rank_mapping(layout, world)
        active = {r for r, loc in enumerate(mapping) if loc is not None}
        _check(clock in active <= alive and plan["active_ranks"] == sorted(active)
               and plan["idle_ranks"] == sorted(alive - active) and mapping == plan["rank_mapping"]
               and plan["strategy"], f"invalid placement at fault {k}")
        status = "ok" if soft_table is None else "selected"
        _check(plan["status"] == status and k in timings, f"bad recovery status at fault {k}")
        window = collect(start, stop, True)
        injection = mark["injection_s"]
        _check(window[0]["start_s"] <= injection <= window[0]["end_s"] and mark["exit_ready_s"] >= injection
               and math.isclose(mark["reference_step_s"], reference, abs_tol=1e-6)
               and mark["actual_offset_s"] >= 0 and mark["prefix_microbatches"] > 0,
               f"invalid injection evidence at fault {k}")
        cost = _cost(window, gbs, injection)
        phases = {p: timings[k][p] for p in PHASES}
        _check(all(0 <= t <= cost["R_wall_s"] + 1e-6 for t in phases.values()), f"bad timing at fault {k}")
        if soft_table is None:
            _check(timings[k]["planning_s"] == phases["decide_s"], f"planning time mismatch at fault {k}")
        audit = _reconcile(timings[k], mark, window[0]["end_s"], phases) if soft_table is None else {}
        if audit:
            tails = [commits[start+j][clock]["previous_report_s"] for j in (1, 2)]
            _check(all(0 <= t <= window[j]["duration_s"] for j, t in enumerate(tails, 1)),
                   f"invalid post-commit timing at fault {k}")
            audit["aftershock_post_commit_s"] = tails
        residual = cost["R_wall_s"] - math.fsum(phases.values())
        prefix = injection - window[0]["start_s"]
        timer = mark["actual_offset_s"]
        donors = sorted(r for r, row in commits[start].items() if row.get("donor"))
        if soft_table is not None:
            _check(sorted(waits[start]) == donors, f"missing donor timing at fault {k}")
        changes = replica_changes(before, placement, gbs)
        out["faults"].append(dict(
            fault_index=k, iteration=start, offset=frozen["offset"], injection_s=injection,
            kind=frozen.get("kind"), positions=[dict(node_index=r//8, local_gpu=r%8) for r in plan["failed_ranks"]],
            reference_step_s=mark["reference_step_s"], actual_offset_s=mark["actual_offset_s"],
            prefix_microbatches=mark["prefix_microbatches"], exit_ready_s=mark["exit_ready_s"],
            failed_ranks=plan["failed_ranks"], active_victims=sorted(victims), idle_victims=sorted(failed-victims),
            active_ranks=sorted(active), idle_ranks=sorted(alive-active), cumulative_lost=world-len(alive),
            active_count=len(active), idle_count=len(alive-active),
            lost_fraction=(world-len(alive))/world, status=status, strategy=plan["strategy"],
            layout=layout, rank_mapping=mapping, mtti_s=spec["mtti_s"], replica_changes=changes,
            microbatches=[r["num_microbatches"] for r in layout["replicas"]],
            microbatch_deltas=[r["after_count"] - r["before_count"] for r in changes],
            phases=phases, wall_minus_phase_sum_s=residual, unattributed_s=residual, **audit,
            donor_ranks=donors, donor_wait_by_rank_s={str(r): t for r, t in waits[start].items()},
            donor_grad_wait_s=max(waits[start].values(), default=None),
            planned_timer_s=frozen["offset"] * mark["reference_step_s"],
            discarded_timer_s=timer, discarded_since_commit_s=prefix, before_timer_s=prefix - timer,
            prefix_plus_R_eq_s=prefix + cost["R_eq_s"], observed_credit_s=cost["G_rec"] / cost["Q_post"],
            first_excess_s=phases["recovery_step_wall_s"] - cost["observed_step_s"],
            charged_aftershock_s=sum(cost["aftershock_excess_s"]),
            **{key: plan[key] for key in ("predicted_peak_bytes", "predicted_recovery_peak_bytes",
                                         "headroom_gib", "predicted_step_s") if key in plan},
            recovery_peak=peak(start, start+1), aftershock_peak=peak(start+1, start+3),
            steady_peak=peak(start+3, stop), **cost))
        if soft_table is None:
            out["faults"][-1].update(u=frozen.get("u"), target_ranks=plan["target_ranks"],
                                     active_count_before=plan["active_count_before"],
                                     previously_failed_ranks=plan["previously_failed_ranks"],
                                     detect_s=phases["detect_s"], planning_s=timings[k]["planning_s"])
        if k in memory:
            out["faults"][-1].update(predicted_peak_bytes=memory[k]["steady_bytes"],
                                     predicted_recovery_peak_bytes=memory[k]["recovery_bytes"])
        reference = cost["observed_step_s"]
    _check(len(commits) == len(steps) and len(planned) == len(marks) == len(layouts)
           and timings.keys() <= marks.keys(), "unexpected commits, faults or layouts")
    out.update(status="ok", failed_fault_index=None)


def _totals(out):
    steps = out["steps"]
    out.update(total_samples=sum(s["samples"] for s in steps),
               total_wall_s=steps[-1]["end_s"] - steps[0]["start_s"] if steps else None)


def replay_soft_smoke(archive: Path) -> dict:
    """Replay original SOFT evidence in memory. Read its summary only after reduction."""
    with tarfile.open(archive, "r:gz") as tar:
        def read(name):
            return json.load(tar.extractfile("smoke/run/" + name))

        spec = read("spec.json")
        table = read("measurements/decision_table.json")
        _check(spec["case_id"] == table["sequence_id"] == "smoke", "expected SOFT smoke")
        for key in ("initial_layout", "mtti_s", "budget_gib"):
            spec[key] = table[key]
        out = dict(steps=[], faults=[])
        _reduce(out, spec, read("measurements/shared_samples.json"),
                tar.extractfile("smoke/run/measurements/events.jsonl"), table)
        _totals(out)
        original = read("chain_summary.json")
    for key in ("clock_rank", "clock_id", "capacity_bytes", "steps", "t0", "total_samples", "total_wall_s"):
        _check(out[key] == original[key], f"SOFT smoke mismatch in {key}")
    _check(len(out["faults"]) == len(original["faults"]) == 2, "incomplete smoke")
    for actual, expected in zip(out["faults"], original["faults"]):
        for key in actual.keys() & expected.keys():
            _check(actual[key] == expected[key], f"SOFT fault {actual['fault_index']} mismatch in {key}")
    return out


def _publish(run, out):
    (run / "chain_summary.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    fields = ("fault_index", "iteration", "status", "strategy", "failed_ranks", "offset", "actual_offset_s",
              "active_count", "idle_count", "active_ranks", "idle_ranks", "cumulative_lost",
              "microbatches", "microbatch_deltas",
              "replica_changes", "t_k", "observed_step_s", "cv_extended", "high_cv", "R_wall_s",
              "G_rec", "Q_post", "R_eq_base_s", "aftershock_s", "aftershock_excess_s", "R_eq_s",
              *PHASES, "wall_minus_phase_sum_s", "planned_timer_s", "discarded_timer_s",
              "discarded_since_commit_s", "before_timer_s", "prefix_plus_R_eq_s", "observed_credit_s",
              "first_excess_s", "charged_aftershock_s", "unattributed_s", "donor_ranks", "donor_grad_wait_s")
    peaks = ("recovery_peak", "aftershock_peak", "steady_peak")
    audit = ("resume_setup_s", "harness_local_s", "injection_wait_s", "controller_log_s",
             "wall_excluding_local_harness_s")
    with (run / "faults.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([*fields, "cv", *(k + "_reserved_bytes" for k in peaks), *audit])
        for f in out["faults"]:
            row = {**f, **f["phases"]}
            writer.writerow([*(json.dumps(row[k]) if isinstance(row[k], list) else row[k] for k in fields),
                             f["windows"]["from_4"]["cv"], *(f[k]["max_reserved_bytes"] for k in peaks),
                             *(row.get(k) for k in audit)])
    lines = [f"# ResiHP {out.get('sequence_id', '')} · {out['status']}", "", "## 复现差异", "",
             "每次故障后先提交一步，再观察两步余震，稳态从第 4 步起取 3 至 6 步，CV 超过 3% 时顺延（1A）。"
             "整节点故障由该节点训练进程退出模拟，代理仍运行，受损副本用剩余段覆盖全部层（2B）。"
             "备用卡限原 TP 组（3A）。按预测速度静态分配完整的 microbatch，未执行 Algorithm 1 按进度差触发的分段迁移（4C）。"
             "正式运行关闭梯度重叠（5B）。故障从当前训练卡或其所在节点中选择，定时信号发出后在通信安全点退出。"
             "以 20 ms 轮询真实进程退出替代论文两级心跳（7A）。"
             "各副本独立使用近似 min–max 重切，分层不计 lm_head，未在 DP 副本上统一求解（8A）。",
             "", "异构布局下按逻辑参数分片将对应持有者分组，在本地反向结束后、Adam 更新前执行同步 FP32 all-reduce，"
             "耗时计入提交间隔及稳态步长。", "", "## 测量结果", ""]
    if out.get("fault_stream_version") == 3:
        lines += ["burst-v2 统一在第 21 步触发一次故障。目标节点的全部训练进程在同一通信安全点退出，"
                  "节点代理和控制面保留。", ""]
    if "failure_reason" in out:
        lines.append(f"失败事件 {out['failed_fault_index']}，{out['failure_reason']}")
    if "t0" in out:
        windows = out["t0"]["windows"]
        lines += [f"共提交 {len(out['steps'])} 步，{out['total_samples']} 个样本，用时 {out['total_wall_s']:.6f} s。",
                  f"T0 第 2–20 步中位数 {windows['from_2']['median_s']:.6f} s，"
                  f"第 4–20 步中位数 {windows['from_4']['median_s']:.6f} s。",
                  f"首批样本 SHA-256 为 `{out['steps'][0]['batch_sha256']}`。"]
    if out["faults"]:
        lines += ["", "恢复墙钟从注入计至首个有效提交。检测项从信号计至决策开始，包含通信排空与退出确认。"
                  "等效损失扣除该步样本对应的稳态时间，最低为零，再加两步正余震。"
                  "表中时间单位为秒。", "",
                  "| 事件 | 提交步 | 故障卡 | 稳态中位数 | CV | R_wall | R_eq | 各副本 microbatch | 变化量 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for f in out["faults"]:
            lines.append(f"| {f['fault_index']} | {f['iteration']} | {f['failed_ranks']} | {f['observed_step_s']:.6f} "
                         f"| {f['windows']['from_4']['cv']:.2%} | {f['R_wall_s']:.6f} | {f['R_eq_s']:.6f} "
                         f"| {f['microbatches']} | {f['microbatch_deltas']} |")
        lines += ["", "各副本的 TP、层区间和按全局样本偏移统计的迁入迁出数见 faults.csv 的 replica_changes。"]
        lines += ["", "## 恢复墙钟对账", "",
                  "按同一计时 rank 从注入信号到首次有效提交计时。子项已含在父项，规划与决策只算一次。"
                  "本地测试开销仅含日志、测量元数据和样本验签。注入会合可能与其他卡排空重叠，"
                  "控制器写日志已包含在会合内。提交集合通信同时承载进度和证据。"
                  "两步余波里上次提交后的报告耗时见 aftershock_post_commit_s。空白表示旧记录缺项。",
                  "", "| 事件 | R_wall (s) | 分项和 (s) | 差额 (ms) | 本地测试 (ms) | 注入会合 (ms) | 其中控制器写入 (ms) | 提交集合通信 (ms) |",
                  "|---|---|---|---|---|---|---|---|"]
        for f in out["faults"]:
            items = f.get("breakdown_s", {})
            times = [f.get("harness_local_s"), items.get("injection_wait"), f.get("controller_log_s"),
                     items.get("commit_collective")]
            cells = " | ".join("" if t is None else f"{1000*t:.3f}" for t in times)
            lines.append(f"| {f['fault_index']} | {f['R_wall_s']:.6f} | {math.fsum(f['phases'].values()):.6f} "
                         f"| {1000*f['wall_minus_phase_sum_s']:.6f} | {cells} |")
    (run / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def report(run: Path) -> dict:
    """Publish partial results too. Only status=ok constitutes a complete run."""
    run = Path(run)
    meta = run / "measurements"
    out = dict(steps=[], faults=[], failed_fault_index=None)
    try:
        spec = json.loads((run / "spec.json").read_bytes())
        if spec.get("stream_source") == "SOFT":
            raw = (run / "fault_sequence.json").read_bytes()
            _check(raw == stream_bytes(spec["case_id"])
                   and hashlib.sha256(raw).hexdigest() == spec["sequence_sha256"]
                   and events(spec["case_id"], spec["world_size"]) == spec["faults"],
                   "SOFT fault sequence evidence mismatch")
        receipt = json.loads((meta / "shared_samples.json").read_bytes())
        with (meta / "events.jsonl").open(encoding="utf-8") as stream:
            _reduce(out, spec, receipt, stream)
    except (ValueError, KeyError, TypeError, IndexError, OSError, ArithmeticError) as exc:
        message = f"{type(exc).__name__}: {exc}"
        oom = "out of memory" in message.lower() or "oom" in message.lower().split()
        out.update(status="oom" if oom else "failed", failure_reason=message)
    _totals(out)
    _publish(run, out)
    return out
