"""Reconstruct verified Qwen commits and observed physical faults for SOFT."""

import csv
import json
import math
from collections import defaultdict
from statistics import mean

from .atomic_traces import intervals, projection_traces
from .config import _parse_train
from .eval import ATOMIC, digest, read, workload, write
from .eval_contract import SOFT_COMMIT
from .memory import common_device_runtime, qwen_memory_budget
from .membership import DEFAULT_TIMEOUT, POLL_SECONDS
from .placement_metrics import replica_changes
from .sample_cache import Samples, committed_batch, witness


def events_by_kind(run, faults, issues, attempt=0, workers=None):
    events = {}
    phase_keys = set()
    boundaries = {f["iteration"] for f in faults}
    required = {
        "commit": (
            "iteration",
            "samples",
            "save_s",
            "effective_tokens",
            "consumed_samples",
            "role_active",
            "loss",
            "peak_bytes",
        ),
        "placement": ("active", "surviving", "layout_hash", "input_batches"),
        "runtime": ("runtime", "reference_runtime", "local_rank"),
        "injection": ("event_id", "iteration", "failed_ranks", "targets"),
        "victim": ("event_id", "iteration"),
        "returned": ("event_id", "wall_s"),
        "exit_codes": ("codes",),
        "recovery_return": ("event_id", "iteration", "cursor", "state_digest"),
        "error": ("status", "phase", "iteration"),
    }
    folder = run / f"attempts/{attempt}/events"
    paths = set(folder.glob("*.jsonl"))
    if workers is not None:
        # After step completion a cached readdir can omit valid log names.
        # Keep unexpected files in the audit too.
        paths.update(folder / f"rank-{r}.jsonl" for r in range(workers))
        paths.add(folder / "rank-controller.jsonl")
    for path in sorted(paths):
        if not path.is_file():
            issues.append(f"missing events: {path}")
            continue
        with path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                try:
                    e = json.loads(line)
                    key = (e["rank"], e["sequence"])
                    if (
                        e["run"] != run.name
                        or e["attempt"] != attempt
                        or e["generation"] < 0
                        or type(e["monotonic_ns"]) is not int
                        or path.stem != f"rank-{e['rank']}"
                        or any(k not in e for k in required.get(e["event"], ()))
                    ):
                        raise ValueError("invalid event identity or fields")
                    if key in events and events[key] != e:
                        raise ValueError("conflicting events")
                    if e["event"] == "recovery_phase" and key not in events:
                        phase, iteration, duration = e["phase"], e["iteration"], e["duration_s"]
                        if (phase not in ("detection", "decision", "world_rebuild", "comm_abort", "world_init",
                                          "plan_agreement", "training_groups",
                                          "state_transfer_and_verify", "state_agreement")
                                or type(iteration) is not int or iteration not in boundaries
                                or type(duration) not in (float, int) or not math.isfinite(duration) or duration < 0):
                            raise ValueError("invalid recovery_phase name, iteration or duration_s")
                        phase_key = (e["rank"], iteration, phase)
                        if phase_key in phase_keys:
                            raise ValueError("duplicate recovery_phase")
                        phase_keys.add(phase_key)
                    events[key] = e
                except (KeyError, ValueError, TypeError) as exc:
                    issues.append(f"{path}:{line_no}: {exc}")
    kinds = defaultdict(list)
    for e in events.values():
        kinds[e["event"]].append(e)
    return kinds


def steps_from_commits(run, spec, events, layouts, anchors, issues):
    by_step = defaultdict(list)
    for e in events["commit"]:
        by_step[e["iteration"]].append(e)
    if not by_step:
        return []
    # Compare every executed row against the common, preflight-verified cache.
    data = Samples(_parse_train(read(run / "configs/train.json")))
    # Older logs always saved once per step and have no explicit save marker.
    periodic = any("checkpoint_saved" in e for e in events["commit"])
    if spec.get("_source") and not periodic:
        raise ValueError("missing periodic checkpoint evidence")
    if periodic and data.config.checkpoint_interval != spec["checkpoint_interval"]:
        raise ValueError("training checkpoint interval differs from the workload")
    ckpt = spec["method"] == "ckpt_restart"
    ready = [e for e in events["train_ready"] if e["rank"] == 0 and e["attempt"] == 0]
    if len(ready) != 1:
        raise ValueError("missing unique rank-0 train_ready")
    previous = ready[0]["monotonic_ns"]
    transitions = {e["iteration"] for e in events["injection"]}
    steps, total = [], 0
    for i, group in sorted(by_step.items()):
        try:
            gen = group[0]["generation"]
            layout = layouts[gen]
            active = [e for e in group if e["role_active"]]
            if (
                i != len(steps) + 1
                or i > spec["train_iters"]
                or any(e["generation"] != gen for e in group)
                or len(group) != len({e["rank"] for e in group})
                or {e["rank"] for e in group} != set(layout["surviving"])
                or {e["rank"] for e in active} != set(layout["active"])
                or any(e["samples"] for e in group if not e["role_active"])
            ):
                raise ValueError("missing or unexpected commits")
            for e in active:
                offsets = layout["input_batches"].get(str(e["rank"]), [])
                if [r[0] for r in e["samples"]] != [
                    (i - 1) * spec["gbs"] + offset for offset in offsets
                ]:
                    raise ValueError("witnesses differ from assigned input microbatches")
            rows = committed_batch(
                [row for e in active for row in e["samples"]], i, spec["gbs"], data.config.seq
            )
            if any(row != witness(data.arrays, row[0]) for row in rows):
                raise ValueError("committed sample differs from shared cache")
            if i == 1 and {str(k): h for k, _, h in rows[:8]} != anchors:
                raise ValueError("executed first samples differ from launch evidence")
            count = sum(row[1] for row in rows)
            losses = [e["loss"] for e in active if e["loss"] is not None]
            if (
                not losses
                or not all(math.isfinite(x) for x in losses)
                or any(
                    e["effective_tokens"] != total + count
                    or e["consumed_samples"] != i * spec["gbs"]
                    for e in active
                )
            ):
                raise ValueError("invalid loss or committed progress")
            # Rank 0 is protected. Both timestamps always come from this process.
            anchor = next(e for e in group if e["rank"] == 0)
            now, save = anchor["monotonic_ns"], anchor["save_s"]
            wall = (now - previous) / 1e9
            saved = not periodic or i % data.config.checkpoint_interval == 0
            if ckpt:
                saved = i in {f["iteration"] for f in spec["faults"]}
                if any(not e["peak_bytes"] or e["peak_bytes"] < 0 for e in active):
                    raise ValueError("missing checkpoint worker peak memory")
                if gen != int(any(i > f["iteration"] for f in spec["faults"])):
                    raise ValueError("commit came from the wrong checkpoint attempt")
            if any(
                (periodic and e.get("checkpoint_saved") is not saved)
                or type(e["save_s"]) not in (int, float)
                or not math.isfinite(e["save_s"])
                or (e["save_s"] <= 0 if saved else e["save_s"] != 0)
                for e in group
            ) or save >= wall:
                raise ValueError("invalid commit interval or save duration")
            if periodic and any(
                type(e.get("compute_only_s")) not in (int, float)
                or not math.isfinite(e["compute_only_s"]) or e["compute_only_s"] <= 0
                for e in active
            ):
                raise ValueError("invalid compute_only_s")
            crossed_fault = i - 1 in transitions
            compute = None if crossed_fault else wall - save
            if crossed_fault and spec["mode"] == ATOMIC:
                starts = [e["monotonic_ns"] for e in events["step_start"]
                          if e["rank"] == 0 and e["generation"] == gen and e["iteration"] == i]
                if len(starts) != 1 or not previous <= starts[0] < now:
                    raise ValueError("missing or invalid rank-0 resumed step_start")
                compute = (now - starts[0]) / 1e9 - save
                if compute <= 0:
                    raise ValueError("invalid resumed compute duration")
            if periodic and compute is not None and anchor["compute_only_s"] > compute:
                raise ValueError("compute_only_s exceeds commit time excluding saves")
            if crossed_fault and spec.get("_source"):
                # The first verified commit is credited to recovery, exactly once.
                compute = None
            total += count
            record = dict(
                iteration=i,
                generation=gen,
                commit_interval_s=wall,
                losses_by_rank={e["rank"]: e["loss"] for e in active if e["loss"] is not None},
                compute_s=compute,
                compute_only_s=anchor.get("compute_only_s"),
                checkpoint_saved=saved,
                save_s=max(e["save_s"] for e in group) if ckpt else save,
                consumed_samples=i * spec["gbs"],
                effective_tokens=total,
                new_effective_tokens=count,
                sequence_tokens=i * spec["gbs"] * data.config.seq,
                peak_bytes=max((e["peak_bytes"] for e in active if e["peak_bytes"] is not None),
                               default=None),
            )
            if spec["mode"] == ATOMIC:
                # Last-stage loss is already normalized by the global batch.
                # Each TP member reports the same contribution.
                leaders = [s["tp_members"][0] for s in layout["stages"]
                           if s["layer_range"][1] == spec["model"]["layers"]]
                contributions = record["losses_by_rank"]
                if not leaders or any(rank not in contributions for rank in leaders):
                    raise ValueError("missing last-stage loss")
                record.update(loss=sum(contributions[r] for r in leaders), batch_verified=True, gbs_consistent=True)
            steps.append(record)
            previous = now
        except (KeyError, TypeError, ValueError, StopIteration, IndexError) as exc:
            issues.append(f"step {i}: {exc}")
            break
    return steps


def observed_faults(spec, events, layouts, steps, codes, errors, issues):
    recs = []
    alive = set(range(spec["world_size"]))
    for injection in sorted(events["injection"], key=lambda e: e["sequence"]):
        n = len(recs)
        try:
            f = spec["faults"][n]
            i, failed = injection["iteration"], injection["failed_ranks"]
            if (
                injection["rank"] != "controller"
                or injection["event_id"] != f["event_id"]
                or i != f["iteration"]
                or failed != f["kill_ranks"]
                or not 1 <= i <= len(steps)
            ):
                raise ValueError("injection differs from committed boundary or physical trace")
            gen = steps[i - 1]["generation"]
            before = layouts[gen]
            targets = set(failed) & set(before["active"])
            victims = [e for e in events["victim"] if e["event_id"] == n]
            if (
                set(injection["targets"]) != targets
                or {e["rank"] for e in victims} != targets
                or any(e["iteration"] != i for e in victims)
                or any(codes.get(str(r)) != -9 for r in targets)
            ):
                raise ValueError("missing confirmed physical exit")
            rec = dict(
                event_id=n,
                iteration=i,
                failed_ranks=failed,
                no_active_target=not targets,
                recovery_credit_steps=0,
            )
            recs.append(rec)
            alive.difference_update(failed)
            if targets and any(
                e["status"] == "aborted"
                and e["iteration"] == i
                and e["phase"] == "recovery"
                and e["rank"] in set(before["surviving"]) - targets
                and codes.get(str(e["rank"])) not in (None, 0, -9)
                for e in errors
            ):
                if len(steps) != i:
                    raise ValueError("commits after abort")
                rec.update(aborted=True, active_ranks=[])
                break
            ends = [
                e for e in events["returned"] if e["event_id"] == n and e["rank"] == "controller"
            ]
            if len(ends) != 1 or not (math.isfinite(ends[0]["wall_s"]) and ends[0]["wall_s"] >= 0):
                raise ValueError("missing controller recovery end")
            after = layouts[gen + bool(targets)]
            rollback_steps = 0
            if targets:
                returns = [e for e in events["recovery_return"] if e["event_id"] == n]
                if (
                    set(after["surviving"]) != set(before["surviving"]) - targets
                    or {e["rank"] for e in returns} != set(after["surviving"])
                    or len({e["state_digest"] for e in returns}) != 1
                    or any(
                        e["generation"] != gen + 1
                        or e["iteration"] != i
                        or e["cursor"]
                        != (i * spec["gbs"] if e["rank"] in after["active"] else None)
                        for e in returns
                    )
                ):
                    raise ValueError("incomplete restored state or progress")
                if any("rollback_steps" in e for e in returns):
                    active = [e for e in returns if e["rank"] in after["active"]]
                    timing = next((e for e in active if e["rank"] == 0), None)
                    if timing is None:
                        raise ValueError("missing rank-0 replay evidence")
                    rollback_steps = timing["rollback_steps"]
                    fields = [e["sources"]["checkpoint"] for e in active]
                    if (type(rollback_steps) is not int or not 0 <= rollback_steps <= i
                            or any(e["rollback_steps"] != rollback_steps for e in active)
                            or any(type(n) is not int or n < 0 for n in fields)
                            or not math.isfinite(timing["replay_s"]) or timing["replay_s"] < 0):
                        raise ValueError("invalid disk recovery evidence")
                    # Replay runs inside restore, so its cost is already in wall_s.
                    rec.update(checkpoint_fields_read=sum(fields), replay_s=timing["replay_s"])
                    if spec.get("_source"):
                        peers = [e["sources"]["peer"] for e in active]
                        if (any(type(x) is not int or x < 0 for x in peers) or not sum(peers)
                                or any(e["io_s"] != 0 for e in active)):
                            raise ValueError("missing evidence of live peer recovery")
                        rec.update(peer_fields=sum(peers), checkpoint_read_s=0.0)
            if not set(after["active"]) <= alive:
                raise ValueError("failed device became active")
            wall = ends[0]["wall_s"] if targets else 0.0
            rec.update(
                active_ranks=after["active"],
                wall_s=wall,
                net_s=wall,
                rollback_s=0.0,
                rollback_steps=rollback_steps,
            )
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            issues.append(f"fault {n}: {exc}")
            break
    return recs


def aligned_recovery(rec, phases, events, layouts, steps, post, gbs):
    """Measure request through verified progress on rank 0's monotonic clock."""
    i = rec["iteration"]
    gen = steps[i - 1]["generation"]

    def stamp(kind, step, generation):
        rows = [e for e in events[kind] if e["rank"] == 0 and e["iteration"] == step
                and e["generation"] == generation]
        if len(rows) != 1 or rows[0].get("event_id", rec["event_id"]) != rec["event_id"]:
            raise ValueError(f"missing unique rank-0 {kind} at step {step}")
        return rows[0]["monotonic_ns"]

    start = stamp("fault_start", i, gen)
    entry = stamp("recovery_entry", i, gen)
    end = stamp("recovery_return", i, gen + 1)
    resumed = stamp("step_start", i + 1, gen + 1)
    commit = stamp("commit", i + 1, gen + 1)
    if not (stamp("commit", i, gen) <= start <= entry <= end <= resumed < commit):
        raise ValueError("recovery events out of order")
    if (steps[i]["generation"] != gen + 1 or not steps[i]["batch_verified"]
            or steps[i + 1]["compute_s"] is None or post["t_s"] is None):
        raise ValueError("missing verified recovery commit or ordinary steps")
    if rec["checkpoint_fields_read"] or rec["rollback_steps"] or rec["replay_s"]:
        raise ValueError("single_gpu recovery used a checkpoint")
    wall = (commit - start) / 1e9
    detection = (entry - start) / 1e9
    first = (commit - resumed) / 1e9
    init = phases["world_init"] + phases["training_groups"]
    comm = phases["comm_abort"] + init
    accounted = phases["decision"] + comm + phases["state_transfer_and_verify"]
    if accounted > (end - entry) / 1e9 + 1e-6:
        raise ValueError("phase totals exceed recovery interval")
    changes = replica_changes(layouts[gen], layouts[gen + 1], gbs)
    rec.update(
        return_wall_s=rec["wall_s"], wall_s=wall, recovery_credit_steps=1,
        net_s=max(0.0, wall - post["t_s"]), detection_s=detection,
        comm_abort_s=phases["comm_abort"], comm_init_s=init, comm_rebuild_s=comm,
        recovery_step_s=first, first_ordinary_step_s=steps[i + 1]["compute_s"],
        post_t_s=post["t_s"], unattributed_s=max(0.0, wall - detection - accounted - first),
        replicas=changes, moved_microbatches=sum(row["moved_out"] for row in changes),
    )
    rec["phase_sources"].update(
        return_wall_s="controller injection to observed return",
        wall_s="rank 0 fault_start to verified resumed commit",
        detection_s="rank 0 fault_start to recovery_entry",
        comm_rebuild_s="rank 0 comm_abort + world_init + training_groups",
        state_transfer_s="rank 0 restore through device completion",
        recovery_step_s="rank 0 resumed step_start to commit",
    )


def measured_stages(spec, steps, recs, events, issues, aborted=False, unverified=None):
    high = len(steps)
    bounds = [0] + [r["iteration"] for r in recs]
    if not aborted and high:
        bounds.append(unverified["iteration"] if unverified else high)
    stages = []
    periodic = any("checkpoint_saved" in e for e in events["commit"])
    atomic = spec["mode"] == ATOMIC
    for a, b in zip(bounds, bounds[1:]):
        ordinary = [s for s in steps if a < s["iteration"] <= b and s["compute_s"] is not None]
        window = (
            (ordinary[5:10] if len(ordinary) >= 10 else ordinary) if spec["mode"] == "smoke" else ordinary[2:][-5:]
        )
        if spec["mode"] == "formal" and len(window) < 3:
            window = []
        stage_idx = len(stages)
        if atomic:
            wanted = spec["contract"]["steady_window"][stage_idx]
            window = [s for s in ordinary if s["iteration"] in wanted]
            if [s["iteration"] for s in window] != wanted:
                issues.append(f"incomplete atomic window at stage {stage_idx}: expected {wanted}")
                window = []
        alive = spec["world_size"] - len({rank for r in recs[:stage_idx] for rank in r["failed_ranks"]})
        members = list(range(spec["world_size"])) if stage_idx == 0 else recs[stage_idx - 1].get("active_ranks")
        active = len(members) if members is not None else None
        stage_steps = [s for s in steps if a < s["iteration"] <= b]
        saves = [s["save_s"] for s in (stage_steps if periodic else window) if s["checkpoint_saved"]]
        for s in stage_steps:
            wall = s["commit_interval_s"]
            s.update(
                samples_per_s=spec["gbs"] / wall,
                tokens_per_s=spec["gbs"] * spec["contract"]["seq_length"] / wall,
                effective_tokens_per_s=s["new_effective_tokens"] / wall,
                effective_tokens_per_s_alive_gpu=s["new_effective_tokens"] / wall / alive,
            )
            if atomic:
                s["sequence_tokens_per_s"] = s["tokens_per_s"]
                s["tokens_per_s"] = s["effective_tokens_per_s"]
        stages.append(
            dict(
                stage=stage_idx,
                initial_gpus=spec["world_size"],
                alive_gpus=alive,
                active_gpus=active,
                gbs=spec["gbs"],
                gbs_consistent=True if stage_steps else None,
                gpu_retention_ratio=active / alive if active is not None and alive else None,
                active_fraction_of_initial=active/spec["world_size"] if active is not None else None,
                t_s=mean(s["compute_s"] for s in window) if window else None,
                save_s=mean(saves) if saves else (0.0 if stage_steps and periodic and spec["method"] != "ckpt_restart" else None),
                effective_tokens_per_sample=mean(s["new_effective_tokens"] for s in window)
                / spec["gbs"]
                if window
                else None,
                peak_allocated_bytes=max(
                    (s["peak_bytes"] for s in ordinary if s["peak_bytes"] is not None), default=None
                ),
                valid_steps=len(ordinary),
                window_iterations=[s["iteration"] for s in window],
            )
        )
        if atomic and window:
            elapsed = sum(s["commit_interval_s"] for s in window)
            rate = sum(s["new_effective_tokens"] for s in window) / elapsed
            stages[-1].update(samples_per_s=len(window) * spec["gbs"] / elapsed,
                              effective_tokens_per_s=rate, effective_tokens_per_s_alive_gpu=rate / alive)
            if periodic:
                compute = sum(s["compute_only_s"] for s in window)
                stages[-1].update(commit_interval_s=elapsed / len(window),
                                  compute_only_s=compute / len(window),
                                  commit_over_compute=elapsed / compute)
    return stages


def export(run):
    spec = read(run / "configs/soft-spec.json")
    workload(spec)
    if spec["method"] == "ckpt_restart":
        from .ckpt_measurements import export_restart
        return export_restart(run, spec)
    atomic = spec["mode"] == ATOMIC
    info = read(run / "launch.json") if (run / "launch.json").exists() else {}
    outcome = read(run / "status.json") if (run / "status.json").exists() else {}
    issues = list(outcome.get("issues", []))
    completed = spec["world_size"] if outcome.get("status") == "finished" else None
    events = events_by_kind(run, spec["faults"], issues, workers=completed)
    layouts = {}
    for e in events["placement"]:
        if layouts.setdefault(e["generation"], e)["layout_hash"] != e["layout_hash"]:
            issues.append("layout disagreement")
    try:
        steps = steps_from_commits(
            run,
            spec,
            events,
            layouts,
            info.get("evidence_identity", {}).get("sample_anchors"),
            issues,
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        steps = []
        issues.append(str(exc))
    codes = events["exit_codes"][0]["codes"] if len(events["exit_codes"]) == 1 else {}
    errors = events["error"]
    recs = observed_faults(spec, events, layouts, steps, codes, errors, issues)
    # An interrupted transition has no verified post-fault rank set. Preserve
    # the pre-fault stage and raw events without publishing a recovery outcome.
    unverified = recs.pop() if atomic and recs and "active_ranks" not in recs[-1] else None
    aborted = bool(recs and recs[-1].get("aborted"))
    high = len(steps)
    stages = measured_stages(spec, steps, recs, events, issues, aborted, unverified)
    periodic = any("checkpoint_saved" in e for e in events["commit"])
    checkpoint_interval = spec["checkpoint_interval"] if periodic else 1
    for r in recs:
        phases = {
            e["phase"]: e["duration_s"]
            for e in events["recovery_phase"]
            if e["rank"] == 0 and e["iteration"] == r["iteration"]
        }
        comm = (
            phases["world_rebuild"] + phases["training_groups"]
            if {"world_rebuild", "training_groups"} <= phases.keys()
            else None
        )
        if {"comm_abort", "world_init", "training_groups"} <= phases.keys():
            comm = phases["comm_abort"] + phases["world_init"] + phases["training_groups"]
        r.update(
            detection_s=phases.get("detection"),
            decision_s=phases.get("decision"),
            comm_rebuild_s=comm,
            state_transfer_s=phases.get("state_transfer_and_verify"),
            restart_init_s=None,
            rollback_loss_s=r.get("rollback_s"),
            phases_disjoint=True,
            phase_sources=dict(
                decision_s="rank 0 plan",
                comm_rebuild_s="rank 0 world rebuild plus training groups",
                state_transfer_s="rank 0 transfer and verify",
            ),
        )
        if atomic:
            r["inject_step"] = r["iteration"] + 1
            peaks = [e.get("peak_bytes") for e in events["recovery_return"] if e["event_id"] == r["event_id"]]
            r["peak_allocated_bytes"] = max(peaks) if peaks and all(type(p) is int and p >= 0 for p in peaks) else None
            r["recovery_peak_bytes"] = r["peak_allocated_bytes"]
            r["load_s"] = None  # State transfer and verification are timed together.
            r.setdefault("wall_s", None)
            r.setdefault("rollback_s", None)
            if spec.get("_source") and not r["no_active_target"] and not r.get("aborted"):
                try:
                    aligned_recovery(r, phases, events, layouts, steps, stages[r["event_id"] + 1], spec["gbs"])
                except (KeyError, ValueError, IndexError, TypeError) as exc:
                    issues.append(f"recovery {r['event_id']}: {exc}")
            if not r["no_active_target"] and not r.get("aborted") and (
                    r["peak_allocated_bytes"] is None or
                    any(r[k] is None for k in ("detection_s", "decision_s", "comm_rebuild_s", "state_transfer_s"))):
                issues.append(f"incomplete recovery evidence at event {r['event_id']}")
    receipts = set(run.glob("attempts/0/nodes/*.cleanup"))
    if completed:
        receipts.update(run / f"attempts/0/nodes/{i}.cleanup" for i in range(completed // 8))
    cleanup = {p.stem: p.read_text().strip() for p in receipts if p.is_file()}
    statuses = {e["status"] for e in errors} | {outcome.get("status")}
    # The launcher exits nonzero for a verified unrecoverable plan as well.
    status = next((s for s in ("oom", "blocked", "estimated_infeasible") if s in statuses), None)
    if status is None and (
        "failed" in {e["status"] for e in errors} or (not aborted and "failed" in statuses)
    ):
        status = "failed"
    budget = None
    if status is None:
        runtime = info.get("evidence_identity", {}).get("runtime")
        ranks = set(range(spec["world_size"]))
        if spec.get("_source"):
            try:
                if info.get("soft_commit") != SOFT_COMMIT:
                    raise ValueError("missing matching SOFT revision")
                devices = [e["reference_runtime"] for e in events["runtime"]]
                runtime = common_device_runtime(devices, spec["image"])
                train = _parse_train(read(run / "configs/train.json"))
                budget = qwen_memory_budget(
                    runtime["memory_bytes"], int(spec["env"]["NU_PREALLOC_VRAM_GB"]),
                    train.memory_budget_bytes,
                )
                if any(e.get("capacity_bytes") != e["reference_runtime"]["memory_bytes"]
                       or e.get("memory_budget_bytes") != budget for e in events["runtime"]):
                    raise ValueError("inconsistent planner memory evidence")
                info["evidence_identity"]["runtime"] = runtime
            except (ValueError, KeyError, OSError) as exc:
                issues.append(str(exc))
        if (
            not runtime
            or info.get("contract") != spec["contract"]
            or len(events["runtime"]) != len(ranks)
            or {e["rank"] for e in events["runtime"]} != ranks
            or any(
                not e["runtime"].get("hip")
                or (not spec.get("_source") and e["reference_runtime"] != runtime)
                or e["local_rank"] != e["rank"] % 8
                for e in events["runtime"]
            )
        ):
            issues.append("missing matching runtime and workload")
        if set(cleanup) != {str(i) for i in range(len(ranks) // 8)} or set(cleanup.values()) - {
            "absent",
            "removed",
        }:
            issues.append("missing successful node cleanup")
        if aborted:
            if outcome.get("status") != "failed" or not outcome.get("exit_code"):
                issues.append("missing nonzero launcher exit at abort")
        else:
            victims = {e["rank"] for e in events["victim"]}
            if (
                outcome.get("status") != "finished"
                or high != spec["train_iters"]
                or len(recs) != len(spec["faults"])
                or {e["rank"] for e in events["finished"] if e["iteration"] == high}
                != ranks - victims
                or codes != {str(r): -9 if r in victims else 0 for r in ranks}
            ):
                issues.append("missing terminal commit, shutdown or scheduled fault")
        if not atomic and any(s["t_s"] is None for s in stages):
            issues.append("insufficient ordinary steps")
        status = "incomplete" if issues else ("aborted" if aborted else "ok")
    oom = next((e for e in errors if e["status"] == "oom"), None)
    meta = read(run / "manifest.json")
    result = dict(
        schema_version=spec["schema_version"],
        method="resihp",
        run_id=run.name,
        **{
            k: spec[k]
            for k in ("mode", "repeat_id", "world_size", "case_id", "model_name", "contract")
        },
        status=status,
        issues=issues,
        errors=errors,
        launch_status=outcome,
        config_id=info.get("config_id", digest(spec)),
        evidence_identity=info.get("evidence_identity"),
        parallel_identity=meta["parallel_identity"],
        stages=stages,
        steps=steps,
        recoveries=recs,
        checkpoint_interval=checkpoint_interval,
        observed_checkpoint_interval=checkpoint_interval if steps else None,
        checkpoint_save_count=sum(s["checkpoint_saved"] for s in steps),
        checkpoint_save_total_s=sum(s["save_s"] for s in steps),
        progress_highwater=high,
        effective_tokens=steps[-1]["effective_tokens"] if steps else 0,
        phase_timings=events["recovery_phase"],
        recovery_sources=events["recovery_return"],
        layouts=list(layouts.values()),
        cleanup=cleanup,
        source_run=str(run),
        error_evidence=dict(
            device=oom["rank"],
            stage=oom["phase"],
            log=str(run / f"attempts/0/events/rank-{oom['rank']}.jsonl"),
        )
        if oom
        else None,
        timing_source="local rank-0 commit intervals; controller measures recovery",
    )
    if spec.get("_source"):
        result.update(
            soft_commit=info.get("soft_commit"), optimizer_schedule=info.get("optimizer_schedule"),
            resihp_commit=info.get("commit"), dirty=info.get("dirty"),
            initial_layer_ranges=spec["initial_layer_ranges"], memory_budget_bytes=budget,
            timing_source="rank 0 monotonic clock, controller for return_wall_s and lifecycle",
            membership=dict(method="os_process_exit", agent_poll_s=POLL_SECONDS,
                            controller_poll_s=POLL_SECONDS, exit_confirmations=1,
                            store_timeout_s=DEFAULT_TIMEOUT.total_seconds()),
            gradient_sync=dict(accumulation="fp32", method="blocking all_reduce by logical slice",
                               overlap_backward=False),
        )
    if atomic:
        atomic_metrics(run, spec, result, events, meta)
    if aborted and result["status"] != "aborted":
        # The contract reserves a terminal aborted record for a verified usable prefix.
        if atomic:
            recs.pop()
        else:
            recs[-1].pop("aborted")
            recs[-1].pop("active_ranks")
    return write_measurements(run, result, steps, events)


def write_measurements(run, result, steps, events):
    dest = run / "measurements"
    write(dest / "measurements.json", result)
    with (dest / "steps.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(steps[0]) if steps else ["iteration", "compute_s", "save_s"]
        )
        writer.writeheader()
        writer.writerows(steps)
    with (dest / "events.jsonl").open("w", encoding="utf-8") as stream:
        for group in events.values():
            for e in group:
                stream.write(json.dumps(e) + "\n")
    return result


def atomic_metrics(run, spec, result, events, meta):
    stamps = {}
    for name in ("controller_start", "observed_train_ready", "observed_last_commit", "exit_codes"):
        records = [e for e in events[name] if e["rank"] == "controller"]
        if len(records) == 1:
            stamps[name] = records[0]["monotonic_ns"]

    def interval(a, b):
        if a in stamps and b in stamps and stamps[b] >= stamps[a]:
            return (stamps[b] - stamps[a]) / 1e9

    lifecycle = dict(init_s=interval("controller_start", "observed_train_ready"),
                     teardown_s=interval("observed_last_commit", "exit_codes"),
                     source="controller monotonic clock, polled rank-0 ready and final commit")
    wall = interval("controller_start", "exit_codes")
    if result["status"] in ("ok", "aborted") and (lifecycle["init_s"] is None or
            result["status"] == "ok" and (lifecycle["teardown_s"] is None or not wall
                                          or interval("observed_train_ready", "observed_last_commit") is None)):
        result["issues"].append("missing controller lifecycle evidence")
        result["status"] = "incomplete"
    result.update(lifecycle=lifecycle, fault_steps=[f["inject_step"] for f in spec["faults"]],
                  checkpoint_interval=spec["contract"]["projection_checkpoint_interval"],
                  workload_id=spec["workload_id"],
                  kind="validation" if spec["case_id"] == "continuous4" else "atomic")
    # Re-export a fault run after its independent no-fault run has finished.
    ref = result
    if spec["case_id"] != "no_fault":
        path = run.parent / f"resihp-{spec['model_name']}-no_fault-r0" / "measurements/measurements.json"
        ref = read(path) if path.is_file() else {}
    t0 = None
    if (ref.get("status") == "ok" and ref.get("case_id") == "no_fault" and
            all(ref.get(k) == result[k] for k in ("method", "mode", "model_name", "repeat_id", "world_size",
                                                  "parallel_identity", "evidence_identity")) and
            ref["stages"][0]["window_iterations"] == [3, 4, 5] and
            all(ref["contract"].get(k) == v for k, v in spec["contract"].items()
                if k not in ("fault_trace_hash", "steady_window", "continuous_trace", "continuous_traces",
                             "weak_scaling_trace", "applicable_intervals_s"))):
        t0 = ref["stages"][0]["t_s"]
    useful = result["progress_highwater"] * t0 if t0 is not None else None
    result.update(t_iter_0_s=t0, t_iter_post_s=[s["t_s"] for s in result["stages"][1:]],
                  ettr=useful / wall if useful is not None and wall and result["status"] == "ok" else None,
                  useful_compute_s=useful, elapsed_s=wall)
    traces = projection_traces(spec, meta)
    scaling = (spec["world_size"] < 256 or meta.get("weak_scaling") or "weak_scaling" in traces
               or "applicable_intervals_s" in spec or "applicable_intervals_s" in spec["contract"])
    if scaling:
        result["applicable_intervals_s"] = intervals(spec["world_size"])
    if result["status"] == "ok" and spec["case_id"] == "single_gpu":
        policies = continuous_policies(run, spec, result, events["runtime"], traces)
        primary = "weak_scaling" if "weak_scaling" in traces else "continuous4"
        if spec["world_size"] == 256 and "continuous4" in traces:
            primary = "continuous4"
        if primary in policies:
            result["continuous_policy"] = policies[primary]
        if len(traces) > 1:
            result["continuous_policies"] = {policy["trace_hash"]: policy for policy in policies.values()}
        if scaling and spec["model_name"] == "8b" and "weak_scaling" not in policies:
            result["weak_scaling_unavailable"] = ("missing weak_scaling trace" if "weak_scaling" not in traces
                                                  else "rank transitions could not be verified")


def continuous_policies(run, spec, result, runtime, traces):
    """Verify the observed transition once, then replay each declared trace independently."""
    from .plan import InfeasiblePlan, build_plan

    c = _parse_train(read(run / "configs/train.json"))
    capacities = [e.get("capacity_bytes") for e in runtime]
    if len(capacities) != c.world_size or not all(type(n) is int and n > 0 for n in capacities):
        return {}
    budget = qwen_memory_budget(
        min(capacities), int(spec["env"]["NU_PREALLOC_VRAM_GB"]), c.memory_budget_bytes
    )
    args = dict(memory_budget=budget, sequence_length=c.seq, vocab_size=c.vocab)
    try:
        initial = build_plan(c, step=0, version=0, **args)
        fault = spec["faults"][0]
        observed = build_plan(c, step=fault["iteration"], version=1, previous=initial,
                              failed_ranks=fault["kill_ranks"], **args)
        if ({e["generation"]: e["layout_hash"] for e in result["layouts"]} != {0: initial.digest, 1: observed.digest}
                or set(observed.active_ranks) != set(result["recoveries"][0]["active_ranks"])):
            return {}
    except InfeasiblePlan:
        return {}

    policies = {}
    for name, trace in traces.items():
        plan = initial
        after, failed = [], set()
        for fault in trace:
            hits = set(plan.active_ranks).intersection(fault["kill_ranks"])
            failed.update(fault["kill_ranks"])
            if hits:
                # Wall-clock projection events need not have an iteration. The
                # planner's step annotates its result; membership is independent of it.
                try:
                    next_plan = build_plan(c, step=fault.get("iteration", plan.step), version=plan.version+1,
                                           previous=plan, failed_ranks=failed, **args)
                except InfeasiblePlan:
                    break
                if not set(next_plan.active_ranks) <= set(plan.active_ranks) - hits:
                    break
                plan = next_plan
            after.append(list(plan.active_ranks))
        else:
            if name != "weak_scaling" or after[0] == list(observed.active_ranks):
                policies[name] = dict(rule="rank_trace", trace_hash=digest(trace), active_after=after)
    return policies
