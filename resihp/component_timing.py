"""Cross-check M3 worker clocks against the victim-host observer, on CPU."""

from .eval import compare

STEP_OPS = ("train", "device_sync", "commit_gather", "commit_verify")


def duration(pair):
    start, end = pair
    if type(start) is not int or type(end) is not int or not 0 < start <= end:
        raise ValueError("invalid restart timer")
    return end - start


def ordered(spans, names):
    previous = 0
    for key in names:
        duration(spans[key])
        if spans[key][0] < previous:
            raise ValueError(f"overlapping restart timer {key}")
        previous = spans[key][1]


def worker_times(raw, event, load):
    """Match each local interval to the original I/O and commit evidence."""
    spans, rank = event["spans_ns"], event["rank"]
    names = ["tcp_worker_ready", "world_init", "tcp_world_ready", "device_check_sync",
             "runtime_evidence", "plan_build", "groups_init", "tcp_groups_ready",
             "model_build", "assignment", "optimizer_build", "pipeline_build", "samples_open",
             "tcp_load_start", "index_read_parse", "adam_state_alloc", "shards_read_install",
             "install_sync", "load_consensus", "tcp_load_done", "placement_evidence", "ready_evidence"]
    for i in range(7, 15):
        names.extend(f"{key}_{i}" for key in ("start_evidence", "tcp_step_start", *STEP_OPS,
                                              "commit_evidence", "tcp_commit"))
    if rank:
        names = [key for key in names if not key.startswith("tcp_")]
    compare("restart timer names", sorted(names), sorted(spans))
    ordered(spans, names)
    duration([event["spawn_ns"], spans[names[0]][0]])
    for key in names:
        if key.startswith("tcp_"):
            compare(key, raw["clock"]["sources_ns"][key[4:]], spans[key][0])
    if not (spans["tcp_load_start" if not rank else "samples_open"][1] <= load["start_ns"]
            <= spans["index_read_parse"][0] <= spans["install_sync"][1]
            <= load["end_ns"] <= spans["load_consensus"][0]):
        raise ValueError("load timer outside state installation")
    for step in raw["steps"]:
        i = step["iteration"]
        row = step["workers"][rank]
        for key, stamp in (("start", "start_ns"), ("commit", "end_ns")):
            start, end = spans[f"{key}_evidence_{i}"]
            if not start <= row[stamp] <= end:
                raise ValueError("step timestamp outside worker timer")
        compute = duration(spans[f"train_{i}"]) + duration(spans[f"device_sync_{i}"])
        compare("compute timer", row["compute_only_s"], compute / 1e9)
    if event["flush_ns"][0] < spans[names[-1]][1]:
        raise ValueError("worker log flush inside recovery")
    return duration(event["flush_ns"])


def recovery_timing(raw):
    first, second = raw["attempts"]
    clock = raw["clock"]
    compare("recovery timing version", 1, clock["timing_version"])
    observed, sent = clock["stages_ns"], clock["sources_ns"]
    reap, login = first["reap_timing"], raw["slurm"]["restart_timing"]
    ordered(reap, ("notify_ns", "evidence_ns", "kill_reap_ns"))
    ordered(login, ("cleanup_check_ns", "prepare_ns", "notify_ns"))
    compare("supervisor send", sent["supervisor"], reap["notify_ns"][0])
    compare("restart send", sent["restart"], login["notify_ns"][0])
    for attempt in raw["attempts"]:
        compare("node timer count", len(attempt["nodes"]), len(attempt["node_timing_ns"]))
    events = second["restart_timing"]
    compare("worker timers", list(range(len(second["physical"]))), [e["rank"] for e in events])
    loads = {e["rank"]: e for e in second["loads"]}
    flush = [worker_times(raw, e, loads[e["rank"]]) for e in events]
    spans = events[0]["spans_ns"]
    elapsed = {key: duration(pair) for key, pair in spans.items()}
    # These local intervals can overlap each other or waiting for other ranks.
    # Never sum node maxima, or subtract them from the observer wall.
    probes = [duration(pair) for pair in second["node_timing_ns"]]
    harness = dict(supervisor_notify_ns=duration(reap["notify_ns"]),
                   controller_evidence_ns=duration(reap["evidence_ns"]),
                   exit_receipts_ns_by_node=[duration(pair) for pair in first["node_timing_ns"]],
                   cleanup_check_ns=duration(login["cleanup_check_ns"]),
                   prepare_ns=duration(login["prepare_ns"]), restart_notify_ns=duration(login["notify_ns"]),
                   probe_ns_by_node=probes, deferred_flush_ns_by_rank=flush)
    # The probe on the head precedes Popen there. Do not use a maximum
    # across parallel nodes as a serial contribution on rank zero.
    prefix = observed["worker_ready"] - observed["injected"]
    cleanup = observed["restart"] - observed["supervisor"]
    launch = observed["worker_ready"] - observed["restart"]
    reap_ns = duration(reap["kill_reap_ns"])
    # Probe and agent both run inside the replacement head container.
    rendezvous = duration([second["node_timing_ns"][0][1], events[0]["spawn_ns"]])
    bootstrap = sent["worker_ready"] - events[0]["spawn_ns"]
    drain_gap = (cleanup - reap_ns - harness["controller_evidence_ns"]
                 - harness["cleanup_check_ns"] - harness["prepare_ns"])
    launch_gap = launch - probes[0] - rendezvous - bootstrap
    before_worker = dict(kill_reap_ns=reap_ns, drain_uncovered_ns=drain_gap,
                         probe_to_spawn_ns=rendezvous, rank0_bootstrap_ns=bootstrap,
                         launch_uncovered_ns=launch_gap)
    steps = []
    for i in range(7, 15):
        begin, end = f"step_start_{i}", f"commit_{i}"
        local = sent[end] - sent[begin]
        measured = sum(elapsed[f"{k}_{i}"] for k in STEP_OPS)
        overhead = elapsed[f"tcp_{begin}"] + elapsed[f"commit_evidence_{i}"]
        steps.append(dict(iteration=i, source_ns=local, operations_ns=measured, harness_ns=overhead,
                          uncovered_ns=local - measured - overhead,
                          receipt_delta_ns=observed[end] - observed[begin] - local))
    windows = {}
    for i in (7, 14):
        end = f"commit_{i}"
        # The closing send starts at the source boundary. Its cost belongs
        # only to a later window. Compare durations, never epochs across hosts.
        parts = {k: elapsed[k] for k, pair in spans.items() if pair[1] <= sent[end] and k != "tcp_" + end}
        evidence = sum(v for k, v in parts.items() if k.startswith("tcp_") or "evidence" in k)
        worker = sent[end] - sent["worker_ready"]
        wall = observed[end] - observed["injected"]
        gap = worker - sum(parts.values())
        delta = observed[end] - observed["worker_ready"] - worker
        # Independent measured sum uses only detection + notification from
        # the observer, then local non-overlapping controller, login and rank 0 timers.
        measured = (observed["supervisor"] - observed["injected"] + harness["controller_evidence_ns"]
                    + reap_ns + harness["cleanup_check_ns"] + harness["prepare_ns"]
                    + probes[0] + rendezvous + bootstrap + sum(parts.values()))
        residual = wall - measured
        compare("wall minus internal timers", residual, drain_gap + launch_gap + gap + delta)
        windows[end] = dict(wall_ns=wall, prefix_ns=prefix, worker_ns=worker,
                            worker_operations_ns=sum(parts.values()) - evidence, worker_harness_ns=evidence,
                            worker_uncovered_ns=gap, receipt_delta_ns=delta,
                            timers_ns=measured, wall_minus_timers_ns=residual)
    return dict(windows=windows, rank0_ns=elapsed, steps=steps, harness=harness, before_worker=before_worker)
