"""CPU acceptance for the four weak-scaling matrices and their declared physical traces."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from resihp import eval_nodes
from resihp.atomic_traces import projection_traces
from resihp.eval import ROOT, digest, main, read, write
from resihp.measurements import continuous_policies
from test_eval_atomic import CASES, atomic_spec, shared_inputs
from test_eval_contract import DCU_CAPACITY_BYTES, fake_commits


# Independent expected results of SOFT's seed-1234 sampling without replacement.
RANKS = {32: [13], 64: [13, 58], 128: [13, 108, 65, 23], 256: [13, 208, 121, 38, 9, 32, 242, 250]}
BASE_D = [600, 1800, 3600, 7200, 30960, 78480]


def weak_events(world):
    return [dict(event_id=i, kill_ranks=[rank]) for i, rank in enumerate(RANKS[world])]


def make_matrix(root, world, shared):
    cases = CASES if world == 256 else [("8b", "no_fault"), ("8b", "single_gpu")]
    runs, evidence = [], {}
    for model, case in cases:
        spec = atomic_spec(root, model, case)
        contract = spec["contract"]
        if world != 256:
            spec.update(world_size=world, gbs=world)
            contract.update(world_size=world, gbs=world)
            del contract["continuous_trace"]
            trace = weak_events(world)
            if world == 32:
                contract["continuous_trace"] = trace
            elif world == 64:
                contract["continuous_traces"] = [dict(name="weak_scaling", events=trace)]
            else:
                contract["weak_scaling_trace"] = trace
                contract["mtbf_s"] = [2*d for d in BASE_D]
        elif model == "8b":
            four_events = contract.pop("continuous_trace")
        spec["workload_id"] = digest(contract)
        del spec["config_id"]
        spec["config_id"] = digest(spec)
        path = root/"configs"/spec["run_id"]/"spec.json"
        write(path, spec)
        runs.append(str(path))
        if model not in evidence:
            cache = shared/f"{world}g"/model
            evidence[model] = shared_inputs(cache, spec)
            data = read(cache/"cache.json")
            write(cache/"cache.json", dict(data, reference_contract=contract))
        write(Path(spec["output_dir"])/"evidence.json", evidence[model])
    manifest = dict(schema_version=4, mode="atomic256", world_size=world, runs=runs)
    if world == 256:
        manifest["continuous_traces"] = [four_events, weak_events(world)]
    path = root/"manifest.json"
    write(path, manifest)
    return path


def test_four_scale_matrix(tmp_path, capsys, monkeypatch):
    shared = tmp_path/"shared"
    coverage = []
    monkeypatch.setattr(eval_nodes, "select_nodes", lambda *_: pytest.fail("scheduler called in dry-run"))
    for world in RANKS:
        manifest = make_matrix(tmp_path/"soft"/f"{world}g", world, shared)
        out = tmp_path/"resihp"/f"{world}g"
        main(["generate", "--world-size", str(world), "--soft-manifest", str(manifest),
              "--output-dir", str(out), "--shared-cache-root", str(shared)])
        capsys.readouterr()
        runs = [Path(p) for p in read(out/"manifest.json")["runs"]]
        assert len(runs) == (10 if world == 256 else 2)
        if world == 256:
            assert runs[0].name == "resihp-14b-single_gpu-r0"
        for run in runs:
            spec = read(run/"configs/soft-spec.json")
            meta = read(run/"manifest.json")
            main(["run", "--run-dir", str(run), "--dry-run"])
            preview = json.loads(capsys.readouterr().out)
            assert preview["ordered_nodes"] == [f"node{i:02}" for i in range(world//8)]
            assert preview["nodes"] == world//8 and preview["ranks_per_node"] == 8
            assert Path(meta["cache"]).parent == shared/f"{world}g"/spec["model_name"]
            assert not (run/"attempts").exists()
            if spec["model_name"] == "8b":
                assert meta["parallel_identity"] == dict(tp=4, pp=4, dp=world//16, recompute=False)
                assert spec["gbs"] == world and spec["repeat_id"] == 0
            fake_commits(run, spec, prepared=True, host_overhead=120)
            main(["export", "--run-dir", str(run)])
            assert capsys.readouterr().out.strip() == "ok", read(run/"measurements/measurements.json")["issues"]
        if world == 256:
            main(["export", "--run-dir", str(runs[0])])
            capsys.readouterr()
        for run in runs:
            spec = read(run/"configs/soft-spec.json")
            m = read(run/"measurements/measurements.json")
            assert m["workload_id"] == spec["workload_id"] and m["contract"] == spec["contract"]
            assert m["progress_highwater"] == spec["train_iters"] and m["ettr"] > 0
            assert m["applicable_intervals_s"] == [d * 256//world for d in BASE_D]
            assert [s["window_iterations"] for s in m["stages"]] == spec["contract"]["steady_window"]
            if (spec["model_name"], spec["case_id"]) != ("8b", "single_gpu"):
                continue
            trace = weak_events(world)
            runtime = [dict(capacity_bytes=DCU_CAPACITY_BYTES) for _ in range(world)]
            if world in (128, 256):
                # TP2 on the embedding stage exceeds 36 GiB at rank 65/208.
                # Verify the feasible prefix without publishing an invented full trajectory.
                assert "continuous_policy" not in m and not m.get("continuous_policies")
                assert m["weak_scaling_unavailable"] == "rank transitions could not be verified"
                n = {128: 2, 256: 1}[world]
                assert not continuous_policies(run, spec, m, runtime, {"weak_scaling": trace[:n+1]})
                trace = trace[:n]
                policy = continuous_policies(run, spec, m, runtime, {"weak_scaling": trace})["weak_scaling"]
            else:
                policy = m["continuous_policy"]
            assert policy["trace_hash"] == digest(trace) and policy["rule"] == "rank_trace"
            assert len(policy["active_after"]) == len(trace)
            assert policy["active_after"][0] == m["recoveries"][0]["active_ranks"]
            mismatched = dict(m, recoveries=[dict(m["recoveries"][0], active_ranks=[0])])
            assert not continuous_policies(run, spec, mismatched, runtime, {"weak_scaling": trace})
            # Each sampled victim hits a different TP4 group. Its lowest two
            # surviving ranks form the new TP2 stage; the other survivor idles.
            active = set(range(world))
            for victim, actual in zip(RANKS[world], policy["active_after"]):
                group = set(range(victim//4*4, victim//4*4+4))
                active -= group
                active.update(sorted(group - {victim})[:2])
                assert actual == sorted(active)
            for d, actual in zip(BASE_D, m["applicable_intervals_s"]):
                coverage.append(dict(world_size=world, reference_mtbf_s=d, interval_s=actual,
                                     trace_hash=policy["trace_hash"], fault_count=len(policy["active_after"])))
    assert len(coverage) == len({(r["world_size"], r["reference_mtbf_s"]) for r in coverage}) == 24
    write(tmp_path/"coverage.json", coverage)


@pytest.mark.parametrize("bad", ["length", "first", "duplicate", "seed", "out_of_range", "control", "boundary"])
def test_reject_bad_weak_trace(tmp_path, bad):
    spec = atomic_spec(tmp_path, "8b", "single_gpu")
    trace = weak_events(256)
    if bad == "length":
        trace.pop()
    elif bad == "boundary":
        trace[1].update(iteration=2, inject_step=2)
    else:
        index, rank = {"first": (0, 12), "duplicate": (1, 13), "seed": (1, 209),
                       "out_of_range": (1, 256), "control": (1, 7)}[bad]
        trace[index]["kill_ranks"] = [rank]
    with pytest.raises(ValueError, match="weak_scaling"):
        projection_traces(spec, dict(weak_scaling_trace=trace))


@pytest.mark.parametrize("world", RANKS)
def test_required_idle_nodes(world, monkeypatch):
    n = world//8
    hosts = [*sorted(eval_nodes.BLACKLIST)[:1], *(f"node{i:02}" for i in range(n+2))]
    size = len(hosts)
    queue = f"999 {n-1} short\n900 {n} smaller\n9 {size} older\n10 {size} chosen"

    def query(argv, **kwargs):
        if argv[0] == "squeue":
            assert "-u" in argv and "RUNNING" in argv
            return queue
        if argv[0] == "scontrol":
            assert argv[-1] == "chosen"
            return "\n".join(reversed(hosts))
        assert argv == eval_nodes.idle_command(10, "chosen", size)
        return "\n".join(f"{h} {'BUSY' if h == 'node00' else 'TRUE_IDLE'}" for h in hosts)

    monkeypatch.setattr(eval_nodes.subprocess, "check_output", query)
    assert eval_nodes.select_nodes(n)[:2] == ("10", [f"node{i:02}" for i in range(1,n+1)])
    queue = f"999 {n-1} short"
    with pytest.raises(ValueError, match=f"at least {n}"):
        eval_nodes.select_nodes(n)
    queue = f"10 {size} chosen"
    hosts[-1] = "a14r4n12"
    hosts[-2] = "a14r4n14"
    with pytest.raises(ValueError, match=f"need {n}"):
        eval_nodes.select_nodes(n)


def test_explicit_cache_and_evidence(tmp_path, capsys):
    shared = tmp_path/"shared"
    manifest = make_matrix(tmp_path/"32", 32, shared)
    make_matrix(tmp_path/"64", 64, shared)
    for size in (32, 64):
        cache = shared/f"{size}g"/"8b"
        out = tmp_path/f"use-{size}"
        main(["generate", "--world-size", "32", "--model", "8b", "--case", "single_gpu",
              "--soft-manifest", str(manifest), "--output-dir", str(out),
              "--cache", str(cache/"samples.json"), "--effective", str(cache/"effective.json")])
        run = Path(read(out/"manifest.json")["runs"][0])
        if size == 64:
            assert read(run/"status.json")["status"] == "blocked"
            with pytest.raises(ValueError, match="shared cache (world_size|gbs|dataset length)"):
                main(["run", "--run-dir", str(run), "--dry-run"])
            continue
        main(["run", "--run-dir", str(run), "--dry-run"])
        assert "verified shared cache" in capsys.readouterr().out
        path = Path(read(run/"manifest.json")["reference_dir"])/"evidence.json"
        identity = read(path)
        bad = dict(identity, sample_anchors=dict(identity["sample_anchors"], **{"0": "corrupt"}))
        write(path, bad)
        with pytest.raises(ValueError, match="shared sample anchors"):
            main(["run", "--run-dir", str(run), "--dry-run"])
        write(path, identity)


def test_shell_32_gpu_dry_run(tmp_path):
    bash = str(Path(shutil.which("git")).parents[1]/"bin/bash.exe") if os.name == "nt" else "bash"
    run = tmp_path/"run"
    write(run/"configs/soft-spec.json", {"mode": "atomic256"})
    # Git Bash needs POSIX paths for the shell gate; Windows Python receives the
    # translated arguments. Supply python3 under the name used in the image.
    if os.name == "nt":
        wrapper = tmp_path/"python3"
        wrapper.write_bytes(b'#!/bin/sh\nexec python "$@"\n')
        out = subprocess.check_output([bash, "-c", 'cygpath -u "$1"', "_", str(run)], text=True).strip()
    else:
        out = str(run)
    cmd = [bash, str(ROOT/"scripts/launch_dcu.sh"), "--world-size", "32", "--jobid", "offline",
           "--config", "train.json", "--faults", "faults.json", "--output-dir", out,
           "--nodelist", "node[00-03]", "--dry-run"]
    res = subprocess.run(cmd, env=dict(os.environ, REPO_DIR=ROOT.as_posix(),
                                       PATH=str(tmp_path)+os.pathsep+os.environ["PATH"]),
                         capture_output=True, text=True)
    assert res.returncode == 0 and "4 nodes x 8 workers" in res.stdout, res.stderr
    assert not (run/"attempts").exists()


def test_bind_published_trace_without_changing_signed_spec(tmp_path, monkeypatch):
    soft = tmp_path/"provider/experiments/e2e_eval"
    soft.mkdir(parents=True)
    (soft/"weak_scaling.py").write_text(f"def fault_ranks(n):\n    return {RANKS!r}[n]\n")
    monkeypatch.setenv("SOFT_REPO", str(tmp_path/"provider"))
    spec = atomic_spec(tmp_path/"reference", "8b", "single_gpu")
    path = tmp_path/"reference/spec.json"
    write(path, spec)
    manifest = tmp_path/"reference/manifest.json"
    write(manifest, dict(schema_version=4, mode="atomic256", world_size=256, runs=[str(path)]))
    out = tmp_path/"resihp"
    main(["generate", "--world-size", "256", "--model", "8b", "--case", "single_gpu",
          "--soft-manifest", str(manifest), "--output-dir", str(out)])
    run = Path(read(out/"manifest.json")["runs"][0])
    assert read(run/"configs/soft-spec.json") == read(path) == spec
    traces = projection_traces(spec, read(run/"manifest.json"))
    assert traces == {"continuous4": spec["contract"]["continuous_trace"], "weak_scaling": weak_events(256)}


def test_256_manifest_trace_list_and_missing_weak_trace(tmp_path, monkeypatch):
    shared = tmp_path/"shared"
    manifest = make_matrix(tmp_path/"reference", 256, shared)
    data = read(manifest)
    legacy, weak = data.pop("continuous_traces")
    spec = next(s for s in map(read, data["runs"]) if s["model_name"] == "8b")
    assert projection_traces(spec, {"continuous_traces": [weak, legacy]}) == {
        "weak_scaling": weak, "continuous4": legacy}
    write(manifest, data)
    monkeypatch.setenv("SOFT_REPO", str(tmp_path/"absent"))
    with pytest.raises(ValueError, match="missing 8b weak_scaling trace"):
        main(["generate", "--world-size", "256", "--soft-manifest", str(manifest),
              "--output-dir", str(tmp_path/"out"), "--shared-cache-root", str(shared)])
