"""Exercise the frozen SOFT CLI with synthetic caches, worker events and native references."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from resihp.eval import digest, main, read, topology, write
from test_eval_atomic import CASES, shared_inputs
from test_eval_contract import SOFT_CLI, fake_commits


def soft_reference(spec, identity):
    """Independent SOFT fixture for the importer's reference-evidence check."""
    faults = spec["faults"]
    # A slow synthetic clock keeps SOFT's expanded 78,480-second CSV small.
    step_s, recovery_s = 120, 240
    world = spec["world_size"]
    alive = set(range(world))
    stages, recoveries = [], []
    bounds = [0, *(f["iteration"] for f in faults), spec["train_iters"]]
    for i, window in enumerate(spec["contract"]["steady_window"]):
        if i:
            fault = faults[i-1]
            alive.difference_update(fault["kill_ranks"])
            recoveries.append(dict(event_id=i-1, iteration=fault["iteration"], failed_ranks=fault["kill_ranks"],
                                   active_ranks=sorted(alive), wall_s=recovery_s, rollback_s=0, recovery_credit_steps=1,
                                   detection_s=None, decision_s=None, comm_rebuild_s=None, state_transfer_s=None,
                                   restart_init_s=None, load_s=None, recovery_peak_bytes=None))
        stages.append(dict(t_s=step_s if window else None, save_s=None, window_iterations=window,
                           valid_steps=bounds[i+1]-bounds[i]-int(i > 0), initial_gpus=world, alive_gpus=len(alive),
                           active_gpus=len(alive), gpu_retention_ratio=1, active_fraction_of_initial=len(alive)/world,
                           gbs=spec["gbs"], gbs_consistent=True, effective_tokens_per_sample=2048 if window else None))
    fault_steps = [f["inject_step"] for f in faults]
    steps = [dict(iteration=i, compute_s=None if i in fault_steps else step_s,
                  commit_interval_s=recovery_s if i in fault_steps else step_s,
                  loss=1, batch_verified=True, gbs_consistent=True) for i in range(1, spec["train_iters"]+1)]
    return dict({k: spec[k] for k in ("schema_version", "mode", "world_size", "repeat_id", "model_name", "case_id",
                                      "config_id", "contract", "workload_id", "run_id", "method", "checkpoint_interval")},
                synthetic=True, status="ok", steps=steps, stages=stages, recoveries=recoveries,
                kind="validation" if spec["case_id"] == "continuous4" else "atomic", fault_steps=fault_steps,
                lifecycle=dict(init_s=1, teardown_s=1, source="synthetic CPU fixture"),
                parallel_identity=topology(spec), progress_highwater=spec["train_iters"], evidence_identity=identity)


@pytest.mark.skipif(not (SOFT_CLI.parent / "contracts/v4/measurements.schema.json").is_file(),
                    reason="requires SOFT_REPO with the frozen atomic256 contract")
def test_official_atomic_import(tmp_path, capsys):
    soft, shared, out = tmp_path/"soft", tmp_path/"shared", tmp_path/"resihp"
    manifest = soft/"manifest.json"

    def cli(script, *args, check=True):
        proc = subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, encoding="utf-8")
        if check:
            assert proc.returncode == 0, proc.stderr
        return proc

    cli(SOFT_CLI, "generate", "--mode", "atomic256", "--world-size", 256, "--output-dir", soft)
    evidence = {}
    for path in read(manifest)["runs"]:
        s = read(path)
        if s["method"] != "soft":
            continue
        cli(SOFT_CLI.with_name("validate_contract.py"), "spec", path)
        model = s["model_name"]
        if model not in evidence:
            evidence[model] = shared_inputs(shared/model, s)
        native = Path(s["output_dir"])
        write(native/"evidence.json", evidence[model])
        write(native/"measurements/measurements.json", soft_reference(s, evidence[model]))

    main(["generate", "--world-size", "256", "--soft-manifest", str(manifest), "--shared-cache-root", str(shared),
          "--output-dir", str(out)])
    runs = {}
    for p in read(out/"manifest.json")["runs"]:
        run = Path(p)
        spec = read(run/"configs/soft-spec.json")
        runs[spec["model_name"], spec["case_id"]] = run
    assert set(runs) == set(CASES)
    capsys.readouterr()
    for case in CASES:  # Exercise the 14b single_gpu gate first.
        run = runs[case]
        main(["run", "--run-dir", str(run), "--dry-run"])
        preview = json.loads(capsys.readouterr().out)
        assert preview["input_status"] == "verified shared cache and worker configs"
        write(run/"dry-run.json", preview)
        fake_commits(run, read(run/"configs/soft-spec.json"), prepared=True, host_overhead=120)
        main(["export", "--run-dir", str(run)])
        assert capsys.readouterr().out.strip() == "ok", read(run/"measurements/measurements.json")["issues"]

    main(["export", "--run-dir", str(runs[CASES[0]])])  # Pair the first gate with its no_fault measurement.
    for run in runs.values():
        path = run/"measurements/measurements.json"
        m, s = read(path), read(run/"configs/soft-spec.json")
        assert m["status"] == "ok" and m["progress_highwater"] == s["train_iters"] and m["ettr"] > 0
        assert m["workload_id"] == s["workload_id"] and m["contract"] == s["contract"]
        assert all(step["loss"] == 1 for step in m["steps"])
        assert [stage["window_iterations"] for stage in m["stages"]] == s["contract"]["steady_window"]
        assert [r["failed_ranks"] for r in m["recoveries"]] == [f["kill_ranks"] for f in s["faults"]]
        if s["case_id"] == "single_gpu":
            policy = m["continuous_policy"]
            assert policy["rule"] == "rank_trace" and policy["trace_hash"] == digest(s["contract"]["continuous_trace"])
            if s["model_name"] == "14b":
                check = read(runs["14b", "continuous4"]/"measurements/measurements.json")
                assert policy["active_after"] == [r["active_ranks"] for r in check["recoveries"]]
        imported = cli(SOFT_CLI, "import-measurements", "--manifest", manifest, "--input", path)
        assert read(Path(imported.stdout.strip())) == m
    assert len(list((soft/"imports").glob("*.json"))) == 10

    original = runs[CASES[0]]/"measurements/measurements.json"
    changed = read(original)
    changed["evidence_identity"]["sample_anchors"]["0"] = "f"*64
    write(tmp_path/"wrong-anchor.json", changed)
    rejected = cli(SOFT_CLI, "import-measurements", "--manifest", manifest, "--input", tmp_path/"wrong-anchor.json",
                   check=False)
    assert rejected.returncode != 0 and "evidence must match" in rejected.stderr
    cli(SOFT_CLI, "simulate", "--manifest", manifest)
    rows = [r for r in read(soft/"simulation/results.json")["rows"] if r["method"] == "resihp"]
    assert len(rows) == 12 * 6
    assert all(r["status"] == "ok" and r["samples_per_s"] > 0 for r in rows), {
        (r["model_name"], r["case_id"], r["status"], r.get("reason")) for r in rows if r["status"] != "ok"}


@pytest.mark.skipif(not (SOFT_CLI.parent / "contracts/v4/measurements.schema.json").is_file(),
                    reason="requires SOFT_REPO with the frozen atomic256 contract")
@pytest.mark.parametrize("aborted", [True, False], ids=["confirmed-abort", "missing-recovery-end"])
def test_official_partial_recovery_import(tmp_path, aborted):
    soft = tmp_path/"soft"
    subprocess.run([sys.executable, str(SOFT_CLI), "generate", "--mode", "atomic256", "--world-size", "256",
                    "--method", "soft", "--model", "14b", "--case", "single_gpu", "--output-dir", str(soft)], check=True)
    manifest = soft/"manifest.json"
    spec = read(read(manifest)["runs"][0])
    run = tmp_path/"resihp-14b-single_gpu-r0"
    run.mkdir()
    identity = fake_commits(run, spec, aborted=aborted)
    if not aborted:
        path = run/"attempts/0/events/rank-controller.jsonl"
        rows = [line for line in path.read_text().splitlines() if json.loads(line)["event"] != "returned"]
        path.write_text("\n".join(rows))
    write(Path(spec["output_dir"])/"measurements/measurements.json", soft_reference(spec, identity))
    main(["export", "--run-dir", str(run)])
    path = run/"measurements/measurements.json"
    m = read(path)
    if aborted:
        assert m["status"] == "aborted" and m["progress_highwater"] == 2
        assert m["recoveries"][0]["active_ranks"] == [] and m["recoveries"][0]["wall_s"] is None
    else:
        assert m["status"] == "incomplete" and m["recoveries"] == [] and len(m["stages"]) == 1
    subprocess.run([sys.executable, str(SOFT_CLI), "import-measurements", "--manifest", str(manifest),
                    "--input", str(path)], check=True)
