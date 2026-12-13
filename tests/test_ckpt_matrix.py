"""Offline v4 evidence, disk gates and handoff. All performance values are synthetic."""

from dataclasses import asdict
import json
from pathlib import Path
import tarfile

import pytest

from resihp import eval_nodes
from resihp.ckpt_launch import survivors
from resihp.ckpt_training import fixed_plan
from resihp.config import _parse_train
from resihp.eval import ROOT, digest, main, read, write
from resihp.measurements import export
from resihp.sample_cache import Samples, file_hash, witness
from scripts import run_ckpt_matrix as matrix
from scripts.report_ckpt_restart import report
from test_eval_atomic import shared_inputs


def make_runs(root, world):
    out = root / f"{world}g"
    shared_inputs(root / f"cache/{world}g/8b", read(ROOT / f"contracts/8b/{world}g/single_gpu.json"))
    main(["generate", "--method", "ckpt_restart", "--world-size", str(world),
          "--shared-cache-root", str(root / "cache"), "--output-dir", str(out)])
    return [Path(p) for p in read(out / "manifest.json")["runs"]]


def simulate(run, small_device=False):
    spec = read(run / "configs/soft-spec.json")
    c = _parse_train(read(run / "configs/train.json"))
    data = Samples(c)
    world = c.world_size
    nodes = [f"node{i}" for i in range(world // 8)]
    fault = bool(spec["faults"])
    launch = read(run / "launch.json")
    write(run / "launch.json", dict(launch, dirty=False, ordered_nodes=nodes))
    write(run / "status.json", dict(status="finished", synthetic=True, exit_code=0))
    rt = dict(hip="synthetic", torch="test", image=spec["image"], device_name="mock", memory_bytes=64 << 30)
    for gen in range(1 + int(fault)):
        folder = run / f"attempts/{gen}"
        stopped = fault and gen == 0
        physical = survivors(c) if gen else list(range(world))
        plan = fixed_plan(c, len(physical), 2 if gen else 0)
        order = [nodes[i // 8] for i in physical[::8]]
        for name in ("endpoint", "released"):
            write(folder / f"rdzv/{name}.json", dict(host="127.0.0.1", port=23455+gen, pid=3))
        (folder / "nodelist.txt").write_text("\n".join(order))
        (folder / "nodes").mkdir()
        (folder / "nodes/launch_ns").write_text(str(gen * 30 * 10**9))
        for i in range(len(order)):
            (folder / f"nodes/{i}.cleanup").write_text("absent")
        records = {}

        def emit(rank, kind, at, **extra):
            stream = records.setdefault(rank, [])
            stream.append(dict(event=kind, attempt=gen, generation=gen, run=run.name,
                               rank=rank, monotonic_ns=int(at*1e9), sequence=len(stream)+1, **extra))

        inputs = {s.tp_members[0]: [] for s in plan.stages if s.stage_id == 0}
        for p in plan.placements:
            if p.stage_id == 0:
                inputs[p.executor_ranks[0]].append(p.micro_batch)
        emit("controller", "controller_start", 31 if gen else 0)
        emit("controller", "observed_train_ready", 45 if gen else 1)
        if stopped:
            emit(0, "disk_space", 9, iteration=2, tensor_bytes=1600, required_bytes=2000,
                 available_bytes=300_000_000_000)
            emit(0, "fault_start", 20, event_id=0, iteration=2)
            emit("controller", "injection", 20, iteration=2, event_id=0, targets=[13], failed_ranks=[13])
            emit(13, "victim", 20, iteration=2, event_id=0)
            emit("controller", "failure_detected", 21, iteration=2, event_id=0, targets=[13])
        else:
            emit("controller", "observed_last_commit", 70 if gen else 26)
        emit("controller", "exit_codes", 28 if stopped else 72 if gen else 28,
             codes={str(r): -9 if stopped else 0 for r in plan.active_ranks})
        for r in plan.active_ranks:
            small = small_device and gen == 0
            actual = dict(rt, memory_bytes=48 << 30) if small and r == 13 else rt
            emit(r, "runtime", 0, runtime=rt, reference_runtime=actual, local_rank=r % 8,
                 memory_budget_bytes=(48 << 30)*7//10 if small else 36 << 30)
            emit(r, "placement", 0, layout_hash=plan.digest, input_batches=inputs, active=plan.active_ranks,
                 surviving=plan.active_ranks, stages=[asdict(s) for s in plan.stages])
            if gen:
                emit(r, "comm_start", 33)
                emit(r, "model_start", 36)
                emit(r, "load_start", 40)
                emit(r, "checkpoint_load", 45, duration_s=5. if r == 9 else 3., bytes=110, tensor_bytes=100,
                     fields=4, step=2)
                emit(r, "restored", 45, iteration=2, rollback_steps=0, effective_tokens=2*world*c.seq)
                emit(r, "step_start", 45, iteration=3)
            if stopped:
                emit(r, "checkpoint_save", 20, duration_s=10. if r == 7 else 8.,
                     fields=4 if r < 16 else 0, bytes=100*int(r < 16)+10*int(r == 0),
                     tensor_bytes=100*int(r < 16), step=2, writer_active=r < 16)
            emit(r, "train_ready", 45 if gen else 1, iteration=2 if gen else 0)
            for i in range(3 if gen else 1, 3 if stopped else c.iterations+1):
                saved = i == 2 and stopped
                now = (54 + (i-3)*4) if gen else 20 if saved else 1 + i*5
                emit(r, "commit", now, iteration=i, loss=1 / plan.config.dp, role_active=True,
                     compute_only_s=2., checkpoint_saved=saved, save_s=(10. if r == 7 else 8.) if saved else 0.,
                     consumed_samples=i*world, effective_tokens=i*world*c.seq, peak_bytes=100+r,
                     samples=[witness(data.arrays, (i-1)*world+j) for j in inputs.get(r, [])])
            if not stopped:
                emit(r, "finished", 71 if gen else 27, iteration=c.iterations)
        (folder / "events").mkdir()
        for r, rows in records.items():
            (folder / f"events/rank-{r}.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
    return export(run)


@pytest.mark.parametrize("world", [32, 64])
def test_four_case_contract_and_maxima(tmp_path, world, capsys):
    runs = make_runs(tmp_path, world)
    for run in runs:
        main(["run", "--run-dir", str(run), "--dry-run"])
        spec = read(run / "configs/soft-spec.json")
        assert spec["method"] == "ckpt_restart" and spec["runtime"] == "resihp"
        assert spec["workload_id"] == digest(spec["contract"])
        if world == 64 and spec["case_id"] == "no_fault":
            assert spec["workload_id"] == "47e4f205e794ea01a31f57bd95cba4f4e8236f658e957761ad1dfe2eec960633"
    base, fault = map(simulate, runs)
    assert base["status"] == "ok", base["issues"]
    assert fault["status"] == "ok", fault["issues"]
    assert base["checkpoint_save_count"] == 0 and base["stages"][0]["save_s"] is None
    assert fault["checkpoint_save_count"] == 1 and fault["stages"][0]["t_s"] is None
    assert fault["stages"][0]["save_s"] == 10 and fault["stages"][1]["save_s"] is None
    assert base["stages"][0]["t_s"] == 5 and fault["stages"][1]["t_s"] == 4
    assert fault["checkpoint_io"]["save"]["bytes_per_s"] == 161
    assert fault["checkpoint_io"]["load"]["slowest_rank"] == 17
    rec, = fault["recoveries"]
    assert rec["load_s"] == 5 and rec["wall_s"] == 34 and rec["net_s"] == 30
    assert rec["microbatches"] == 32 and rec["recovery_peak_bytes"] == 100 + world//2 - 1
    assert rec["rollback_steps"] == 0 and not rec["rollback_representative"]
    assert rec["restart_init_s"] == 10 and rec["teardown_s"] == 7
    assert rec["unattributed_s"] == 2 and rec["recovery_step_s"] == 9
    assert rec["active_ranks"] == list(range(8)) + list(range(16, world//2+8))
    raw = [run / "measurements/measurements.json" for run in runs]
    hashes = list(map(file_hash, raw))
    report([tmp_path], tmp_path / "report")
    assert list(map(file_hash, raw)) == hashes
    path = runs[-1] / "attempts/1/events/rank-9.jsonl"
    path.write_text("".join(row for row in path.read_text().splitlines(True) if "checkpoint_load" not in row))
    assert export(runs[-1])["status"] == "incomplete"


def test_new_attempt_uses_remaining_device_capacities(tmp_path):
    single = make_runs(tmp_path, 32)[1]
    result = simulate(single, small_device=True)
    assert result["status"] == "ok", result["issues"]
    assert result["attempt_memory_budget_bytes"] == [(48 << 30)*7//10, 36 << 30]


def test_probe_all_and_use_only_idle(monkeypatch):
    calls = []
    def output(args):
        calls.append(args)
        if args[0] == "squeue":
            return "999 8 x[0-7]\n23 8 n[0-7]"
        if args[0] == "scontrol":
            return " ".join(f"n{i}" for i in range(8))
        return "n0 busy\n" + "\n".join(f"n{i} TRUE_IDLE" for i in range(1, 8))
    monkeypatch.setattr(eval_nodes, "_output", output)
    assert eval_nodes.checkpoint_nodes("23", 4)[1] == ["n1", "n2", "n3", "n4"]
    assert "--jobid=23" in calls[-1] and "8" in calls[-1]
    with pytest.raises(ValueError, match="eligible"):
        eval_nodes.checkpoint_nodes("23", 8)


def test_matrix_requires_port_fix_and_published_branch(monkeypatch):
    from subprocess import CompletedProcess
    sha = "a"*40
    monkeypatch.setattr(matrix, "check_checkout", lambda expected: None)
    calls = []
    def run(args, **kwargs):
        calls.append(args)
        return CompletedProcess(args, int(args[1] == "merge-base" and not fixed), published)

    monkeypatch.setattr(matrix.subprocess, "run", run)
    fixed, published = False, "b"*40
    with pytest.raises(SystemExit, match="TCPStore"):
        matrix.verify_checkout(sha)
    fixed = True
    with pytest.raises(SystemExit, match="fetch"):
        matrix.verify_checkout(sha)
    published = sha
    matrix.verify_checkout(sha)
    assert calls[-2][-2:] == [matrix.PORT_FIX, sha] and calls[-1][-1] == matrix.REMOTE_REF


def test_report_space_change_before_worker_write(tmp_path, monkeypatch):
    from types import SimpleNamespace
    args = SimpleNamespace(expected_commit="a"*40, jobid="23")
    evidence = dict(input_sha256={}, sample_anchors=[], effective_model={})
    monkeypatch.setattr(matrix, "verify_checkout", lambda sha: None)
    monkeypatch.setattr(matrix, "prepare", lambda *a: (None, None, None, evidence))
    monkeypatch.setitem(matrix.CACHE_SIGNATURES, 32, digest(evidence))
    monkeypatch.setattr(matrix, "check_space", lambda c: {"remaining_bytes": 201_000_000_000})

    def evaluate(*a, **kw):
        write(tmp_path / "measurements/measurements.json",
              {"errors": [{"phase": "disk_space", "error": "shortfall=1 bytes"}]})
        raise matrix.subprocess.CalledProcessError(1, "run")

    monkeypatch.setattr(matrix, "evaluate", evaluate)
    with pytest.raises(SystemExit, match="single32 stopped before save: shortfall=1"):
        matrix.submit(tmp_path, "single32", args)
    assert not (tmp_path / "checkpoints").exists()


def test_matrix_gates_and_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix, "RUNS", tmp_path)
    monkeypatch.setattr(matrix, "verify_checkout", lambda sha: None)
    monkeypatch.setattr(matrix, "require_cache", lambda folder: None)
    calls = []
    monkeypatch.setattr(matrix.time, "sleep", calls.append)
    monkeypatch.setattr(matrix, "evaluate", lambda *a, **k: None)

    def submit(run, name, args):
        calls.append(name)
        write(run / "checkpoints/iter_0000002/index.json", {})
        (run / "checkpoints/iter_0000002/shard.bin").write_bytes(b"omitted")
        write(run / "measurements/measurements.json", {})

    monkeypatch.setattr(matrix, "submit", submit)
    out = tmp_path / "out"
    argv = ["--expected-commit", "a"*40, "--shared-cache-root", str(tmp_path), "--jobid", "23",
            "--output-root", str(out)]
    matrix.main(argv)
    assert calls == ["nofault32", 15, "single32", 15, "nofault64", 15, "single64"]
    with pytest.raises(SystemExit):
        matrix.main(argv)
    for case in matrix.CASES:
        with tarfile.open(out / f"{case}.tar.gz") as archive:
            assert len(archive.getnames()) > 1
            assert not any(name.endswith(".bin") for name in archive.getnames())
        assert (out / f"{case}.tar.gz.sha256").read_text().startswith(file_hash(out / f"{case}.tar.gz"))
    assert len(list(out.rglob("shard.bin"))) == 4
