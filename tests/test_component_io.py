"""M2 rotation and M3 state installation with real local CPU/Gloo workers."""

from dataclasses import replace
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pytest
import torch
import torch.distributed as dist

from resihp import ckpt_io
from resihp.ckpt_training import fixed_plan
from resihp.config import TrainConfig
from resihp.qwen_state import Run, commit_progress
from resihp.sample_cache import file_hash
from test_ckpt_io import _run, _same_state
from test_qwen_e2e import _groups, cache
from test_qwen_rollback import group


def test_14b_space_gate(monkeypatch):
    c = TrainConfig(5120, 40, 40, 1024, 1, 1234, 4, 8, 8, 20, ffn=17408, groups=8, kv=128,
                    vocab=152576, dtype="bfloat16")
    assert ckpt_io.checkpoint_size(c) == (206_848_051_200, 206_863_985_664)
    available = 266_863_985_664
    calls = []

    def df(cmd, **kwargs):
        assert kwargs["stdin"] == subprocess.DEVNULL
        calls.append(cmd[1])
        return "Disk report" if cmd[1] == "-h" else f"Avail\n{available}"

    monkeypatch.setattr(subprocess, "check_output", df)
    info = ckpt_io.check_space(c, m2=True)
    assert info["minimum_free_bytes"] == available
    assert info["remaining_bytes"] == info["reserve_bytes"] == 60_000_000_000
    available -= 1
    with pytest.raises(OSError, match="shortfall=1 bytes"):
        ckpt_io.check_space(c, m2=True)
    assert calls == ["-h", "-B1", "-h", "-B1"]


@pytest.mark.parametrize("stage,minimum", [
    *((s, 30_000_000_000) for s in ("prepare", "smoke", "m5", "m1", "native_tp4", "native_tp1", "pack-small", "pack")),
    ("m2", 266_863_985_664),
    *((s, 60_000_000_000) for s in ("m3a", "m3b", "m4dp4", "m4dp2", "m4dp1")),
])
def test_stage_disk_thresholds(stage, minimum, monkeypatch, capsys):
    from resihp.component_run import check_disk

    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(cmd[1]))

    def df(cmd, **kwargs):
        calls.append(cmd[1])
        return f"Avail\n{free}"

    monkeypatch.setattr(subprocess, "check_output", df)
    free = minimum
    check_disk(stage)
    free -= 1
    with pytest.raises(OSError, match="shortfall=1 bytes"):
        check_disk(stage)
    assert calls == ["-h", "-B1", "-h", "-B1"]
    assert capsys.readouterr().out.splitlines() == [
        f"[{stage}] minimum_free_bytes={minimum} available_bytes={n}" for n in (minimum, minimum-1)]


@pytest.mark.parametrize("cursor", [768, 6144])
def test_m2_published_snapshot_cursor(tmp_path, cursor):
    from resihp.component_run import snapshot
    from resihp.eval import write

    index = tmp_path / "m2/checkpoints/iter_0000006/index.json"
    write(index, dict(version=4, step=6, cursor=cursor, config_id="v2", effective_tokens=123))
    ranks = []
    for rank in range(32):
        (index.parent / f"step-6-rank-{rank}.bin").write_bytes(b"data")
        ranks.append(dict(rank=rank, writer_active=True, tensor_bytes=4, index_bytes=index.stat().st_size))
    source = dict(saves=[dict(index_sha256=file_hash(index), ranks=ranks)], steps=[dict(effective_tokens=123)])
    if cursor == 6144:
        assert snapshot(tmp_path, source, "v2", 1024) == str(index)
    else:
        with pytest.raises(ValueError, match="invalid M2"):
            snapshot(tmp_path, source, "v2", 1024)


def _model(root, dp=1):
    c = cache(root)
    # Expand the existing eight-row toy dataset to cover the selected batches.
    path = Path(c.cache)
    meta = json.loads(path.read_text())
    for key, entry in meta["arrays"].items():
        arr = root / entry["file"]
        rows = np.arange(20)
        np.save(arr, rows if key == "sample_ids" else np.load(arr)[rows % 8])
        entry["sha256"] = file_hash(arr)
    path.write_text(json.dumps(meta))
    return replace(c, tp=1, dp=dp, batch_size=dp, iterations=20 // dp, dropout=.1,
                   lr_decay_iters=18, initial_layer_ranges=[[0, 2]])


@pytest.fixture
def workspace(monkeypatch, tmp_path):
    monkeypatch.setattr(ckpt_io, "HOME", str(tmp_path))
    root = tmp_path / "harry/lxh/e2e_runs/fixture/m2"
    root.mkdir(parents=True)
    return root


def test_component_worker_uses_last_save_and_resumes_at_seven(group, workspace, monkeypatch):
    from types import SimpleNamespace
    from resihp import component_clock, qwen_worker
    from resihp.component_run import snapshot
    from resihp.config import FailureEvent
    from resihp.eval import write
    from resihp.measurements import events_by_kind

    c = _model(workspace)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("RESIHP_METHOD", "ckpt_restart")
    def check_rotated(c, m2):
        assert m2 and ckpt_io.M2_MIN_FREE == 266_863_985_664
        assert not list((workspace / "checkpoints").glob("iter_*"))
        return dict(minimum_free_bytes=ckpt_io.M2_MIN_FREE, available_bytes=ckpt_io.M2_MIN_FREE)

    monkeypatch.setattr(ckpt_io, "check_space", check_rotated)
    sources = {}

    def send(name):
        # No per-step JSONL, even at the final marker.
        assert not (workspace.parent / "m3b/attempts/1/events/rank-0.jsonl").exists()
        sources[name] = time.monotonic_ns()
        return sources[name]

    monkeypatch.setattr(component_clock, "send", send)

    def launch(stage, attempt, count, **spec):
        # Each generation receives a fresh environment from the agent.
        monkeypatch.setenv("TRITON_CACHE_DIR", "/tmp/resihp-rank-0/triton")
        monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "/tmp/resihp-rank-0/inductor")
        ctl = SimpleNamespace(world_size=1, tp_group=group, world_group=group, executor_group=group,
                              gradient_groups={}, boundary_groups={}, store=SimpleNamespace(set=lambda *a: None),
                              shutdown=lambda: None, build_training_groups=lambda p: None,
                              training_step=lambda: ctl.training_run.step(),
                              attach_run=lambda run, **kw: setattr(ctl, "training_run", run))
        monkeypatch.setattr(qwen_worker.ControlPlane, "initialize", lambda **kw: ctl)
        run = workspace.parent / stage
        write(run / "configs/soft-spec.json", dict(method="ckpt_restart", mode="ckpt_components",
                                                    stage=stage, env={}, **spec))
        monkeypatch.setenv("RESIHP_RUN_DIR", str(run))
        monkeypatch.setenv("RESIHP_ATTEMPT", str(attempt))
        monkeypatch.setenv("RESIHP_COMPONENT_STAGE", stage)
        monkeypatch.setenv("RESIHP_SPAWN_NS", str(time.monotonic_ns()))
        loaded = SimpleNamespace(train=replace(c, iterations=count), failures=[FailureEvent(6, 33)] if spec else [])
        qwen_worker.train(loaded, None, torch.device("cpu"))
        issues = []
        events = events_by_kind(run, [], issues, attempt)
        assert not issues
        return events

    saved = launch("m2", 0, 6)
    assert [e["iteration"] for e in saved["disk_space"]] == [4, 5, 6]
    assert [e["step"] for e in saved["checkpoint_save"]] == [4, 5, 6]
    assert [e["step"] for e in saved["checkpoint_cleanup"]] == [4, 5]
    final = saved["checkpoint_save"][-1]
    folder = workspace / "checkpoints/iter_0000006"
    assert final["directory_inode"] == folder.stat().st_ino
    assert final["written_files"] == {p.name: [p.stat().st_ino, p.stat().st_size] for p in folder.iterdir()}
    meta = dict(saves=[dict(ranks=saved["checkpoint_save"][-1:])], steps=saved["commit"])
    path = workspace / "checkpoints/iter_0000006/index.json"
    with pytest.raises(ValueError, match="invalid M2"):
        snapshot(workspace.parent, meta, c.config_id, 1024)  # toy cursor 6, production cursor 6144
    resumed = launch("m3b", 1, 14, checkpoint_path=str(path))
    assert [e["optimizer_step"] for e in resumed["commit"]] == list(range(7, 15))
    assert resumed["commit"][0]["samples"][0][0] == 6
    assert not resumed["checkpoint_save"] and not resumed["replay"]
    assert list(sources) == list(component_clock.PHASES[5:])
    check_worker_timing(resumed, sources)


def check_worker_timing(events, sources):
    """Real CPU worker intervals, synthetic multi-host prefix and signed TCP jitter."""
    from resihp.component_timing import recovery_timing

    event, = events["restart_timing"]
    spans = event["spans_ns"]
    assert spans["optimizer_build"][1] <= spans["adam_state_alloc"][0]
    assert spans["tcp_commit_14"][1] <= event["flush_ns"][0]
    # CPU/Gloo skips the accelerator inventory exchange.
    spans["device_check_sync"] = [spans["tcp_world_ready"][1]] * 2
    first = dict(nodes=["a"], node_timing_ns=[[10, 50]],
                 reap_timing=dict(notify_ns=[12, 20], evidence_ns=[20, 21], kill_reap_ns=[21, 45]))
    spawn = event["spawn_ns"]
    second = dict(nodes=["b"], node_timing_ns=[[spawn-100, spawn-80]], physical=[0],
                  loads=events["checkpoint_load"], restart_timing=[event])
    login = dict(cleanup_check_ns=[5, 6], prepare_ns=[6, 9], notify_ns=[9, 15])
    observed = {key: t + 500_000 for key, t in sources.items()}
    observed["commit_7"] -= 17
    observed["commit_14"] += 23
    observed.update(injected=spawn+497_000, supervisor=spawn+498_000, restart=spawn+499_000)
    raw = dict(clock=dict(stages_ns=observed, sources_ns=dict(sources, supervisor=12, restart=9),
                          timing_version=1), attempts=[first, second], slurm=dict(restart_timing=login),
               steps=[dict(iteration=c["iteration"], workers=[dict(start_ns=s["monotonic_ns"],
                           end_ns=c["monotonic_ns"], compute_only_s=c["compute_only_s"])])
                      for s, c in zip(events["step_start"], events["commit"])])
    timing = recovery_timing(raw)
    assert timing["before_worker"]["probe_to_spawn_ns"] == 80
    assert timing["before_worker"]["launch_uncovered_ns"] == 900
    assert timing["before_worker"]["drain_uncovered_ns"] == 971
    for name, jitter in (("commit_7", -17), ("commit_14", 23)):
        w = timing["windows"][name]
        assert w["worker_harness_ns"] > 0
        assert w["receipt_delta_ns"] == jitter
        prefix = timing["before_worker"]
        assert w["wall_minus_timers_ns"] == (w["worker_uncovered_ns"] + jitter
                                             + prefix["drain_uncovered_ns"] + prefix["launch_uncovered_ns"])
        assert w["wall_ns"] == (w["prefix_ns"] + w["worker_operations_ns"] + w["worker_harness_ns"]
                                + w["worker_uncovered_ns"] + jitter)
        assert w["wall_ns"] == w["timers_ns"] + w["wall_minus_timers_ns"]
    assert timing["steps"][0]["receipt_delta_ns"] == -17
    raw["steps"][0]["workers"][0]["compute_only_s"] += .1
    with pytest.raises(ValueError, match="compute timer"):
        recovery_timing(raw)
    spans["optimizer_build"][0] = spans["model_build"][0]
    with pytest.raises(ValueError, match="overlapping"):
        recovery_timing(raw)
    del spans["adam_state_alloc"]
    with pytest.raises(ValueError, match="timer names"):
        recovery_timing(raw)


def test_three_saves_and_lr_floor(group, workspace):
    plan = fixed_plan(_model(workspace), 1, 0)
    decay = plan.config.lr_decay_iters
    run = _run(plan, group)
    for step in range(1, 21):
        run.step()
        assert commit_progress(run, plan, group) == step
        actual = run.runtime.optimizer.adam.param_groups[0]["lr"]
        expected = 1e-6 + 4.5e-6 * (1 + math.cos(math.pi * min(decay, step - 1) / decay))
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-18)
        if step in (4, 5, 6):
            slot = ckpt_io.reserve_slot(workspace, step)
            path = slot.directory / "index.json"
            saved = ckpt_io.save(run, path, plan, group, True, slot=slot)
            assert saved["start_ns"] < saved["shard_end_ns"] <= saved["published_ns"] <= saved["end_ns"]
            assert saved["blocking_s"] == saved["duration_s"] == (saved["end_ns"] - saved["start_ns"]) / 1e9
            assert saved["index_bytes"] == path.stat().st_size
            if step < 6:
                cleaned = slot.retire()
                assert cleaned["start_ns"] >= saved["end_ns"]
                assert cleaned["bytes"] == saved["bytes"] and cleaned["files"] == 2
                assert not slot.directory.exists()
            else:
                with pytest.raises(OSError, match="retained"):
                    slot.retire()
                restored = _run(replace(plan, step=step), group, False)
                loaded = ckpt_io.load(restored, path, replace(plan, step=step), group, "cpu")
                assert loaded["duration_s"] == (loaded["end_ns"] - loaded["start_ns"]) / 1e9
                assert loaded["start_unix_ns"] >= saved["published_unix_ns"] > 0
                _same_state(run, restored)
                run = restored
    assert list((workspace / "checkpoints").iterdir()) == [workspace / "checkpoints/iter_0000006"]


@pytest.mark.parametrize("damage", ["extra", "swapped", "unpublished"])
def test_refuse_foreign_files(group, workspace, damage):
    slot = ckpt_io.reserve_slot(workspace, 4)
    index = slot.directory / "index.json"
    shard = slot.directory / "step-4-rank-0.bin"
    if damage != "unpublished":
        plan = fixed_plan(_model(workspace), 1, 0)
        run = _run(plan, group)
        for _ in range(4):
            run.step()
            commit_progress(run, plan, group)
        ckpt_io.save(run, index, plan, group, True, slot=slot)
    if damage == "extra":
        (slot.directory / "foreign").write_text("untouched")
    elif damage == "swapped":
        shard.rename(workspace / "original.bin")
        shard.write_bytes((workspace / "original.bin").read_bytes())
    else:
        index.write_text("foreign")
    before = {p: p.read_bytes() for p in slot.directory.iterdir()}
    with pytest.raises(OSError):
        slot.retire()
    assert before == {p: p.read_bytes() for p in slot.directory.iterdir()}


def test_reject_outside_and_reserved_names(workspace, tmp_path):
    for path in (tmp_path, workspace / "iter_0000002", workspace / "measurements"):
        path.mkdir(exist_ok=True)
        with pytest.raises(OSError):
            ckpt_io.reserve_slot(path, 4)
    with pytest.raises(OSError):
        ckpt_io.reserve_slot(workspace, 2)
    ckpt_io.reserve_slot(workspace, 4)
    with pytest.raises(FileExistsError):
        ckpt_io.reserve_slot(workspace, 4)


def _restore_dp(rank, c, root):
    torch.set_num_threads(1)
    index = root / "shared/index.json"
    for dp in (8, 4):
        if rank >= dp:
            return
        dist.init_process_group("gloo", init_method=(root / f"init-{dp}").as_uri(), rank=rank, world_size=dp)
        plan = fixed_plan(c, dp, 1)
        ctl = _groups(plan, rank)

        def build(p, initialize):
            return Run.build(p, rank, ctl.tp_group, ctl.executor_group, ctl.boundary_groups, "cpu",
                             gradient_groups=ctl.gradient_groups, initialize=initialize)

        if dp == 8:
            ref = build(replace(plan, step=0), True)
            ref.step()
            commit_progress(ref, plan, dist.group.WORLD)
            save = ckpt_io.save(ref, index, plan, dist.group.WORLD, rank == 0)
            assert save["writer_active"] == (rank == 0) == (save["published_ns"] is not None)
            assert (save["shard_end_ns"] is not None) == (rank == 0)
        run = build(plan, False)
        loaded = ckpt_io.load(run, index, plan, dist.group.WORLD, "cpu")
        assert loaded["step"] == 1 and loaded["tensor_bytes"] > 0
        if dp == 8:
            _same_state(run, ref)
            ref.step()
            commit_progress(ref, plan, dist.group.WORLD)
        run.step()
        assert commit_progress(run, plan, dist.group.WORLD) == 2 and run.effective_tokens == 48
        n = 8 // dp
        assert [r[0] for r in run.runtime.sample_witnesses] == list(range(8 + n*rank, 8 + n*(rank+1)))
        for name in ref.stage.shards:
            torch.testing.assert_close(run.field(name, "master"), ref.field(name, "master"))
        ctl.shutdown()


@pytest.mark.skipif(os.environ.get("RESIHP_TEST_DP8") != "1",
                    reason="set RESIHP_TEST_DP8=1 on a host with memory for eight PyTorch processes")
def test_dp8_checkpoint_restores_dp8_and_dp4(tmp_path):
    c = replace(_model(tmp_path, 8), sample_cycle_size=20)
    torch.multiprocessing.spawn(_restore_dp, args=(c, tmp_path), nprocs=8)
