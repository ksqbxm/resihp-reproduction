"""Synthetic worker observations on CPU. Never use these durations as performance data."""

from collections import defaultdict
from dataclasses import asdict
import math
import tarfile

import pytest

from resihp import component_contract as cc, component_measurements, component_run, eval_nodes
from resihp.ckpt_launch import survivors
from resihp.ckpt_training import fixed_plan
from resihp.component_clock import PHASES
from resihp.component_results import audit, export
from resihp.eval import read, write
from resihp.sample_cache import Samples, file_hash, witness
from scripts.validate_ckpt_components import verify
from test_component_contract import cache


SHA = "1"*40
SECOND = 10**9
TENSORS = 206848051200
READ_COPY = 206865899520


@pytest.fixture(autouse=True)
def small_cycle(monkeypatch):
    monkeypatch.setattr(cc, "SAMPLE_COUNT", 2560)


def events_for(c, spec, generation, data, clock):
    m3 = "fault_rank" in spec
    stopped = m3 and generation == 0
    size = 128 if generation and spec["stage"] == "m3b" else c.world_size
    initial = 6 if m3 else 0
    layout = fixed_plan(c, size, initial).digest
    rt = dict(image=spec["image"], hip="mock", device_name="fixture", memory_bytes=64<<30, torch="mock")
    events = defaultdict(list)

    def emit(rank, name, **fields):
        events[name].append(dict(rank=rank, attempt=generation, generation=generation, **fields))

    emit("controller", "exit_codes", codes={str(r): -9 if stopped else 0 for r in range(size)})
    if stopped:
        emit("controller", "failure_detected", iteration=6, targets=[34])
        emit(34, "step_start", iteration=7, monotonic_ns=clock["target_start"])
    for rank in range(size):
        emit(rank, "train_ready", iteration=initial)
        emit(rank, "placement", active=list(range(size)), layout_hash=layout)
        emit(rank, "runtime", local_rank=rank%8, runtime=rt, reference_runtime=rt, memory_budget_bytes=36<<30)
        if m3:
            emit(rank, "restored", iteration=6, rollback_steps=0, effective_tokens=6144*2048)
            emit(rank, "checkpoint_load", step=6, duration_s=3., fields=5, bytes=READ_COPY//32+10,
                 tensor_bytes=READ_COPY//32, index_bytes=10, start_ns=SECOND, end_ns=4*SECOND, start_unix_ns=100*SECOND)
        if not stopped:
            emit(rank, "finished", iteration=c.iterations)
    if stopped:
        return events
    now = 10*SECOND
    for i in range(initial+1, c.iterations+1):
        save = spec["stage"] == "m2" and i >= 4
        start = now + 1
        now += SECOND * (10 if i-initial <= 3 else 4)
        if save:
            emit(0, "disk_space", iteration=i, df_h="mock", available_bytes=406_863_985_664,
                 minimum_free_bytes=406_863_985_664, required_bytes=TENSORS+15934464, remaining_bytes=200*SECOND,
                 tensor_bytes=TENSORS)
            if i < 6:
                emit(0, "checkpoint_cleanup", step=i, start_ns=now, end_ns=now+1,
                     duration_s=1e-9, bytes=TENSORS+10, files=33)
        for r in range(size):
            emit(r, "step_start", iteration=i, monotonic_ns=start)
            count = 1024 // (size // 32)
            offset = 1024*(i-1) + (r//32)*count
            samples = [witness(data.arrays, j % c.sample_cycle_size)
                       for j in range(offset, offset+count)] if r%32 == 0 else []
            if save:
                tensor = TENSORS//32 if r < 32 else 0
                index = 10 if not r else 0
                emit(r, "checkpoint_save", step=i, writer_active=r<32, bytes=tensor+index, index_bytes=index,
                     fields=4 if tensor else 0, tensor_bytes=tensor, blocking_s=2., duration_s=2.,
                     start_ns=now-2*SECOND-1, shard_end_ns=now-SECOND if tensor else None,
                     published_ns=now-2 if not r else None, published_unix_ns=now if not r else None,
                     end_ns=now-1)
            emit(r, "commit", iteration=i, monotonic_ns=now, samples=samples, effective_tokens=i*1024*2048,
                 optimizer_step=i, consumed_samples=i*1024, loss=1/(size//32) if r%32>=28 else None,
                 role_active=True, compute_only_s=1., save_s=2. if save else 0.,
                 checkpoint_saved=save, peak_bytes=1000+r, lr=1e-6+4.5e-6*(1+math.cos(math.pi*min(i-1,18)/18)))
    return events


def measured(root, stage, shared, monkeypatch, commit=SHA):
    run = root / stage
    c, spec, evidence = cc.build(stage, shared, verify_sources=False)
    m3 = "fault_rank" in spec
    if m3:
        spec.update(sources={s:file_hash(component_run.measurement(root, s)) for s in ("m1", "m2")},
                    reference_step_s=4., checkpoint_path=str(root/"m2")+"/checkpoints/iter_0000006/index.json")
    nodes = [f"n{k:02}" for k in range(c.world_size//8)]
    write(run/"configs/soft-spec.json", spec)
    write(run/"configs/train.json", asdict(c))
    write(run/"configs/faults.json", dict(events=[dict(event_id=0, after_iteration=6, failed_ranks=[34])] if m3 else []))
    write(run/"launch.json", dict(commit=commit, jobid="123", ordered_nodes=nodes, evidence_identity=evidence))
    write(run/"status.json", dict(status="finished", exit_code=0))
    if stage == "m2":
        write(run/"checkpoints/iter_0000006/index.json", {})
    clock = {k:(idx+1)*SECOND for idx,k in enumerate(PHASES)}
    if m3:
        write(run/"component_clock.json", dict(host=nodes[4], clock_id=["boot",None], fault_rank=34, exit_code=-9,
                                               stages_ns=clock, sources_ns=clock))
        write(run/"attempts/0/ranks/exit-34.json", dict(rank=34, code=-9, clock_id=["boot",None],
                                                       **{k:clock[k] for k in PHASES[:3]}))
    for n in range(int(m3)+1):
        folder = run / f"attempts/{n}"
        actual = [nodes[r//8] for r in survivors(c,(34,))[::8]] if n and stage=="m3b" else nodes
        for what in ("endpoint","released"):
            write(folder/f"rdzv/{what}.json", dict(host="host0", port=4000+n, transport="tcp",
                                                 bootstrap_port=16800+n, agents=len(actual), exchange_s=.1))
        (folder/"nodelist.txt").write_text("\n".join(actual))
        (folder/"nodes").mkdir()
        for i in range(len(actual)):
            (folder/f"nodes/{i}.cleanup").write_text("removed")
    data = Samples(c)
    monkeypatch.setattr(component_measurements, "events_by_kind",
                        lambda run, fs, issues, n, workers: events_for(c, spec, n, data, clock))
    export(run)


def test_full_component_packet_and_corruption(tmp_path, monkeypatch, capsys):
    from scripts import ckpt14_handoff as cli

    shared = cache(tmp_path/"cache")
    root = tmp_path/"trial"
    write(component_run.measurement(root, "m5"), dict(stage="m5", commit=SHA, **cc.routes()))
    for stage in cc.STAGES:
        measured(root, stage, shared, monkeypatch)
    output = capsys.readouterr().out
    for i in (4, 5, 6):
        assert f"[m2 step={i}] minimum_free_bytes=406863985664 available_bytes=406863985664" in output
    monkeypatch.setattr(cli, "RUNS", tmp_path)
    monkeypatch.setattr(cli, "PIN", file_hash(shared / "cache.json"))
    monkeypatch.setenv("CK14_ROOT", root.name)
    monkeypatch.setenv("CK14_SHA", SHA)
    monkeypatch.setattr(cli, "verify_checkout", lambda sha: None)
    calls = []
    monkeypatch.setattr(cli, "check_disk", lambda stage: calls.append(stage))
    monkeypatch.setattr(cli.subprocess, "run", lambda argv, **kw: calls.append(argv[0]))
    assert cli.main("pack")["status"] == "pending"
    assert calls == ["pack", "sha256sum"]
    assert (root/"ckpt_components.tar.gz.sha256").read_text().split()[0] == file_hash(root/"ckpt_components.tar.gz")
    proof = verify(root)
    assert proof["status"] == "ok" and proof["events"] == 114
    result = read(root/"ckpt_components.json")
    assert result["schema_version"] == 2
    base = result["baseline"]
    assert base["consumed_samples"] == 20480 and base["steps"][0]["loss"] == 1.
    assert result["checkpoint_training"][-1]["consumed_samples"] == 6144
    assert result["checkpoint_attempt"]["rank_map"] == result["training_contract"]["rank_map"]
    second = base["windows"]["from_2"]
    assert second["iterations"] == list(range(2, 21)) and second["n"] == 19
    assert second["samples_per_s"] == 1024/4
    assert second["window_samples_per_s"] == pytest.approx(1024*19/(2*10 + 17*4))
    assert result["baseline"]["windows"]["steady"]["median_s"] == 4.
    assert result["baseline"]["windows"]["all_20"]["cv"] > 0
    assert result["baseline"]["windows"]["steady"]["cv"] == 0
    for dp in (4, 2, 1):
        scaled = result["scaled_training"][f"m4dp{dp}"]
        assert scaled["new_samples"] == scaled["consumed_samples"] == 8192
        assert scaled["attempts"][0]["microbatches"] == 1024//dp
        assert scaled["windows"]["all_8"]["n"] == 8
        assert scaled["windows"]["steady"]["iterations"] == list(range(4, 9))
        assert scaled["windows"]["steady"]["cv"] == 0
        assert "all_20" not in scaled["windows"]
    assert [s["retained"] for s in result["checkpoint_saves"]] == [False, False, True]
    for stage, size in (("m3a",256), ("m3b",128)):
        s = result["restarts"][stage]
        assert s["consumed_samples"] == 14336 and s["new_samples"] == 8192
        assert s["attempts"][1]["microbatches"] == 1024//(size//32)
        assert s["attempts"][1]["rank_map"][32] == [1, 0, 0]
        assert s["attempts"][1]["physical_ranks"][32] == (32 if stage == "m3a" else 40)
        assert len(s["load"]["ranks"]) == size
        assert s["load"]["by_writer_node"]["writer"]["count"] == 32
        assert s["load"]["bytes_per_s"] == size*(READ_COPY//32+10)/3
        assert [w["excess_s"] for w in s["warmup"]] == pytest.approx([6,6,6], abs=1.1e-9)
        assert sum(s["phase_ns"].values()) == s["wall_s"]*SECOND
    with tarfile.open(root/"ckpt_components.tar.gz") as archive:
        assert len(archive.getnames()) == 10
        assert all(p.endswith(".json") for p in archive.getnames())
    with pytest.raises(FileExistsError):
        verify(root, True)
    result["restarts"]["m3a"]["wall_s"] += 1
    write(root/"ckpt_components.json",result)
    with pytest.raises(ValueError,match="recomputed"):
        verify(root)
    raw = read(component_run.measurement(root,"m3b"))
    for key, value in (("consumed_samples",0),("samples",[]),("lr",0),("peak_bytes",0)):
        worker = raw["steps"][0]["workers"][0]
        orig = worker[key]
        worker[key] = value
        with pytest.raises(ValueError):
            audit(raw)
        worker[key] = orig
    workers = raw["steps"][0]["workers"]
    workers[24]["loss"] = 1.
    with pytest.raises(ValueError, match="before final stage"):
        audit(raw)
    workers[24]["loss"] = None
    original = workers[0]["samples"][0][2]
    workers[0]["samples"][0][2] = "0"*64
    with pytest.raises(ValueError, match="source batch hash"):
        audit(raw)
    workers[0]["samples"][0][2] = original
    missing = workers.pop()
    with pytest.raises(ValueError, match="logical workers"):
        audit(raw)
    workers.append(missing)
    load = raw["attempts"][1]["loads"][0]
    load["bytes"] -= 1
    load["tensor_bytes"] -= 1
    with pytest.raises(ValueError, match="load bytes"):
        audit(raw)
    load["bytes"] += 1
    load["tensor_bytes"] += 1
    raw["clock"]["stages_ns"]["detected"] = 0
    with pytest.raises(ValueError):
        audit(raw)
    raw["steps"] = []
    with pytest.raises(ValueError,match="committed steps"):
        audit(raw)


def test_reject_pre_upgrade_receipts(tmp_path, monkeypatch):
    shared = cache(tmp_path/"cache")
    root = tmp_path/"trial"
    old = "63addc050aaddbcb2ac5e4242ee6899d68949176"
    receipt = dict(stage="m5", commit=old, **cc.routes())
    write(component_run.measurement(root, "m5"), receipt)
    with pytest.raises(ValueError, match="source commit"):
        component_run.check_routes(receipt, SHA)
    with pytest.raises(ValueError, match="M5"):
        component_run.check_routes(dict(receipt, commit=SHA, paths={}), SHA)
    measured(root, "m1", shared, monkeypatch, old)
    path = component_run.measurement(root, "m1")
    legacy = read(path)
    with pytest.raises(ValueError, match="source commit"):
        component_run.previous(root, "m1", SHA, legacy["config_id"])
    with pytest.raises(ValueError, match="provenance"):
        audit(dict(legacy, schema_version=1))
    legacy["attempts"][0]["endpoint"] = dict(host="host0", port=4000, pid=3)
    with pytest.raises(ValueError, match="TCP bootstrap"):
        audit(legacy)
    for stage in ("m5", *cc.STAGES):
        with pytest.raises(ValueError, match="source commit"):
            component_run.check_source_commit(stage, SHA, old)


def test_published_handoff_optional_m1_reference(tmp_path, monkeypatch):
    from scripts import ckpt14_handoff as cli

    shared = cache(tmp_path / "shared")
    root = tmp_path / "experiment"
    write(component_run.measurement(root, "m5"), dict(stage="m5", commit=SHA, **cc.routes()))
    measured(root, "m1", shared, monkeypatch)
    path = component_run.measurement(root, "m1")
    raw = read(path)
    monkeypatch.setattr(cli, "RUNS", tmp_path)
    monkeypatch.setattr(cli, "CACHE", shared)
    monkeypatch.setattr(cli, "PIN", raw["evidence"]["cache_sha256"])
    monkeypatch.setenv("CK14_SHA", SHA)
    monkeypatch.setenv("CK14_ROOT", root.name)
    monkeypatch.setattr(cli, "verify_checkout", lambda value: value == SHA)
    monkeypatch.setattr(cli, "file_hash", lambda p: cli.SUMS if p.name == "SHA256SUMS" else cli.PIN)
    write(tmp_path / "shared_build_r3/ckpt_handoff.json",
          dict(cache_dir=str(shared), cache_sha256=cli.PIN, generator=cli.GENERATOR, sample_count=192000))
    calls = []
    monkeypatch.setattr(cli.subprocess, "run", lambda argv, **kwargs: calls.append(argv[0]))
    monkeypatch.setattr(cli, "run", lambda args: calls.append(args.stage))
    before = file_hash(path)
    assert cli.main("check-m1")["status"] == "pending"
    assert cli.main("check-m1", 4.)["status"] == "pass"
    assert file_hash(path) == before and not calls
    for invalid in ("0", "-1", "nan", "inf", "bad"):
        with pytest.raises(SystemExit, match="positive"):
            cli.main("check-m1", invalid)
    cli.main("m2")
    assert calls == ["sha256sum", "m2"]
    for ns in (3799999999, 4200000001, 3800000000, 4200000000):
        calls.clear()
        now = raw["steps"][0]["workers"][0]["end_ns"]
        for step in raw["steps"][1:]:
            step["workers"][0].update(start_ns=now+1, end_ns=now+ns)
            now += ns
        write(path, raw)
        if abs(ns-4*SECOND) > 200000000:
            with pytest.raises(SystemExit, match="5%"):
                cli.main("m2", "4.0")
            assert not calls
        else:
            cli.main("m2", "4.0")
            assert calls[-2:] == ["sha256sum", "m2"]


def test_components_probe_whole_allocation(monkeypatch):
    def output(argv):
        if argv[0] == "squeue":
            return "33 32 n[00-31]"
        if argv[0] == "scontrol":
            return "\n".join(f"n{i:02}" for i in range(32))
        assert "32" in argv
        return "n00 BUSY\n" + "\n".join(f"n{i:02} TRUE_IDLE" for i in range(1,32))
    monkeypatch.setattr(eval_nodes, "_output", output)
    assert eval_nodes.checkpoint_nodes("33", 16, components=True)[1][0] == "n01"
    with pytest.raises(ValueError, match="eligible"):
        eval_nodes.checkpoint_nodes("33", 32, components=True)
    with pytest.raises(ValueError, match="eight-node"):
        eval_nodes.checkpoint_nodes("33", 4)


def test_c1_compares_only_pinned_measurements(tmp_path):
    from scripts.compare_ckpt_c1 import C1, compare_c1
    from test_ckpt_report import generate

    paths = [generate(tmp_path, 32, case) for case in ("no_fault", "single_gpu")]
    with pytest.raises(ValueError, match="aab2667"):
        compare_c1(*paths)
    for path in paths:
        write(path, dict(read(path), resihp_commit=C1, launch_status=dict(status="finished")))
    before = [file_hash(p) for p in paths]
    report = compare_c1(*paths)
    assert report["components"]["detection_and_cleanup"]["ratio"] == 9/8.4
    assert report["components"]["save"]["ratio"] == 24/50.86
    assert [file_hash(p) for p in paths] == before
