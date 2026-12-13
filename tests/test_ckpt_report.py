"""Small synthetic costs for the ckpt_restart offline handoff."""

import hashlib
import json
import math
import os
from pathlib import Path

import pytest

from resihp.atomic_traces import REFERENCE_MTBF
from resihp.ckpt_projection import project
from resihp.eval_contract import ROOT, SOFT_COMMIT, checkpoint_spec
from scripts.report_ckpt_restart import report


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def io(count, duration):
    ranks = [dict(rank=i, logical_rank=i, node=f"node{i // 8}", duration_s=duration, bytes=100, tensor_bytes=99)
             for i in range(count)]
    return dict(ranks=ranks, bytes=100 * count, tensor_bytes=99 * count,
                duration_s=duration, bytes_per_s=100 * count / duration,
                min_s=duration, p50_s=duration, p95_s=duration, max_s=duration, slowest_rank=0)


def generate(root, world, case):
    spec = checkpoint_spec(read(ROOT / f"{world}g/{case}.json"))
    fault = case == "single_gpu"
    t0, cost, post = world / 16, world * 0.75, world / 8
    stages = [dict(t_s=None if fault else t0, save_s=cost if fault else None,
                   window_iterations=[] if fault else [3, 4, 5])]
    if fault:
        stages.append(dict(t_s=post, save_s=None, window_iterations=[5, 6, 7]))
    rec = dict(failed_ranks=[13], active_ranks=list(range(16, 16 + world//2)), iteration=2,
               recovery_credit_steps=1, rollback_steps=0, rollback_s=0, post_t_s=post, wall_s=131,
               net_s=131-post, detection_s=1, teardown_s=8, restart_init_s=61, process_container_s=51,
               comm_init_s=6, model_optimizer_s=4, load_s=30, recovery_step_s=29, warmup_s=29-post,
               first_ordinary_step_s=post+1, unattributed_s=2, overlap_s=0, recovery_peak_bytes=3000)
    steps = [dict(iteration=i, compute_s=post if fault else t0, loss=1 + i * 0.01 * fault,
                  batch_verified=True, gbs_consistent=True, checkpoint_saved=fault and i == 2,
                  save_s=cost if fault and i == 2 else 0) for i in range(1, spec["train_iters"] + 1)]
    m = dict(spec, status="ok", resihp_commit="a"*40, soft_commit=SOFT_COMMIT, producer="resihp", dirty=False,
             parallel_identity=dict(tp=4, pp=4, dp=world//16, recompute=False), progress_highwater=len(steps),
             steps=steps, stages=stages, recoveries=[rec] if fault else [], fault_steps=[3] if fault else [],
             checkpoint_save_count=int(fault), checkpoint_save_total_s=cost if fault else 0,
             checkpoint_io=dict(save=io(world, cost), load=io(world//2, 30)) if fault else {},
             launch_status=dict(synthetic=True), lifecycle=dict(init_s=62, teardown_s=7),
             evidence_identity=dict(sample_anchors={"0": "x"}), ports=[4400, 5500] if fault else [4400],
             gradient_sync=dict(method="blocking all_reduce by logical slice", overlap_backward=False))
    m["endpoints"] = [dict(host="localhost", port=p, pid=p+1) for p in m["ports"]]
    p = root / f"{world}g/{spec['run_id']}/measurements/measurements.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(m), encoding="utf-8")
    return p


def test_report_and_cost_sources(tmp_path):
    roots = [tmp_path / "first", tmp_path / "second"]
    paths = [generate(roots[i], w, c) for w in (32, 64) for i, c in enumerate(("no_fault", "single_gpu"))]
    before = {p: p.read_bytes() for p in paths}
    dest = tmp_path / "new"
    md = report(roots, dest).read_text(encoding="utf-8")
    assert "合成事件" in md and "未运行固定版本" in md and "50.86" in md
    assert "单故障重启 | localhost | 5500" in md and "逻辑 GiB/s" in md and "node7" in md
    for i, world in enumerate((32, 64)):
        folder = dest / f"{world}g"
        ref, single = [read(folder / f"paired_{name}.json") for name in ("reference", "single")]
        assert ref["stages"][0]["save_s"] == world * 0.75
        assert single["stages"][0]["t_s"] == world / 16
        assert single["stages"][1]["save_s"] == world * 0.75
        assert ref["provenance"]["single_gpu"]["sha256"] == hashlib.sha256(before[paths[2*i+1]]).hexdigest()
        rows = read(folder / "projections.json")["rows"]
        assert len(rows) == len(REFERENCE_MTBF)*6
        main, raw, ideal, repl, fixed50, fixed100 = rows[:6]
        delta = 600 * 256 / world
        assert raw["projection_checkpoint_interval"] == pytest.approx(math.sqrt(2*world*0.75*delta)/(world/16))
        assert main["projection_checkpoint_interval"] == round(raw["projection_checkpoint_interval"])
        assert ideal["projected_rollback_s"] == ideal["save_per_step_s"] == 0
        assert ideal["recovery_wall_s"] == 129
        assert repl["post_t_s"] == world / 16
        assert repl["projected_rollback_s"] == main["projected_rollback_s"] / 2
        assert fixed50["expected_rollback_steps"] == 25
        assert fixed100["expected_rollback_steps"] == 50
        effective = world / 8 + world * 0.75 / 50
        n = 2 + math.floor((delta - 131 - 25 * (world/8) - (world/8 + 1)) / effective)
        assert fixed50["committed_steps"] == n
        assert fixed50["ettr"] == pytest.approx(n * (world/16) / (delta+69))
        assert fixed50["window_ettr"] == pytest.approx(n * (world/16) / delta)
        assert fixed50["init_fraction"] == 62 / (delta+69)
        assert fixed50["teardown_fraction"] == 7 / (delta+69)
        diff = read(folder / "local_diff.json")["rows"][0]
        assert diff["main_minus_comparison"]["projected_rollback_s"] == (
            main["projected_rollback_s"] - raw["projected_rollback_s"])
        assert not (folder / "soft_preview.json").exists()
        assert not (folder / "preview_diff.json").exists()
    assert before == {p: p.read_bytes() for p in paths}
    with pytest.raises(FileExistsError):
        report(roots, dest)


@pytest.mark.parametrize("problem", ["missing", "mixed", "tamper", "duplicate", "cache", "nofault_save", "io"])
def test_refuse_invalid_inputs(tmp_path, problem):
    base = generate(tmp_path, 32, "no_fault")
    roots = [tmp_path]
    if problem != "missing":
        path = generate(tmp_path, 32, "single_gpu")
        if problem == "nofault_save":
            path = base
        m = read(path)
        if problem == "mixed":
            m["resihp_commit"] = "f" * 40
        elif problem == "tamper":
            m["stages"][-1]["t_s"] += 1
        elif problem == "duplicate":
            roots.append(tmp_path)
        elif problem == "cache":
            m["evidence_identity"]["sample_anchors"]["0"] = "changed"
        elif problem == "nofault_save":
            m["stages"][0]["save_s"] = 0
        elif problem == "io":
            m["checkpoint_io"]["load"]["ranks"][0]["duration_s"] += 1
        path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError):
        report(roots, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.skipif(not os.environ.get("SOFT_REPO"), reason="optional pinned SOFT cross-check")
def test_pinned_preview(tmp_path):
    files = [generate(tmp_path, w, case) for w in (32, 64) for case in ("no_fault", "single_gpu")]
    before = [p.read_bytes() for p in files]
    dest = tmp_path / "out"
    report([tmp_path], dest, Path(os.environ["SOFT_REPO"]))
    assert [p.read_bytes() for p in files] == before
    for world in (32, 64):
        folder = dest / f"{world}g"
        preview = read(folder / "soft_preview.json")
        assert preview["provenance"]["soft_commit"] == SOFT_COMMIT
        assert len(preview["rows"]) == 6
        assert all(row["atomic"]["status"] == "ok" for row in preview["rows"])
        assert all(not row["unexplained"] for row in read(folder / "preview_diff.json")["rows"])


def test_restart_at_window_boundary_is_credited_only_once(tmp_path):
    base = read(generate(tmp_path, 32, "no_fault"))
    single = read(generate(tmp_path, 32, "single_gpu"))
    base["stages"][0]["save_s"] = single["stages"][0]["save_s"]
    row = next(project(base, single))
    rec = single["recoveries"][0]
    rec["wall_s"] = row["interval_s"] - row["projected_rollback_s"]
    assert next(project(base, single))["committed_steps"] == 1
    rec["wall_s"] += 0.01
    assert next(project(base, single))["committed_steps"] == 0


def test_never_write_report_into_soft(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        report([], tmp_path / "soft" / "preview", tmp_path / "soft")
    assert not (tmp_path / "soft").exists()
