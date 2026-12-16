"""Run the production prefix, member rebuild and peer path on tiny CPU Qwen stages."""

from dataclasses import asdict
import json
import math

import numpy as np

from resihp import chain_report
from resihp.chain_contract import digest, events, plan_layout
from resihp.config import TrainConfig
from resihp.launch import launch, summarize
from resihp.plan import build_plan
from resihp.sample_cache import witness


def test_two_real_exits_with_overlap_off(tmp_path, monkeypatch):
    run = tmp_path
    meta = run / "measurements"
    meta.mkdir()
    (run / "logs").mkdir()
    for name, value in dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
                            HIP_VISIBLE_DEVICES="", RESIHP_CHAIN_RUN=str(run)).items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("RESIHP_RUN_DIR", raising=False)
    rng = np.random.default_rng(1234)
    values = rng.integers(0, 32, (384, 5), dtype=np.int64)
    arrays = dict(tokens=values[:, :-1], labels=values[:, 1:], loss_mask=np.ones((384, 4), np.float32),
                  sample_ids=np.arange(384), position_ids=np.tile(np.arange(4), (384, 1)))
    for key, arr in arrays.items():
        np.save(run / (key + ".npy"), arr)

    def write(path, data):
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    manifest = write(run / "samples.json", dict(schema_version=1, seq_length=4, seed=1234, split="98,1,1",
                     arrays={name: dict(file=name+".npy") for name in arrays}))
    hashes = [digest([witness(arrays, j) for j in range(i, i+128)]) for i in range(0, 384, 128)]
    write(meta / "shared_samples.json", dict(batch_sha256=hashes, cache_sha256=digest(hashes)))
    c = TrainConfig(8, 2, 2, 128, 1, 1234, 2, 2, 2, 38, model_family="qwen3", ffn=16, groups=2,
                    kv=4, vocab=32, seq=4, cache=str(manifest), chain=True, recompute=True,
                    checkpoint_interval=0, lr_decay_iters=38, initial_layer_ranges=[[0, 1], [1, 2]])
    config = write(run / "config.json", asdict(c))
    # Preserve the official smoke offsets, with targets adapted to this tiny 8-rank layout.
    faults = [dict(event, u=u) for event, u in zip(events("smoke"), (.35, .4), strict=True)]
    failures = write(run / "failures.json", dict(events=faults))
    write(run / "spec.json", dict(case_id="smoke", initial_layout=plan_layout(build_plan(c, step=0, version=0)),
                                  world_size=8, model=dict(layers=2), gbs=128, budget_gib=30.6, mtti_s=600,
                                  contract=dict(padded_vocab_size=32), overlap_grad_reduce=False,
                                  faults=faults))
    codes, killed = launch(config, failures, timeout=480)
    assert summarize(codes, killed)[1] and killed == [3, 4]
    records = [json.loads(line) for line in (meta / "rank_0.jsonl").read_text().splitlines()]
    commits = [r for r in records if r["event"] == "commit"]
    assert 32 <= len(commits) <= 38
    cuts = [r for r in records if r["event"] == "chain_fault"]
    assert len(cuts) == 2 and cuts[0]["iteration"] == 21 and 27 <= cuts[1]["iteration"] <= 30
    assert cuts[0]["prefix_microbatches"] == 1 and cuts[1]["prefix_microbatches"] > 0
    assert [r["iteration"] for r in commits if r["recovery"]] == [r["iteration"] for r in cuts]
    assert len(commits) >= cuts[-1]["iteration"] + 5
    for i, row in enumerate(commits, 1):
        assert row["iteration"] == row["adam_step"] == i
        assert math.isclose(row["learning_rate"], 1e-6 + 4.5e-6 * (1 + math.cos(math.pi*i/38)))
        assert row["consumed_samples"] == 128*i and row["effective_tokens"] == 512*i
        assert row["batch_verified"] and row["batch_sha256"] == hashes[(i-1) % len(hashes)]
    with (meta / "events.jsonl").open("wb") as out:
        for file in meta.glob("rank_*.jsonl"):
            for line in file.read_bytes().splitlines():
                row = json.loads(line)
                if row["event"] == "restored":
                    assert row["sources"].get("checkpoint", 0) == 0
                out.write(line + b"\n")
    monkeypatch.setattr(chain_report, "events", lambda case, world_size: faults)
    summary = chain_report.report(run)
    assert summary["status"] == "ok", summary.get("failure_reason")
    assert [f["active_count"] for f in summary["faults"]] == [7, 6]
    for fault in summary["faults"]:
        parts = fault["breakdown_s"]
        assert math.isclose(sum(parts.values()), fault["R_wall_s"], abs_tol=1e-6)
        assert abs(fault["wall_minus_phase_sum_s"]) <= 1e-6
        assert all(parts[name] > 0 for name in (
            "model_rebuild", "optimizer_rebuild", "adam_state_alloc", "sample_cache_open",
            "install_and_release_old", "observe_exit", "training_step", "commit_collective"))
        assert 0 < fault["harness_local_s"] < fault["R_wall_s"]
        assert 0 < parts["injection_wait"] < fault["detect_s"]
        assert 0 <= fault["controller_log_s"] <= parts["injection_wait"] + 1e-6
        assert len(fault["aftershock_post_commit_s"]) == 2
        assert all(t > 0 for t in fault["aftershock_post_commit_s"])
        assert math.isclose(fault["wall_excluding_local_harness_s"] + fault["harness_local_s"],
                            fault["R_wall_s"])
    assert all(s["loss_agrees"] for s in summary["steps"])
    assert not list(run.rglob("*.pt"))
