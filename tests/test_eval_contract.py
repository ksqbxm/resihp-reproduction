"""Public SOFT contract, grouped events and conservative measurement accounting."""

import json
import hashlib
import os
import sys
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from resihp.eval import (
    IMAGE,
    digest,
    external,
    materialize,
    topology,
    translate,
    read,
    main,
    workload,
    write,
)
from resihp.measurements import export
from resihp.memory import qwen_memory_budget
from resihp.sample_cache import file_hash


SOFT_CLI = (
    Path(os.environ.get("SOFT_REPO", Path(__file__).resolve().parents[2] / "SOFT"))
    / "experiments/e2e_eval/eval.py"
)
FIXTURE = Path(__file__).parent / "fixtures/soft_14b_single_v3.json"
DCU_CAPACITY_BYTES = 68_702_699_520


def reference(spec=None):
    spec = read(FIXTURE) if spec is None else spec
    m, gbs = spec["model"], spec["gbs"]
    l, h, f, a = (m[k] for k in ("layers", "hidden", "ffn", "heads"))
    ev = dict(
        effective_model=dict(
            num_layers=l,
            hidden_size=h,
            ffn_hidden_size=f,
            num_attention_heads=a,
            num_query_groups=8,
            kv_channels=128,
            attention_dropout=0.1,
            hidden_dropout=0.1,
            global_batch_size=gbs,
            seed=1234,
            padded_vocab_size=152064,
            layernorm_epsilon=1e-5,
        )
    )
    eff = dict(
        eod_mask_loss=False,
        main_grads_dtype="fp32",
        main_params_dtype="fp32",
        exp_avg_dtype="fp32",
        exp_avg_sq_dtype="fp32",
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_eps=1e-8,
        weight_decay=0.01,
        decoupled_weight_decay=True,
        apply_wd_to_qk_layernorm=False,
        lr=1e-5,
        min_lr=1e-6,
        lr_decay_style="cosine",
        lr_warmup_iters=0,
        clip_grad=1.0,
        init_method_std=0.02,
        reset_position_ids=False,
        reset_attention_mask=False,
        lr_decay_iters=spec["contract"].get("lr_decay_iters", spec["train_iters"]),
        calculate_per_token_loss=False,
        scaled_init=True,
    )
    em = ev["effective_model"]
    em.update(
        recompute_granularity="full" if spec["recompute"] else None,
        recompute_method="uniform" if spec["recompute"] else None,
        recompute_num_layers=1 if spec["recompute"] else None,
        eod_mask_loss=False,
        reset_position_ids=False,
        reset_attention_mask=False,
        init_method_std=0.02,
        fp16=False,
        bf16=True,
        accumulate_allreduce_grads_in_fp32=True,
        main_params_dtype="torch.float32",
        main_grads_dtype="torch.float32",
        exp_avg_dtype="torch.float32",
        exp_avg_sq_dtype="torch.float32",
    )
    ev["effective_model"] = {k: str(v) for k, v in em.items()}
    return spec, ev, eff


def test_matrix_bind():
    from resihp.config import ConfigError, _parse_failures

    s, ev, eff = reference()
    c, contract, schedule = translate(s, "cache.json", ev, eff, topology(s))
    assert c.world_size == 64 and c.batch_size == s["gbs"]
    assert contract == s["contract"] and schedule["events"][0]["failed_ranks"] == [13]
    with pytest.raises(ConfigError, match="failed_rank"):
        _parse_failures({"events": [{"after_iteration": 30, "failed_rank": 13}]}, c)
    eff["exp_avg_dtype"] = "bf16"
    with pytest.raises(ValueError, match="exp_avg_dtype"):
        translate(s, "cache.json", ev, eff, topology(s))


def test_reject_old_semantics_and_wrong_fault():
    s, _, _ = reference()
    s["schema_version"] = 1
    with pytest.raises(ValueError, match="schema version"):
        workload(s)
    s["schema_version"] = 3
    s["faults"][0]["kill_ranks"] = [0, 13]
    with pytest.raises(ValueError, match="fault_trace_hash"):
        workload(s)


def test_missing_or_duplicate_evidence(tmp_path):
    s, _, _ = reference()
    write(tmp_path / "manifest.json", dict(parallel_identity=topology(s)))
    write(tmp_path / "configs/soft-spec.json", s)
    write(tmp_path / "status.json", dict(status="finished"))
    assert export(tmp_path)["status"] == "incomplete"
    events = tmp_path / "attempts/0/events/rank-1.jsonl"
    events.parent.mkdir(parents=True)
    e = dict(
        event="error",
        run=tmp_path.name,
        rank=1,
        generation=0,
        attempt=0,
        sequence=0,
        iteration=1,
        monotonic_ns=10,
        phase="state_transfer",
        status="oom",
    )
    events.write_text(json.dumps(e) + "\n" + json.dumps(e) + "\n")
    m = export(tmp_path)
    assert m["status"] == "oom" and len(m["errors"]) == 1
    assert m["stages"] == [] and m["checkpoint_interval"] == 1
    events.write_text(events.read_text() + "{")
    assert export(tmp_path)["issues"]


def test_output_must_be_external():
    with pytest.raises(ValueError):
        external("some-output")
    with pytest.raises(ValueError):
        external(Path(__file__).resolve().parent)


def test_materialize_matches_sample_bytes_and_rejects_changed_reference(tmp_path, monkeypatch):
    from resihp import eval as evaluation
    from resihp.eval_preflight import validate

    spec, ev, eff = reference()
    ref, run = tmp_path / "soft", tmp_path / "resihp"
    monkeypatch.setattr(evaluation, "DATA", str(tmp_path / "fixture"))
    monkeypatch.setattr(evaluation, "TOKENIZER", str(tmp_path))
    spec["contract"].update(data_path=evaluation.DATA, tokenizer=evaluation.TOKENIZER)
    sources = {}
    for name in ("fixture.bin", "fixture.idx", "tokenizer.json"):
        p = tmp_path / name
        p.write_bytes(b"fixture")
        sources[name] = file_hash(p)
    cache = ref / "data_cache"
    cache.mkdir(parents=True)
    n = spec["gbs"] * spec["train_iters"]
    arrays = {
        "sample_ids": np.arange(n),
        "tokens": np.zeros((n, 2048), dtype=np.int16),
        "labels": np.ones((n, 2048), dtype=np.int16),
        "loss_mask": np.ones((n, 2048), dtype=np.float32),
        "position_ids": np.broadcast_to(np.arange(2048, dtype=np.int16), (n, 2048)),
    }
    files = {}
    for key, array in arrays.items():
        path = cache / f"{key}.npy"
        np.save(path, array)
        files[key] = {"file": path.name, "sha256": file_hash(path)}
    eff["sample_arrays_sha256"] = {k: v["sha256"] for k, v in files.items()}
    ev.update(runtime={"image": IMAGE}, input_sha256=sources)
    write(ref / "evidence.json", ev)
    write(ref / "effective.json", eff)
    write(
        cache / "samples.json",
        dict(
            schema_version=1,
            seq_length=2048,
            seed=1234,
            split="98,1,1",
            generator_version="fixture",
            eod_mask_loss=False,
            input_sha256=ev["input_sha256"],
            arrays=files,
        ),
    )
    write(run / "configs/soft-spec.json", spec)
    write(
        run / "manifest.json",
        dict(
            reference_hash=digest(spec),
            reference_dir=str(ref),
            cache=None,
            effective=None,
            parallel_identity=topology(spec),
        ),
    )
    h = hashlib.sha256(b"".join(arrays[k][0].tobytes() for k in ("tokens", "labels", "loss_mask")))
    identity = dict(ev, sample_anchors={str(i): h.hexdigest() for i in range(8)})
    measured = ref / "measurements/measurements.json"
    write(measured, dict(schema_version=3, status="ok", evidence_identity=identity))
    assert materialize(run, verify=False)["evidence_identity"] == identity
    layout = topology(spec, tp=1, pp=8)
    meta = read(run / "manifest.json")
    write(run / "manifest.json", dict(meta, parallel_identity=layout))
    materialize(run, verify=False)
    direct, _, _ = translate(spec, cache / "samples.json", ev, eff, layout)
    assert (direct.tp, direct.pp, direct.dp) == (1, 8, 8)
    assert read(run / "configs/train.json") == asdict(direct)
    arguments = (run, run / "configs/train.json", run / "configs/faults.json", 64)
    validate(*arguments)
    identity["sample_anchors"]["0"] = "changed"
    write(measured, dict(schema_version=3, status="ok", evidence_identity=identity))
    with pytest.raises(ValueError, match="measured reference identity"):
        materialize(run, verify=False)
    (run / "attempts").mkdir()
    with pytest.raises(FileExistsError, match="existing attempt"):
        validate(*arguments)


def fake_inputs(run, spec):
    from resihp.sample_cache import witness

    spec, ev, eff = reference(spec)
    cfg_dir = run / "configs"
    cache_dir = run / "data_cache"
    cache_dir.mkdir(exist_ok=True)
    gbs, seq = spec["gbs"], 2048
    n = gbs * spec["train_iters"]
    arrays = dict(
        sample_ids=np.arange(n),
        tokens=np.zeros((n, seq), dtype=np.int16),
        labels=np.ones((n, seq), dtype=np.int16),
        loss_mask=np.ones((n, seq), dtype=np.uint8),
        position_ids=np.broadcast_to(np.arange(seq, dtype=np.int16), (n, seq)),
    )
    arrays["loss_mask"][:, 0] = 0
    files = {}
    for key, v in arrays.items():
        path = cache_dir / f"{key}.npy"
        np.save(path, v)
        files[key] = dict(file=path.name, sha256=file_hash(path))
    cache = cache_dir / "samples.json"
    write(cache, dict(schema_version=1, seq_length=seq, seed=1234, split="98,1,1", arrays=files))
    c, _, _ = translate(spec, cache, ev, eff, topology(spec))
    write(cfg_dir / "train.json", asdict(c))
    write(cfg_dir / "soft-spec.json", spec)
    write(run / "manifest.json", dict(parallel_identity=topology(spec)))
    rt = {"hip": "test", "image": spec["image"]}
    identity = dict(
        ev,
        runtime=rt,
        input_sha256={"source": "fixture"},
        sample_anchors={str(i): witness(arrays, i)[2] for i in range(8)},
    )
    write(run / "launch.json", dict(evidence_identity=identity, contract=spec["contract"]))
    return arrays, identity


def fake_commits(run, spec, *, aborted=False, bad=None, host_overhead=0, prepared=False):
    """Write synthetic worker events, optionally consuming a materialized shared cache."""
    from resihp.config import _parse_train
    from resihp.sample_cache import Samples, witness

    world, gbs = spec["world_size"], spec["gbs"]
    bundled = bool(spec.get("_source"))
    if prepared:
        from resihp.plan import build_plan

        c = _parse_train(read(run / "configs/train.json"))
        arrays = Samples(c).arrays
        identity = read(run / "launch.json")["evidence_identity"]
        budget = qwen_memory_budget(DCU_CAPACITY_BYTES, int(spec["env"]["NU_PREALLOC_VRAM_GB"]))
        planning = dict(memory_budget=budget, sequence_length=c.seq, vocab_size=c.vocab)
        plan = build_plan(c, step=0, version=0, **planning)
    else:
        arrays, identity = fake_inputs(run, spec)
    rt = identity.get("runtime") or dict(torch="synthetic", hip="synthetic", image=spec["image"],
                                         device_name="BW", memory_bytes=DCU_CAPACITY_BYTES)
    write(
        run / "status.json",
        dict(status="failed" if aborted else "finished", exit_code=int(aborted), synthetic=True),
    )
    events = run / "attempts/0/events"
    events.mkdir(parents=True)
    nodes = events.parent / "nodes"
    nodes.mkdir()
    for i in range(world // 8):
        (nodes / f"{i}.cleanup").write_text("absent")
    rows = {}

    def emit(rank, gen, event, at, **kw):
        buf = rows.setdefault(rank, [])
        buf.append(
            dict(
                rank=rank,
                attempt=0,
                generation=gen,
                event=event,
                sequence=len(buf) + 1,
                run=run.name,
                monotonic_ns=int(at * 1e9),
                **kw,
            )
        )

    alive = list(range(world))
    schedule = {f["iteration"]: f for f in spec["faults"]}
    killed = set()
    gen = 0

    def place(gen):
        if prepared:
            inputs = {s.tp_members[0]: [] for s in plan.stages if s.layer_range[0] == 0}
            for p in plan.placements:
                if p.executor_ranks[0] in inputs:
                    inputs[p.executor_ranks[0]].append(p.micro_batch)
            emit(0, gen, "placement", 0, active=list(plan.active_ranks), surviving=alive.copy(),
                 layout_hash=plan.digest, input_batches=inputs, stages=[asdict(s) for s in plan.stages])
            return inputs
        emit(
            0,
            gen,
            "placement",
            0,
            active=alive.copy(),
            surviving=alive.copy(),
            layout_hash=str(gen),
            input_batches={"0": list(range(gbs))},
            stages=[dict(layer_range=[0, spec["model"]["layers"]], tp_members=[0])],
        )
        return {0: list(range(gbs))}

    for r in alive:
        emit(r, 0, "runtime", 0, runtime=rt, reference_runtime=rt, local_rank=r % 8,
             capacity_bytes=DCU_CAPACITY_BYTES if prepared else None,
             memory_budget_bytes=budget if prepared else None)
    inputs = place(0)
    now = 1
    emit(0, 0, "train_ready", now, iteration=0)
    emit("controller", 0, "controller_start", 0)
    emit("controller", 0, "observed_train_ready", now)
    total_tokens = 0
    for i in range(1, spec["train_iters"] + 1):
        now += 5.5 + host_overhead
        if i - 1 in schedule:
            now += 9
            if spec["mode"] == "atomic256":
                emit(0, gen, "step_start", now - 5.5 - host_overhead, iteration=i)
        samples = [witness(arrays, row) for row in range((i - 1) * gbs, i * gbs)]
        total_tokens += sum(row[1] for row in samples)
        if i == 2 and bad == "replay":
            samples = [witness(arrays, r) for r in range(gbs)]
        if i == 2 and bad == "content":
            samples[0][2] = "f" * 64
        if i == 2 and bad == "mask":
            samples[0][1] -= 1
        last_stages = [s for s in plan.stages if s.layer_range[1] == c.num_layers] if prepared else []
        output_ranks = {rank for stage in last_stages for rank in stage.tp_members}
        for r in alive:
            active = not prepared or r in plan.active_ranks
            loss = (1.0 / len(last_stages) if r in output_ranks else None) if prepared else 1.0
            emit(
                r,
                gen,
                "commit",
                now,
                iteration=i,
                samples=[samples[j] for j in inputs.get(r, [])],
                loss=loss,
                consumed_samples=i * gbs,
                effective_tokens=total_tokens if active else None,
                save_s=0.0 if bundled else 3.0,
                **(dict(checkpoint_saved=False, compute_only_s=5.0 if active else None) if bundled else {}),
                role_active=active,
                peak_bytes=120,
            )
        if i in schedule:
            event = schedule[i]
            victims = event["kill_ranks"]
            killed.update(victims)
            if bundled:
                emit(0, gen, "fault_start", now, event_id=gen, targets=victims, iteration=i)
                emit(0, gen, "recovery_entry", now + 0.75, iteration=i)
            emit(
                "controller",
                gen,
                "injection",
                now,
                event_id=gen,
                iteration=i,
                failed_ranks=victims,
                targets=victims,
            )
            for r in victims:
                emit(r, gen, "victim", now, event_id=gen, iteration=i)
            alive = [r for r in alive if r not in victims]
            if aborted:
                emit(0, 0, "error", now + 1, status="aborted", phase="recovery", iteration=i)
                break
            if spec["mode"] == "atomic256":
                rebuild = ("comm_abort", "world_init") if bundled else ("world_rebuild",)
                for phase in ("detection", "decision", "training_groups", *rebuild, "state_transfer_and_verify"):
                    emit(0, gen, "recovery_phase", now + 1, phase=phase, iteration=i, duration_s=0.5)
            if prepared:
                plan = build_plan(c, step=i, version=gen+1, failed_ranks=killed, previous=plan, **planning)
            inputs = place(gen + 1)
            for r in alive:
                emit(
                    r,
                    gen + 1,
                    "recovery_return",
                    now + 9,
                    event_id=gen,
                    peak_bytes=500 + r,
                    iteration=i,
                    cursor=i * gbs if not prepared or r in plan.active_ranks else None,
                    state_digest="same",
                    **(dict(rollback_steps=0, replay_s=0.0, io_s=0.0, sources={"checkpoint": 0, "peer": int(r == 12)})
                       if bundled and r in plan.active_ranks else {}),
                )
            emit("controller", gen, "returned", now + 9, event_id=gen, wall_s=9.0)
            gen += 1
    if not aborted:
        emit("controller", gen, "observed_last_commit", now)
        for r in alive:
            emit(r, 1, "finished", now + 1, iteration=i)
    emit(
        "controller",
        0,
        "exit_codes",
        now + 1,
        codes={str(r): (-9 if r in killed else int(aborted)) for r in range(world)},
    )
    for rank, buf in rows.items():
        (events / f"rank-{rank}.jsonl").write_text("\n".join(map(json.dumps, buf)))
    return identity


@pytest.mark.parametrize("bad", ["replay", "content", "mask"])
def test_invalid_actual_consumption_stops_highwater(tmp_path, bad):
    s = read(FIXTURE)
    fake_commits(tmp_path, s, bad=bad)
    result = export(tmp_path)
    assert result["status"] == "incomplete" and result["progress_highwater"] == 1


def test_commit_interval_includes_host_overhead_and_excludes_fault(tmp_path):
    fake_commits(tmp_path, read(FIXTURE), host_overhead=4)
    result = export(tmp_path)
    assert result["status"] == "ok", result["issues"]
    assert result["stages"][1]["window_iterations"] == [10, 11, 12]
    for stage in result["stages"]:
        assert stage["t_s"] == 6.5 and stage["save_s"] == 3
    assert result["recoveries"][0]["net_s"] == 9
    assert result["effective_tokens"] == 12 * 64 * 2047
    step = result["steps"][-1]
    assert step["effective_tokens_per_s"] == pytest.approx(64 * 2047 / 9.5)


def test_corrupt_phase_preserves_observations_and_marks_incomplete(tmp_path):
    fake_commits(tmp_path, read(FIXTURE))
    path = tmp_path / "attempts/0/events/rank-0.jsonl"
    lines = path.read_text().splitlines()
    event = dict(json.loads(lines[-1]), event="recovery_phase", iteration=6, phase="decision")
    bad = [{}, {"duration_s": float("nan")}, {"duration_s": -1}, {"duration_s": 1, "phase": "other"},
           {"duration_s": 1, "iteration": 9}, {"duration_s": 0.5}, {"duration_s": 0.25}]
    with path.open("a") as stream:
        for i, values in enumerate(bad, 1):
            stream.write("\n" + json.dumps(dict(event, sequence=event["sequence"]+i, **values)))
    m = export(tmp_path)
    assert m["status"] == "incomplete" and m["progress_highwater"] == 12
    assert m["recoveries"][0]["decision_s"] == 0.5
    for i in (1, 2, 3, 4, 5, 7):
        assert any(f"{path}:{len(lines)+i}:" in issue for issue in m["issues"])


@pytest.mark.skipif(not SOFT_CLI.exists(), reason="requires SOFT_REPO for live interoperability")
@pytest.mark.parametrize("world", [64, 128, 256])
def test_live_soft_matrix_and_import(tmp_path, world):
    soft, base = tmp_path / "soft", tmp_path / "baseline"

    def cli(*args):
        subprocess.run([sys.executable, str(SOFT_CLI), *map(str, args)], check=True)

    cli("generate", "--mode", "formal", "--world-size", world, "--output-dir", soft, "--method", "soft")
    manifest = soft / "manifest.json"
    main(
        [
            "generate",
            "--world-size",
            str(world),
            "--output-dir",
            str(base),
            "--soft-manifest",
            str(manifest),
        ]
    )
    runs = list(map(Path, read(base / "manifest.json")["runs"]))
    assert len(runs) == 36
    for run in runs:
        main(["run", "--run-dir", str(run), "--jobid", "test", "--nodelist", "test", "--dry-run"])
        s = read(run / "configs/soft-spec.json")
        _, ev, eff = reference(s)
        c, contract, _ = translate(s, "fixture", ev, eff, topology(s))
        assert (c.tp, c.pp, c.dp) == (s["model"]["tp"], s["model"]["pp"], s["gbs"] // 16)
        assert c.world_size == world and s["gbs"] == c.batch_size and contract == s["contract"]
        if s["model_name"] == "32b" and s["case_id"] == "no_fault" and s["repeat_id"] == 0:
            from collections import Counter
            from resihp.plan import build_plan
            from resihp.qwen_layout import gradient_partitions

            plan = build_plan(c, step=0, version=0, sequence_length=c.seq, vocab_size=c.vocab)
            calls = Counter()
            for name, parts in gradient_partitions(plan):
                for owners in parts:
                    # Same pipeline stage in every physical replica.
                    assert len({r % (c.tp * c.pp) // c.tp for r in owners}) == 1
                    if len(owners) > 1:
                        calls.update(owners)
            # 11 parameters per layer, two endpoint parameters and one scalar for clipping.
            assert max(calls.values()) + 1 == (64 // c.pp) * 11 + 3
    for repeat, status in enumerate(("blocked", "ok", "aborted")):
        case = "continuous4" if status == "aborted" else "single_gpu"
        run = base / f"resihp-14b-{case}-r{repeat}"
        s = read(run / "configs/soft-spec.json")
        if status != "blocked":
            identity = fake_commits(run, s, aborted=status == "aborted")
            write(
                Path(s["output_dir"]) / "measurements/measurements.json",
                dict(
                    schema_version=3,
                    status="ok",
                    evidence_identity=identity,
                    **{k: s[k] for k in ("method", "world_size", "model_name", "case_id", "mode",
                                         "repeat_id", "config_id", "contract")},
                ),
            )
        result = export(run)
        assert result["status"] == status, result["issues"]
        if status == "blocked":
            assert result["recoveries"] == result["steps"] == result["stages"] == []
        if status == "aborted":
            assert len(s["faults"]) == 4 and len(result["recoveries"]) == len(result["stages"]) == 1
            assert result["progress_highwater"] == s["faults"][0]["iteration"]
        cli(
            "import-measurements",
            "--manifest",
            manifest,
            "--input",
            run / "measurements/measurements.json",
        )
