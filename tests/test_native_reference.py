"""Reproduce the image's conflicting namespace packages without a cluster."""

from dataclasses import asdict
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from resihp import component_contract as cc, component_run as trials, native_reference as native
from resihp.eval import read, write
from resihp.native_components import native_inputs
from test_component_contract import cache


def source(path, text=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize("stage,world", [(s, n) for s in trials.NATIVE for n in (64, 128)])
def test_native_worker_isolates_namespaces(tmp_path, stage, world):
    vendor = tmp_path / "native_src"
    legacy = tmp_path / "workspace/Megatron-LM"
    other = tmp_path / "site-packages"
    for old in (legacy, other):
        source(old / "hcu_megatron/training/__init__.py")
        source(old / "hcu_megatron/training/arguments.py", "parse_adaptor_args = True")
        source(old / "megatron/__init__.py")
        source(old / "megatron/training/__init__.py", "image = True")
    source(legacy / "gpt_builders.py", "image = True")
    source(vendor / "hcu_megatron/training/arguments.py", "process_adaptor_args = True")
    source(vendor / "hcu_megatron/megatron_adaptor.py",
           "from hcu_megatron.training.arguments import process_adaptor_args")
    for path in ("Megatron-LM/megatron/training/__init__.py", "Megatron-LM/megatron/training/training.py",
                 "Megatron-LM/megatron/core/__init__.py", "gpt_builders.py", "input_store.py", "model_provider.py"):
        source(vendor / path)
    script = vendor / "pretrain_gpt.py"
    source(script, """
import gpt_builders, megatron.training
from hcu_megatron import megatron_adaptor
assert not hasattr(gpt_builders, 'image') and not hasattr(megatron.training, 'image')
assert __name__ == 'native_bootstrap'
""")
    probe = """
from pathlib import Path
import os, sys
from resihp import native_reference as n
vendor, legacy = map(Path, sys.argv[1:3])
n.IMAGE_MEGATRON = legacy
import gpt_builders, megatron.training, hcu_megatron.training.arguments as old
assert old.parse_adaptor_args and megatron.training.image and gpt_builders.image
sys.argv = sys.argv[3:]
n._bootstrap(vendor, sys.argv[0])
for paths in (sys.path, os.environ['PYTHONPATH'].split(os.pathsep)):
    assert paths[:2] == [str(vendor), str(vendor/'Megatron-LM')]
    assert not any(Path(p).is_relative_to(legacy) for p in paths)
"""
    argv = [sys.executable, "-B", "-c", probe, str(vendor), str(legacy), str(script), *native.train_argv(world, stage)]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (legacy, legacy / "megatron", other))))
    output = subprocess.check_output(argv, env=env, text=True)
    for name in ("hcu_megatron.megatron_adaptor", "hcu_megatron.training.arguments", "megatron.training"):
        assert f"{name} __file__={vendor}" in output
    assert not (vendor / "hcu_megatron/__init__.py").exists()
    assert not (vendor / "hcu_megatron/training/__init__.py").exists()
    source(vendor / "hcu_megatron/training/arguments.py",
           f"process_adaptor_args = True\n__file__ = {str(legacy / 'hcu_megatron/training/arguments.py')!r}")
    bad = subprocess.run(argv, env=env, text=True, capture_output=True)
    assert bad.returncode and "hcu_megatron.training.arguments loaded outside" in bad.stderr


@pytest.mark.parametrize("stage", [*trials.NATIVE, "m2", "m3a", "m3b", "m4dp1"])
def test_agent_selects_native_only_for_reference(tmp_path, monkeypatch, stage):
    from resihp import cluster

    monkeypatch.setenv("RESIHP_METHOD", "ckpt_restart")
    monkeypatch.setenv("RESIHP_COMPONENT_STAGE", stage)
    monkeypatch.setenv("PYTHONPATH", "/workspace/Megatron-LM")
    monkeypatch.delenv("CK14_NATIVE_DIR", raising=False)
    monkeypatch.setattr(cluster, "load_config", lambda *a: None)
    monkeypatch.setattr(cluster, "attempt", lambda _: (1, ()))
    monkeypatch.setattr(cluster.membership, "connect", lambda *a: None)
    monkeypatch.setattr(cluster, "monitor", lambda *a: None)
    monkeypatch.setattr(cluster, "cleanup_children", lambda *a: None)

    def spawn(argv, env, **kwargs):
        if stage in trials.NATIVE:
            assert argv[2] == "resihp.native_reference"
            assert env["CK14_NATIVE_DIR"] == env["PYTHONPATH"].split(os.pathsep)[0] == str(tmp_path / "native_src")
            assert "/workspace/Megatron-LM" not in env["PYTHONPATH"]
        else:
            assert argv[2] == "resihp.train" and "CK14_NATIVE_DIR" not in env
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "Popen", spawn)
    assert cluster.agent(host="host", port=1, node_id=0, ranks_per_node=8, config_path=tmp_path / "configs/train.json",
                         failures_path=tmp_path / "configs/faults.json", log_dir=tmp_path / "logs") == {0: 0}


def test_native_retry_selection_and_m2_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(trials, "RUNS", tmp_path)
    monkeypatch.setattr(trials, "verify_checkout", lambda sha: None)
    monkeypatch.setenv("RESIHP_METHOD", "ckpt_restart")
    monkeypatch.setattr(cc, "SAMPLE_COUNT", 2560)
    sha = "2" * 40
    shared = cache(tmp_path / "cache")
    root = tmp_path / f"{trials.SERIES}64"
    write(trials.measurement(root, "m5"), dict(stage="m5", commit=trials.BASELINE_COMMIT, **cc.routes(64)))
    write(trials.measurement(root, "m1"), dict(stage="m1", commit=trials.BASELINE_COMMIT,
          source_run=str(root / "m1"), contract=dict(world_size=64)))
    for stage in trials.NATIVE:
        old = trials._new_native_run(root, stage)
        assert old == root / stage
        if stage == "native_tp1":
            write(old / "status.json", dict(status="failed", exit_code=1))
        run = trials._new_native_run(root, stage)
        assert run.name == stage + "_retry1"
        if stage == "native_tp4":
            assert not list(old.iterdir())
        else:
            assert read(old / "status.json")["exit_code"] == 1
        c, spec, evidence = native_inputs(64, stage, shared, False)
        write(run / "launch.json", dict(stage=stage, commit=sha, cache_dir=str(shared), initial_world_size=64,
                                         cache_sha256=evidence["cache_sha256"], evidence_identity=evidence))
        write(run / "configs/soft-spec.json", spec)
        write(run / "configs/train.json", asdict(c))
        write(run / "configs/faults.json", dict(events=[]))
        monkeypatch.setattr(trials, "native_inputs", lambda w, s, cache, verify_sources: native_inputs(w, s, cache, False))
        trials.validate_inputs(run, run / "configs/train.json", run / "configs/faults.json", 64)
        path = run / "measurements/measurements.json"
        write(path, dict(stage=stage, commit=sha, source_run=str(run), contract=dict(world_size=64)))
        assert trials.measurement(root, stage) == path
        with pytest.raises(RuntimeError, match="already finished"):
            trials._new_native_run(root, stage)
    trials.check_order(root, "m2", sha, 64)
    with pytest.raises(ValueError, match="source commit"):
        trials.check_order(root, "m2", "3" * 40, 64)
    write(old / "measurements/measurements.json", {})
    with pytest.raises(ValueError, match="ambiguous"):
        trials.measurement(root, stage)
