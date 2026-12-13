"""Exercise full-stop supervision and the second Slurm step without a GPU or scheduler."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import timedelta
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from resihp import ckpt_launch, cluster, membership, rendezvous
from resihp.config import FailureEvent, LoadedConfig, TrainConfig
from resihp.observe import ControllerClock
from test_eval_supervisor import Child, Store


def config(world):
    return TrainConfig(4096, 36, 32, world, 1, 1234, 4, 4, world // 16, 7,
                       model_family="qwen3", ffn=12288, groups=8, kv=128)


@pytest.mark.parametrize("world,nodes", [(32, [0, 2]), (64, [0, 2, 3, 4])])
def test_restarted_world(monkeypatch, world, nodes):
    loaded = LoadedConfig(config(world), (FailureEvent(2, 13),))
    monkeypatch.setenv("RESIHP_METHOD", "ckpt_restart")
    for index in range(2):
        monkeypatch.setenv("RESIHP_ATTEMPT", str(index))
        size, faults = ckpt_launch.attempt(loaded)
        assert size == (world // 2 if index else world)
        assert faults == (() if index else loaded.failures)
    assert ckpt_launch.survivors(loaded.train) == [n * 8 + i for n in nodes for i in range(8)]
    with pytest.raises(ValueError, match="attempt"):
        ckpt_launch.attempt(LoadedConfig(loaded.train, ()))


def supervisor():
    s = membership.Supervisor.__new__(membership.Supervisor)
    s.ranks, s.store, s.exit_codes = (0, 13, 16), Store(), {}
    s._children = {rank: Child(None) for rank in s.ranks}
    s.store.set("experiment/train_ready", "1")
    return s


@pytest.mark.parametrize("mode", ["normal", "failure", "early", "residual"])
def test_exit_driven_checkpoint_supervisor(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("RESIHP_RUN_DIR", str(tmp_path))
    attempt = int(mode == "normal")
    monkeypatch.setenv("RESIHP_ATTEMPT", str(attempt))
    s = supervisor()
    clock = ControllerClock([] if attempt else [FailureEvent(2, 13)], 7)
    if mode == "normal":
        s.store.set("experiment/last_commit", "1")
        for child in s._children.values():
            child.code = 0
    elif mode == "early":
        s._children[13].code = -9
    else:
        s.store.set("experiment/0/request", json.dumps(dict(iteration=2, failed_ranks=[13], targets=[13])))
        s._children[13].poll = lambda: -9 if "experiment/0/release" in s.store else None
        if mode == "residual":
            s._children[16].kill = lambda: None
    if mode == "residual":
        with pytest.raises(TimeoutError, match="did not exit"):
            s.serve_checkpoint(timeout=0, clock=clock)
    elif mode == "early":
        with pytest.raises(RuntimeError, match="unexpected worker exit"):
            s.serve_checkpoint(timeout=1, clock=clock)
    else:
        assert s.serve_checkpoint(timeout=1, clock=clock) == {r: 0 if attempt else -9 for r in s.ranks}
    assert not any(k.startswith("boundary/") for k in s.store)
    assert [s._children[r].kills for r in (0, 13)] == ([0, 0] if attempt else [1, 0])
    clock.events.fp.close()
    path = tmp_path / f"attempts/{attempt}/events/rank-controller.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert all(e["attempt"] == e["generation"] == attempt for e in events)
    if mode == "failure":
        assert [e["event"] for e in events] == ["observed_train_ready", "injection", "failure_detected"]


def test_two_controllers_with_real_tcpstore(tmp_path, monkeypatch):
    pytest.importorskip("torch.distributed")
    loaded = LoadedConfig(config(32), (FailureEvent(2, 13),))
    monkeypatch.setattr(cluster, "load_config", lambda *_: loaded)
    monkeypatch.setenv("RESIHP_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("RESIHP_METHOD", "ckpt_restart")
    host = "127.0.0.1"
    with ThreadPoolExecutor(max_workers=1) as pool:
        for number, size in enumerate((32, 16)):
            monkeypatch.setenv("RESIHP_ATTEMPT", str(number))
            directory = tmp_path / f"attempts/{number}/rdzv"
            directory.mkdir(parents=True)
            result = pool.submit(cluster.controller, host=host, port=0, timeout=10,
                                 config_path="train", failures_path="faults", rendezvous_dir=directory)
            port = rendezvous.wait_port(directory, host, timeout=10)
            store = membership.connect(host, port, timeout=timedelta(seconds=5))
            store.set("experiment/train_ready", "1")
            assert not store.check(["agent/0/kill"])
            if number == 0:
                request = dict(iteration=2, failed_ranks=[13], targets=[13])
                store.set("experiment/0/request", json.dumps(request))
                store.wait(["experiment/0/release"])
                assert not store.check(["agent/0/kill"])
                store.set("agent/13/exit", "-9")
                store.wait([f"agent/{r}/kill" for r in range(size) if r != 13])
                assert not result.done()
            else:
                store.set("experiment/last_commit", "1")
            for r in range(size):
                if number or r != 13:
                    store.set(f"agent/{r}/exit", "0" if number else "-9")
            del store
            codes, targets = result.result(timeout=10)
            assert codes == {r: 0 if number else -9 for r in range(size)}
            assert targets == ([] if number else [13])
            rendezvous.verify_released(host, port, timeout=0)


@pytest.mark.parametrize("scenario", ["no_fault", "single", "missing_cleanup", "residual"])
def test_slurm_checkpoint_attempts(tmp_path, scenario):
    root = Path(__file__).resolve().parents[1]
    cfg = tmp_path / "configs"
    cfg.mkdir()
    (cfg / "train.json").write_text(json.dumps(asdict(config(32))))
    faults = [] if scenario == "no_fault" else [dict(event_id=0, after_iteration=2, failed_ranks=[13])]
    (cfg / "faults.json").write_text(json.dumps(dict(events=faults)))
    codes = {r: -9 for r in range(32)}
    if scenario == "residual":
        del codes[31]
    events = [dict(event="failure_detected", targets=[13]), dict(event="exit_codes", codes=codes)]
    (tmp_path / "control").write_text("\n".join(map(json.dumps, events)))
    bash = str(Path(shutil.which("git")).parents[1] / "bin/bash.exe") if os.name == "nt" else "bash"
    script = r'''
python3() {
    if [[ $2 == resihp.ckpt_launch ]]; then "$PY" -B "$@"; else echo "${!#}" > finished; fi
}
sleep() { :; }
srun() {
    if read -r line; then return 5; fi
    echo "$RESIHP_ATTEMPT $SCALE $NODES $NODELIST $PORT" >> steps
    dir="attempts/$RESIHP_ATTEMPT"
    mkdir -p "$dir/nodes" "$dir/events"
    cp control "$dir/events/rank-controller.jsonl"
    if [[ $RESIHP_ATTEMPT == 0 ]]; then echo 10.0.0.1 > "$RDZV/head_ip"; fi
    if [[ $RESIHP_ATTEMPT == 1 && "$*" != *"--head-ip 10.0.0.1"* ]]; then return 6; fi
    echo endpoint > "$RDZV/endpoint.json"
    echo endpoint > "$RDZV/released.json"
    for ((i=0; i<NODES; i++)); do
        if [[ $SCENARIO != missing_cleanup || $i != 0 ]]; then echo absent > "$dir/nodes/$i.cleanup"; fi
    done
}
source "$0" "$@"
'''
    command = [bash, "-c", script, (root / "scripts/launch_dcu.sh").as_posix(),
               "--scale", "32", "--nodes", "4", "--run-dir", ".", "--jobid", "fake",
               "--nodelist", "node0,node1,node2,node3"]
    env = dict(os.environ, MODE="atomic256", RESIHP_RUN_DIR=".", RESIHP_METHOD="ckpt_restart",
               RESIHP_CONFIG="configs/train.json", RESIHP_FAULTS="configs/faults.json",
               PYTHONPATH=str(root), PY=Path(sys.executable).as_posix(), SCENARIO=scenario)
    proc = subprocess.run(command, cwd=tmp_path, env=env, input="not stdin", text=True,
                          capture_output=True, timeout=15)
    assert proc.returncode == int(scenario in ("residual", "missing_cleanup")), proc.stderr
    expected = ["0 32 4 node0,node1,node2,node3 0"]
    if scenario == "single":
        expected.append("1 16 2 node0,node2 0")
        assert (tmp_path / "attempts/1/nodelist.txt").read_text().splitlines() == ["node0", "node2"]
    assert (tmp_path / "steps").read_text().splitlines() == expected
    assert (tmp_path / "finished").read_text().strip() == str(proc.returncode)
