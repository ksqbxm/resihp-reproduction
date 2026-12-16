"""CPU-only full-stop checks. A real killed process must not own the TCPStore."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from resihp import ckpt_launch, cluster, component_clock, membership, rendezvous
from resihp.config import FailureEvent, LoadedConfig, TrainConfig
from resihp.observe import ControllerClock


@pytest.mark.parametrize("stage,size", [("m3a", 256), ("m3b", 128)])
def test_frozen_component_attempts(tmp_path, monkeypatch, stage, size):
    c = TrainConfig(5120, 40, 40, 1024, 1, 1234, 4, 8, 8, 14,
                    model_family="qwen3", ffn=17408, groups=8, kv=128, vocab=152576)
    loaded = LoadedConfig(c, (FailureEvent(6, 33),))
    monkeypatch.setenv("RESIHP_METHOD", "ckpt_restart")
    monkeypatch.setenv("RESIHP_COMPONENT_STAGE", stage)
    monkeypatch.setenv("RESIHP_ATTEMPT", "0")
    assert ckpt_launch.attempt(loaded) == (256, loaded.failures)
    monkeypatch.setenv("RESIHP_ATTEMPT", "1")
    assert ckpt_launch.attempt(loaded) == (size, ())
    with pytest.raises(ValueError, match="component restart fault"):
        ckpt_launch.attempt(LoadedConfig(c, (FailureEvent(6, 35),)))
    previous = tmp_path / "attempts/0"
    (previous / "events").mkdir(parents=True)
    nodes = [f"node{i}" for i in range(32)]
    (previous / "nodelist.txt").write_text("\n".join(nodes))
    codes = {str(r): -9 for r in range(256)}
    codes["35"] = -6
    events = [dict(event="failure_detected", targets=[33]), dict(event="exit_codes", codes=codes)]
    (previous / "events/rank-controller.jsonl").write_text("\n".join(map(json.dumps, events)))
    monkeypatch.setattr(ckpt_launch, "load_config", lambda *_: loaded)
    expected = nodes if stage == "m3a" else nodes[:4] + nodes[5:17]
    assert ckpt_launch.restart_nodes(tmp_path) == expected


class LocalChild(subprocess.Popen):
    """Use the Linux -9 exit status also for the Windows TerminateProcess test."""

    terminated = False

    def kill(self):
        self.terminated = True
        super().kill()

    def poll(self):
        code = super().poll()
        return -9 if os.name == "nt" and self.terminated and code == 1 else code


def child():
    import torch
    import torch.distributed as dist

    root = Path(os.environ["RESIHP_RUN_DIR"])
    rank = int(os.environ["RANK"])
    generation = int(os.environ["RESIHP_ATTEMPT"])
    log = SimpleNamespace(rank=rank, attempt=generation)
    store = membership.connect(os.environ[membership.HOST_ENV], int(os.environ[membership.PORT_ENV]))
    mark = component_clock.mark
    mark(log, "worker_ready")
    dist.init_process_group("gloo", init_method=(root / f"gloo-{generation}").as_uri(),
                            rank=int(rank == 7), world_size=2)
    mark(log, "world_ready")
    group = dist.new_group([0, 1])
    mark(log, "groups_ready")
    path = root / f"state-{rank}.pt"
    if generation:
        mark(log, "load_start")
        state = torch.load(path, weights_only=True)
        dist.barrier(group=group)
        mark(log, "load_done")
    else:
        state = torch.tensor([6.])
        torch.save(state, path)
        dist.barrier(group=group)
    if rank == 0:
        store.set("experiment/train_ready", "1")
    for step in range(7, 15):
        mark(log, "step_start", step, store)
        if not generation:
            # Keep the CPU busy in this iteration until the supervisor stops it.
            while True:
                state.mul_(1.)
        delta = torch.tensor([.5])
        dist.all_reduce(delta, group=group)
        state.add_(delta)
        assert state.item() == step
        mark(log, "commit", step)
    (root / f"result-{rank}").write_text(str(int(state.item())))
    if rank == 0:
        store.set("experiment/last_commit", "1")
    dist.destroy_process_group()


def test_node_zero_rank_seven_exit_and_restart(tmp_path, monkeypatch):
    from queue import Queue
    pytest.importorskip("torch.distributed")
    monkeypatch.setenv("RESIHP_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("RESIHP_FAULT_RANK", "7")
    host = "127.0.0.1"
    with ThreadPoolExecutor(max_workers=2) as pool:
        ready = Queue()
        observer = pool.submit(component_clock.observe, tmp_path, host, 255, ready.put)
        monkeypatch.setenv("RESIHP_CLOCK", ready.get(timeout=5))
        component_clock.send("probe")
        for generation in (0, 1):
            monkeypatch.setenv("RESIHP_ATTEMPT", str(generation))
            if generation:
                component_clock.send("restart")
            clock = ControllerClock([] if generation else [FailureEvent(6, 7)], 14)
            log_dir = tmp_path / f"attempts/{generation}/ranks"
            log_dir.mkdir()
            supervisor = membership.Supervisor([0, 7], host=host, port=0)
            children = {}
            try:
                for rank in (0, 7):
                    env = dict(os.environ, RANK=str(rank), OMP_NUM_THREADS="1", **supervisor.env())
                    children[rank] = LocalChild([sys.executable, "-B", "-c",
                                                "import sys;sys.path.insert(0,'tests');"
                                                "from test_component_launch import child;child()"],
                                               env=env, cwd=Path(__file__).resolve().parents[1])
                    supervisor.register(rank, cluster.RemoteProcess(supervisor.store, rank))
                monitor = pool.submit(cluster.monitor, children, membership.connect(host, supervisor.port),
                                      log_dir, None if generation else 7, 40_000_000)
                codes = supervisor.serve_checkpoint(timeout=120, clock=clock, mid_step=True)
                receipt = monitor.result(timeout=5)
                if not generation:
                    assert receipt[1] >= receipt[0] > 0
                    assert clock.reap_timing["evidence_ns"][1] == clock.reap_timing["kill_reap_ns"][0]
                assert codes == {r: 0 if generation else -9 for r in (0, 7)}
                assert clock.targets == ([] if generation else [7])
            except BaseException:
                if not observer.done():
                    component_clock.send("abort")
                raise
            finally:
                for proc in children.values():
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()
                clock.events.fp.close()
                supervisor.close()
            rendezvous.verify_released(host, supervisor.port, timeout=0)
        observer.result(timeout=5)
    record = json.loads((tmp_path / "component_clock.json").read_text())
    stamps = record["stages_ns"]
    assert tuple(stamps) == component_clock.PHASES
    assert record["timing_version"] == 1
    for end in ("commit_7", "commit_14"):
        src = record["sources_ns"]
        wall = stamps[end] - stamps["injected"]
        worker = src[end] - src["worker_ready"]
        print(f"CPU loopback {end} wall_ns={wall} rank0_ns={worker} "
              f"receipt_delta_ns={stamps[end] - stamps['worker_ready'] - worker}")
    assert stamps["injected"] - stamps["target_start"] >= 40_000_000
    assert record["fault_rank"] == 7 and record["exit_code"] == -9
    assert list(stamps.values()) == sorted(stamps.values())
    assert [(tmp_path / f"result-{rank}").read_text() for rank in (0, 7)] == ["14", "14"]


def test_component_clock_launch_step(tmp_path):
    import shutil
    root = Path(__file__).resolve().parents[1]
    hosts = [f"n{i:02}" for i in range(32)]
    post = hosts[:4] + hosts[5:17]
    (tmp_path / "configs").mkdir()
    for name, obj in (("soft-spec", dict(mode="ckpt_components", stage="m3b", fault_rank=33)),
                      ("train", {}), ("faults", {})):
        (tmp_path / f"configs/{name}.json").write_text(json.dumps(obj))
    (tmp_path / "launch.json").write_text(json.dumps(dict(jobid="9", ordered_nodes=hosts)))
    # Drive the actual login script with fake Slurm. Only local temp files are touched.
    script = r'''
python3() {
    case "$*" in
        *eval_preflight*) return 0 ;;
        *component_clock*probe*) test "$RESIHP_CLOCK" == 127.0.0.1:123 ;;
        *component_clock*restart*) test -f attempts/0/nodes/31.cleanup && echo restart >> steps ;;
        *ckpt_launch*) echo "$POST" ;;
        *) "$PY" -B "$@" ;;
    esac
}
srun() {
    if read -r line; then return 5; fi
    if [[ "$*" == *"--gres=none"* ]]; then
        [[ "$*" == *"-w n04"* ]] || return 4
        echo "$RESIHP_FAULT_RANK" > observer
        echo 127.0.0.1:123
        return 0
    fi
    [[ "$RESIHP_ATOMIC" == 1 && "$RESIHP_COMPONENT_STAGE" == m3b && "$RESIHP_CLOCK" == 127.0.0.1:123 ]] || return 3
    echo "$RESIHP_ATTEMPT $SCALE $NODES $PORT" >> steps
    mkdir -p "$RDZV/../nodes"
    [[ -d "$RDZV/../events" && -d "$RDZV/../ranks" && -d checkpoints ]] || return 6
    echo endpoint > "$RDZV/endpoint.json"
    echo endpoint > "$RDZV/released.json"
    for ((i=0; i<NODES; i++)); do echo absent > "$RDZV/../nodes/$i.cleanup"; done
}
source "$0" "$@" --output-dir "$PWD"
'''
    bash = str(Path(shutil.which("git")).parents[1] / "bin/bash.exe") if os.name == "nt" else "bash"
    command = [bash, "-c", script, (root / "scripts/launch_dcu.sh").as_posix(),
               "--world-size", "256", "--jobid", "9", "--nodelist", ",".join(hosts),
               "--config", "configs/train.json", "--faults", "configs/faults.json"]
    env = dict(os.environ, PY=Path(sys.executable).as_posix(), REPO_DIR=root.as_posix(),
               RESIHP_METHOD="ckpt_restart", POST=",".join(post))
    proc = subprocess.run(command, cwd=tmp_path, env=env, input="not stdin", text=True,
                          capture_output=True, timeout=45)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (tmp_path / "observer").read_text().strip() == "33"
    assert (tmp_path / "steps").read_text().splitlines() == ["0 256 32 0", "restart", "1 128 16 0"]
    assert (tmp_path / "attempts/1/nodelist.txt").read_text().splitlines() == post


def test_premature_peer_exit_fails_closed(monkeypatch, tmp_path):
    from test_ckpt_launch import supervisor

    monkeypatch.setenv("RESIHP_RUN_DIR", str(tmp_path))
    control = supervisor()
    control.store.set(component_clock.EARLY, "16")
    control._children[16].code = 1
    clock = ControllerClock([FailureEvent(6, 13)], 14)
    with pytest.raises(RuntimeError, match="pre-injection"):
        control.serve_checkpoint(timeout=1, clock=clock, mid_step=True)
    assert not clock.targets
    clock.events.fp.close()
