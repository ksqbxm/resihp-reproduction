"""Drive the actual step monitor with two simulated srun clients."""

from contextlib import contextmanager
import subprocess
import threading

import pytest

from resihp import slurm_steps
from resihp.eval import read, write


@pytest.mark.parametrize("case", ["success", "peer_failure", "pending_srun", "missing_gpu", "missing_cleanup"])
def test_cross_job_smoke_steps(tmp_path, monkeypatch, case):
    from pathlib import Path
    from resihp.eval import COMPONENT_ENV, IMAGE, ROOT
    from resihp.eval_contract import RUN_ENV

    plan = dict(jobids=["101", "202"], nodes=["a", "z"], owners={"a": "202", "z": "101"},
                remaining_s={"101": 3600, "202": 7200}, estimate_minutes=5, margin_minutes=30)
    folder = tmp_path / "attempts/0"
    step_failure = case in ("peer_failure", "pending_srun")
    clients, cancelled, terminated = {}, [], []
    monkeypatch.setattr(slurm_steps, "refresh_jobs", lambda p: p)

    class Client:
        def __init__(self, argv, **options):
            assert argv[0] == "srun" and options["stdin"] == subprocess.DEVNULL
            self.job = argv[1].removeprefix("--jobid=")
            host, step = {"101": ("z", "7"), "202": ("a", "18")}[self.job]
            assert argv[2] == "--nodelist=" + host and argv[argv.index("-N") + 1] == "1"
            phase, token, role, directory, order, *command = argv[argv.index("resihp.slurm_steps") + 1:]
            assert phase == "node" and role == "smoke" and order == "a,z"
            assert Path(directory) == folder / "rdzv/tcp"
            assert command[:2] == ["bash", str(ROOT / "scripts/launch_dcu.sh")]
            args = dict(zip(command[2::2], command[3::2]))
            assert {"--phase": "node", "--scale": "16", "--nodes": "2", "--ranks-per-node": "8",
                    "--port": "0", "--rendezvous-dir": str(folder / "rdzv"),
                    "--run-dir": str(tmp_path)}.items() <= args.items()
            expected = {**COMPONENT_ENV, **RUN_ENV, "RESIHP_IMAGE": IMAGE, "REPO_DIR": str(ROOT),
                        "RESIHP_METHOD": "ckpt_restart", "RESIHP_COMPONENT_STAGE": "smoke"}
            assert expected.items() <= options["env"].items()
            if not step_failure:
                node = plan["nodes"].index(host)
                if node == 0:
                    for name in ("endpoint", "released"):
                        write(folder / "rdzv" / f"{name}.json", dict(port=3000))
                if not (case == "missing_cleanup" and node == 1):
                    (folder / f"nodes/{node}.cleanup").write_text("removed")
                for rank in range(8 * node, 8 * node + 8):
                    if case == "missing_gpu" and rank == 15:
                        continue
                    pair = dict(value=10, ns=200+rank) if rank in (0, 8) else None
                    write(folder / f"ranks/{rank}.json",
                          dict(rank=rank, world=dict(value=136, ns=100+rank), pair=pair))
            line = f"{token} {self.job} {step} {host}\n"
            if self.job == "101" and case == "pending_srun":
                line = "unverified 101 99 z\n"
            self.parsed = threading.Event()
            self.stdout = self.pipe(line)
            self.code = (1 if self.job == "202" else None) if step_failure else 0
            clients[self.job] = self

        @contextmanager
        def pipe(self, line):
            try:
                yield [line]
            finally:
                self.parsed.set()

        def poll(self):
            # Deliver the identity to the real reader before the peer exits.
            assert self.parsed.wait(timeout=3)
            return self.code

        def terminate(self):
            terminated.append(self.job)
            self.code = -15

        def wait(self, timeout):
            assert self.code is not None
            return self.code

    def scancel(argv, **options):
        assert options["stdin"] == subprocess.DEVNULL
        assert argv == ["scancel", "101.7"]
        cancelled.append(argv[1])
        clients["101"].code = -15

    monkeypatch.setattr(subprocess, "Popen", Client)
    monkeypatch.setattr(subprocess, "run", scancel)
    if case == "success":
        slurm_steps.launch(tmp_path, plan, smoke=True)
    elif step_failure:
        with pytest.raises(RuntimeError, match=r"202\.18 exited 1"):
            slurm_steps.launch(tmp_path, plan, smoke=True)
    else:
        with pytest.raises((RuntimeError, ValueError, FileNotFoundError)):
            slurm_steps.launch(tmp_path, plan, smoke=True)
    assert list(clients) == ["101", "202"]
    assert cancelled == (["101.7"] if case == "peer_failure" else [])
    assert terminated == (["101"] if case == "pending_srun" else [])
    record = read(tmp_path / "slurm.json")
    assert record["status"] == ("finished" if case == "success" else "failed")
    if case == "success":
        assert record["gpu"]["world"]["max_ns"] == 115
        assert record["gpu"]["pair"]["max_ns"] == 208
    if case == "missing_cleanup":
        assert record["cleanup_issues"] == ["z container cleanup: missing"]
    assert [(row["jobid"], row["step_id"], row["nodes"], row["remaining_s"]) for row in record["steps"]] == [
        ("101", None if case == "pending_srun" else "7", ["z"], 3600),
        ("202", "18", ["a"], 7200),
    ]


def test_split_restart_and_provenance(tmp_path, monkeypatch):
    from resihp import ckpt_launch, component_results, component_run

    hosts = list("abcdefgh")
    post = list("acde")
    plan = dict(jobids=["22", "11"], nodes=hosts, owners={n: "11" if n in post else "22" for n in hosts},
                remaining_s={"11": 7200, "22": 6500}, estimate_minutes=30, margin_minutes=30)
    monkeypatch.setattr(slurm_steps, "refresh_jobs", lambda p: p)
    monkeypatch.setenv("RESIHP_COMPONENT_STAGE", "m3b")
    monkeypatch.setattr(ckpt_launch, "restart_nodes", lambda run: post)
    write(tmp_path / "configs/soft-spec.json", dict(fault_rank=9))
    fired, started = [], []
    endpoint = "10.0.0.2:3333"
    def send(event, addr):
        fired.append((event, addr))
        return slurm_steps.time.monotonic_ns()

    monkeypatch.setattr(slurm_steps.component_clock, "send", send)

    class FakeStep:
        def __init__(self, job, nodes, role, command, env, wake):
            self.proc = self
            self.step = str(len(started))
            started.append((role, job, nodes))
            self.address = endpoint if role == "observer" else None
            if role == "observer":
                assert nodes == ["b"] and env["RESIHP_FAULT_RANK"] == "9"
                return
            attempt = int(env["RESIHP_ATTEMPT"])
            expected = post if attempt else hosts
            folder = tmp_path / "attempts" / str(attempt)
            assert env["RESIHP_CLOCK"] == endpoint
            assert (folder / "nodelist.txt").read_text().splitlines() == expected
            assert command[command.index("--nodes")+1] == str(len(expected))
            assert command[command.index("--rendezvous-dir")+1] == str(folder / "rdzv")
            if attempt:
                assert fired == [("probe", endpoint), ("restart", endpoint)]
            if "a" in nodes:
                for name in ("endpoint", "released"):
                    write(folder / f"rdzv/{name}.json", dict(port=3000+attempt))
            for node in nodes:
                (folder / f"nodes/{expected.index(node)}.cleanup").write_text("removed")

        def poll(self):
            return 0 if self.check() else None

        def check(self):
            return self.address is None or len(started) == 4

    monkeypatch.setattr(slurm_steps, "Step", FakeStep)
    monkeypatch.setattr(slurm_steps, "cancel", lambda steps: None)
    slurm_steps.launch(tmp_path, plan)
    assert started == [("observer", "22", ["b"]), ("train", "22", list("bfgh")),
                       ("train", "11", post), ("train", "11", post)]
    raw = dict(slurm=read(tmp_path / "slurm.json"), jobid="11", fault_rank=9,
               attempts=[dict(nodes=hosts), dict(nodes=post)])
    timers = raw["slurm"]["restart_timing"]
    stamps = [t for key in ("cleanup_check_ns", "prepare_ns", "notify_ns") for t in timers[key]]
    assert stamps == sorted(stamps) and stamps[1] == stamps[2] and stamps[3] == stamps[4]
    assert component_results.slurm_provenance(raw)["steps"][-1]["attempt"] == 1
    raw["slurm"]["plan"]["excluded_nodes"] = ["z"]
    assert component_results.slurm_provenance(raw)["excluded_nodes"] == ["z"]
    raw["slurm"]["plan"]["excluded_nodes"] = ["a"]
    with pytest.raises(ValueError, match="excluded node"):
        component_results.slurm_provenance(raw)
    raw["slurm"]["plan"]["excluded_nodes"] = []
    raw["slurm"]["steps"][-1]["nodes"] = ["b"]
    with pytest.raises(ValueError, match="Slurm step placement"):
        component_results.slurm_provenance(raw)
    other = dict(attempts=[dict(nodes=list("abcdefgx"))])
    write(component_run.measurement(tmp_path, "m1"), other)
    assert component_run.preferred_nodes(tmp_path, 8) == other["attempts"][0]["nodes"]
    assert component_results.node_changes(dict(m3b=raw, m1=other)) == [
        dict(reference="m1/0", attempt="m3b/0", removed=["x"], added=["h"])]


def test_partial_cleanup_reports_each_missing_node(tmp_path):
    (tmp_path / "nodes").mkdir()
    (tmp_path / "nodes/1.cleanup").write_text("absent")
    (tmp_path / "nodes/2.cleanup").write_text("failed")
    issues = slurm_steps.cleanup_issues(tmp_path, ["a", "b", "c"])
    assert "TCPStore" in issues[0]
    assert issues[1:] == ["a container cleanup: missing", "c container cleanup: failed"]
