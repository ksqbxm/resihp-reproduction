"""Drive the actual step monitor with two simulated srun clients."""

from contextlib import contextmanager
import subprocess
import threading

import pytest

from resihp import slurm_steps
from resihp.eval import read, write


@pytest.mark.parametrize("case", ["success", "peer_failure", "pending_srun"])
def test_cross_job_smoke_steps(tmp_path, monkeypatch, case):
    plan = dict(jobids=["101", "202"], nodes=["a", "z"], owners={"a": "202", "z": "101"},
                remaining_s={"101": 3600, "202": 7200}, estimate_minutes=5, margin_minutes=30)
    clients, cancelled, terminated = {}, [], []
    monkeypatch.setattr(slurm_steps, "refresh_jobs", lambda p: p)

    class Client:
        def __init__(self, argv, **options):
            assert argv[0] == "srun" and options["stdin"] == subprocess.DEVNULL
            self.job = argv[1].removeprefix("--jobid=")
            host, step = {"101": ("z", "7"), "202": ("a", "18")}[self.job]
            assert argv[2] == "--nodelist=" + host and argv[argv.index("-N") + 1] == "1"
            token, role, directory, order = argv[-4:]
            assert role == "smoke" and order == "a,z"
            assert directory == str(tmp_path / "attempts/0/rdzv")
            line = f"{token} {self.job} {step} {host}\n"
            if self.job == "101" and case == "pending_srun":
                line = "unverified 101 99 z\n"
            self.parsed = threading.Event()
            self.stdout = self.pipe(line)
            self.code = 0 if case == "success" else (1 if self.job == "202" else None)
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
    else:
        with pytest.raises(RuntimeError, match=r"202\.18 exited 1"):
            slurm_steps.launch(tmp_path, plan, smoke=True)
    assert list(clients) == ["101", "202"]
    assert cancelled == (["101.7"] if case == "peer_failure" else [])
    assert terminated == (["101"] if case == "pending_srun" else [])
    record = read(tmp_path / "slurm.json")
    assert record["status"] == ("finished" if case == "success" else "failed")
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
    monkeypatch.setattr(slurm_steps.component_clock, "send", lambda event, addr: fired.append((event, addr)))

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
    assert component_results.slurm_provenance(raw)["steps"][-1]["attempt"] == 1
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
