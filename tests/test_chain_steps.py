"""CPU-only launcher tests. No Slurm, Docker or GPU required."""

import io
import json
import subprocess
import threading
from types import SimpleNamespace

import pytest

from resihp import chain_launch, chain_steps
from scripts import run_resihp_chain as runner


def test_split_smoke_launch_and_provenance(tmp_path, monkeypatch):
    run = tmp_path / "smoke"
    run.mkdir()
    args = SimpleNamespace(expected_commit="a"*40, output_root=tmp_path, world_size=256, only="smoke",
                           jobids=["11", "22"], split_smoke=True, estimate_minutes=15, margin_minutes=30)
    monkeypatch.setattr(runner, "space", lambda *_: None)
    monkeypatch.setattr(runner, "checkout", lambda *_: None)
    monkeypatch.setattr(runner, "collect", lambda *_: None)
    spec = runner.chain_contract._spec("smoke")
    monkeypatch.setattr(runner.chain_contract, "prepare", lambda *a, **kw: spec)

    def select(jobs, count, seconds, preferred, *, split_smoke):
        assert (jobs, count, seconds, preferred, split_smoke) == (["11", "22"], 2, 2700, [], True)
        return {"n1": "22", "n9": "11"}, {"11": 8000, "22": 6000}, []

    monkeypatch.setattr(runner.chain_nodes, "select", select)
    calls = []

    def popen(cmd, **kwargs):
        calls.append(cmd)
        assert kwargs["stdin"] == subprocess.DEVNULL
        hosts, token, job = cmd[-5:-2]
        assert hosts == "n1,n9"
        node = {"11": "n9", "22": "n1"}[job]
        assert f"--jobid={job}" in cmd and f"--nodelist={node}" in cmd and "--ntasks=1" in cmd
        msg = f"RESIHP_STEP {token} {job} 8 {node}\n"
        return SimpleNamespace(stdout=io.StringIO(msg), wait=lambda: 0, returncode=0)

    monkeypatch.setattr(subprocess, "Popen", popen)
    assert runner.execute(run, "smoke", args) == ["n1", "n9"]
    assert len(calls) == 2 and calls[0][-4] == calls[1][-4]
    data = json.loads((run / "provenance.json").read_bytes())
    assert data["placement"] == {
        "n1": dict(jobid="22", step_id="8", remaining_s=6000, node_index=0),
        "n9": dict(jobid="11", step_id="8", remaining_s=8000, node_index=1),
    }


def test_failed_step_cancels_only_live_peer(monkeypatch):
    ready = threading.Event()
    stopped = threading.Event()
    calls = []

    class Child:
        returncode = None

        def __init__(self, job, **kwargs):
            self.job = job
            self.stdout = io.StringIO(f"RESIHP_STEP abc {job} 3 n{job}\n")

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            assert (ready if self.job == "11" else stopped).wait(3)
            self.returncode = 42 if self.job == "11" else 143
            return self.returncode

    def cancel(cmd, **kwargs):
        calls.append(cmd)
        assert kwargs["stdin"] == subprocess.DEVNULL
        stopped.set()

    monkeypatch.setattr(subprocess, "Popen", Child)
    monkeypatch.setattr(subprocess, "run", cancel)
    placement = {"n11": {"jobid": "11"}, "n22": {"jobid": "22"}}
    with pytest.raises(subprocess.CalledProcessError) as error:
        chain_steps.launch({"11": "11", "22": "22"}, placement, "abc", io.StringIO(), ready.set)
    assert error.value.returncode == 42
    assert calls == [["scancel", "--signal=USR1", "22.3"]]


def test_unverified_id_never_sent_to_scancel(monkeypatch):
    child = SimpleNamespace(stdout=io.StringIO("RESIHP_STEP abc 11 batch n1\n"),
                            poll=lambda: None, terminate=lambda: None, kill=lambda: None,
                            wait=lambda **kw: 0, returncode=0)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: child)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unverified step"))
    with pytest.raises(RuntimeError, match="unexpected step"):
        chain_steps.launch({"11": "cmd"}, {"n1": {"jobid": "11"}}, "abc", io.StringIO(), lambda: None)


def test_same_scale_history_and_node_change(tmp_path):
    for case, nodes in [("smoke", ["x", "y"]), ("t0", ["n1", "n2", "n3", "n4"])]:
        runner.write(tmp_path / f"{case}.complete.json", dict(commit="abc", run=case, ordered_nodes=nodes))
    refs = runner.references(tmp_path, 32, "abc")
    assert list(refs) == ["t0"]
    runner.report_nodes(tmp_path, ["n2", "n3", "n4", "n5"], refs)
    assert "节点组合变化**，相对 t0 移出 n1，加入 n5" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_cleanup_retry_targets_only_missing_host_and_its_attempt(monkeypatch, tmp_path):
    (tmp_path / "nodes").mkdir()
    (tmp_path / "nodes/0.cleanup").write_text("absent\n")
    calls = []
    monkeypatch.setenv("SLURMD_NODENAME", "n9")
    monkeypatch.setenv("SLURM_JOB_ID", "11")
    monkeypatch.setenv("SLURM_STEP_ID", "7")
    ids = iter(["ours", ""])

    def output(cmd, **kwargs):
        assert cmd[-1] == "label=resihp.owner=abc-1"
        return next(ids)

    def run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[0] == "srun":
            assert kwargs["stdin"] == subprocess.DEVNULL
            assert "--jobid=11" in cmd and "--nodelist=n9" in cmd
            chain_launch.host(tmp_path, *cmd[-3:])

    monkeypatch.setattr(subprocess, "check_output", output)
    monkeypatch.setattr(subprocess, "run", run)
    placement = {"n1": {"jobid": "22"}, "n9": {"jobid": "11"}}
    chain_steps.recover_cleanup(tmp_path, placement, "abc", io.StringIO())
    assert calls[1:] == [["docker", "rm", "-f", "ours"]]
    assert (tmp_path / "nodes/1.cleanup").read_text().strip() == "removed"
