"""Slurm preflight uses only allowlisted jobs and complete, fresh idle probes."""

import subprocess

import pytest

from resihp import chain_nodes


def fake_slurm(monkeypatch, queue, allocations, states):
    calls = []
    monkeypatch.setenv("SLURM_JOB_ID", "999")
    monkeypatch.setenv("SLURM_NTASKS", "999")

    def output(argv, *, stdin, env, **kwargs):
        calls.append(argv)
        assert stdin == subprocess.DEVNULL
        assert "SLURM_JOB_ID" not in env and "SLURM_NTASKS" not in env
        if argv[0] == "squeue":
            job = argv[argv.index("-j") + 1]
            return queue[job]
        if argv[0] == "scontrol":
            assert argv[:3] == ["scontrol", "show", "hostnames"]
            return allocations[argv[3]]
        assert argv[0] == "srun" and argv[-1].endswith("/check_idle.py")
        assert "--ntasks=" + argv[argv.index("-N") + 1] in argv
        return states[next(a.split("=")[1] for a in argv if a.startswith("--jobid="))]

    monkeypatch.setattr(subprocess, "check_output", output)
    return calls


@pytest.mark.parametrize("record", [
    "999 RUNNING 1-00:00:00 2 n[1-2]",   # belongs to a different job
    "11 PENDING 03:00:00 2",
    "11 RUNNING 59:59 2 n[1-2]",
])
def test_excluded_jobs_not_probed(monkeypatch, record):
    calls = fake_slurm(monkeypatch, {"11": record}, {}, {})
    with pytest.raises(ValueError, match="only 0 eligible"):
        chain_nodes.select(["11"], 2, 3600, [])
    assert [cmd[0] for cmd in calls] == ["squeue"]


def test_priority_cross_job_fallback_rank_order_and_reuse(monkeypatch):
    queue = {"22": "22 RUNNING 1-00:00:01 3 n[3-5]", "11": "11 RUNNING UNLIMITED 2 n[1-2]"}
    nodes = {"n[3-5]": "n5\nn4\nn3", "n[1-2]": "n2\nn1"}
    states = {"22": "n4 BUSY\nn5 TRUE_IDLE\nn3 TRUE_IDLE", "11": "n2 TRUE_IDLE\nn1 TRUE_IDLE"}
    fake_slurm(monkeypatch, queue, nodes, states)
    monkeypatch.setattr(chain_nodes.time, "monotonic", lambda: 0.0)
    args = ["22", "11"]
    chosen, times, probes = chain_nodes.select(args, 3, 3600, [])
    assert list(chosen.items()) == [("n1", "11"), ("n3", "22"), ("n5", "22")]
    assert times == {"22": 86401, "11": None}
    assert len(probes) == 2
    states["22"] = "n3 TRUE_IDLE\nn4 BUSY\nn5 TRUE_IDLE"
    assert list(chain_nodes.select(args, 3, 3600, [])[0]) == list(chosen)
    with pytest.raises(ValueError, match="only 2 eligible"):
        chain_nodes.select(["22"], 3, 3600, [])
    assert chain_nodes.select(args, 2, 3600, [])[0] == {"n3": "22", "n5": "22"}
    assert chain_nodes.select(args, 2, 3600, ["n1", "n5"])[0] == {"n1": "11", "n5": "22"}
    assert chain_nodes.select(args, 2, 3600, [], split_smoke=True)[0] == {"n1": "11", "n3": "22"}


def test_unusable_docker_host_is_not_selected(monkeypatch):
    fake_slurm(monkeypatch, {"11": "11 RUNNING UNLIMITED 2 a14r4n[15-16]"},
               {"a14r4n[15-16]": "a14r4n15\na14r4n16"},
               {"11": "a14r4n15 TRUE_IDLE\na14r4n16 TRUE_IDLE"})
    assert chain_nodes.select(["11"], 1, 60, ["a14r4n15"])[0] == {"a14r4n16": "11"}


def test_time_expires_during_probes(monkeypatch):
    fake_slurm(monkeypatch, {"11": "11 RUNNING 01:00:01 1 n1"}, {"n1": "n1"}, {"11": "n1 TRUE_IDLE"})
    ticks = iter([1.0, 3.0])
    monkeypatch.setattr(chain_nodes.time, "monotonic", lambda: next(ticks))
    with pytest.raises(ValueError, match="only 0 eligible"):
        chain_nodes.select(["11"], 1, 3600, [])
