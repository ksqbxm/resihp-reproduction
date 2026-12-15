"""Exercise allocation discovery using only simulated Slurm responses."""

import argparse
import subprocess

import pytest

from resihp import eval_nodes


def test_job_options_and_smoke_allowlist(monkeypatch, tmp_path, capsys):
    from resihp import slurm_steps
    from scripts import ckpt14_handoff as cli

    monkeypatch.setenv("CK14_EXCLUDE_NODES", "a14r4n15")
    parser = argparse.ArgumentParser()
    cli.allocation_args(parser)
    assert parser.parse_args(["--jobid", "123"]).jobid == "123"
    assert parser.parse_args(["--exclude-nodes", "bad1,bad2"]).exclude_nodes == "bad1,bad2"
    with pytest.raises(SystemExit):
        parser.parse_args(["--jobid", "123", "--jobids", "456,789"])
    monkeypatch.setenv("CK14_JOB", "987")
    monkeypatch.setenv("CK14_JOBS", "999,998")
    monkeypatch.setenv("CK14_SHA", "a"*40)
    monkeypatch.setattr(cli, "RUNS", tmp_path)
    monkeypatch.setattr(cli, "verify_checkout", lambda sha: None)
    monkeypatch.setattr(cli, "check_disk", lambda stage: None)
    called = []
    monkeypatch.setattr(slurm_steps, "launch", lambda root, plan, smoke: called.append((plan, smoke)))
    slurm(monkeypatch, {"234": running("a14r4n15", "z", left="06:00"), "345": running("a", left="06:00")})
    args = parser.parse_args(["--jobids", "234,345", "--estimate-minutes", "4", "--margin-minutes", "2"])
    cli.main("smoke", **vars(args))
    assert called[0][0]["owners"] == {"a": "345", "z": "234"} and called[0][1]
    assert called[0][0]["excluded_nodes"] == ["a14r4n15"]
    assert "Verified cross-job smoke" in capsys.readouterr().out

    def failed(*args, **kwargs):
        raise RuntimeError("GPU verification failed")

    monkeypatch.setattr(slurm_steps, "launch", failed)
    with pytest.raises(RuntimeError, match="GPU verification failed"):
        cli.main("smoke", **vars(args))
    assert "Verified cross-job smoke" not in capsys.readouterr().out


def slurm(monkeypatch, jobs):
    calls = []

    def output(argv, **kwargs):
        assert kwargs["stdin"] == subprocess.DEVNULL
        calls.append(argv)
        if argv[0] == "squeue":
            job = argv[argv.index("-j") + 1]
            assert "-u" not in argv and argv[-1] == "%i %T %L %D %N"
            # A stray row from the shared account must never authorize this allocation.
            result = "999 RUNNING UNLIMITED 64 other\n"
            if job in jobs:
                state, left, nodes = jobs[job]
                result += f"{job} {state} {left} {len(nodes)} hosts-{job}\n"
            return result
        if argv[0] == "scontrol":
            assert argv[1:3] == ["show", "hostnames"]
            return "\n".join(jobs[argv[-1].removeprefix("hosts-")][2])
        job = argv[2].removeprefix("--jobid=")
        nodes = jobs[job][2]
        assert argv == eval_nodes.idle_command(job, f"hosts-{job}", len(nodes))
        return "\n".join(f"{node} {nodes[node]}" for node in reversed(nodes))

    monkeypatch.setattr(subprocess, "check_output", output)
    return calls


def running(*nodes, left="02:00:00"):
    return "RUNNING", left, dict.fromkeys(nodes, "TRUE_IDLE")


@pytest.mark.parametrize("ids", ["", "3,3", "3,", "-j4", "3.0", "1,all"])
def test_invalid_list_never_queries_slurm(monkeypatch, ids):
    calls = slurm(monkeypatch, {})
    with pytest.raises(ValueError, match="numeric"):
        eval_nodes.select_jobs(ids, 2, 10)
    assert not calls


def test_skip_missing_pending_short_and_busy(monkeypatch, capsys):
    jobs = {"2": ("PENDING", "UNLIMITED", {"pending": "TRUE_IDLE"}),
            "3": running("short", left="44:59"),
            "4": ("RUNNING", "45:00", {"busy": "BUSY", "unknown": "ERROR", "ok": "TRUE_IDLE"})}
    calls = slurm(monkeypatch, jobs)
    plan = eval_nodes.select_jobs("1,2,3,4", 1, 15)
    assert plan["owners"] == {"ok": "4"} and plan["remaining_s"]["4"] == 2700
    assert [c[c.index("-j")+1] for c in calls if c[0] == "squeue"] == ["1", "2", "3", "4"]
    assert [c for c in calls if c[0] == "srun"] == [eval_nodes.idle_command("4", "hosts-4", 3)]
    report = capsys.readouterr().out
    assert "ok -> 4" in report and "job=4 selected_nodes=1" in report
    assert "PENDING" in report and "left=44:59" in report
    with pytest.raises(ValueError, match="only 1"):
        eval_nodes.select_jobs("1,2,3,4", 2, 15)


def test_whole_job_first_then_combine_by_priority(monkeypatch):
    jobs = {"7": running("n9", "n5"), "3": running("n4", "n1", "n2", left="1-00:00:00"),
            "2": running("n0", left="UNLIMITED")}
    slurm(monkeypatch, jobs)
    assert eval_nodes.select_jobs("7,3,2", 3, 10)["nodes"] == ["n1", "n2", "n4"]
    plan = eval_nodes.select_jobs("7,3,2", 4, 10, preferred=["n4", "n0"])
    assert plan["owners"] == {"n1": "3", "n4": "3", "n5": "7", "n9": "7"}
    assert plan["remaining_s"] == {"7": 7200, "3": 86400, "2": None}
    assert len(plan["probes"]) == 3
    jobs["7"] = running("n5", "n9")
    jobs["3"] = running("n2", "n1", "n4")
    again = eval_nodes.select_jobs("7,3,2", 4, 10, preferred=["n4", "n0"])
    assert again["nodes"] == plan["nodes"] == ["n1", "n4", "n5", "n9"]


def test_two_job_smoke_forces_one_distinct_host_per_job(monkeypatch):
    jobs = {"8": running("a", "b"), "5": running("a")}
    slurm(monkeypatch, jobs)
    assert eval_nodes.select_jobs("8,5", 2, 5, smoke=True)["owners"] == {"a": "5", "b": "8"}
    jobs["5"] = running("a", left="34:59")
    with pytest.raises(ValueError, match="only 1"):
        eval_nodes.select_jobs("8,5", 2, 5, smoke=True)
    with pytest.raises(ValueError, match="exactly two"):
        eval_nodes.select_jobs("8", 2, 5, smoke=True)


def test_256_exclude_true_idle_even_if_preferred(monkeypatch, capsys):
    first = [f"a13r1n{i:02}" for i in range(16)]
    second = [f"a14r4n{i:02}" for i in range(17)]
    bad = "a14r4n15"
    ids = "1422479,1432465"
    jobs = {"1422479": running(*first), "1432465": running(*second)}
    slurm(monkeypatch, jobs)
    previous = eval_nodes.select_jobs(ids, 32, 15)["nodes"]
    assert previous[-1] == bad
    plan = eval_nodes.select_jobs(ids, 32, 15, preferred=previous, exclude_nodes=bad)
    assert plan["nodes"] == first + second[:15] + ["a14r4n16"]
    assert bad not in plan["owners"] and plan["owners"]["a14r4n16"] == "1432465"
    assert "job=1432465 excluded=a14r4n15" in capsys.readouterr().out
    eval_nodes.refresh_jobs(plan)
    plan["owners"][bad] = "1432465"
    plan["nodes"] = sorted(plan["owners"])
    with pytest.raises(ValueError, match="excluded node"):
        eval_nodes.refresh_jobs(plan)

    jobs["1432465"] = running(*second[:16])
    with pytest.raises(ValueError, match="only 31 eligible idle nodes; need 32"):
        eval_nodes.select_jobs(ids, 32, 15, exclude_nodes=bad)


def test_exclusion_precedes_whole_job_choice(monkeypatch):
    calls = slurm(monkeypatch, {"1": running("a", "b", "c"), "2": running("d", "e")})
    with pytest.raises(ValueError, match="exact Slurm hostnames"):
        eval_nodes.select_jobs("1,2", 2, 5, exclude_nodes="a*")
    assert not calls
    assert eval_nodes.select_jobs("1,2", 2, 5, exclude_nodes="a,c")["nodes"] == ["d", "e"]


def test_refresh_checks_only_selected_jobs(monkeypatch):
    jobs = {"8": running("b", "a", left="40:00"), "9": running("c")}
    calls = slurm(monkeypatch, jobs)
    plan = eval_nodes.select_jobs("8,9", 2, 30, margin_minutes=5)
    calls.clear()
    jobs["8"] = running("b", "a", left="35:00")
    eval_nodes.refresh_jobs(plan)
    assert [c[0] for c in calls] == ["squeue", "scontrol"]
    assert plan["remaining_s"]["8"] == 2100
    jobs["8"] = running("b", "a", left="34:59")
    with pytest.raises(ValueError, match="need at least"):
        eval_nodes.refresh_jobs(plan)
    jobs["8"] = running("b", "d")
    with pytest.raises(ValueError, match="no longer owns"):
        eval_nodes.refresh_jobs(plan)
    plan["owners"]["a"] = "999"
    with pytest.raises(ValueError, match="outside"):
        eval_nodes.refresh_jobs(plan)
