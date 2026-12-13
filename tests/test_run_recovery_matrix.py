"""Exercise the matrix CLI offline and simulate the four real submissions."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from resihp.eval import read, write
from resihp.eval_contract import local_manifest
from scripts import run_recovery_matrix as matrix
from test_eval_atomic import shared_inputs


RUNS = ["32g/resihp-8b-no_fault-r0", "32g/resihp-8b-single_gpu-r0",
        "64g/resihp-8b-no_fault-r0", "64g/resihp-8b-single_gpu-r0"]
SHA = "a" * 40


def arguments(root, sha=SHA):
    return ["--shared-cache-root", str(root / "cache"), "--output-root", str(root / "out"),
            "--expected-commit", sha]


def test_offline_cli(tmp_path, monkeypatch):
    # Use a clean, isolated checkout without touching local untracked files.
    repo = tmp_path / "repo"
    for pattern in ("resihp/**/*.py", "contracts/8b/**/*.json", "scripts/run_recovery_matrix.py"):
        for path in matrix.ROOT.glob(pattern):
            dest = repo / path.relative_to(matrix.ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    git("init", "-q")
    git("add", "--", "resihp", "contracts/8b", "scripts/run_recovery_matrix.py")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "-qm", "Offline fixture")
    head = git("rev-parse", "HEAD")
    for world in (32, 64):
        spec = read(local_manifest(world)["runs"][0])
        shared_inputs(tmp_path / f"cache/{world}g/8b", spec)
    command = [sys.executable, "-B", str(repo / "scripts/run_recovery_matrix.py"),
               *arguments(tmp_path, head), "--dry-run"]
    text = subprocess.check_output(command, cwd=tmp_path, text=True, timeout=60)
    previews = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    assert [p["nodes"] for p in previews] == [4, 4, 8, 8]
    assert [len(p["faults"]) for p in previews] == [0, 1, 0, 1]
    out = tmp_path / "out"
    assert sorted(p.relative_to(out).as_posix() for p in out.glob("*g/resihp-*")) == RUNS
    assert not list(out.rglob("attempts"))
    for run in RUNS:
        info = read(out / run / "launch.json")
        assert info["commit"] == head and info["dirty"] is False
    single = tmp_path / "single"
    subprocess.run([*command, "--output-root", str(single), "--only", "single64"],
                   cwd=tmp_path, check=True, timeout=60)
    assert [p.relative_to(single).as_posix() for p in single.glob("*g/resihp-*")] == [RUNS[3]]
    assert not list(single.rglob("attempts"))
    pair = tmp_path / "pair"
    output = subprocess.check_output([*command, "--output-root", str(pair), "--only", matrix.PAIR],
                                     cwd=tmp_path, text=True, timeout=60)
    previews = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    assert [(p["nodes"], len(p["faults"])) for p in previews] == [(8, 0), (8, 1)]
    assert sorted(p.relative_to(pair).as_posix() for p in pair.glob("*g/resihp-*")) == RUNS[2:]
    assert not list(pair.rglob("attempts")) and not list(pair.glob("*.tar.gz"))
    monkeypatch.setattr(matrix, "ROOT", repo)
    with pytest.raises(SystemExit, match="HEAD"):
        matrix.check_checkout("0" * 40)
    (repo / "untracked").touch()
    with pytest.raises(SystemExit, match="clean checkout"):
        matrix.check_checkout(head)


def test_reject_old_output_internal_output_and_short_sha(tmp_path):
    args = arguments(tmp_path)
    (tmp_path / "out").mkdir()
    for bad in (args, args + ["--output-root", str(matrix.ROOT / "generated")],
                arguments(tmp_path / "other", SHA[:7])):
        with pytest.raises(SystemExit) as exc:
            matrix.main(bad)
        assert exc.value.code == 2


@pytest.mark.parametrize("case", ["dry", "full", "preflight", "status", "resihp_commit", "dirty"])
def test_matrix_order_and_gates(tmp_path, monkeypatch, case):
    events = []
    monkeypatch.setattr(matrix, "check_checkout", lambda expected: None)
    monkeypatch.setattr(matrix.time, "sleep", events.append)

    def simulate(action, *args):
        if action == "generate":
            events.append(args[args.index("--world-size") + 1])
            return
        assert action == "run"
        run = Path(args[args.index("--run-dir") + 1])
        name = run.relative_to(tmp_path / "out").as_posix()
        if "--dry-run" in args:
            events.append("dry " + name)
            if case == "preflight" and name == RUNS[-1]:
                raise SystemExit("invalid cache")
            return
        events.append(name)
        result = dict(status="ok", resihp_commit=SHA, dirty=False)
        if case in result:
            result[case] = {"status": "incomplete", "resihp_commit": "b" * 40, "dirty": True}[case]
        write(run / "measurements/measurements.json", result)

    monkeypatch.setattr(matrix, "evaluate", simulate)
    preflight = ["32", "64"] + ["dry " + name for name in RUNS]
    if case == "dry":
        matrix.main(arguments(tmp_path) + ["--dry-run"])
        assert events == preflight
    elif case == "full":
        matrix.main(arguments(tmp_path))
        assert events == preflight + [RUNS[0], 15, RUNS[1], 15, RUNS[2], 15, RUNS[3]]
    else:
        with pytest.raises(SystemExit, match="invalid"):
            matrix.main(arguments(tmp_path))
        assert events == preflight + ([] if case == "preflight" else RUNS[:1])


@pytest.mark.parametrize("options", [
    ["--only", "single64,nofault64", "--dry-run"], ["--only", "single64"],
    ["--only", "nofault32,single32", "--dry-run"], ["--only", matrix.PAIR],
    ["--only", "nofault32", "--jobid", "1"], ["--jobid", "1", "--nodes", "n[1-8]"],
])
def test_reject_invalid_selection_before_generation(tmp_path, options):
    with pytest.raises(SystemExit) as exc:
        matrix.main(arguments(tmp_path) + options)
    assert exc.value.code == 2 and not (tmp_path / "out").exists()


@pytest.mark.parametrize("job,nodes", [
    ("43", "n1 n2 n3 n4"), ("42", "n1 n2 n3 n5"), ("42", "n1 n1 n2 n3"), ("42", "n1 n2"),
])
def test_selection_must_belong_to_one_running_job(monkeypatch, job, nodes):
    def query(argv, **kwargs):
        assert kwargs["stdin"] == subprocess.DEVNULL
        if argv[0] == "squeue":
            assert argv[argv.index("-t") + 1] == "RUNNING"
            return "42 4 n[1-4]"
        assert argv[:3] == ("scontrol", "show", "hostnames")
        return "n1 n2 n3 n4" if argv[3] == "n[1-4]" else nodes

    monkeypatch.setattr(subprocess, "check_output", query)
    with pytest.raises(SystemExit, match="RUNNING|distinct"):
        matrix.allocation(job, "chosen", 4)


@pytest.mark.parametrize("name,error", [
    ("single64", None), ("nofault64", None), ("nofault32", None), ("single32", None), ("single64", "cache"),
    ("single64", "space"), ("single32", "launch"), ("single32", "status"),
])
def test_one_case_submission_and_archive(tmp_path, monkeypatch, capsys, name, error):
    world, case = matrix.CASES[name]
    for key in ("samples", "cache", "effective"):
        write(tmp_path / f"cache/{world}g/8b/{key}.json", {"arrays": {}})
    count = world // 8
    paths = [f"n{i}" for i in range(count)]
    run = tmp_path / f"out/{world}g/resihp-8b-{case}-r0"
    evidence = dict(input_sha256={}, sample_anchors={}, effective_model={})
    monkeypatch.setitem(matrix.CACHE_SIGNATURES, world, matrix.digest(evidence))
    if error == "cache":
        evidence["sample_anchors"]["0"] = "unexpected"
    config = SimpleNamespace(lr_decay_iters=18, checkpoint_interval=20)
    monkeypatch.setattr(matrix, "check_checkout", lambda expected: None)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=200 * 10**9 - (error == "space")))

    def prepare(path, verify):
        assert path == run and verify
        return config, None, None, evidence

    def query(argv, **kwargs):
        assert error not in ("space", "cache")
        if argv[0] == "squeue":
            return f"42 {count + 1} allocated"
        return " ".join([*paths, "n8"] if argv[-1] == "allocated" else reversed(paths))

    commands = []

    def simulate(action, *args, log):
        commands.append(action)
        if action == "generate":
            assert args[args.index("--case") + 1] == case
            assert args[args.index("--world-size") + 1] == str(world)
            return
        assert args[:2] == ("--run-dir", str(run))
        if "--dry-run" in args:
            return
        assert args[2:] == ("--jobid", "42", "--nodelist", ",".join(paths))
        for entry in ("attempts/0/endpoint.json", "checkpoints/index.json", "nodes/tmp-0/secret",
                      "cluster.authkey", "authkey"):
            write(run / entry, {})
        if error == "launch":
            raise subprocess.CalledProcessError(1, "eval")
        write(run / "measurements/measurements.json", dict(
            status="failed" if error == "status" else "ok", resihp_commit=SHA, dirty=False))

    monkeypatch.setattr(matrix, "prepare", prepare)
    monkeypatch.setattr(matrix, "evaluate", simulate)
    monkeypatch.setattr(subprocess, "check_output", query)
    args = arguments(tmp_path) + ["--only", name, "--jobid", "42", "--nodes", "selection"]
    if error:
        with pytest.raises(subprocess.CalledProcessError if error == "launch" else SystemExit):
            matrix.main(args)
    else:
        matrix.main(args)
    expected = [] if error == "space" else ["generate", "run"]
    if error not in ("space", "cache"):
        expected.append("run")
    assert commands == expected
    archive = tmp_path / "out" / (name + ("-FAILED.tar.gz" if error else ".tar.gz"))
    output = capsys.readouterr().out
    assert "Archive ready" in output and ("FAILED" if error else "OK") in output
    assert Path(str(archive) + ".sha256").read_text().strip() == matrix.file_hash(archive) + "  " + archive.name
    with tarfile.open(archive) as tar:
        files = tar.getnames()
        assert "launcher.log" in files
        if error not in ("space", "cache"):
            assert any(p.endswith("endpoint.json") for p in files)
        assert not any(bad in p for p in files for bad in ("checkpoints", "tmp-", "authkey"))


@pytest.mark.parametrize("fail", [None, "first", "second", "nodes"])
def test_paired_submission_rechecks_allocation_and_archives_separately(tmp_path, monkeypatch, fail):
    out = tmp_path / "out"
    base, fault = [out / p for p in RUNS[2:]]
    evidence = dict(input_sha256={}, sample_anchors={}, effective_model={})
    config = SimpleNamespace(lr_decay_iters=18, checkpoint_interval=20)
    monkeypatch.setitem(matrix.CACHE_SIGNATURES, 64, matrix.digest(evidence))
    monkeypatch.setattr(matrix, "check_checkout", lambda expected: None)
    monkeypatch.setattr(matrix, "require_cache", lambda folder: None)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=200 * 10**9))
    events = []
    selection = ["--jobid", "42", "--nodelist", "n1,n2,n3,n4,n5,n6,n7,n8"]

    def prepare(path, verify):
        assert verify
        events.append(("cache", path))
        return config, None, None, evidence

    def allocation(job, hosts, count):
        assert (job, hosts, count) == ("42", "n[1-8]", 8)
        events.append("allocation")
        if fail == "nodes" and 15 in events:
            return [*selection[:3], "n2,n3,n4,n5,n6,n7,n8,n9"]
        return selection

    def sleep(seconds):
        assert (out / "nofault64.tar.gz.sha256").is_file()
        events.append(seconds)

    def simulate(action, *args, log):
        if action == "generate":
            assert "--case" not in args and args[args.index("--world-size") + 1] == "64"
            events.append("generate")
            for run in (base, fault):
                write(run / "manifest.json", {"case": run.name})
            return
        run = Path(args[1])
        print(run.name, file=log)
        if "--dry-run" in args:
            return
        assert list(args[2:]) == selection
        events.append(("run", run))
        write(run / "attempts/0/endpoint.json", {"port": 42000})
        if (fail == "first" and run == base) or (fail == "second" and run == fault):
            raise SystemExit("failed launch")
        write(run / "measurements/measurements.json", dict(status="ok", resihp_commit=SHA, dirty=False))

    monkeypatch.setattr(matrix, "prepare", prepare)
    monkeypatch.setattr(matrix, "allocation", allocation)
    monkeypatch.setattr(matrix.time, "sleep", sleep)
    monkeypatch.setattr(matrix, "evaluate", simulate)
    args = arguments(tmp_path) + ["--only", "nofault64,single64", "--jobid", "42", "--nodes", "n[1-8]"]
    if fail:
        with pytest.raises(SystemExit, match="nodes changed|failed launch"):
            matrix.main(args)
    else:
        matrix.main(args)
    expected = ["generate", ("cache", base), "allocation", ("run", base)]
    if fail != "first":
        expected.extend([15, ("cache", fault), "allocation"])
        if fail != "nodes":
            expected.append(("run", fault))
    assert events == expected
    assert len(list(out.glob("*.tar.gz"))) == (1 if fail == "first" else 2)
    for name, own, other, failed in (("nofault64", base, fault, fail == "first"),
                                     ("single64", fault, base, bool(fail))):
        path = out / (name + ("-FAILED.tar.gz" if failed else ".tar.gz"))
        assert Path(str(path) + ".sha256").read_text().strip() == matrix.file_hash(path) + "  " + path.name
        with tarfile.open(path) as tar:
            files = tar.getnames()
            assert own.relative_to(out).as_posix() + "/manifest.json" in files
            assert not any(other.name in entry or ".tar.gz" in entry for entry in files)
            assert [entry for entry in files if entry.endswith("launcher.log")] == [name + ".launcher.log"]
            assert other.name not in tar.extractfile(name + ".launcher.log").read().decode()
        if fail == "first":
            break


def test_missing_cache_lists_metadata_and_arrays(tmp_path):
    write(tmp_path / "samples.json", {"arrays": {"tokens": {"file": "tokens.npy"}}})
    with pytest.raises(SystemExit) as exc:
        matrix.require_cache(tmp_path)
    for name in ("cache.json", "effective.json", "tokens.npy"):
        assert str(tmp_path / name) in str(exc.value)


def test_stop_signals_only_own_eval_session(monkeypatch):
    child = MagicMock(pid=5678)
    child.__enter__.return_value = child
    child.wait.side_effect = [KeyboardInterrupt(), 143]
    child.poll.return_value = None
    spawn, send = MagicMock(return_value=child), MagicMock()
    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(matrix, "os", SimpleNamespace(name="posix", killpg=send))
    monkeypatch.setattr(matrix.signal, "SIGUSR1", 10, raising=False)
    with pytest.raises(SystemExit) as exc:
        matrix.evaluate("run", log=object())
    assert exc.value.code == 130 and child.wait.call_count == 2
    assert spawn.call_args.kwargs["start_new_session"] is True
    assert spawn.call_args.kwargs["stdin"] == subprocess.DEVNULL
    send.assert_called_once_with(5678, 10)
