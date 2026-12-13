"""Exercise the matrix CLI offline and simulate the three real submissions."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from resihp.eval import read, write
from resihp.eval_contract import local_manifest
from scripts import run_recovery_matrix as matrix
from test_eval_atomic import shared_inputs


RUNS = ["32g/resihp-8b-no_fault-r0", "32g/resihp-8b-single_gpu-r0", "64g/resihp-8b-single_gpu-r0"]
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
    assert [p["nodes"] for p in previews] == [4, 4, 8]
    assert [len(p["faults"]) for p in previews] == [0, 1, 1]
    out = tmp_path / "out"
    assert sorted(p.relative_to(out).as_posix() for p in out.glob("*g/resihp-*")) == RUNS
    assert not list(out.rglob("attempts"))
    for run in RUNS:
        info = read(out / run / "launch.json")
        assert info["commit"] == head and info["dirty"] is False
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
        assert events == preflight + [RUNS[0], 15, RUNS[1], 15, RUNS[2]]
    else:
        with pytest.raises(SystemExit, match="invalid"):
            matrix.main(arguments(tmp_path))
        assert events == preflight + ([] if case == "preflight" else RUNS[:1])
