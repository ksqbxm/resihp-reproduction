"""Offline atomic256 contract fixtures; these are not GPU measurements."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from resihp import eval_nodes
from resihp.eval import DATA, ROOT, digest, main, read, topology, workload, write
from resihp.measurements import export
from resihp.sample_cache import file_hash, witness
from test_eval_contract import FIXTURE, fake_commits, reference


CASES = [("14b", "single_gpu"), ("14b", "no_fault"), ("8b", "no_fault"), ("32b", "no_fault"),
         ("8b", "single_gpu"), ("32b", "single_gpu"), ("14b", "same_node_double"),
         ("14b", "cross_node_double"), ("14b", "node_failure"), ("14b", "continuous4")]
TRACES = {"single_gpu": [[13]], "same_node_double": [[12, 13]], "cross_node_double": [[13, 29]],
          "node_failure": [list(range(8, 16))], "continuous4": [[22], [39], [64], [101]], "no_fault": []}


def atomic_spec(root, model, case):
    s = read(FIXTURE)
    layers, hidden, ffn, heads, tp, pp, gbs = {
        "8b": (36, 4096, 12288, 32, 4, 4, 256), "14b": (40, 5120, 17408, 40, 4, 8, 128),
        "32b": (64, 5120, 25600, 64, 8, 8, 64)}[model]
    arch = dict(layers=layers, hidden=hidden, ffn=ffn, heads=heads, groups=8, kv=128)
    end = 5 if case == "no_fault" else 18 if case == "continuous4" else 7
    name = f"soft-{model}-{case}-r0"
    faults = [dict(event_id=i, iteration=n - 1, inject_step=n, kill_ranks=r)
              for i, (n, r) in enumerate(zip((3, 7, 11, 15), TRACES[case]))]
    s.update(schema_version=4, mode="atomic256", run_id=name, model_name=model, case_id=case,
             output_dir=str(root/name), world_size=256, model=dict(arch, tp=tp, pp=pp),
             train_iters=end, gbs=gbs, checkpoint_interval=20, faults=faults, recompute=model != "8b")
    s["env"].update(RCCL_DELAY_UNLINK_SHM="1", NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT",
                    NU_PREALLOC_VRAM_GB="36", NU_RECOVERY_WAVE_MB="32", NU_RECOVERY_SYNC_WAVES="1")
    windows = {"no_fault": [[3, 4, 5]], "continuous4": [[], [5, 6], [9, 10], [13, 14], [17, 18]]}
    s["contract"].update(model=arch, model_name=model, world_size=256, gbs=gbs, lr_decay_iters=18,
                         dataset_iters=18, steady_window=windows.get(case, [[], [5, 6, 7]]),
                         projection_checkpoint_interval=20, mtbf_s=[600, 1800, 3600, 7200, 30960, 78480],
                         fault_trace_hash=digest(faults), measurement_semantics="atomic256")
    ranks = {"8b": [15, 19, 32, 50], "14b": [22, 39, 64, 101], "32b": [57, 120, 142, 192]}[model]
    s["contract"]["continuous_trace"] = [dict(event_id=i, iteration=4*i+2, inject_step=4*i+3, kill_ranks=[r])
                                          for i, r in enumerate(ranks)]
    if model == "8b":
        s["contract"]["recompute"] = None
    del s["config_id"]
    s["fault_seed"] = 1234
    s["workload_id"] = digest(s["contract"])
    s["config_id"] = digest(s)
    return s


def shared_inputs(root, spec):
    _, ev, eff = reference(spec)
    root.mkdir(parents=True)
    n = spec["gbs"] * 18
    arrays = dict(sample_ids=np.arange(n), tokens=np.zeros((n, 2048), dtype=np.uint8),
                  labels=np.ones((n, 2048), dtype=np.uint8), loss_mask=np.ones((n, 2048), dtype=np.uint8),
                  position_ids=np.broadcast_to(np.arange(2048, dtype=np.int16), (n, 2048)))
    files = {}
    for key, a in arrays.items():
        p = root / (key + ".npy")
        np.save(p, a)
        files[key] = dict(file=p.name, sha256=file_hash(p))
    ev.update(runtime={"image": spec["image"], "hip": "synthetic"}, input_sha256={k: "fixture" for k in
              (Path(DATA + ".bin").name, Path(DATA + ".idx").name, "tokenizer.json")},
              sample_anchors={str(i): witness(arrays, i)[2] for i in range(8)})
    write(root/"samples.json", dict(schema_version=1, seq_length=2048, seed=1234, split="98,1,1",
          arrays=files, eod_mask_loss=False, generator_version="offline-fixture", input_sha256=ev["input_sha256"]))
    write(root/"effective.json", dict(eff, sample_arrays_sha256={k: v["sha256"] for k,v in files.items()}))
    write(root/"cache.json", dict(generator_argv=["fixture", "--eval-iters", "0", "--eval-interval", "100000"],
                                  evidence_identity=ev))
    return ev


def test_ten_offline_launches(tmp_path, capsys, monkeypatch):
    specs, evidence = [], {}
    cache, out = tmp_path/"shared", tmp_path/"resihp"
    # A scheduler call in dry-run is a test failure.
    monkeypatch.setattr(eval_nodes, "select_nodes", lambda: pytest.fail("unexpected Slurm discovery"))
    for model, case in CASES:
        s = atomic_spec(tmp_path, model, case)
        p = Path(s["output_dir"])/"spec.json"
        write(p, s)
        specs.append(str(p))
        if model not in evidence:
            evidence[model] = shared_inputs(cache/model, s)
        write(p.with_name("evidence.json"), evidence[model])
    manifest = tmp_path/"manifest.json"
    write(manifest, dict(schema_version=4, world_size=256, runs=specs))
    gen = ["generate", "--mode", "atomic256", "--world-size", "256", "--soft-manifest", str(manifest),
           "--output-dir", str(out), "--shared-cache-root", str(cache)]
    main(gen)
    capsys.readouterr()
    runs = list(map(Path, read(out/"manifest.json")["runs"]))
    assert len(runs) == 10
    previews = []
    for (model, case), run in zip(CASES, runs):
        main(["run", "--run-dir", str(run), "--dry-run"])
        preview = json.loads(capsys.readouterr().out)
        c, schedule = read(run/"configs/train.json"), read(run/"configs/faults.json")
        assert c["lr_decay_iters"] == 18 and c["iterations"] == preview["train_iters"]
        assert (c["tp"], c["pp"], c["dp"], c["batch_size"]) == {
            "8b": (4,4,16,256), "14b": (4,8,8,128), "32b": (8,8,4,64)}[model]
        assert [e["failed_ranks"] for e in schedule["events"]] == TRACES[case]
        assert [e["after_iteration"]+1 for e in schedule["events"]] == [3,7,11,15][:len(TRACES[case])]
        assert preview["preflight_argv"][-1] == eval_nodes.IDLE_SCRIPT
        assert preview["ordered_nodes"] == sorted(set(preview["ordered_nodes"])) and preview["nodes"] == 32
        assert not (run/"attempts").exists()
        previews.append(preview)
    write(tmp_path/"dry-run-previews.json", previews)
    for key, value in (("NCCL_SHM_DISABLE", "1"), ("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")):
        with monkeypatch.context() as m:
            m.setenv(key, value)
            with pytest.raises(ValueError, match=key):
                main(["run", "--run-dir", str(runs[0]), "--dry-run"])
    # Detect tampering even if the .npy header, dtype and shape still match.
    data = cache/"14b/tokens.npy"
    with data.open("r+b") as f:
        f.seek(-1, 2)
        f.write(b"x")
    with pytest.raises(ValueError, match="hash mismatch: tokens"):
        main(["run", "--run-dir", str(runs[0]), "--dry-run"])
    with data.open("r+b") as f:
        f.seek(-1, 2)
        f.write(b"\0")
    effective = cache/"14b/effective.json"
    effective.rename(effective.with_suffix(".hidden"))
    with pytest.raises(FileNotFoundError, match="effective.json"):
        main(["run", "--run-dir", str(runs[0]), "--dry-run"])
    effective.with_suffix(".hidden").rename(effective)
    invalid = tmp_path/"invalid.json"
    write(invalid, dict(schema_version=4, world_size=256, runs=specs[:-1]+specs[:1]))
    gen[gen.index(str(manifest))] = str(invalid)
    gen[gen.index(str(out))] = str(tmp_path/"duplicate")
    with pytest.raises(ValueError, match="atomic matrix"):
        main(gen)


@pytest.mark.parametrize("case", ["no_fault", "single_gpu", "continuous4"])
def test_atomic_observed_metrics(tmp_path, case):
    spec = atomic_spec(tmp_path, "14b", case)
    run = tmp_path/f"resihp-14b-{case}-r0"
    run.mkdir()
    identity = fake_commits(run, spec)
    m = export(run)
    assert m["status"] == "ok", m["issues"]
    assert m["checkpoint_interval"] == 20 and m["observed_checkpoint_interval"] == 1
    assert all(step["batch_verified"] and step["gbs_consistent"] for step in m["steps"])
    assert m["lifecycle"]["init_s"] == m["lifecycle"]["teardown_s"] == 1
    assert [s["window_iterations"] for s in m["stages"]] == spec["contract"]["steady_window"]
    assert m["steps"][-1]["loss"] == 1 and m["steps"][-1]["effective_tokens_per_s"] == pytest.approx(128*2047/5.5)
    assert m["steps"][-1]["tokens_per_s"] < m["steps"][-1]["sequence_tokens_per_s"]
    if case != "no_fault":
        assert m["ettr"] is None
        stage = m["stages"][-1]
        alive = 256 - len(spec["faults"])
        assert stage["gpu_retention_ratio"] == 1 and stage["active_fraction_of_initial"] == alive/256
        assert stage["effective_tokens_per_s_alive_gpu"] == pytest.approx(128*2047/5.5/alive)
        assert m["recoveries"][-1]["peak_allocated_bytes"] == 755
        assert m["recoveries"][-1]["comm_rebuild_s"] == 1
        assert m["recoveries"][-1]["recovery_peak_bytes"] == 755 and m["recoveries"][-1]["load_s"] is None
        for recovery in m["recoveries"]:
            resumed = m["steps"][recovery["iteration"]]
            assert resumed["compute_s"] == 2.5 and resumed["commit_interval_s"] == 14.5
            assert recovery["wall_s"] == recovery["net_s"] == 9 and recovery["recovery_credit_steps"] == 0
        ref_spec = atomic_spec(tmp_path, "14b", "no_fault")
        ref = tmp_path/"resihp-14b-no_fault-r0"
        ref.mkdir()
        assert fake_commits(ref, ref_spec) == identity
        export(ref)
        m = export(run)
        assert all(t == 2.5 for t in m["t_iter_post_s"])
    assert m["t_iter_0_s"] == 2.5
    assert m["ettr"] == pytest.approx(spec["train_iters"] * 2.5 / (2 + spec["train_iters"]*5.5 + len(spec["faults"])*9))
    if case == "single_gpu":
        events = run/"attempts/0/events/rank-0.jsonl"
        rows = [json.loads(line) for line in events.read_text().splitlines()]
        events.write_text("\n".join(json.dumps(e) for e in rows if e.get("phase") != "decision"))
        result = export(run)
        assert result["status"] == "incomplete" and result["recoveries"][0]["decision_s"] is None
        events.write_text("\n".join(json.dumps(e) for e in rows if e["event"] != "step_start"))
        result = export(run)
        assert result["status"] == "incomplete" and result["progress_highwater"] == 2


def test_atomic_layout_and_boundary(tmp_path):
    spec = atomic_spec(tmp_path, "8b", "single_gpu")
    with pytest.raises(ValueError, match="atomic TP/PP"):
        topology(spec, 8, 4)
    spec["faults"][0]["inject_step"] = 4
    spec["contract"]["fault_trace_hash"] = digest(spec["faults"])
    with pytest.raises(ValueError, match="inject steps"):
        workload(spec)


def test_atomic_fingerprints(tmp_path):
    spec = atomic_spec(tmp_path, "32b", "single_gpu")
    spec["workload_id"] = "0" * 64
    with pytest.raises(ValueError, match="workload fingerprint"):
        workload(spec)
    spec["contract"]["continuous_trace"][1]["kill_ranks"] = [13]
    spec["workload_id"] = digest(spec["contract"])
    with pytest.raises(ValueError, match="continuous_trace"):
        workload(spec)


def test_discover_allocation(monkeypatch):
    nodes = ["a12r1n09"] + [f"node{i:02}" for i in reversed(range(63))]
    table = "9999 32 small\n99 64 tie\n100 64 allocation\n9000 31 tiny"
    def fake(argv, **kwargs):
        if argv[0] == "squeue":
            assert argv[argv.index("-t")+1] == "RUNNING" and "-u" in argv
            return table
        if argv[0] == "scontrol":
            return "\n".join(nodes)
        assert argv == eval_nodes.idle_command(100, "allocation", 64)
        assert kwargs["stdin"] == subprocess.DEVNULL
        return "\n".join(f"{n} {'BUSY' if n == 'node00' else 'TRUE_IDLE'}" for n in nodes)
    monkeypatch.setattr(eval_nodes.subprocess, "check_output", fake)
    job, selected, _ = eval_nodes.select_nodes()
    assert job == "100" and selected == ["a12r1n09"] + [f"node{i:02}" for i in range(1, 32)]
    table = "100 31 small"
    with pytest.raises(ValueError, match="at least 32"):
        eval_nodes.select_nodes()
    table = "100 32 allocation"
    nodes = nodes[:32]
    def undersized(argv, **kwargs):
        if argv[0] == "srun":
            return "\n".join(f"{n} {'TRUE_IDLE' if i < 23 else 'BUSY'}" for i, n in enumerate(nodes))
        return fake(argv)
    monkeypatch.setattr(eval_nodes.subprocess, "check_output", undersized)
    with pytest.raises(ValueError, match="only 23"):
        eval_nodes.select_nodes()


def test_discovery_keeps_nodes_in_one_measured_allocation(monkeypatch):
    def probe(argv):
        if argv[0] == "squeue":
            return "10 3 large\n11 2 small"
        if argv[0] == "scontrol":
            return "a b c" if argv[-1] == "large" else "d e"
        if "--jobid=10" in argv:
            return "a TRUE_IDLE\nb BUSY\nc BUSY"
        assert "--jobid=11" in argv
        return "d TRUE_IDLE\ne TRUE_IDLE"

    monkeypatch.setattr(eval_nodes, "_output", probe)
    job, nodes, _ = eval_nodes.select_nodes(2)
    assert job == "11" and nodes == ["d", "e"]


def test_atomic_explicit_allocation(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_COMPILE_DISABLE", "0")
    run = tmp_path/"run"
    spec = atomic_spec(tmp_path, "14b", "single_gpu")
    write(run/"configs/soft-spec.json", spec)
    write(run/"manifest.json", {"reference_hash": digest(spec)})
    monkeypatch.setattr("resihp.eval.materialize", lambda *args, **kwargs: {})
    monkeypatch.setattr("resihp.measurements.export", lambda run: None)
    nodes = [f"node{i:02}" for i in range(32)]
    hosts = ",".join(nodes)
    probe = eval_nodes.idle_command("42", hosts, 32)
    probes, launches = [], []
    state = "BUSY"

    def output(argv, **kwargs):
        if argv == ["scontrol", "show", "hostnames", "node[00-31]"]:
            return "\n".join(reversed(nodes))
        assert argv == probe
        assert kwargs["stdin"] == subprocess.DEVNULL
        probes.append(argv)
        return "\n".join(f"{node} {state if node == nodes[-1] else 'TRUE_IDLE'}" for node in nodes)

    def launch(argv, **kwargs):
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert kwargs["env"]["TORCH_COMPILE_DISABLE"] == "1"
        launches.append(argv)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "check_output", output)
    monkeypatch.setattr(subprocess, "run", launch)
    cmd = ["run", "--run-dir", str(run)]
    job = ["--jobid", "42"]
    selected = ["--nodelist", "node[00-31]"]
    for args, reason in ((job, "together"), (selected, "together"),
                         (job + ["--nodelist", nodes[0]], "32 distinct nodes"),
                         (job + ["--nodelist", ",".join(nodes[1:] + [nodes[-1]])], "32 distinct nodes")):
        with pytest.raises(ValueError, match=reason):
            main(cmd + args)
    assert eval_nodes.requested_nodes("42", ",".join(reversed(nodes)), 32, dry_run=True) == ("42", nodes, probe)
    assert not probes and not launches
    with pytest.raises(ValueError, match="idle"):
        main(cmd + job + selected)
    assert probes == [probe] and not launches
    state = "TRUE_IDLE"
    main(cmd + job + selected)
    info = read(run/"launch.json")
    assert probes == [probe, probe] and launches == [info["argv"]]
    assert info["environment"]["TORCH_COMPILE_DISABLE"] == "1"
    assert info["jobid"] == "42" and info["ordered_nodes"] == nodes
    index = info["argv"].index("--jobid")
    assert info["argv"][index:index+4] == ["--jobid", "42", "--nodelist", hosts]
    assert info["argv"][info["argv"].index("--port")+1] == "0"


def test_login_srun_stdin(tmp_path):
    bash = str(Path(shutil.which("git")).parents[1]/"bin/bash.exe") if os.name == "nt" else "bash"
    (tmp_path/"fixture.json").write_text("{}")
    cmd = [bash, "-c", '''
srun() {
    if read -r line; then exit 3; fi
    echo "$TORCH_COMPILE_DISABLE" > compile-flag
    printf '%s\\n' "$@" > step-args
}
source "$0" "$@"
''', (ROOT/"scripts/launch_dcu.sh").as_posix(), "--scale", "8", "--jobid", "offline",
           "--nodes", "1", "--nodelist", "node00", "--run-dir", "."]
    env = dict(os.environ, RESIHP_RUN_DIR="", RESIHP_CONFIG="fixture.json",
               RESIHP_FAULTS="fixture.json", TORCH_COMPILE_DISABLE="0")
    result = subprocess.run(cmd, cwd=tmp_path, env=env, input="next command\n", text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert (tmp_path/"compile-flag").read_text().strip() == "1"
    args = (tmp_path/"step-args").read_text(encoding="utf-8").splitlines()
    assert args[args.index("--port")+1] == "0"
    directory = tmp_path / args[args.index("--rendezvous-dir")+1]
    assert directory.name.startswith("rdzv.") and directory.is_dir()


@pytest.mark.parametrize("failed", ["none", "agent", "controller"])
def test_head_container_reaps_both_roles(tmp_path, failed):
    bash = str(Path(shutil.which("git")).parents[1]/"bin/bash.exe") if os.name == "nt" else "bash"
    (tmp_path / "rdzv").mkdir()
    cmd = [bash, "-c", r'''
python3() {
    [[ "$1 $2" == "-m resihp.cluster" && "$*" == *"--rendezvous-dir rdzv"* ]] || exit 7
    echo started > "$3"
    if [[ $3 == "$FAIL" ]]; then sleep 0.15; exit 9; fi
    if [[ $FAIL != none ]]; then
        trap 'echo reaped > stopped; exit 143' TERM
        for ((i=0; i<40; i++)); do sleep 0.05; done
        exit 8
    fi
}
source "$0" "$@"
''', (ROOT/"scripts/launch_dcu.sh").as_posix(), "--phase", "container", "--scale", "8",
           "--nodes", "1", "--ranks-per-node", "8", "--run-dir", ".", "--head-ip", "127.0.0.1",
           "--rendezvous-dir", "rdzv"]
    result = subprocess.run(cmd, cwd=tmp_path, env=dict(os.environ, REPO_DIR=".", RESIHP_RUN_DIR="",
                            SLURM_NODEID="0", FAIL=failed), capture_output=True, text=True, timeout=10)
    assert result.returncode == (0 if failed == "none" else 9), result.stderr
    assert (tmp_path / "controller").exists() and (tmp_path / "agent").exists()
    assert (tmp_path / "stopped").exists() == (failed != "none")


@pytest.mark.parametrize("missing", ["none", "release", "node"])
def test_step_requires_all_cleanup_receipts(tmp_path, missing):
    bash = str(Path(shutil.which("git")).parents[1]/"bin/bash.exe") if os.name == "nt" else "bash"
    (tmp_path / "fixture.json").write_text("{}")
    cmd = [bash, "-c", r'''
python3() { [[ "$*" == *"--finish"* ]] && echo "${!#}" > finished; }
scontrol() { echo node00; }
sleep() { :; }
srun() {
    [[ "$*" == *"--kill-on-bad-exit=1"* ]] || return 7
    mkdir -p attempts/0/nodes
    echo published > "$RDZV/endpoint.json"
    if [[ $MISSING != release ]]; then echo published > "$RDZV/released.json"; fi
    if [[ $MISSING != node ]]; then echo absent > attempts/0/nodes/0.cleanup; fi
}
source "$0" "$@"
''', (ROOT/"scripts/launch_dcu.sh").as_posix(), "--scale", "8", "--nodes", "1", "--run-dir", ".",
           "--jobid", "offline", "--nodelist", "node00"]
    result = subprocess.run(cmd, cwd=tmp_path, env=dict(os.environ, RESIHP_RUN_DIR=".", MISSING=missing,
                            RESIHP_CONFIG="fixture.json", RESIHP_FAULTS="fixture.json"),
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == int(missing != "none"), result.stderr
    assert (tmp_path / "finished").read_text().strip() == str(result.returncode)


def test_node_head_ip_publication_and_refresh(tmp_path):
    bash = str(Path(shutil.which("git")).parents[1]/"bin/bash.exe") if os.name == "nt" else "bash"
    (tmp_path/"docker").write_bytes(b'#!/bin/sh\nprintf "%s\\n" "$@" > docker-argv\n')
    (tmp_path/"docker").chmod(0o755)
    # Model a client that observes the rename on its second directory scan.
    # Advance Bash's clock in sleep so the timeout path also runs locally.
    (tmp_path/"hooks").write_bytes(b'''export PATH="$PWD:$PATH"
[[ $(type -P docker) == "$PWD/docker" ]] || exit 77
ip() { echo '2: eno1 inet 10.12.13.14/24'; }
sync() {
    [[ $# == 2 && $1 == ./head_ip && $2 == . && ! -e head_ip.tmp ]] || return 1
    command cat "$1" > synced || return 1
    if [[ $OSTYPE == linux* ]]; then command sync "$@"; fi
}
slept=0
ls() {
    [[ ${!#} == . ]] || exit 97
    echo refresh >> polls
    if (( slept )) && [[ -f published ]]; then mv published head_ip; fi
}
sleep() {
    [[ $1 == 1 && $slept == 0 ]] || exit 98
    echo sleep >> polls
    slept=1
    SECONDS=$((SECONDS + 120))
}
''')

    def node(index):
        return subprocess.run([bash, (ROOT/"scripts/launch_dcu.sh").as_posix(), "--phase", "node",
                               "--run-dir", ".", "--scale", "16", "--nodes", "2", "--ranks-per-node", "8"],
                              cwd=tmp_path, env=dict(os.environ, BASH_ENV="./hooks", RESIHP_RUN_DIR="",
                                                     RESIHP_ATOMIC="0", SLURM_NODEID=str(index)),
                              capture_output=True, text=True, timeout=15)

    addr, argv, polls = (tmp_path/name for name in ("head_ip", "docker-argv", "polls"))
    head = node(0)
    assert head.returncode == 0, head.stderr
    assert (tmp_path/"synced").read_text() == addr.read_text() == "10.12.13.14\n"
    ready = node(1)
    assert ready.returncode == 0, ready.stderr
    assert polls.read_text().splitlines() == ["refresh"]
    polls.unlink()
    addr.rename(tmp_path/"published")
    argv.unlink()
    worker = node(1)
    assert worker.returncode == 0, worker.stderr
    args = argv.read_text().splitlines()
    assert "TORCH_COMPILE_DISABLE=1" in args
    assert args[args.index("--head-ip")+1] == "10.12.13.14"
    assert polls.read_text().splitlines() == ["refresh", "sleep", "refresh"]
    addr.unlink()
    argv.unlink()
    missing = node(1)
    assert missing.returncode == 1 and "no head address after 120s" in missing.stderr
    assert not argv.exists()


@pytest.mark.parametrize("foreign", [False, True])
def test_node_container_argv_and_cleanup(tmp_path, foreign):
    """Execute the real node phase with only a fake docker on PATH."""
    bash = (str(Path(shutil.which("git")).parents[1]/"bin/bash.exe") if os.name == "nt" else "bash")
    name = "node31"
    (tmp_path/"nodelist.txt").write_bytes("".join(f"node{i:02}\n" for i in range(32)).encode())
    # Git Bash lacks the Linux procfs UUID; provide a test owner for this invocation.
    (tmp_path/"cat").write_bytes(b'#!/bin/bash\nif [[ $1 == /proc/sys/kernel/random/uuid ]]; then echo owner; else /bin/cat "$@"; fi\n')
    (tmp_path/"docker").write_bytes(b'''#!/bin/bash
case "$1" in
    image) echo image-id ;;
    run) [[ -d checkpoints && -w checkpoints ]] || exit 3
         printf '%s\\n' "$@" > args; while [[ "$1" != --cidfile ]]; do shift; done
         printf '%064d\\n' 1 > "$2" ;;
    inspect) echo "$OWNER_FOR_TEST" ;;
    ps) [[ "$*" == *"label=resihp.owner=owner"* ]] ;;
    rm) printf '%s\\n' "$@" > removed ;;
    *) exit 2 ;;
esac
''')
    for name_in_path in ("docker", "cat"):
        (tmp_path/name_in_path).chmod(0o755)
    env = dict(os.environ, PATH=str(tmp_path)+os.pathsep+os.environ["PATH"], RESIHP_ATOMIC="1",
               RESIHP_RUN_DIR="./", SLURMD_NODENAME=name, SLURM_NODEID="3",
               OWNER_FOR_TEST="foreign" if foreign else "owner")
    p = subprocess.run([bash, "-c", 'export PATH="$PWD:$PATH"; [[ $(type -P docker) == "$PWD/docker" ]] || exit 77; exec bash "$@"',
                        "fixture", (ROOT/"scripts/launch_dcu.sh").as_posix(), "--phase", "node",
                        "--scale", "256", "--nodes", "32", "--ranks-per-node", "8",
                        "--head-ip", "127.0.0.1", "--run-dir", "."], cwd=tmp_path, env=env,
                       capture_output=True, text=True)
    assert p.returncode == int(foreign), p.stderr
    argv = (tmp_path/"args").read_text().splitlines()
    assert {"SLURM_NODEID=31", "RCCL_DELAY_UNLINK_SHM=1", "NCCL_PXN_DISABLE=0",
            "TORCH_COMPILE_DISABLE=1", "RCCL_PXN_GPU_BALANCE=1", "resihp.owner=owner"} <= set(argv)
    assert not {"--timing-log-level", "--nonuniform-parallel-profile-timers"} & set(argv)
    assert not any("NCCL_SHM_DISABLE" in a or "expandable_segments" in a for a in argv)
    cleanup = tmp_path/"attempts/0/nodes/31.cleanup"
    assert cleanup.read_text().strip() == ("failed" if foreign else "removed")
    if foreign:
        assert not (tmp_path/"removed").exists()
    else:
        assert (tmp_path/"removed").read_text().splitlines() == ["rm", "-f", "1".zfill(64)]
