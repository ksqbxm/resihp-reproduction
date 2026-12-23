"""Exercise the signed incident, planner and supervisor without Slurm or GPUs."""

import hashlib
import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from resihp import chain_contract as contract
from resihp.chain_capacity import preflight
from resihp.config import ConfigError, load_config
from resihp.launch import summarize
from resihp.membership import ChainClock, Supervisor


@pytest.mark.parametrize("world,case,count", [(64, "S8", 8), (128, "S16", 16), (256, "S32", 32)])
@pytest.mark.parametrize("model,layers,ffn", [("8b", 36, 12288), ("14b", 40, 17408), ("32b", 64, 25600)])
def test_burst_contract_and_routes(world, case, count, model, layers, ffn, tmp_path, monkeypatch):
    monkeypatch.setattr(contract, "verify_cache", lambda *_: {})
    spec = contract.prepare(tmp_path, case, world_size=world, model_name=model)
    cfg = load_config(tmp_path / "config.json", tmp_path / "failures.json")
    event, = cfg.failures
    assert cfg.train == contract.train_config(case, world_size=world, model_name=model)
    assert (cfg.train.num_layers, cfg.train.ffn) == (layers, ffn)
    assert spec["model_name"] == model and spec["sequence_id"] == case
    assert (cfg.train.iterations, cfg.train.lr_decay_iters) == (29, {64: 92, 128: 164, 256: 308}[world])
    assert spec["faults"] == [asdict(event)]
    assert event.offset == 0.20239074186485384
    assert event.target_ranks == [8*n+i for n in (1, 5, 9, 13)[:world//64] for i in range(8)]
    assert spec["sequence_sha256"] == hashlib.sha256((tmp_path / "fault_sequence.json").read_bytes()).hexdigest()
    assert spec["sequence_sha256"] == contract.BURST_SHA
    assert spec["env"].get("NCCL_MAX_NCHANNELS") == ("16" if world == 256 else None)
    control = contract._spec(contract.SEQUENCES[world][0], world)
    for key in ("gbs", "mtti_s", "cache_sha256", "overlap_grad_reduce", "recompute", "checkpoint_interval", "env"):
        assert spec[key] == control[key]
    assert spec["contract"]["rank_mapping"] == control["contract"]["rank_mapping"]
    data = preflight(world, model, case)
    assert data["gate_ok"] and data["failed_ranks"] == event.target_ranks
    assert data["active"] == world-count
    assert data["steady_bytes"] < 30.6 * 2**30 and data["recovery_bytes"] < 62.98 * 2**30
    assert data["calibration_sha256"] == spec["calibration_sha256"]
    assert sum(r["num_microbatches"] for r in data["layout"]["replicas"]) == 4*world


def test_reject_wrong_scale_and_changed_targets(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="unsupported"):
        contract.events("S32", 128)
    with pytest.raises(ValueError, match="fixed burst"):
        contract.resolve_fault([0, 1], [], "node_failure", None, [8])
    monkeypatch.setattr(contract, "verify_cache", lambda *_: {})
    spec = contract.prepare(tmp_path, "S16", world_size=128)
    spec["faults"][0]["target_ranks"].pop()
    (tmp_path / "failures.json").write_text(json.dumps({"events": spec["faults"]}))
    with pytest.raises(ConfigError, match="frozen"):
        load_config(tmp_path / "config.json", tmp_path / "failures.json")
    monkeypatch.setattr(contract, "BURST_PATH", tmp_path / "failures.json")
    with pytest.raises(ValueError, match="SHA-256"):
        contract.events("S16", 128)


def test_supervisor_waits_for_every_victim_before_publishing(tmp_path, monkeypatch):
    monkeypatch.setenv("RESIHP_CHAIN_RUN", str(tmp_path))
    monkeypatch.setattr(contract, "verify_cache", lambda *_: {})
    (tmp_path / "logs").mkdir()
    contract.prepare(tmp_path, "S32", world_size=256, model_name="32b")
    cfg = load_config(tmp_path / "config.json", tmp_path / "failures.json")
    clock = ChainClock(cfg)
    victims = cfg.failures[0].target_ranks
    survivors = sorted(set(range(256)) - set(victims))

    class Store(dict):
        def check(self, keys):
            return all(k in self for k in keys)

        def set(self, key, value):
            if key == "boundary/1/members":
                assert clock.targets == victims and set(supervisor.exit_codes) == set(victims)
                assert json.loads(value) == survivors
                self["chain/done"] = "26"
            self[key] = value

        def add(self, key, delta):
            return len(survivors) if key == "boundary/1/arrivals" else 0

    store = Store({"chain/cut/1": json.dumps([20, list(range(256)), victims])})
    supervisor = Supervisor.__new__(Supervisor)
    supervisor.store, supervisor.ranks = store, tuple(range(256))
    supervisor._children, supervisor.exit_codes = {}, {}

    def poll(rank):
        if rank in victims and "chain/cut/1/release" in store:
            # The last victim is reaped one poll later.
            if rank != victims[-1] or store.get("polls"):
                return -9
            store["polls"] = 1
        return 0 if "chain/finish" in store else None

    for rank in supervisor.ranks:
        supervisor.register(rank, SimpleNamespace(poll=lambda r=rank: poll(r)))
    codes = supervisor.serve(timeout=3, clock=clock)
    clock.events.close()
    assert summarize(codes, clock.targets)[1]
    assert len(codes) == 256 and clock.done
