"""Controller observations use one clock and never arm the same event twice."""

import json
from types import SimpleNamespace

import pytest

from resihp.config import FailureEvent
from resihp.membership import ChainClock, Supervisor
from resihp.observe import ControllerClock


class Store(dict):
    def set(self, key, value):
        self[key] = value

    def get(self, key):
        return self[key]

    def check(self, keys):
        return all(key in self for key in keys)

    def add(self, key, value):
        return int(self.get(key)) if key in self else 0


class Child:
    def __init__(self, code):
        self.code = code
        self.kills = 0

    def poll(self):
        return self.code

    def kill(self):
        self.kills += 1
        self.code = -9


def test_chain_release_includes_controller_write_duration(tmp_path, monkeypatch):
    monkeypatch.setenv("RESIHP_CHAIN_RUN", str(tmp_path))
    (tmp_path / "logs").mkdir()
    clock = ChainClock(SimpleNamespace(failures=[SimpleNamespace(kind="single_gpu", u=0.)]))
    store = Store()
    store.set("chain/cut/1", json.dumps([20, [0, 1], [1]]))
    ticks = iter([9., 9.125])
    monkeypatch.setattr("resihp.membership.time.perf_counter", lambda: next(ticks))
    try:
        clock.poll(store)
    finally:
        clock.events.close()
    assert float(store.get("chain/cut/1/release")) == .125
    assert json.loads((tmp_path / "logs/controller.jsonl").read_text())["event"] == "cut"


def test_lifecycle_markers_are_observed_once_without_faults(tmp_path, monkeypatch):
    monkeypatch.setenv("RESIHP_RUN_DIR", str(tmp_path))
    clock = ControllerClock([], 5)
    store = Store()
    for key in ("train_ready", "last_commit"):
        store.set("experiment/" + key, "1")
        clock.poll(store)
        clock.poll(store)
    clock.events.fp.close()
    records = [json.loads(line) for line in next(tmp_path.rglob("*.jsonl")).read_text().splitlines()]
    assert [r["event"] for r in records] == ["observed_train_ready", "observed_last_commit"]
    assert records[0]["monotonic_ns"] <= records[1]["monotonic_ns"]


def test_controller_observes_group_then_inactive_target(tmp_path, monkeypatch):
    monkeypatch.setenv("RESIHP_RUN_DIR", str(tmp_path))
    clock = ControllerClock([FailureEvent(3, 12, (13,)), FailureEvent(7, 15, event_id=1)], 20)
    store = Store()
    for i, targets in enumerate(([12, 13], [])):
        store.set(
            f"experiment/{i}/request",
            json.dumps(
                dict(iteration=[3, 7][i], failed_ranks=[[12, 13], [15]][i], targets=targets)
            ),
        )
        clock.poll(store)
        clock.poll(store)
        assert store.get(f"experiment/{i}/release") == "1"
        store.set(f"experiment/{i}/returned", "1")
        clock.poll(store)
    clock.poll(store)
    assert clock.targets == [12, 13]
    clock.events.fp.close()
    events = [json.loads(line) for line in next(tmp_path.rglob("*.jsonl")).read_text().splitlines()]
    assert [e["event"] for e in events] == ["injection", "returned"] * 2
    assert all(e["wall_s"] >= 0 for e in events if e["event"] == "returned")


def test_timeout_cleans_only_registered_live_children():
    s = Supervisor.__new__(Supervisor)
    s.ranks = (1, 2, 3)
    s._children = {r: Child(None if r == 3 else -9) for r in s.ranks}
    s.store = Store()
    s.exit_codes = {}
    with pytest.raises(TimeoutError):
        s.serve(timeout=0)
    assert s.exit_codes == {1: -9, 2: -9}
    assert [p.kills for p in s._children.values()] == [0, 0, 1]


@pytest.mark.parametrize("code", [-9, 0, 1])
def test_unplanned_exit_terminates_workers_immediately(tmp_path, monkeypatch, code):
    monkeypatch.setenv("RESIHP_RUN_DIR", str(tmp_path))
    clock = ControllerClock([], 3)
    s = Supervisor.__new__(Supervisor)
    s.ranks, s.store, s.exit_codes = (0, 1), Store(), {}
    s._children = {0: Child(None), 1: Child(code)}
    with pytest.raises(RuntimeError, match="worker failed"):
        s.serve(timeout=10, clock=clock)
    assert s._children[0].kills == 1
    assert s.exit_codes == {1: code}
