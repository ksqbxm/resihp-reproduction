"""Exercise local worker cleanup without a scheduler or a distributed backend."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from resihp import cluster, launch


@pytest.mark.parametrize("role", ["launcher", "agent"])
@pytest.mark.parametrize("outcome", ["partial_spawn", "store_error", "finished"])
def test_worker_cleanup(role, outcome, tmp_path, monkeypatch):
    config = SimpleNamespace(train=SimpleNamespace(world_size=2, model_family="tiny"), failures=[])
    module = cluster if role == "agent" else launch
    monkeypatch.setattr(module, "load_config", lambda *_: config)
    monkeypatch.delenv("RESIHP_RUN_DIR", raising=False)
    store = Mock()
    monkeypatch.setattr(cluster.membership, "connect", lambda *_: store)
    supervisor = Mock()
    supervisor.env.return_value = {}
    supervisor.serve.return_value = {0: 0, 1: 0}
    monkeypatch.setattr(launch, "Supervisor", lambda _: supervisor)
    if outcome == "store_error":
        store.check.side_effect = supervisor.serve.side_effect = RuntimeError("store lost")
    events, workers, streams = [], [], []
    supervisor.close.side_effect = lambda: events.append("close")

    def spawn(argv, *, env, stdout=None, **kwargs):
        assert argv[2] == "resihp.train"
        if stdout is not None:
            streams.append(stdout)
        if outcome == "partial_spawn" and env["RANK"] == "1":
            raise OSError("failed to spawn")
        worker = Mock(returncode=0 if outcome == "finished" else None)
        worker.poll.return_value = worker.returncode
        worker.kill.side_effect = lambda: events.append("kill")
        worker.wait.side_effect = lambda: events.append("wait")
        workers.append(worker)
        return worker

    monkeypatch.setattr(module.subprocess, "Popen", spawn)

    def run():
        if role == "launcher":
            return launch.launch("train", "faults")[0]
        return cluster.agent(host="127.0.0.1", port=1234, node_id=0, ranks_per_node=2,
                             config_path="train", failures_path="faults", log_dir=tmp_path)

    if outcome == "finished":
        assert run() == {0: 0, 1: 0}
        if role == "agent":
            assert store.set.call_args_list == [call("agent/0/exit", "0"), call("agent/1/exit", "0")]
    else:
        with pytest.raises(OSError if outcome == "partial_spawn" else RuntimeError,
                           match="failed to spawn" if outcome == "partial_spawn" else "store lost"):
            run()
    count = 1 if outcome == "partial_spawn" else 2
    assert len(workers) == count
    for worker in workers:
        worker.wait.assert_called_once_with()
        assert worker.kill.call_count == int(outcome != "finished")
    stops = [] if outcome == "finished" else ["kill"] * count
    assert events == stops + ["wait"] * count + (["close"] if role == "launcher" else [])
    if role == "agent":
        assert len(streams) == 2 and all(stream.closed for stream in streams)


def test_cleanup_handles_worker_exiting_during_kill():
    running, raced = Mock(), Mock()
    running.poll.return_value = raced.poll.return_value = None
    raced.kill.side_effect = ProcessLookupError()
    launch.cleanup_children([running, raced])
    running.kill.assert_called_once_with()
    running.wait.assert_called_once_with()
    raced.wait.assert_called_once_with()
