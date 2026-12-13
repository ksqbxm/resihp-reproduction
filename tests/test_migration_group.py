"""The migration communicator must include live donors left idle by re-planning."""

from unittest.mock import Mock, call

import pytest
import torch
import torch.distributed as dist

from resihp.config import TrainConfig
from resihp.control import ControlPlane, WARMUP_ENV
from resihp.plan import build_plan


def plans(family="qwen3"):
    config = TrainConfig(16, 2, 4, 4, 1, 1234, 4, 1, 2, 3, model_family=family,
                         ffn=16, groups=4, kv=4, vocab=32, seq=4)
    before = build_plan(config, step=0, version=0)
    after = build_plan(config, step=2, version=1, previous=before, failed_ranks=[1])
    return before, after


@pytest.mark.parametrize("warmup", ["0", "1"])
@pytest.mark.parametrize("rank", [0, 3])
def test_survivor_group_lifetime(monkeypatch, warmup, rank):
    before, after = plans()
    assert set(after.live_ranks) - set(after.active_ranks) == {3}
    control = ControlPlane(rank, after.live_ranks, None, "nccl")
    world = control.world_group = object()
    monkeypatch.setenv(WARMUP_ENV, warmup)
    created = []

    def new_group(*, ranks, backend, timeout):
        group = object()
        created.append((ranks, backend, group))
        return group

    monkeypatch.setattr(dist, "new_group", new_group)
    monkeypatch.setattr(dist, "all_reduce", Mock())
    monkeypatch.setattr(dist, "destroy_process_group", Mock())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(torch, "zeros", Mock())
    control.build_training_groups(after)
    migration = control.migration_group
    assert created[-1] == (list(range(7)), "nccl", migration)
    assert migration is not control.executor_group
    assert (control.executor_group is None) == (rank == 3)
    held = [group for group in control._training_groups() if group is not None]
    assert held[-1] is migration
    expected = [migration] if warmup == "0" else held
    assert [c.kwargs["group"] for c in dist.all_reduce.call_args_list] == expected
    assert torch.cuda.synchronize.call_count == len(expected)

    restore = Mock(return_value=(None, "digest"))
    monkeypatch.setattr("resihp.qwen_state.restore", restore)
    control._recover_state(after, before)
    assert restore.call_args.args[5] is world
    assert restore.call_args.kwargs["migration_group"] is migration
    control.destroy_training_groups()
    assert dist.destroy_process_group.call_args_list == [call(group) for group in held]
    assert control.migration_group is None
    assert control.world_group is world


@pytest.mark.parametrize("family,backend,version", [
    ("qwen3", "nccl", 0), ("qwen3", "gloo", 1), ("tiny", "nccl", 1),
])
def test_no_migration_group_outside_qwen_gpu_recovery(monkeypatch, family, backend, version):
    plan = plans(family)[version]
    control = ControlPlane(0, plan.live_ranks, None, backend)
    monkeypatch.setenv(WARMUP_ENV, "0")
    monkeypatch.setattr(dist, "new_group", Mock())
    control.build_training_groups(plan)
    assert control.migration_group is None


def test_recovery_times_teardown_and_initialization_separately(monkeypatch):
    before, _ = plans()
    control = ControlPlane(0, before.live_ranks, None, "nccl")
    elapsed = 0
    phases = []

    def delay(seconds):
        def operation(*args, **kwargs):
            nonlocal elapsed
            elapsed += seconds
        return operation

    def record(phase, seconds):
        nonlocal elapsed
        phases.append((phase, seconds))
        elapsed += 1  # The observer's own work must not inflate the next phase.

    monkeypatch.setattr("time.monotonic", lambda: elapsed)
    control.phase_observer = record
    control.dissolve_world = delay(1)
    control.form_world = delay(2)
    control.agree = delay(3)
    control.build_training_groups = delay(4)
    control._recover_state = delay(5)
    control.safe_point(before.config, before, (), (1,), next_step=2)
    assert phases == [
        ("decision", 0), ("comm_abort", 1), ("world_init", 2), ("plan_agreement", 3),
        ("training_groups", 4), ("state_transfer_and_verify", 5), ("state_agreement", 6),
    ]
