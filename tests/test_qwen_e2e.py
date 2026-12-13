"""Numerical and recovery tests with a real Gloo TP group and small Qwen dimensions."""

import hashlib
import json
import math
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from resihp import qwen_state, qwen_transfer
from resihp.config import TrainConfig
from resihp.parallel.reshard import ReshardError
from resihp.plan import build_plan
from resihp.qwen import QwenStage
from resihp.qwen_layout import tiles, weights
from resihp.qwen_state import Run, commit_progress, restore, save
from resihp.sample_cache import Samples, file_hash


def cache(root):
    rng = np.random.default_rng(4)
    data = rng.integers(0, 32, (8, 5))
    arrays = dict(
        sample_ids=np.arange(8),
        tokens=data[:, :-1],
        labels=data[:, 1:],
        position_ids=np.tile(np.arange(4), (8, 1)),
        loss_mask=np.ones((8, 4), np.float32),
    )
    arrays["loss_mask"][::2, 2:] = 0
    meta = {}
    for k, v in arrays.items():
        p = root / (k + ".npy")
        np.save(p, v)
        meta[k] = dict(file=p.name, sha256=file_hash(p))
    path = root / "samples.json"
    path.write_text(
        json.dumps(dict(schema_version=1, seq_length=4, seed=1234, split="98,1,1", arrays=meta))
    )
    return TrainConfig(
        12,
        2,
        4,
        2,
        1,
        1234,
        2,
        1,
        1,
        3,
        model_family="qwen3",
        ffn=16,
        groups=2,
        kv=4,
        vocab=32,
        seq=4,
        cache=str(path),
        dropout=0.0,
        config_id="test",
    )


def dense(model, tokens):
    """Independent dense reference, using PyTorch's grouped causal attention."""
    c = model.config

    def w(name):
        return model.shards[name + ".weight"][0]

    def norm(x, n):
        return F.rms_norm(x, (x.shape[-1],), w(n), eps=c.rms_eps)

    def rotate(x):
        pos = torch.arange(tokens.size(1)).float()
        inv = 1000000 ** (-torch.arange(0, c.kv, 2).float() / c.kv)
        phi = torch.outer(pos, inv)
        a, b = x.chunk(2, -1)
        return torch.cat([a * phi.cos() - b * phi.sin(), b * phi.cos() + a * phi.sin()], -1)

    x = F.embedding(tokens, w("token_embedding"))
    for gid in range(c.num_layers):
        p = f"layers.{gid}."
        a = norm(x, p + "attn_norm")
        q, k, v = [
            F.linear(a, w(p + "attn." + n + "_proj"))
            .reshape(*a.shape[:2], -1, c.kv)
            .transpose(1, 2)
            for n in ("q", "k", "v")
        ]
        att = F.scaled_dot_product_attention(
            rotate(norm(q, p + "attn.q_norm")),
            rotate(norm(k, p + "attn.k_norm")),
            v,
            is_causal=True,
            enable_gqa=True,
        )
        x = x + F.linear(att.transpose(1, 2).reshape(*x.shape[:2], -1), w(p + "attn.out_proj"))
        a = norm(x, p + "mlp_norm")
        x = x + F.linear(
            F.silu(F.linear(a, w(p + "mlp.gate"))) * F.linear(a, w(p + "mlp.up")), w(p + "mlp.down")
        )
    return F.linear(norm(x, "final_norm"), w("lm_head"))


def _numerical(rank, c, folder):
    torch.set_num_threads(1)
    root = Path(folder)
    dist.init_process_group(
        "gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=c.tp,
        timeout=timedelta(seconds=60),
    )
    group = dist.group.WORLD
    plan = build_plan(c, step=0, version=0, vocab_size=c.vocab, sequence_length=c.seq)
    run = Run.build(plan, rank, group, group, {}, "cpu", gradient_groups={(0, 1): group})
    ref = QwenStage(c, range(2), True, True, None, "cpu", single=True)
    data = Samples(c, verify=True).batch(0)
    pred = dense(ref, data["tokens"])
    torch.testing.assert_close(run.stage(tokens=data["tokens"]), pred, rtol=1e-5, atol=1e-6)
    ce = F.cross_entropy(pred.transpose(1, 2), data["labels"], reduction="none")
    mask = data["loss_mask"]
    expected = ((ce * mask).sum(1) / mask.sum(1)).mean()
    expected.backward()
    torch.nn.utils.clip_grad_norm_(ref.parameters(), 1)
    opt = torch.optim.AdamW(
        [
            dict(params=[p for p in ref.parameters() if p.ndim > 1], weight_decay=0.01),
            dict(params=[p for p in ref.parameters() if p.ndim == 1], weight_decay=0),
        ],
        lr=1e-5,
        foreach=False,
    )
    opt.step()
    assert run.step() == pytest.approx(float(expected.detach()), abs=1e-5)
    for n, (p, axis) in run.stage.shards.items():

        def owned(t):
            return t if axis is None else t.chunk(c.tp, dim=axis)[rank]

        torch.testing.assert_close(p, owned(ref.shards[n][0]), rtol=1e-5, atol=1e-6)
        # First moment also checks gradient sign, magnitude and global norm clipping.
        moment = opt.state[ref.shards[n][0]]["exp_avg"]
        torch.testing.assert_close(run.field(n, "exp_avg"), owned(moment), rtol=2e-5, atol=1e-7)
    path = root / "checkpoints/index.json"
    commit_progress(run, plan, group)
    assert run.effective_tokens == mask.sum().item()
    save(run, path, plan, group, rank == 0)
    # Restore under the same placement and compare the very next update.
    nextplan = build_plan(
        c, step=1, version=1, previous=plan, vocab_size=c.vocab, sequence_length=c.seq
    )
    from resihp.checkpoint import CheckpointError

    bad = root / "bad-index.json"
    for invalid_size, message in [
        (True, "rank 1: invalid checkpoint block"),
        (False, "checkpoint indices disagree"),
    ]:
        if rank == 1:
            index = json.loads(path.read_text())
            index.pop("checksum")
            if invalid_size:
                next(iter(index["blocks"].values()))[2] += 1
            else:
                index["effective_tokens"] -= 1
            index["checksum"] = hashlib.sha256(
                json.dumps(index, sort_keys=True).encode()
            ).hexdigest()
            bad.write_text(json.dumps(index))
        with pytest.raises(CheckpointError, match=message):
            restore(
                None,
                nextplan,
                plan,
                rank,
                bad if rank == 1 else path,
                group,
                group,
                group,
                {},
                "cpu",
                gradient_groups={(0, 1): group},
            )
    with patch.object(qwen_state, "read_index", side_effect=AssertionError("unexpected disk recovery")):
        again, digest = restore(
            run, nextplan, plan, rank, path, group, group, group, {}, "cpu",
            gradient_groups={(0, 1): group},
        )
    assert digest and again.effective_tokens == run.effective_tokens
    expected_next = run.step()
    assert again.step() == expected_next
    commit_progress(again, nextplan, group)
    assert again.cursor == again.runtime.optimizer.completed == 2
    assert again.effective_tokens == int(again.samples.arrays["loss_mask"][:4].sum())
    for n in run.stage.shards:
        for fld in ("param", "master", "exp_avg", "exp_avg_sq"):
            assert torch.equal(again.field(n, fld), run.field(n, fld))
    assert [row[0] for row in again.runtime.sample_witnesses] == ([2, 3] if rank == 0 else [])
    dist.destroy_process_group()
    if rank == 0 and c.tp == 2:
        dist.init_process_group(
            "gloo", init_method=(root / "survivor-store").as_uri(), rank=0, world_size=1
        )
        singleton = dist.group.WORLD
        post = build_plan(
            c,
            step=1,
            version=1,
            failed_ranks=[1],
            previous=plan,
            vocab_size=c.vocab,
            sequence_length=c.seq,
        )
        restored, _ = restore(
            None,
            post,
            plan,
            0,
            path,
            singleton,
            singleton,
            singleton,
            {},
            "cpu",
            gradient_groups={},
        )
        assert restored.sources["checkpoint"] and restored.cursor == 1
        assert restored.effective_tokens == mask.sum().item()
        assert restored.step() == pytest.approx(expected_next, abs=1e-5)
        commit_progress(restored, post, singleton)
        assert restored.effective_tokens == again.effective_tokens
        assert restored.runtime.optimizer.completed == 2
        dist.destroy_process_group()


def test_tp_update_and_checkpoint_reshard(tmp_path):
    c = replace(cache(tmp_path), recompute=True)
    torch.multiprocessing.spawn(_numerical, args=(c, str(tmp_path)), nprocs=2, join=True)


def _bf16_numerical(rank, c, folder, backend):
    if backend == "nccl":
        torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    dist.init_process_group(
        "gloo", init_method=(Path(folder) / "bf16-store").as_uri(), rank=rank, world_size=c.tp
    )
    group = dist.new_group(list(range(c.tp)), backend=backend)
    plan = build_plan(c, step=0, version=0, vocab_size=c.vocab, sequence_length=c.seq)
    run = Run.build(plan, rank, group, group, {}, device, gradient_groups={(0, 1): group})
    ref = QwenStage(
        replace(c, dtype="float32"), range(c.num_layers), True, True, None, "cpu", single=True
    )
    # Start both sides from the identical BF16-rounded weights.
    with torch.no_grad():
        for p in ref.parameters():
            p.copy_(p.bfloat16())
    data = Samples(c).batch(0)
    pred = dense(ref, data["tokens"])
    output = run.stage(tokens=data["tokens"].to(device)).detach().cpu().float()
    eps = torch.finfo(torch.bfloat16).eps
    # Relative L2 tolerances allow several BF16 rounding operations per block.
    assert (output - pred.detach()).norm() <= 4 * eps * pred.detach().norm()
    ce = F.cross_entropy(pred.transpose(1, 2), data["labels"], reduction="none")
    mask = data["loss_mask"]
    loss = ((ce * mask).sum(1) / mask.sum(1)).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(ref.parameters(), 1)
    assert run.step() == pytest.approx(loss.item(), rel=2 * eps)
    reference, actual = [], []
    for name, (_, axis) in run.stage.shards.items():
        g = ref.shards[name][0].grad
        reference.append((g if axis is None else g.chunk(c.tp, dim=axis)[rank]).reshape(-1))
        actual.append((run.field(name, "exp_avg").cpu() / 0.1).reshape(-1))
    reference = torch.cat(reference)
    assert (torch.cat(actual) - reference).norm() <= 8 * eps * reference.norm()
    assert run.runtime.optimizer.completed == 1
    dist.destroy_process_group(group)
    dist.destroy_process_group()


@pytest.mark.parametrize(
    "backend",
    [
        "gloo",
        pytest.param(
            "nccl",
            marks=pytest.mark.skipif(
                not torch.version.hip or torch.cuda.device_count() < 2,
                reason="requires two HIP devices",
            ),
        ),
    ],
)
def test_bf16_against_dense_fp32(tmp_path, backend):
    c = replace(cache(tmp_path), model_dim=128, kv=128, ffn=256, dtype="bfloat16")
    torch.multiprocessing.spawn(
        _bf16_numerical, args=(c, str(tmp_path), backend), nprocs=2, join=True
    )


def test_cache_hash_and_widths(tmp_path):
    c = cache(tmp_path)
    Samples(c, verify=True)
    with (tmp_path / "tokens.npy").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="hash"):
        Samples(c, verify=True)
    large = replace(c, model_dim=5120, num_heads=64, kv=128, groups=8)
    shapes = {name: shape for name, shape, _ in weights(large)}
    assert shapes["layers.0.attn.out_proj.weight"] == (5120, 8192)
    assert shapes["layers.0.attn.k_proj.weight"] == (1024, 5120)


def _groups(plan, rank):
    from resihp.control import ControlPlane

    ctl = ControlPlane(rank, plan.live_ranks, None, "gloo")
    ctl.world_group = dist.group.WORLD
    ctl.build_training_groups(plan)
    return ctl


def _check_committed_fields(run, path, index):
    files = {}
    c = run.stage.config
    for name, shape, axis in weights(c):
        if name not in run.stage.shards:
            continue
        for field in qwen_transfer.FIELDS:
            actual = run.field(name, field)
            parts = []
            for start, width in tiles(shape, axis, c.tp):
                filename, pos, size = index["blocks"][f"{name}/{start}/{field}"][:3]
                if filename not in files:
                    files[filename] = (path.parent / filename).read_bytes()
                dims = list(shape)
                if axis is not None:
                    dims[axis] = width
                data = bytearray(files[filename][pos:pos + size])
                parts.append(torch.frombuffer(data, dtype=actual.dtype).reshape(dims))
            expected = parts[0] if axis is None else torch.cat(parts, dim=axis).chunk(
                run.stage.tp_size, dim=axis
            )[run.stage.tp_rank]
            assert torch.equal(actual, expected), (name, field)


def _check_transfer_errors(recover, rank):
    # Physical rank 3 is idle in the new plan, but still holds a required TP4 slot.
    source = qwen_state._source_bytes

    def broken_pack(old, block):
        if rank == 3:
            raise RuntimeError("injected packing failure")
        return source(old, block)

    with patch.object(qwen_state, "_source_bytes", broken_pack):
        with pytest.raises(ReshardError, match="rank 3: injected packing failure"):
            recover()


def _migration(rank, c, folder):
    # Groups rendezvous via a file in this CPU test. Production uses TCPStore.
    torch.set_num_threads(1)
    root = Path(folder)
    path = root / "checkpoints/index.json"
    dist.init_process_group(
        "gloo", init_method=(root / "initial").as_uri(), rank=rank, world_size=c.world_size
    )
    plan = build_plan(c, step=0, version=0, vocab_size=c.vocab, sequence_length=c.seq)
    ctl = _groups(plan, rank)
    run = Run.build(
        plan,
        rank,
        ctl.tp_group,
        ctl.executor_group,
        ctl.boundary_groups,
        "cpu",
        gradient_groups=ctl.gradient_groups,
    )
    run.step()
    commit_progress(run, plan, dist.group.WORLD)
    assert run.effective_tokens == int(run.samples.arrays["loss_mask"][:c.batch_size].sum())
    # Keep a byte-exact oracle for the test even in cases where recovery cannot read it.
    save(run, path, plan, dist.group.WORLD, rank == 0)
    ctl.shutdown()
    failed = [1, 6] if c.tp == 4 else [1]
    if rank in failed:
        return
    post = build_plan(
        c,
        step=1,
        version=1,
        previous=plan,
        failed_ranks=failed,
        vocab_size=c.vocab,
        sequence_length=c.seq,
    )
    dist.init_process_group(
        "gloo", init_method=(root / "post").as_uri(), rank=post.live_ranks.index(rank),
        world_size=len(post.live_ranks), timeout=timedelta(seconds=60),
    )
    ctl = _groups(post, rank)

    def recover():
        return restore(
            run, post, plan, rank, path, dist.group.WORLD, ctl.tp_group, ctl.executor_group,
            ctl.boundary_groups, "cpu", gradient_groups=ctl.gradient_groups,
        )

    index = json.loads(path.read_text())
    # A complete replica or complementary TP slots must be sufficient without the index.
    if c.dp == 2 and c.tp == 2:
        assert any(route.donor_kind == "peer_replica" for route in post.state_routes)
    # Force many packets per pair, including the packing failure/draining case.
    with patch.object(qwen_transfer, "PACKET_BYTES", 1024), patch.object(
        dist, "broadcast", side_effect=AssertionError("world payload broadcast")
    ), patch.object(qwen_state, "read_index", wraps=qwen_state.read_index) as read_index:
        if c.dp == 2:
            read_index.side_effect = AssertionError("unexpected disk recovery")
        if c.tp == 4:
            assert all(route.donor_kind == "checkpoint" for route in post.state_routes)
            _check_transfer_errors(recover, rank)
        with patch.object(dist, "send", wraps=dist.send) as send, patch.object(
            dist, "recv", wraps=dist.recv
        ) as recv:
            run, digest = recover()
        if c.tp == 4 and rank in (3, 7):
            recv.assert_not_called()
            if rank == 3:
                assert send.call_count > 1
            else:
                send.assert_not_called()
        if c.dp == 2:
            read_index.assert_not_called()
        else:
            read_index.assert_called_once()

    digests = [None] * len(post.live_ranks)
    dist.all_gather_object(digests, digest)
    assert digest and len(set(digests)) == 1
    if run:
        assert run.cursor == run.runtime.optimizer.completed == index["step"]
        assert run.effective_tokens == index["effective_tokens"]
        assert all(s["step"].item() == run.cursor for s in run.runtime.optimizer.adam.state.values())
        _check_committed_fields(run, path, index)
        if c.dp == 2:
            assert not run.sources["checkpoint"] and run.io_s == 0
        else:
            assert run.sources["checkpoint"] and not run.sources["local"] and not run.sources["peer"]
        if c.tp == 4:
            assert run.stage.tp_size == 2 and run.sources["peer"] and not run.sources["checkpoint"]
        if c.pp == 2:
            assert plan.stages[1].layer_range != post.stages[1].layer_range
        if c.dp == 2 and rank == 0:
            assert run.sources["peer"] > 0
        run.step()
        assert all(2 <= row[0] < 4 for row in run.runtime.sample_witnesses)
    else:
        assert c.tp == 4 and rank in (3, 7)
    commit_progress(run, post, dist.group.WORLD)
    if run:
        assert run.cursor == run.runtime.optimizer.completed == 2
        assert run.effective_tokens == int(run.samples.arrays["loss_mask"][:2 * c.batch_size].sum())
        assert all(s["step"].item() == 2 for s in run.runtime.optimizer.adam.state.values())
    if run and c.dp == 2:
        # Compare the next distributed update to a single dense optimizer.
        ref = QwenStage(c, range(c.num_layers), True, True, None, "cpu", single=True)
        opt = torch.optim.AdamW(
            [
                dict(params=[p for p in ref.parameters() if p.ndim > 1], weight_decay=0.01),
                dict(params=[p for p in ref.parameters() if p.ndim == 1], weight_decay=0),
            ],
            foreach=False,
        )
        for step in (0, 1):
            batch = run.samples.batch(step)
            logits = dense(ref, batch["tokens"])
            mask = batch["loss_mask"]
            losses = F.cross_entropy(logits.transpose(1, 2), batch["labels"], reduction="none")
            ((losses * mask).sum(1) / mask.sum(1)).mean().backward()
            torch.nn.utils.clip_grad_norm_(ref.parameters(), 1)
            for group in opt.param_groups:
                group["lr"] = 1e-6 + 4.5e-6 * (1 + math.cos(math.pi * step / c.iterations))
            opt.step()
            opt.zero_grad()
        for name, (param, axis) in run.stage.shards.items():
            rp = ref.shards[name][0]
            for actual, expected in [
                (param, rp),
                (run.field(name, "master"), rp),
                (run.field(name, "exp_avg"), opt.state[rp]["exp_avg"]),
                (run.field(name, "exp_avg_sq"), opt.state[rp]["exp_avg_sq"]),
            ]:
                if axis is not None:
                    expected = expected.chunk(run.stage.tp_size, dim=axis)[run.stage.tp_rank]
                torch.testing.assert_close(actual, expected, rtol=4e-5, atol=1e-6)
    save(run, path, post, dist.group.WORLD, rank == 0)
    assert json.loads(path.read_text())["step"] == 2
    ctl.shutdown()


@pytest.mark.parametrize("tp,pp,dp", [(2, 1, 2), (2, 2, 1), (4, 1, 2)])
def test_qwen_multirank_donor_and_pipeline(tmp_path, tp, pp, dp):
    c = replace(
        cache(tmp_path),
        tp=tp,
        pp=pp,
        dp=dp,
        num_heads=8 if tp == 4 else 4,
        groups=4 if tp == 4 else 2,
        num_layers=6 if pp == 2 else 2,
        recompute=True,
        dropout=0.0 if dp == 2 else 0.1,
        dtype="float32" if dp == 2 else "bfloat16",
    )
    torch.multiprocessing.spawn(_migration, args=(c, str(tmp_path)), nprocs=c.world_size, join=True)


@pytest.mark.parametrize("degree", [1, 2, 4, 8])
def test_initial_shards_reconstruct_the_same_weights(tmp_path, monkeypatch, degree):
    c = replace(cache(tmp_path), groups=8, num_heads=8, model_dim=16, tp=1)
    full = QwenStage(c, range(2), True, True, None, "cpu", single=True)
    c = replace(c, tp=degree)
    monkeypatch.setattr(dist, "get_world_size", lambda group: degree)
    for rank in range(degree):
        monkeypatch.setattr(dist, "get_rank", lambda group: rank)
        shard = QwenStage(c, range(2), True, True, None, "cpu")
        for name, (p, axis) in shard.shards.items():
            expected = full.shards[name][0]
            if axis is not None:
                expected = expected.chunk(degree, dim=axis)[rank]
            assert torch.equal(p, expected)


def test_qwen_requires_one_sample_per_microbatch(tmp_path):
    from dataclasses import asdict

    from resihp.config import ConfigError, _parse_train

    with pytest.raises(ConfigError, match="micro_batch_size=1"):
        _parse_train(asdict(replace(cache(tmp_path), micro_batch_size=2)))


def test_full_layer_recompute_with_delayed_backward(tmp_path, monkeypatch):
    import resihp.qwen as qwen

    c = replace(cache(tmp_path), dropout=0.2)
    ids = torch.tensor([[1, 2, 3, 4]])
    plain = QwenStage(c, range(2), True, True, None, "cpu", single=True)
    full = QwenStage(replace(c, recompute=True), range(2), True, True, None, "cpu", single=True)
    calls = []
    orig = qwen.checkpoint

    def check(fn, x, gid, **kwargs):
        calls.append(gid)
        return orig(fn, x, gid, **kwargs)

    monkeypatch.setattr(qwen, "checkpoint", check)
    for m in (plain, full):
        m.sample = 13
        y = m(tokens=ids)
        m.sample = 29
        y.sum().backward()
        if m is plain:
            expected = y.detach()
        else:
            torch.testing.assert_close(y, expected)
    assert calls == [0, 1]
    for a, b in zip(plain.parameters(), full.parameters()):
        torch.testing.assert_close(a.grad,b.grad)
