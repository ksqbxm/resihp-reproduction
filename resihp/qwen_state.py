"""Stream the committed logical state through bounded, topology-independent tiles."""

import hashlib
import json
import math
import os
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist

from .checkpoint import CheckpointError
from .observe import timed
from .parallel.pp import PipelineRuntime
from .parallel.reshard import ReshardError
from .qwen import QwenStage, QwenUpdate
from .qwen_layout import tiles, tile_view, weights
from .qwen_transfer import FIELDS, packets, rank_work
from .recovery import dp_assignment, stage_of
from .sample_cache import Samples, committed_batch


class Run:
    @classmethod
    def build(
        cls,
        plan,
        rank,
        tp_group,
        executor_group,
        boundaries,
        device,
        *,
        gradient_groups,
        initialize=True,
        spans=None,
    ):
        stage = stage_of(plan, rank)
        if stage is None:
            return None
        self = cls()
        stages = [s for s in plan.stages if s.replica_id == stage.replica_id]
        with timed(spans, "model_build"):
            self.stage = QwenStage(
                plan.config,
                range(*stage.layer_range),
                stage == stages[0],
                stage == stages[-1],
                tp_group,
                device,
                initialize=initialize,
            )
        with timed(spans, "assignment"):
            assignment = dp_assignment(plan)
        with timed(spans, "optimizer_build"):
            optimizer = QwenUpdate(self.stage, executor_group, plan, rank, gradient_groups)
        with timed(spans, "pipeline_build"):
            self.runtime = PipelineRuntime(
                self.stage,
                rank=rank,
                replica_id=stage.replica_id,
                assignment=assignment,
                group=executor_group,
                boundary_groups=boundaries,
                optimizer=optimizer,
            )
        with timed(spans, "samples_open"):
            self.samples = Samples(plan.config)
        self.cursor = plan.step
        self.effective_tokens = 0
        return self

    def step(self):
        batch = self.samples.batch(self.cursor)
        loss = self.runtime.train_step(batch)
        self.cursor += 1
        return loss

    def field(self, name, field):
        if field == "param":
            return self.stage.shards[name][0].detach()
        update = self.runtime.optimizer
        master = update.master[name]
        if field == "master":
            return master.detach()
        return update.adam.state[master][field]


def chunks(c):
    for name, shape, axis in weights(c):
        for start, width in tiles(shape, axis, c.tp):
            yield name, axis, start, width


def view(run, name, field, axis, start, width):
    if not run or name not in run.stage.shards:
        return None
    return tile_view(run.field(name, field), axis, run.stage.tp_rank, start, width)


def raw(t):
    return t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def gather(value, group):
    values = [None] * dist.get_world_size(group)
    dist.all_gather_object(values, value, group=group)
    return values


def commit_progress(run, plan, group, *, spans=None):
    """Commit a complete optimizer update and its sample witnesses on every survivor."""
    progress = None
    if run:
        progress = (run.cursor, run.runtime.optimizer.completed, run.effective_tokens)
    if spans is not None:
        start = time.monotonic_ns()
    records = gather((progress, run.runtime.sample_witnesses if run else []), group)
    if spans is not None:
        gathered = time.monotonic_ns()
    steps = {p for p, _ in records if p is not None}
    if len(steps) != 1:
        raise CheckpointError("inconsistent commit cursor or token count")
    cursor, completed, tokens = steps.pop()
    if completed != cursor:
        raise CheckpointError("optimizer step does not match data cursor")
    batch = committed_batch(
        [row for _, rows in records for row in rows],
        cursor, plan.config.batch_size, plan.config.seq, cycle_size=getattr(plan.config, "sample_cycle_size", None),
    )
    if run:
        run.effective_tokens = tokens + sum(row[1] for row in batch)
    if spans is not None:
        spans[f"commit_gather_{cursor}"] = [start, gathered]
        spans[f"commit_verify_{cursor}"] = [gathered, time.monotonic_ns()]
    return cursor


def write_shard(run, config, stream, filename):
    entries = {}
    for name, axis, start, width in chunks(config):
        if axis is None and run.stage.tp_rank:
            continue
        for field in FIELDS:
            part = view(run, name, field, axis, start, width)
            if part is None:
                break
            data = raw(part)
            offset = stream.tell()
            stream.write(data)
            entries[f"{name}/{start}/{field}"] = [filename, offset, len(data)]
    stream.flush()
    os.fsync(stream.fileno())
    return entries


def checkpoint_index(run, plan, records, version):
    index = {k: v for _, rows in records for k, v in rows.items()}
    if len(index) != sum(1 for _ in chunks(plan.config)) * len(FIELDS):
        raise CheckpointError("incomplete checkpoint coverage")
    if run.runtime.optimizer.completed != run.cursor:
        raise CheckpointError("optimizer step does not match data cursor")
    if any(
        int(state["step"].item()) != run.cursor
        for state in run.runtime.optimizer.adam.state.values()
    ):
        raise CheckpointError("Adam scalar step mismatch")
    return dict(
        version=version,
        config_id=plan.config.config_id,
        step=run.cursor,
        cursor=run.cursor * plan.config.batch_size,
        plan_version=plan.version,
        effective_tokens=run.effective_tokens,
        rng=dict(seed=plan.config.seed, scheme="sample-layer-role-v1"),
        blocks=index,
    )


def save(run, path, plan, group, writer):
    """Persist an already committed step. Only the periodic save path touches disk."""
    path = Path(path)
    replica = min(s.replica_id for s in plan.stages)
    entries, issue = {}, None
    try:
        if run and run.runtime.replica_id == replica:
            path.parent.mkdir(parents=True, exist_ok=True)
            filename = f"step-{run.cursor}-rank-{run.runtime.rank}.bin"
            with (path.parent / filename).open("wb") as f:
                entries = write_shard(run, plan.config, f, filename)
    except Exception as exc:
        issue = str(exc)
    records = gather((issue, entries), group)
    issues = [msg for msg, _ in records if msg]
    if issues:
        raise CheckpointError(str(issues))
    if writer:
        try:
            old = json.loads(path.read_text()) if path.exists() else {}
            payload = checkpoint_index(run, plan, records, version=3)
            tmp = path.with_suffix(".tmp")
            payload["checksum"] = hashlib.sha256(
                json.dumps(payload, sort_keys=True).encode()
            ).hexdigest()
            with tmp.open("w", encoding="utf-8") as f:
                json.dump(payload, f)
                f.flush()
                os.fsync(f.fileno())
            tmp.replace(path)
            # Only delete files produced by the previous committed generation.
            for filename in {row[0] for row in old.get("blocks", {}).values()}:
                if Path(filename).name == filename and filename.startswith(
                    f"step-{old['step']}-rank-"
                ):
                    (path.parent / filename).unlink(missing_ok=True)
        except Exception as exc:
            issue = str(exc)
    issues = [msg for msg in gather(issue, group) if msg]
    if issues:
        raise CheckpointError(str(issues))


def read_index(path, plan, previous):
    return parse_index(path.read_bytes(), plan, previous)


def parse_index(data, plan, previous, *, restart=False):
    index = json.loads(data)
    if not isinstance(index, dict):
        raise CheckpointError("invalid checkpoint index")
    checksum = None
    if restart and index["version"] == 4:
        # Only the atomic, per-iteration ckpt_restart format omits a digest.
        if "checksum" in index:
            raise CheckpointError("unexpected v4 checksum")
    else:
        checksum = index.pop("checksum")
        if checksum != hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest():
            raise CheckpointError("checkpoint index checksum mismatch")
    c = plan.config
    step = index["step"]
    if (
        index["version"] not in ((2, 3, 4) if restart else (2, 3))
        or index["config_id"] != c.config_id
        or type(step) is not int or not 0 < step <= plan.step
        or index["cursor"] != step * c.batch_size
        or not 0 <= index["plan_version"] <= previous.version
        or index["rng"] != dict(seed=c.seed, scheme="sample-layer-role-v1")
    ):
        raise CheckpointError("checkpoint identity or progress mismatch")
    blocks = index["blocks"]
    if (
        not isinstance(blocks, dict)
        or type(index["effective_tokens"]) is not int
        or not 0 <= index["effective_tokens"] <= index["cursor"] * c.seq
    ):
        raise CheckpointError("invalid checkpoint metadata")
    stride = {
        n: math.prod(shape) // shape[axis] if axis is not None else 1
        for n, shape, axis in weights(c)
    }
    for name, axis, start, width in chunks(c):
        for field in FIELDS:
            record = blocks[f"{name}/{start}/{field}"]
            if not isinstance(record, list) or len(record) != (4 if index["version"] == 2 else 3):
                raise CheckpointError("invalid checkpoint block")
            filename, offset, size = record[:3]
            itemsize = 2 if field == "param" and c.dtype == "bfloat16" else 4
            if (
                Path(filename).name != filename
                or not filename.startswith(f"step-{step}-rank-")
                or type(offset) is not int
                or offset < 0
                or type(size) is not int
                or size != width * stride[name] * itemsize
            ):
                raise CheckpointError("invalid checkpoint block")
    return index, checksum


def prepare_optimizer(run, step, effective_tokens):
    run.cursor = step
    run.effective_tokens = effective_tokens
    upd = run.runtime.optimizer
    upd.completed = step
    for m in upd.master.values():
        upd.adam.state[m] = dict(
            step=torch.tensor(float(step)),
            exp_avg=torch.empty_like(m),
            exp_avg_sq=torch.empty_like(m),
        )


def _replacement(plan, rank, tp, executor, boundaries, device, gradient_groups, effective_tokens):
    new = Run.build(
        plan,
        rank,
        tp,
        executor,
        boundaries,
        device,
        gradient_groups=gradient_groups,
        initialize=False,
    )
    if new:
        prepare_optimizer(new, plan.step, effective_tokens)
    return new


def _source_bytes(old, block):
    part = view(old, block.name, block.field, block.axis, block.start, block.width)
    return part.contiguous().view(torch.uint8).reshape(-1)


def _install(new, block, value):
    target = view(new, block.name, block.field, block.axis, block.start, block.width)
    # An FP32 field can follow an odd number of BF16 elements in a packet.
    if value.storage_offset() % target.element_size():
        value = value.clone()
    target.copy_(value.view(target.dtype).reshape(target.shape))


def _exchange(payload, peer, sending, group):
    # One bounded packet already contains multiple logical fields. Both ends
    # wait on the current stream before reusing the packet's device storage.
    op = dist.P2POp(dist.isend if sending else dist.irecv, payload, peer, group=group)
    for request in dist.batch_isend_irecv([op]):
        request.wait()


def read_shards(run, config, path, index, *, verify=False):
    files = {}
    count = size_read = 0
    with ExitStack() as stack:
        for name, axis, offset, width in chunks(config):
            for field in FIELDS:
                target = view(run, name, field, axis, offset, width)
                if target is None:
                    break
                filename, pos, size = index["blocks"][f"{name}/{offset}/{field}"][:3]
                if filename not in files:
                    files[filename] = stack.enter_context((path.parent / filename).open("rb"))
                f = files[filename]
                f.seek(pos)
                data = bytearray(f.read(size))
                if len(data) != size:
                    raise CheckpointError(f"truncated checkpoint shard {filename}")
                if verify:
                    if data != raw(target):
                        raise CheckpointError(f"state mismatch: {name}/{offset}/{field}")
                else:
                    target.copy_(torch.frombuffer(data, dtype=target.dtype).reshape(target.shape))
                size_read += size
                count += 1
    return count, size_read


def _restore_disk(
    old, plan, previous, rank, path, world, tp, executor, boundaries, device, *, gradient_groups
):
    """Roll the whole model back together, then replay without re-injecting faults."""
    start = time.monotonic()
    path = Path(path)
    try:
        index, checksum = read_index(path, plan, previous)
        issue = None
    except (OSError, ValueError, TypeError, KeyError, CheckpointError) as exc:
        checksum, issue = None, f"rank {rank}: {exc}"
    reports = gather((checksum, issue), world)
    failures = [err for _, err in reports if err]
    if failures or len({value for value, _ in reports}) != 1:
        raise CheckpointError("; ".join(failures) or "checkpoint indices disagree")

    saved = replace(plan, step=index["step"])
    count = 0
    try:
        new = _replacement(saved, rank, tp, executor, boundaries, device, gradient_groups,
                           index["effective_tokens"])
        count, _ = read_shards(new, plan.config, path, index)
    except Exception as exc:
        issue = f"rank {rank}: {exc}"
    failures = [msg for msg in gather(issue, world) if msg]
    if failures:
        raise CheckpointError("; ".join(failures))
    loaded = time.monotonic()
    for _ in range(saved.step, plan.step):
        if new:
            new.step()
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)
        commit_progress(new, plan, world)
    # An idle survivor may hold the old generation but not the new one.
    progress = {(r.cursor, r.runtime.optimizer.completed, r.effective_tokens)
                for r in (old, new) if r}
    advances = set().union(*gather(progress, world))
    if len(advances) != 1:
        raise CheckpointError("replayed progress differs from committed progress")
    cursor, completed, tokens = advances.pop()
    if cursor != plan.step or completed != cursor:
        raise CheckpointError("replay missed the committed step")
    if new:
        new.sources = dict(local=0, peer=0, checkpoint=count)
        new.io_s = loaded - start
        new.rollback_steps = plan.step - saved.step
        new.replay_s = time.monotonic() - loaded if new.rollback_steps else 0.0
    return new, f"{checksum}:{plan.digest}:{cursor}:{tokens}"


def restore(
    old, plan, previous, rank, path, world, tp, executor, boundaries, device, *, gradient_groups,
    migration_group=None,
):
    held = (
        (rank, old.stage.tp_size, old.stage.tp_rank, list(old.stage.shards))
        if old else (rank, 0, 0, [])
    )
    progress = (old.cursor, old.runtime.optimizer.completed, old.effective_tokens) if old else None
    reports = gather((held, progress), world)
    direct, links = rank_work(plan, rank, [h for h, _ in reports])
    # A single missing shard forces all ranks to use the same older generation.
    if any(gather(bool(direct["checkpoint"]), world)):
        return _restore_disk(old, plan, previous, rank, path, world, tp, executor, boundaries,
                             device, gradient_groups=gradient_groups)
    advances = {p for _, p in reports if p is not None}
    if len(advances) != 1:
        raise ReshardError("inconsistent donor progress")
    cursor, completed, tokens = advances.pop()
    if cursor != plan.step or completed != cursor:
        raise ReshardError("donor cursor differs from plan")
    # Agreement covers the common generation and progress only. Tensor equality
    # is verified by the numerical tests outside the timed recovery.
    checksum = f"{plan.digest}:{cursor}:{tokens}"

    sources = {"local": 0, "peer": 0, "checkpoint": 0}
    gpu = torch.device(device).type == "cuda"
    if gpu and migration_group is None:
        raise ReshardError("device migration requires a survivor NCCL/RCCL group")
    transport = migration_group if gpu else world
    issue = None
    try:
        new = _replacement(
            plan, rank, tp, executor, boundaries, device, gradient_groups, tokens
        )
        schedule = [(pair, list(packets(links[pair]))) for pair in sorted(links)]
        capacity = max((size for _, batches in schedule for _, size in batches), default=0)
        buffer = torch.empty(capacity, dtype=torch.uint8, device=device)
        for source, blocks in direct.items():
            for block in blocks:
                _install(new, block, _source_bytes(old, block))
                sources[source] += 1
    except Exception as exc:
        issue = f"rank {rank}: {exc}"
    issues = [x for x in gather(issue, world) if x]
    if issues:
        raise ReshardError(str(issues))

    # Every endpoint visits a subsequence of the same pair/packet order.
    # Once communication begins, drain it even if packing or installation fails.
    group_rank = {owner: i for i, owner in enumerate(plan.live_ranks)}
    for (donor, target), batches in schedule:
        for batch, size in batches:
            payload = buffer[:size]
            if rank == target:
                _exchange(payload, group_rank[donor], False, transport)
            if issue is None:
                try:
                    offset = 0
                    for block in batch:
                        part = payload.narrow(0, offset, block.size)
                        if rank == donor:
                            part.copy_(_source_bytes(old, block))
                        else:
                            _install(new, block, part)
                            sources["peer"] += 1
                        offset += block.size
                except Exception as exc:
                    issue = f"rank {rank}: {exc}"
            if rank == donor:
                if issue is not None:
                    payload.zero_()
                _exchange(payload, group_rank[target], True, transport)
    if gpu:
        torch.cuda.synchronize(device)
    issues = [x for x in gather(issue, world) if x]
    if issues:
        raise ReshardError(str(issues))
    if new:
        new.sources = sources
        new.io_s = new.replay_s = 0.0
        new.rollback_steps = 0
    return new, checksum
