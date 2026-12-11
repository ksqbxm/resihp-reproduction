"""Stream the committed logical state through bounded, topology-independent tiles."""

import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

from .checkpoint import CheckpointError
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
    ):
        stage = stage_of(plan, rank)
        if stage is None:
            return None
        self = cls()
        stages = [s for s in plan.stages if s.replica_id == stage.replica_id]
        self.stage = QwenStage(
            plan.config,
            range(*stage.layer_range),
            stage == stages[0],
            stage == stages[-1],
            tp_group,
            device,
            initialize=initialize,
        )
        self.runtime = PipelineRuntime(
            self.stage,
            rank=rank,
            replica_id=stage.replica_id,
            assignment=dp_assignment(plan),
            group=executor_group,
            boundary_groups=boundaries,
            optimizer=QwenUpdate(self.stage, executor_group, plan, rank, gradient_groups),
        )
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


def save(run, path, plan, group, writer):
    path = Path(path)
    replica = min(s.replica_id for s in plan.stages)
    entries, issue = {}, None
    try:
        if run and run.runtime.replica_id == replica:
            path.parent.mkdir(parents=True, exist_ok=True)
            filename = f"step-{run.cursor}-rank-{run.runtime.rank}.bin"
            with (path.parent / filename).open("w+b") as f:
                for name, axis, start, width in chunks(plan.config):
                    if axis is None and run.stage.tp_rank:
                        continue
                    for field in FIELDS:
                        part = view(run, name, field, axis, start, width)
                        if part is None:
                            break
                        data = raw(part)
                        offset = f.tell()
                        f.write(data)
                        entries[f"{name}/{start}/{field}"] = [
                            filename,
                            offset,
                            len(data),
                            hashlib.sha256(data).hexdigest(),
                        ]
                f.flush()
                os.fsync(f.fileno())
                for _, offset, size, digest in entries.values():
                    f.seek(offset)
                    if hashlib.sha256(f.read(size)).hexdigest() != digest:
                        raise CheckpointError("checkpoint write verification failed")
    except Exception as exc:
        issue = str(exc)
    records = gather(
        (issue, entries, run.cursor if run else None, run.runtime.sample_witnesses if run else []),
        group,
    )
    issues = [msg for msg, _, _, _ in records if msg]
    if issues:
        raise CheckpointError(str(issues))
    steps = {step for _, _, step, _ in records if step is not None}
    if len(steps) != 1:
        raise CheckpointError("inconsistent commit cursor")
    batch = committed_batch(
        [row for _, _, _, rows in records for row in rows],
        steps.pop(),
        plan.config.batch_size,
        plan.config.seq,
    )
    if run:
        run.effective_tokens += sum(row[1] for row in batch)
    if writer:
        try:
            old = json.loads(path.read_text()) if path.exists() else {}
            index = {k: v for _, rows, _, _ in records for k, v in rows.items()}
            if len(index) != sum(1 for _ in chunks(plan.config)) * len(FIELDS):
                raise CheckpointError("incomplete checkpoint coverage")
            if run.runtime.optimizer.completed != run.cursor:
                raise CheckpointError("optimizer step does not match data cursor")
            if any(
                int(state["step"].item()) != run.cursor
                for state in run.runtime.optimizer.adam.state.values()
            ):
                raise CheckpointError("Adam scalar step mismatch")
            payload = dict(
                version=2,
                config_id=plan.config.config_id,
                step=run.cursor,
                cursor=run.cursor * plan.config.batch_size,
                plan_version=plan.version,
                effective_tokens=run.effective_tokens,
                rng=dict(seed=plan.config.seed, scheme="sample-layer-role-v1"),
                blocks=index,
            )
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
    index = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(index, dict):
        raise CheckpointError("invalid checkpoint index")
    checksum = index.pop("checksum")
    if checksum != hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest():
        raise CheckpointError("checkpoint index checksum mismatch")
    c = plan.config
    if (
        index["version"],
        index["config_id"],
        index["step"],
        index["cursor"],
        index["plan_version"],
        index["rng"],
    ) != (
        2,
        c.config_id,
        plan.step,
        plan.step * c.batch_size,
        previous.version,
        dict(seed=c.seed, scheme="sample-layer-role-v1"),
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
            filename, offset, size, block_hash = blocks[f"{name}/{start}/{field}"]
            itemsize = 2 if field == "param" and c.dtype == "bfloat16" else 4
            if (
                Path(filename).name != filename
                or not filename.startswith(f"step-{plan.step}-rank-")
                or type(offset) is not int
                or offset < 0
                or type(size) is not int
                or size != width * stride[name] * itemsize
                or not isinstance(block_hash, str)
                or len(block_hash) != 64
            ):
                raise CheckpointError("invalid checkpoint block")
    return index, checksum


def _replacement(old, plan, rank, tp, executor, boundaries, device, gradient_groups, effective_tokens):
    # Park live donor state on the host before allocating the new generation.
    if old:
        old.stage.cpu()
        # Moving devices may replace registered Parameter instances.
        old.stage.shards = {
            name: (old.stage.get_parameter(name.replace(".", "__")), axis)
            for name, (_, axis) in old.stage.shards.items()
        }
        update = old.runtime.optimizer
        for p in update.master.values():
            p.data = p.data.cpu()
            for f in ("exp_avg", "exp_avg_sq"):
                update.adam.state[p][f] = update.adam.state[p][f].cpu()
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
        upd = new.runtime.optimizer
        upd.completed = plan.step
        new.effective_tokens = effective_tokens
        for m in upd.master.values():
            upd.adam.state[m] = dict(
                step=torch.tensor(float(plan.step)),
                exp_avg=torch.empty_like(m),
                exp_avg_sq=torch.empty_like(m),
            )
    return new


def _source_bytes(old, block):
    part = view(old, block.name, block.field, block.axis, block.start, block.width)
    return part.contiguous().view(torch.uint8).reshape(-1)


def _install(new, block, value):
    if hashlib.sha256(raw(value)).hexdigest() != block.digest:
        raise ReshardError(f"checkpoint disagreement {block.name}/{block.start}/{block.field}")
    target = view(new, block.name, block.field, block.axis, block.start, block.width)
    # An FP32 field can follow an odd number of BF16 elements in a packet.
    if value.storage_offset() % target.element_size():
        value = value.clone()
    target.copy_(value.view(target.dtype).reshape(target.shape))
    if hashlib.sha256(raw(target)).hexdigest() != block.digest:
        raise ReshardError(f"installation failed {block.name}/{block.field}")


def restore(
    old, plan, previous, rank, path, world, tp, executor, boundaries, device, *, gradient_groups
):
    path = Path(path)
    try:
        index, checksum = read_index(path, plan, previous)
        issue = None
    except (OSError, ValueError, TypeError, KeyError, CheckpointError) as exc:
        checksum, issue = None, f"rank {rank}: {exc}"
    held = (
        (rank, old.stage.tp_size, old.stage.tp_rank, list(old.stage.shards))
        if old else (rank, 0, 0, [])
    )
    reports = gather((checksum, issue, held), world)
    failures = [err for _, err, _ in reports if err]
    if failures or len({value for value, _, _ in reports}) != 1:
        raise CheckpointError("; ".join(failures) or "checkpoint indices disagree")

    sources = {"local": 0, "peer": 0, "checkpoint": 0}
    io_s = 0.0
    try:
        new = _replacement(
            old, plan, rank, tp, executor, boundaries, device, gradient_groups, index["effective_tokens"]
        )
        direct, links = rank_work(plan, rank, [r[2] for r in reports], index["blocks"])
        schedule = [(pair, list(packets(links[pair]))) for pair in sorted(links)]
        capacity = max((size for _, batches in schedule for _, size in batches), default=0)
        buffer = torch.empty(capacity, dtype=torch.uint8, device="cpu")
        for source, blocks in direct.items():
            for block in blocks:
                if source == "checkpoint":
                    start = time.monotonic()
                    with (path.parent / block.filename).open("rb") as f:
                        f.seek(block.offset)
                        value = torch.frombuffer(bytearray(f.read(block.size)), dtype=torch.uint8)
                    io_s += time.monotonic() - start
                else:
                    value = _source_bytes(old, block)
                _install(new, block, value)
                sources[source] += 1
    except Exception as exc:
        issue = f"rank {rank}: {exc}"
    issues = [x for x in gather(issue, world) if x]
    if issues:
        raise ReshardError(str(issues))

    # Every endpoint visits a subsequence of the same pair/packet order.
    # Once communication begins, drain it even if packing or verification fails.
    group_rank = {owner: i for i, owner in enumerate(plan.live_ranks)}
    for (donor, target), batches in schedule:
        for batch, size in batches:
            payload = buffer[:size]
            if rank == target:
                dist.recv(payload, src=group_rank[donor], group=world)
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
                dist.send(payload, dst=group_rank[target], group=world)
    issues = [x for x in gather(issue, world) if x]
    if issues:
        raise ReshardError(str(issues))
    if new:
        new.sources = sources
        new.io_s = io_s
    return new, checksum
