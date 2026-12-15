"""A rank-local Qwen3 pipeline stage and its mixed-precision update."""

from collections import Counter
import hashlib
import math

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .parallel.tp import _CopyToRegion, _GatherLastDim, _ReduceFromRegion
from .qwen_layout import gradient_partitions, owns, tiles, tile_view, weights


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:8], "little")


class QwenStage(nn.Module):
    def __init__(
        self, config, layers, first, last, group, device, *, initialize=True, single=False
    ):
        super().__init__()
        self.config, self.group = config, group
        self.tp_size = 1 if single else dist.get_world_size(group)
        self.tp_rank = 0 if single else dist.get_rank(group)
        self.layer_ids, self.is_first, self.is_last = tuple(layers), first, last
        self.dim, self.sequence_length, self.vocab_size = config.model_dim, config.seq, config.vocab
        self.shards = {}
        self.sample = 0
        for name, shape, axis in weights(config):
            if not owns(name, self.layer_ids, first, last):
                continue
            local = list(shape)
            if axis is not None:
                local[axis] //= self.tp_size
            p = nn.Parameter(torch.empty(local, dtype=getattr(torch, config.dtype), device=device))
            self.register_parameter(name.replace(".", "__"), p)
            self.shards[name] = p, axis
            if initialize:
                with torch.no_grad():
                    for start, width in tiles(shape, axis, config.tp):
                        view = tile_view(p, axis, self.tp_rank, start, width)
                        if view is None:
                            continue
                        if axis is None:
                            view.fill_(1)
                        else:
                            gen = torch.Generator().manual_seed(seed_for(config.seed, name, start))
                            std = 0.02
                            if config.scaled_init and ("out_proj" in name or ".down." in name):
                                std /= math.sqrt(2 * config.num_layers)
                            view.copy_(torch.randn(view.shape, generator=gen).mul_(std))

    def local_shards(self):
        return self.shards

    def forward(self, *, tokens=None, hidden=None):
        c = self.config

        def w(name):
            return self.shards[name + ".weight"][0]

        def copy(x):
            return _CopyToRegion.apply(x, self.group) if self.tp_size > 1 else x

        def reduce(x):
            return _ReduceFromRegion.apply(x, self.group) if self.tp_size > 1 else x

        def norm(x, weight):
            y = x.float()
            return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + c.rms_eps)).to(
                x.dtype
            ) * weight

        sample = self.sample  # Stays fixed for delayed PP backward/recomputation.

        def drop(x, gid, role, shard=0):
            if not self.training or not c.dropout:
                return x
            gen = torch.Generator(device=x.device).manual_seed(
                seed_for(c.seed, sample, gid, role, shard)
            )
            mask = torch.rand(x.shape, device=x.device, generator=gen) >= c.dropout
            return x * mask / (1 - c.dropout)

        if self.is_first:
            width = c.vocab // self.tp_size
            ids = tokens - self.tp_rank * width
            x = reduce(
                F.embedding(ids.clamp(0, width - 1), w("token_embedding")).masked_fill(
                    ((ids < 0) | (ids >= width)).unsqueeze(-1), 0
                )
            )
            x = drop(x, -1, "embedding")
        else:
            x = hidden
        positions = torch.arange(x.shape[1], device=x.device).float()
        angles = torch.outer(
            positions, 1000000 ** (-torch.arange(0, c.kv, 2, device=x.device).float() / c.kv)
        )
        cos, sin = (v.repeat(1, 2).to(x.dtype) for v in (angles.cos(), angles.sin()))

        def rotate(t):
            a, b = t.chunk(2, -1)
            return t * cos + torch.cat((-b, a), -1) * sin

        def block(x, gid):
            prefix = f"layers.{gid}."
            a = copy(norm(x, w(prefix + "attn_norm")))
            q, k, v = (
                F.linear(a, w(prefix + "attn." + key + "_proj"))
                .view(*a.shape[:2], -1, c.kv)
                .transpose(1, 2)
                for key in ("q", "k", "v")
            )
            q = rotate(norm(q, w(prefix + "attn.q_norm")))
            k = rotate(norm(k, w(prefix + "attn.k_norm")))

            def core(q, k, v):
                copies = c.num_heads // c.groups
                logits = (q @ k.repeat_interleave(copies, 1).transpose(-2, -1)) / math.sqrt(c.kv)
                mask = torch.ones((q.size(2), k.size(2)), device=q.device, dtype=torch.bool).triu(1)
                prob = logits.float().masked_fill(mask, -torch.inf).softmax(-1).to(q.dtype)
                values = v.repeat_interleave(copies, 1)
                if self.training and c.dropout:
                    gen = torch.Generator(device=q.device).manual_seed(
                        seed_for(c.seed, sample, gid, "attn", self.tp_rank)
                    )
                    prob = (
                        prob
                        * (torch.rand(prob.shape, generator=gen, device=q.device) >= c.dropout)
                        / (1 - c.dropout)
                    )
                return prob @ values

            out = core(q, k, v)
            out = out.transpose(1, 2).reshape(*x.shape[:2], -1)
            x = x + drop(reduce(F.linear(out, w(prefix + "attn.out_proj"))), gid, "residual1")
            a = copy(norm(x, w(prefix + "mlp_norm")))
            out = F.silu(F.linear(a, w(prefix + "mlp.gate"))) * F.linear(a, w(prefix + "mlp.up"))
            return x + drop(reduce(F.linear(out, w(prefix + "mlp.down"))), gid, "residual2")

        for gid in self.layer_ids:
            x = checkpoint(block, x, gid, use_reentrant=False) if c.recompute and self.training else block(x, gid)
        if self.is_last:
            logits = F.linear(copy(norm(x, w("final_norm"))), w("lm_head"))
            return _GatherLastDim.apply(logits, self.group, self.tp_rank, self.tp_size)
        return x


class QwenUpdate:
    """FP32 gradients, master weights and Adam moments, with global clipping."""

    def __init__(self, stage, group, plan, rank, gradient_groups):
        self.stage, self.group = stage, group
        # Only this rank's slices enter its update. All ranks share the same
        # parameter order even when stages use different TP degrees.
        self.reductions = {}
        for name, parts in gradient_partitions(plan):
            if name in stage.shards:
                shares = Counter(r for owners in parts for r in owners)
                self.reductions[name] = [
                    (
                        gradient_groups[owners] if len(owners) > 1 else None,
                        rank == owners[0],
                        stage.shards[name][1] == 1 and any(shares[r] > 1 for r in owners),
                    )
                    for owners in parts
                    if rank in owners
                ]
        self.master, self.grad = {}, {}
        groups = [[], []]
        for name, (p, _) in stage.shards.items():
            m = nn.Parameter(p.detach().float().clone())
            self.master[name] = m
            groups[int(p.ndim == 1)].append(m)

            # Capture only the accumulator. A hook retaining the optimizer
            # would keep the entire old device generation alive after migration.
            def accumulate(param, key=name, gradients=self.grad):
                if key in gradients:
                    gradients[key].add_(param.grad)
                else:
                    gradients[key] = param.grad.detach().float().clone()
                param.grad = None

            p.register_post_accumulate_grad_hook(accumulate)
        self.adam = torch.optim.AdamW(
            [dict(params=groups[0], weight_decay=0.01), dict(params=groups[1], weight_decay=0.0)],
            lr=1e-5,
            betas=(0.9, 0.999),
            eps=1e-8,
            foreach=False,
        )
        self.completed = 0

    def zero_grad(self, **kwargs):
        self.adam.zero_grad(set_to_none=True)
        self.grad.clear()

    def next_learning_rate(self):
        c = self.stage.config
        decay_iters = c.lr_decay_iters or c.iterations
        return 1e-6 + 0.5 * 9e-6 * (1 + math.cos(math.radians(180 * self.completed / decay_iters)))

    @torch.no_grad()
    def step(self):
        s = self.stage
        device = next(s.parameters()).device
        norm2 = torch.zeros((), device=device)
        for name, p in self.master.items():
            grad = self.grad.pop(name, None)
            p.grad = grad if grad is not None else torch.zeros_like(p)
            axis = s.shards[name][1]
            reductions = self.reductions[name]
            if axis is None:
                # Q/K normalization sees a different set of heads on each TP
                # rank. Other norm gradients are already replicated by TP.
                if s.tp_rank and not name.endswith(("attn.q_norm.weight", "attn.k_norm.weight")):
                    p.grad.zero_()
                slices = (p.grad,)
            else:
                slices = p.grad.chunk(len(reductions), dim=axis)
            for part, (group, count_norm, strided) in zip(slices, reductions):
                # In a heterogeneous column shard, every owner issues identical
                # row chunks. Only the wider owner's view needs packing (<=4 MiB).
                blocks = part.split(max(1, (1 << 20) // part.size(1))) if strided else (part,)
                for block in blocks:
                    buf = block.contiguous()
                    if group is not None:
                        dist.all_reduce(buf, group=group)
                        block.copy_(buf)
                    if count_norm:
                        norm2 += torch.linalg.vector_norm(buf).square()
        dist.all_reduce(norm2, group=self.group)
        if not torch.isfinite(norm2):
            raise FloatingPointError("non-finite gradient norm")
        scale = (1 / (norm2.sqrt() + 1e-6)).clamp(max=1)
        for p in self.master.values():
            p.grad.mul_(scale)
        lr = self.next_learning_rate()
        for group in self.adam.param_groups:
            group["lr"] = lr
        self.adam.step()
        for name, p in self.master.items():
            s.shards[name][0].copy_(p)
        self.completed += 1
        self.zero_grad()
