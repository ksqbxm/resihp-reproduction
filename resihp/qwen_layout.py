"""Logical Qwen weights and topology-independent transfer tiles."""

import math


def weights(c):
    h, q, k, f = c.model_dim, c.num_heads * c.kv, c.groups * c.kv, c.ffn
    yield "token_embedding.weight", (c.vocab, h), 0
    for i in range(c.num_layers):
        for name, shape, axis in (
            ("attn_norm", (h,), None),
            ("mlp_norm", (h,), None),
            ("attn.q_norm", (c.kv,), None),
            ("attn.k_norm", (c.kv,), None),
            ("attn.q_proj", (q, h), 0),
            ("attn.k_proj", (k, h), 0),
            ("attn.v_proj", (k, h), 0),
            ("attn.out_proj", (h, q), 1),
            ("mlp.gate", (f, h), 0),
            ("mlp.up", (f, h), 0),
            ("mlp.down", (h, f), 1),
        ):
            yield f"layers.{i}.{name}.weight", shape, axis
    yield "final_norm.weight", (h,), None
    yield "lm_head.weight", (c.vocab, h), 0


def owns(name, layers, first, last):
    if name.startswith("layers."):
        return int(name.split(".")[1]) in layers
    return first if name == "token_embedding.weight" else last


def tiles(shape, axis, initial_tp):
    """Keep tile boundaries inside every possible power-of-two TP shard."""
    if axis is None:
        yield 0, shape[0]
        return
    # All allowed layouts for the formal GQA models divide eight. Use one
    # canonical partition so changing the initial layout preserves the weights.
    parts = max(initial_tp, min(8, shape[axis] & -shape[axis]))
    width = shape[axis] // parts
    limit = max(1, (1 << 20) // (math.prod(shape) // shape[axis]))
    for base in range(0, shape[axis], width):
        for start in range(base, base + width, limit):
            yield start, min(limit, base + width - start)


def tile_view(tensor, axis, index, start, width):
    if tensor is None or axis is None:
        return tensor
    length = tensor.shape[axis]
    offset = start - index * length
    return tensor.narrow(axis, offset, width) if 0 <= offset < length else None


def gradient_partitions(plan):
    """Physical owners of each logical gradient slice, in parameter and slice order."""
    c = plan.config
    for name, _, axis in weights(c):
        # The embedding and head follow the first and last layer respectively.
        layer = (
            int(name.split(".")[1])
            if name.startswith("layers.")
            else 0
            if name.startswith("token_embedding.")
            else c.num_layers - 1
        )
        owners = [s.tp_members for s in plan.stages if s.layer_range[0] <= layer < s.layer_range[1]]
        if axis is None:
            yield name, (tuple(sorted(r for replica in owners for r in replica)),)
        else:
            count = max(map(len, owners))
            yield (
                name,
                tuple(
                    tuple(sorted(replica[i * len(replica) // count] for replica in owners))
                    for i in range(count)
                ),
            )
