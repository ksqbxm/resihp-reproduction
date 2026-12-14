"""Analytical memory budget used by all planning decisions.

The single calculator: the TP ``k_min`` search (:mod:`resihp.planner.tp`) and the DP
``MemoryFeasible`` gate (:mod:`resihp.planner.dp`) both call :func:`memory_feasible`,
and there is no second formula anywhere. ``in_flight_micro_batches`` has no default on
purpose -- a silent ``1`` would under-count the activation peak of every stage the 1F1B
schedule warms up; callers derive it from :func:`resihp.planner.pp.peak_in_flight`.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass

from .config import TrainConfig
from .validate import positive_int


_BYTES_PER_FP32 = 4
STEADY_LIMIT_BYTES = 306 * (1 << 30) // 10
RECOVERY_LIMIT_BYTES = 6298 * (1 << 30) // 100


def qwen_memory_budget(capacity_bytes: int, prealloc_gib: int, ceiling: int | None = None) -> int:
    """SOFT fa70f21, nonuniform_recovery_engine._recovery_hbm_bytes_per_gpu.

    The preallocation setting caps the planner's 70% hardware budget in GiB.
    """
    budget = capacity_bytes * 7 // 10
    if prealloc_gib > 0:
        budget = min(budget, prealloc_gib << 30)
    return min(budget, ceiling) if ceiling is not None else budget


def common_device_runtime(devices, image):
    """Match runtime identities, retaining the smallest observed card capacity."""
    if not devices or not all(isinstance(d, dict) for d in devices):
        raise ValueError("missing device runtime")
    capacities = [d.get("memory_bytes") for d in devices]
    if not all(type(n) is int and n > 0 for n in capacities):
        raise ValueError("invalid physical memory capacity")
    runtime = dict(devices[0], memory_bytes=min(capacities))
    if (runtime.get("image") != image
            or not all(runtime.get(k) for k in ("torch", "hip", "device_name"))
            or any(dict(d, memory_bytes=runtime["memory_bytes"]) != runtime for d in devices)):
        raise ValueError("inconsistent DCU runtime")
    return runtime


@dataclass(frozen=True)
class MemoryBreakdown:
    sharded_parameters: int
    boundary_parameters: int
    gradients: int
    adam_exp_avg: int
    adam_exp_avg_sq: int
    activation: int
    master: int = 0
    communication: int = 0
    recovery: int = 0

    @property
    def state_bytes(self) -> int:
        """Live weights, master and Adam moments after the optimizer clears gradients."""
        return (self.sharded_parameters + self.boundary_parameters + self.master
                + self.adam_exp_avg + self.adam_exp_avg_sq)

    @property
    def total(self) -> int:
        return self.state_bytes + self.gradients + self.activation + self.communication + self.recovery


@dataclass(frozen=True)
class RankMemory:
    steady_bytes: int
    old_state_bytes: int
    new_state_bytes: int
    scratch_bytes: int
    recovery_bytes: int


def _layout_memory(plan) -> dict[int, MemoryBreakdown]:
    from .planner.pp import peak_in_flight

    c = plan.config
    counts = Counter((p.replica_id, p.stage_id) for p in plan.placements)
    pipelines = defaultdict(list)
    for stage in plan.stages:
        pipelines[stage.replica_id].append(stage)
    result = {}
    for replica, pipeline in pipelines.items():
        for index, stage in enumerate(sorted(pipeline, key=lambda s: s.stage_id)):
            count = counts[replica, stage.stage_id]
            estimate = estimate_memory(
                c, tp_degree=stage.tp_degree, stage_layers=stage.stage_layers,
                micro_batches=count, sequence_length=c.seq, vocab_size=c.vocab,
                in_flight_micro_batches=peak_in_flight(
                    count, stage_index=index, num_stages=len(pipeline)
                ),
                first=index == 0, last=index == len(pipeline) - 1,
            )
            for rank in stage.tp_members:
                result[rank] = estimate
    return result


def plan_memory(plan, previous=None) -> dict[int, RankMemory]:
    """Per-survivor tensor budget for training and peer recovery.

    Qwen builds a complete replacement even on unchanged stages. During copying
    both generations coexist with one packet and at most two 4 MiB tile copies
    (contiguous source and alignment fix). Idle ranks own no state for that
    generation. Allocator fragmentation and RCCL workspaces require device checks.
    """
    from .qwen_transfer import PACKET_BYTES

    restoring = previous is not None and previous is not plan
    old = _layout_memory(previous) if restoring else {}
    new = _layout_memory(plan)
    result = {}
    for rank in plan.live_ranks:
        steady = new[rank].total if rank in new else 0
        before = old[rank].state_bytes if rank in old else 0
        after = new[rank].state_bytes if rank in new else 0
        scratch = PACKET_BYTES + (8 << 20) if restoring and (before or after) else 0
        recovery = before + after + scratch if restoring else 0
        result[rank] = RankMemory(steady, before, after, scratch, recovery)
    return result


def estimate_memory(
    config: TrainConfig,
    *,
    tp_degree: int,
    stage_layers: int,
    micro_batches: int,
    sequence_length: int,
    vocab_size: int,
    in_flight_micro_batches: int,
    first: bool = True,
    last: bool = True,
) -> MemoryBreakdown:
    """Return the resident FP32 bytes for one stage and TP rank.

    Every Transformer weight is sharded over TP. Per section 3.3 the embedding
    and LM head use the same fixed TP shard layout as ordinary layers, so their
    ``boundary_parameters`` term is divided by ``tp_degree`` just like the rest.
    The activation estimate follows section 3.5: only micro-batches still
    awaiting backward count toward the peak. TP-sharded attention/MLP
    intermediates are divided by ``tp_degree``; the layer input/output after
    TP all-reduce is complete on every rank and is therefore not divided. That
    boundary activation is counted for a single layer rather than expanded over
    ``stage_layers``, so the activation figure is a lower-bound estimate.
    """
    for name, value in (
        ("tp_degree", tp_degree),
        ("stage_layers", stage_layers),
        ("micro_batches", micro_batches),
        ("sequence_length", sequence_length),
        ("vocab_size", vocab_size),
        ("in_flight_micro_batches", in_flight_micro_batches),
    ):
        positive_int(name, value)
    if in_flight_micro_batches > micro_batches:
        raise ValueError("in_flight_micro_batches cannot exceed micro_batches")
    if config.model_dim % tp_degree or config.num_heads % tp_degree:
        raise ValueError("tp_degree must divide model_dim and num_heads")

    if config.model_family == "qwen3":
        from math import prod
        from .qwen_layout import weights
        # Count embedding and output weights only on their owning stages.
        layer = boundary = 0
        for name, shape, axis in weights(config):
            count = prod(shape) // (1 if axis is None else tp_degree)
            if name.startswith("layers.0."):
                layer += stage_layers * count
            elif (first and name == "token_embedding.weight") or (last and name in ("final_norm.weight", "lm_head.weight")):
                boundary += count
        b = 2 if config.dtype == "bfloat16" else 4
        persistent = 4 * (layer + boundary)
        tokens = config.micro_batch_size * sequence_length
        score = tokens * sequence_length * config.num_heads // tp_degree
        saved = tokens * (4*config.model_dim + (3*config.ffn + 2*config.kv*
                         (config.num_heads + config.groups))//tp_degree) * b
        live = stage_layers * in_flight_micro_batches
        activations = (live * tokens * config.model_dim * b + saved + score * (4+b)
                       if config.recompute else live * (saved + score * (4+b)))
        if last:
            activations += in_flight_micro_batches * tokens * vocab_size * (4+b)
        return MemoryBreakdown(layer*b, boundary*b, persistent, persistent, persistent,
                               activations, persistent, 4*(1<<20)+tokens*config.model_dim*b,
                               4*(1<<20))

    # Per Transformer layer: Q/K/V/O and two MLP matrices, plus two LayerNorms.
    layer_parameters = 12 * config.model_dim**2 + 4 * config.model_dim
    sharded_parameters = stage_layers * layer_parameters * _BYTES_PER_FP32 // tp_degree
    # Section 3.3: embedding/LM head share one fixed TP shard layout, so this
    # boundary term is divided by tp_degree exactly like the per-layer weights.
    boundary_parameters = 2 * vocab_size * config.model_dim * _BYTES_PER_FP32 // tp_degree
    gradients = sharded_parameters + boundary_parameters
    adam_exp_avg = gradients
    adam_exp_avg_sq = gradients

    # Section 3.5 requires retaining activations until their matching backward.
    # Only in-flight micro-batches contribute. Internal attention/MLP tensors
    # are TP-sharded, while the all-reduced layer boundary is complete per rank.
    # This counts one layer's boundary activation, not stage_layers of them, so
    # the result is a deliberate lower bound on the true activation peak.
    tokens = in_flight_micro_batches * config.micro_batch_size * sequence_length
    sharded_activation = tokens * config.model_dim * _BYTES_PER_FP32 // tp_degree
    replicated_boundary_activation = tokens * config.model_dim * _BYTES_PER_FP32
    activation = sharded_activation + replicated_boundary_activation
    return MemoryBreakdown(
        sharded_parameters=sharded_parameters,
        boundary_parameters=boundary_parameters,
        gradients=gradients,
        adam_exp_avg=adam_exp_avg,
        adam_exp_avg_sq=adam_exp_avg_sq,
        activation=activation,
    )


def memory_feasible(
    config: TrainConfig,
    *,
    tp_degree: int,
    stage_layers: int,
    micro_batches: int,
    sequence_length: int,
    vocab_size: int,
    memory_budget: int,
    in_flight_micro_batches: int,
    first: bool = True,
    last: bool = True,
) -> bool:
    positive_int("memory_budget", memory_budget)
    return estimate_memory(
        config,
        tp_degree=tp_degree,
        stage_layers=stage_layers,
        micro_batches=micro_batches,
        sequence_length=sequence_length,
        vocab_size=vocab_size,
        in_flight_micro_batches=in_flight_micro_batches, first=first, last=last,
    ).total <= memory_budget
