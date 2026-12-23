"""Immutable, versioned execution plan assembled from the planner primitives.

A plan is a deterministic function of ``(config, step, version, cumulative
failed ranks, previous plan)``. It is rebuilt from scratch on every fail-stop
event; the ``previous`` plan supplies the *old* layout so that layer and state
migrations describe ``previous -> current`` rather than ``initial config ->
current``. Communication ranks, TP shards, and PP owners are read only from the
plan, never inferred from an older layout at run time.

Rank layout convention: ``rank = ((replica * PP + stage) * TP + tp_local)``, so
each ``(replica, stage)`` owns a contiguous block of ``TP`` ranks.
"""

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from typing import Iterable

from .config import TrainConfig
from .memory import RECOVERY_LIMIT_BYTES, STEADY_LIMIT_BYTES, plan_memory
from .planner.dp import DPPlacement, DPStage, DPTopology, InfeasibleDP, assign
from .planner.pp import (
    InfeasiblePP,
    balanced_layers,
    owner_ranges,
    peak_in_flight,
    repartition_pp,
)
from .planner.tp import InfeasibleTP, choose_tp
from .validate import non_negative_int, unique_ranks


#: The persistent training state a migrating logical tensor carries. ``grad`` is
#: deliberately absent: a safe point is reached only after the current iteration's
#: AdamW step has been applied, so the gradients then resident are spent values the
#: next iteration recomputes from scratch. They are in no checkpoint and in no route.
RECOVERED_STATES = ("param", "exp_avg", "exp_avg_sq", "step")
#: State groups that belong to a replica's first / last executable stage rather than
#: to any one layer (plan 3.4), and so are routed as units of their own.
BOUNDARY_GROUPS = ("embedding", "head")
_DONOR_KINDS = frozenset({"prev_owner", "peer_replica", "checkpoint"})
_RESHARD_METHODS = frozenset({"peer_copy", "gather_reshard", "checkpoint_restore"})


@dataclass(frozen=True)
class StagePlan:
    """TP membership and contiguous layer ownership for one active stage."""

    replica_id: int
    stage_id: int
    tp_degree: int
    tp_members: tuple[int, ...]
    layer_range: tuple[int, int]

    @property
    def stage_layers(self) -> int:
        return self.layer_range[1] - self.layer_range[0]


@dataclass(frozen=True)
class StateRoute:
    """How one group of a replica's logical state reaches its new owner ranks.

    The plan's executable recovery instruction, not a description of one:
    :func:`resihp.recovery.recover` reads these routes to decide what this rank must
    fetch, under which source layout, into which target layout. It performs no routing
    decision of its own.

    A route covers one **state group** -- either a single global layer (``layer`` set,
    ``boundary`` empty) or one of :data:`BOUNDARY_GROUPS` (``layer`` ``None``), which
    follow the replica's first / last executable stage rather than any layer.
    ``donor_degree`` / ``target_degree`` are the TP layouts the state is read under and
    written into; ``donor_degree`` is 0 exactly for a checkpoint restore.
    """

    replica_id: int
    layer: int | None
    boundary: str  # "" for a layer route, else one of BOUNDARY_GROUPS
    target_ranks: tuple[int, ...]
    target_degree: int
    donor_kind: str  # prev_owner | peer_replica | checkpoint
    donor_ranks: tuple[int, ...]  # empty only for a checkpoint restore
    donor_degree: int
    reshard: str  # peer_copy | gather_reshard | checkpoint_restore
    states: tuple[str, ...] = RECOVERED_STATES


@dataclass(frozen=True)
class PlanInfeasibleReason:
    code: str
    message: str


class InfeasiblePlan(ValueError):
    """Raised when no executable plan exists for the current failure signature."""

    def __init__(self, reason: PlanInfeasibleReason):
        super().__init__(reason.message)
        self.reason = reason


class PlanInvariantError(ValueError):
    """Raised when an ExecutionPlan violates a locked structural invariant."""


@dataclass(frozen=True)
class ExecutionPlan:
    version: int
    step: int
    config: TrainConfig
    failed_ranks: tuple[int, ...]
    active_ranks: tuple[int, ...]  # ranks assigned to an active stage this plan
    stages: tuple[StagePlan, ...]
    placements: tuple[DPPlacement, ...]
    state_routes: tuple[StateRoute, ...]

    def _canonical(self) -> dict:
        config = self.config
        return {
            "version": self.version,
            "step": self.step,
            "config": {
                "model_dim": config.model_dim,
                "num_layers": config.num_layers,
                "num_heads": config.num_heads,
                "batch_size": config.batch_size,
                "micro_batch_size": config.micro_batch_size,
                "tp": config.tp,
                "pp": config.pp,
                "dp": config.dp,
            },
            "failed_ranks": list(self.failed_ranks),
            "active_ranks": list(self.active_ranks),
            "stages": [
                [s.replica_id, s.stage_id, s.tp_degree, list(s.tp_members), list(s.layer_range)]
                for s in self.stages
            ],
            "placements": [
                [p.micro_batch, p.stage_id, p.replica_id, list(p.executor_ranks)]
                for p in self.placements
            ],
            "state_routes": [
                [
                    r.replica_id,
                    r.layer,
                    r.boundary,
                    list(r.target_ranks),
                    r.target_degree,
                    r.donor_kind,
                    list(r.donor_ranks),
                    r.donor_degree,
                    r.reshard,
                    list(r.states),
                ]
                for r in self.state_routes
            ],
        }

    @property
    def digest(self) -> str:
        """Stable hash over the whole normalized plan, shared by every rank."""
        canonical = json.dumps(self._canonical(), sort_keys=True, separators=(",", ":"))
        return sha256(canonical.encode("utf-8")).hexdigest()

    @property
    def live_ranks(self) -> tuple[int, ...]:
        """All ranks that have not failed (a superset of ``active_ranks``)."""
        return tuple(rank for rank in range(self.config.world_size) if rank not in set(self.failed_ranks))


def _stage_domains(config: TrainConfig) -> dict[int, dict[int, tuple[int, ...]]]:
    domains: dict[int, dict[int, tuple[int, ...]]] = {}
    for replica in range(config.dp):
        for stage in range(config.pp):
            first = (replica * config.pp + stage) * config.tp
            domains.setdefault(replica, {})[stage] = tuple(range(first, first + config.tp))
    return domains


def _old_layout(config: TrainConfig, previous: "ExecutionPlan | None") -> dict[int, dict[int, tuple[tuple[int, ...], tuple[int, int]]]]:
    """Return ``replica -> stage -> (members, layer_range)`` for the old plan.

    With no previous plan the old layout is the pristine initial topology.
    """
    if previous is not None:
        layout: dict[int, dict[int, tuple[tuple[int, ...], tuple[int, int]]]] = {}
        for stage in previous.stages:
            layout.setdefault(stage.replica_id, {})[stage.stage_id] = (stage.tp_members, stage.layer_range)
        return layout

    domains = _stage_domains(config)
    if config.initial_layer_ranges is not None:
        ranges = tuple(tuple(pair) for pair in config.initial_layer_ranges)
    else:
        ranges = owner_ranges(
            tuple(len(stage) for stage in balanced_layers(config.num_layers, config.pp))
        )
    return {
        replica: {stage: (domains[replica][stage], ranges[stage]) for stage in range(config.pp)}
        for replica in range(config.dp)
    }


def _group_owner(
    stage_layout: dict[int, tuple[tuple[int, ...], tuple[int, int]]],
    layer: int | None,
    boundary: str,
) -> tuple[int, ...]:
    """TP members currently owning one state group, layer or boundary alike.

    A boundary group follows the replica's first / last executable stage (plan 3.4); a
    layer follows the stage whose range contains it.
    """
    if boundary:
        ordered = sorted(stage_layout)
        return stage_layout[ordered[0 if boundary == "embedding" else -1]][0]
    for members, layer_range in stage_layout.values():
        if layer_range[0] <= layer < layer_range[1]:
            return members
    raise AssertionError("layer is not owned by any stage in the layout")


def _repartition(old_layers, old_tp, new_tp):
    """``repartition_pp``, with its structured reason carried into the plan's own."""
    try:
        return repartition_pp(old_layers, old_tp, new_tp)
    except InfeasiblePP as error:
        raise InfeasiblePlan(
            PlanInfeasibleReason(error.reason.code, error.reason.message)
        ) from error


def _state_route(
    old_layout: dict[int, dict[int, tuple[tuple[int, ...], tuple[int, int]]]],
    replica: int,
    layer: int | None,
    boundary: str,
    old_members: tuple[int, ...],
    new_members: tuple[int, ...],
    failed_set: set[int],
) -> StateRoute:
    """Pick the donor for one state group: own previous owner, healthy peer, checkpoint.

    Plan 3.3/3.6 fix this order and admit no other: the state is collected from a
    healthy replica whenever one still holds it, and the pre-failure checkpoint is
    consulted only when it survives nowhere. Recovery executes the choice made here.
    """

    def route(kind: str, donors: tuple[int, ...], method: str) -> StateRoute:
        return StateRoute(
            replica_id=replica,
            layer=layer,
            boundary=boundary,
            target_ranks=new_members,
            target_degree=len(new_members),
            donor_kind=kind,
            donor_ranks=donors,
            donor_degree=len(donors),
            reshard=method,
        )

    if all(rank not in failed_set for rank in old_members):
        method = "peer_copy" if len(old_members) == len(new_members) else "gather_reshard"
        return route("prev_owner", old_members, method)
    for peer in sorted(old_layout):
        if peer == replica:
            continue
        peer_members = _group_owner(old_layout[peer], layer, boundary)
        if all(rank not in failed_set for rank in peer_members):
            return route("peer_replica", peer_members, "gather_reshard")
    return route("checkpoint", (), "checkpoint_restore")


def _state_groups(num_layers: int) -> tuple[tuple[int | None, str], ...]:
    """Every routable state group of one replica: each layer, then the two boundaries."""
    return tuple((layer, "") for layer in range(num_layers)) + tuple(
        (None, boundary) for boundary in BOUNDARY_GROUPS
    )


def boundary_hops(plan: "ExecutionPlan") -> tuple[tuple[int, ...], ...]:
    """Sorted union groups of every pipeline hop this plan's assignment creates.

    The pipeline boundaries are read from the assignment, so a hop exists exactly where
    a micro-batch actually moves between two stages. Each hop gets its own process group
    whose ranks are the sorted union of both adjacent stages' full ``executor_ranks``
    (de-duplicated). The scatter/gather boundary transfer scatters the activation into
    ``N = max(TP_send, TP_recv)`` chunks, P2P-sends each chunk between its own
    (sender, receiver) rank pair, and the receiver reconstructs by intra-node
    all-gather; every chunk op for a hop rides this one union group so NCCL's coalesced
    P2P uses a single communicator (see :mod:`resihp.parallel.pp`). Two TP1 stages give
    a two-rank union, identical to the old leader pair, so TP1 hops are unchanged.
    """
    pipelines: dict[int, list[DPPlacement]] = {}
    for placement in plan.placements:
        pipelines.setdefault(placement.micro_batch, []).append(placement)
    hops = set()
    for places in pipelines.values():
        ordered = sorted(places, key=lambda placement: placement.stage_id)
        for upstream, downstream in zip(ordered, ordered[1:]):
            union = set(upstream.executor_ranks) | set(downstream.executor_ranks)
            hops.add(tuple(sorted(union)))
    return tuple(sorted(hops))


def build_plan(
    config: TrainConfig,
    *,
    step: int,
    version: int,
    failed_ranks: Iterable[int] = (),
    previous: "ExecutionPlan | None" = None,
    memory_budget: int | None = None,
    sequence_length: int = 1,
    vocab_size: int | None = None,
) -> ExecutionPlan:
    """Chain TP, PP, and DP planning into one immutable, verified plan.

    Each stage's surviving ranks fix its TP degree/members via ``choose_tp``.
    Chains check memory after repartition and actual microbatch allocation.
    Other workloads retain the historical TP and DP gates. ``repartition_pp`` then
    redistributes contiguous layers for the new degrees relative to the previous
    layout -- a fully dead stage becomes zero layers and its layers move to the
    replica's survivors, so a single dead stage never discards a whole replica.
    ``assign`` finally distributes micro-batches across the surviving replicas.

    ``vocab_size`` is a topology constraint, not only a memory input: the token
    embedding and the LM head are sharded over vocabulary, so a degree that does not
    divide it cannot be built. Pass it and no such degree is ever selected; leave it
    out (as pure planning tests do) and only the dimension constraints apply. A
    ``memory_budget`` requires it either way.

    Peak activation memory is never guessed: each stage's in-flight micro-batch count
    comes from :func:`resihp.planner.pp.peak_in_flight`, replayed from the very 1F1B
    schedule :class:`resihp.parallel.pp.PipelineRuntime` executes.
    """
    step = non_negative_int("step", step)
    version = non_negative_int("version", version)
    if previous is not None and not isinstance(previous, ExecutionPlan):
        raise TypeError("previous must be an ExecutionPlan or None")

    failed = unique_ranks("failed_ranks", failed_ranks)
    if failed and failed[-1] >= config.world_size:
        raise ValueError(f"failed_ranks contains an out-of-range rank: {failed[-1]}")
    failed_set = set(failed)
    if config.chain:
        if previous is not None and not set(previous.failed_ranks) <= failed_set:
            raise PlanInvariantError("failed ranks must grow monotonically")
        # A TP1 stage may shed layers after reconfiguration. Its old layer
        # count cannot be used to reject the new TP degree before PP runs.
        steady_limit = min(n for n in (STEADY_LIMIT_BYTES, config.memory_budget_bytes,
                                       memory_budget) if n is not None)
        memory_budget = None
        sequence_length, vocab_size = config.seq, config.vocab
    micro_batches = config.batch_size // config.micro_batch_size
    domains = _stage_domains(config)
    old_layout = _old_layout(config, previous)

    stages: list[StagePlan] = []
    state_routes: list[StateRoute] = []
    wiped_out: list[tuple[list[int], list[int], list[int]]] = []
    for replica in range(config.dp):
        old_layers = [0] * config.pp
        old_tp = [0] * config.pp
        for stage, (members, layer_range) in old_layout.get(replica, {}).items():
            old_layers[stage] = layer_range[1] - layer_range[0]
            old_tp[stage] = len(members)

        # The old pipeline is the only shape available when TP degrees are chosen --
        # the repartition needs those degrees before it can produce the new one -- so a
        # stage's 1F1B position is taken from it, and the in-flight count from the whole
        # global micro-batch set, an upper bound on any replica's share. Both over-
        # rather than under-state the peak, and the DP gate below re-checks every stage
        # against the layout that is actually published.
        old_active = [stage for stage in range(config.pp) if old_tp[stage] > 0]

        new_members: dict[int, tuple[int, ...]] = {}
        new_tp = [0] * config.pp
        for stage in range(config.pp):
            survivors = tuple(rank for rank in domains[replica][stage] if rank not in failed_set)
            if not survivors:
                continue
            try:
                choice = choose_tp(
                    config,
                    active_ranks=survivors,
                    min_degree=1,
                    first=stage == old_active[0], last=stage == old_active[-1],
                    stage_layers=max(1, old_layers[stage]),
                    micro_batches=micro_batches,
                    sequence_length=sequence_length,
                    vocab_size=vocab_size,
                    memory_budget=memory_budget,
                    in_flight_micro_batches=peak_in_flight(
                        micro_batches,
                        stage_index=old_active.index(stage),
                        num_stages=len(old_active),
                    ),
                )
            except InfeasibleTP as error:
                raise InfeasiblePlan(
                    PlanInfeasibleReason(error.reason.code, error.reason.message)
                ) from error
            new_members[stage] = choice.members
            new_tp[stage] = choice.degree

        if not any(new_tp):
            if config.chain:
                raise InfeasiblePlan(PlanInfeasibleReason(
                    "no_executable_pp", f"replica {replica} has no surviving TP pool"
                ))
            # Every stage of this replica lost all its ranks. Other replicas may still
            # carry the run, so remember the input rather than deciding here -- but
            # only from a replica that still had a pipeline, since one emptied by an
            # earlier event holds no layers and says nothing about this one.
            if any(old_tp):
                wiped_out.append((old_layers, old_tp, new_tp))
            continue

        pp_plan = _repartition(old_layers, old_tp, new_tp)

        for stage in range(config.pp):
            layer_range = pp_plan.layer_ranges[stage]
            if layer_range is None:
                continue
            members = new_members[stage]
            stages.append(StagePlan(replica, stage, new_tp[stage], members, layer_range))

        new_stage_layout = {
            stage: (new_members[stage], pp_plan.layer_ranges[stage])
            for stage in range(config.pp)
            if pp_plan.layer_ranges[stage] is not None
        }
        # A state group needs a route exactly when the TP members owning it change.
        # Different stages hold disjoint rank domains, so that single test covers a
        # layer moving stage, a stage changing degree, a rank changing seat within its
        # stage, and a boundary tensor following a new first / last executable stage.
        # It is deliberately *stage*-granular, not per-rank: when one member of a group
        # is replaced, every member re-acquires it, including one whose own shard index
        # never moved. That is a superset of the strictly necessary set and it is the
        # cheaper one to be right about -- recovery gathers once per source layout
        # whatever the layout holds, so the extra names cost local reconstruction and no
        # transfer, while narrowing them would need a second seat-tracking rule here.
        for layer, boundary in _state_groups(config.num_layers):
            old_members = _group_owner(old_layout[replica], layer, boundary)
            new_owner = _group_owner(new_stage_layout, layer, boundary)
            if old_members != new_owner:
                state_routes.append(
                    _state_route(
                        old_layout, replica, layer, boundary, old_members, new_owner, failed_set
                    )
                )

    if not stages:
        # No replica survived, so there is no pipeline left to lay out. That is the PP
        # planner's own condition, so ask it rather than inventing a second name: with
        # every stage at zero capacity it always raises ``no_executable_pp``. There is
        # always something to ask about, because the previous plan had at least one
        # replica with a pipeline and it either survives here or was just recorded.
        _repartition(*wiped_out[0])

    # The DP allocator takes the minimum stage capacity in each pipeline.
    # For chains, every stage carries the same measured-model replica weight.
    capacities = {}
    if config.chain:
        from .chain_capacity import replica_capacities
        capacities = replica_capacities(stages, config)
    topology = DPTopology(
        config=config,
        stages=tuple(
            DPStage(s.replica_id, s.stage_id, s.tp_members, s.stage_layers,
                    s.tp_degree, capacities.get(s.replica_id))
            for s in stages
        ),
        micro_batches=micro_batches,
        sequence_length=sequence_length,
        vocab_size=1 if vocab_size is None else vocab_size,
        memory_budget=memory_budget,
    )
    try:
        assignment = assign(step, failed, topology)
    except InfeasibleDP as error:
        raise InfeasiblePlan(
            PlanInfeasibleReason(error.reason.code, error.reason.message)
        ) from error
    if config.chain and len(assignment.micro_batches_per_replica) != config.dp:
        raise InfeasiblePlan(PlanInfeasibleReason(
            "no_feasible_dp_target", "every chain replica must receive microbatches"
        ))

    active_ranks = tuple(sorted({rank for stage in stages for rank in stage.tp_members}))
    plan = ExecutionPlan(
        version=version,
        step=step,
        config=config,
        failed_ranks=failed,
        active_ranks=active_ranks,
        stages=tuple(stages),
        placements=assignment.placements,
        state_routes=tuple(replace(r, states=(*r.states, "master")) for r in state_routes)
        if config.model_family == "qwen3" else tuple(state_routes),
    )
    assert_invariants(plan, previous=previous)
    if config.chain:
        for rank, usage in plan_memory(plan, previous).items():
            for phase, required, limit in (
                ("steady", usage.steady_bytes, steady_limit),
                ("recovery", usage.recovery_bytes, RECOVERY_LIMIT_BYTES),
            ):
                if required > limit:
                    raise InfeasiblePlan(PlanInfeasibleReason(
                        "no_feasible_dp_target",
                        f"rank {rank} {phase} memory {required} exceeds {limit} bytes",
                    ))
    return plan


def assert_invariants(plan: ExecutionPlan, previous: ExecutionPlan | None = None) -> None:
    """Assert every locked structural invariant (plan §4.B) for one plan.

    ``active_ranks`` are the ranks assigned to an active stage in this plan. When
    ``previous`` is given, also assert the cross-plan invariants: the version strictly
    increases and failures accumulate, which together with the single-plan check that
    active and failed ranks never overlap is exactly "a failed rank never re-enters
    the training path".
    """
    config = plan.config
    pp = config.pp
    micro_batches = config.batch_size // config.micro_batch_size

    active = set(plan.active_ranks)
    failed = set(plan.failed_ranks)
    if len(plan.active_ranks) != len(active):
        raise PlanInvariantError("active_ranks contains duplicate ranks")
    if active & failed:
        raise PlanInvariantError("active and failed ranks overlap")

    assigned = [rank for stage in plan.stages for rank in stage.tp_members]
    if len(assigned) != len(set(assigned)):
        raise PlanInvariantError("a rank is assigned to multiple stages")
    if set(assigned) != active:
        raise PlanInvariantError("assigned ranks do not match active ranks")

    stages_by_replica: dict[int, list[StagePlan]] = {}
    active_stage_ids: dict[int, set[int]] = {}
    for stage in plan.stages:
        if stage.tp_degree != len(stage.tp_members):
            raise PlanInvariantError("stage tp_degree does not match its member count")
        stages_by_replica.setdefault(stage.replica_id, []).append(stage)
        active_stage_ids.setdefault(stage.replica_id, set()).add(stage.stage_id)
    for replica, replica_stages in stages_by_replica.items():
        cursor = 0
        for stage in sorted(replica_stages, key=lambda s: s.stage_id):
            if stage.stage_layers < 1 or stage.layer_range != (cursor, cursor + stage.stage_layers):
                raise PlanInvariantError(f"replica {replica} layer ranges are not contiguous")
            cursor = stage.layer_range[1]
        if cursor != config.num_layers:
            raise PlanInvariantError(f"replica {replica} layers do not cover the model")

    members_by_key = {(s.replica_id, s.stage_id): s.tp_members for s in plan.stages}
    if config.chain:
        # Standbys may enter only their original physical TP pool. A failed
        # stage has no capacity; its layers move to the other live stages.
        for replica, domains in _stage_domains(config).items():
            for stage, domain in domains.items():
                pool = tuple(r for r in domain if r not in failed)
                degree = 1 << (len(pool).bit_length() - 1) if pool else 0
                if members_by_key.get((replica, stage), ()) != pool[:degree]:
                    raise PlanInvariantError("stage membership differs from original TP pool")
    placements_by_mb: dict[int, list[DPPlacement]] = {}
    for placement in plan.placements:
        if members_by_key.get((placement.replica_id, placement.stage_id)) != placement.executor_ranks:
            raise PlanInvariantError("a placement executor does not match its stage TP members")
        placements_by_mb.setdefault(placement.micro_batch, []).append(placement)
    if set(placements_by_mb) != set(range(micro_batches)):
        raise PlanInvariantError("micro-batch coverage is incomplete")
    for micro_batch, places in placements_by_mb.items():
        replicas = {placement.replica_id for placement in places}
        if len(replicas) != 1:
            raise PlanInvariantError(f"micro-batch {micro_batch} is split across replicas")
        replica = replicas.pop()
        ran = [placement.stage_id for placement in places]
        if len(ran) != len(set(ran)):
            raise PlanInvariantError(f"micro-batch {micro_batch} runs a stage more than once")
        if set(ran) != active_stage_ids[replica]:
            raise PlanInvariantError(f"micro-batch {micro_batch} does not run its replica's stages exactly once")

    routed = set()
    for route in plan.state_routes:
        if route.donor_kind not in _DONOR_KINDS or route.reshard not in _RESHARD_METHODS:
            raise PlanInvariantError("state route has an unknown donor kind or reshard method")
        if (route.layer is None) == (route.boundary == ""):
            raise PlanInvariantError("state route must name exactly one layer or boundary")
        if route.boundary not in ("",) + BOUNDARY_GROUPS:
            raise PlanInvariantError("state route names an unknown boundary group")
        if (route.replica_id, route.layer, route.boundary) in routed:
            raise PlanInvariantError("a state group is routed more than once")
        routed.add((route.replica_id, route.layer, route.boundary))
        if not route.target_ranks or set(route.target_ranks) - active:
            raise PlanInvariantError("state route target ranks are empty or not active")
        if route.target_degree != len(route.target_ranks):
            raise PlanInvariantError("state route target degree does not match its target ranks")
        if route.donor_degree != len(route.donor_ranks):
            raise PlanInvariantError("state route donor degree does not match its donor ranks")
        if not route.states:
            raise PlanInvariantError("state route migrates no state")
        if "grad" in route.states:
            raise PlanInvariantError("gradients are not persistent state and are never routed")
        if route.donor_kind == "checkpoint":
            if route.donor_ranks or route.reshard != "checkpoint_restore":
                raise PlanInvariantError("checkpoint route must have no donor ranks")
        elif not route.donor_ranks or set(route.donor_ranks) & failed:
            raise PlanInvariantError("state route donor ranks are empty or failed")

    if previous is not None:
        if plan.version <= previous.version:
            raise PlanInvariantError("plan version must strictly increase")
        # Fail-stop's cross-plan guarantee is that a *failed* rank never returns to
        # the training path. This check plus the ``active & failed`` one above carry
        # it between them: failures accumulate, and no accumulated failure is active.
        # It is deliberately not "the active set only ever shrinks" -- a healthy rank
        # the previous plan left idle (``choose_tp`` takes the largest power-of-two
        # prefix of a stage's survivors, so it can leave one out) is a resource a later
        # plan may legitimately pick up again, which is not a resurrection.
        if not set(previous.failed_ranks) <= failed:
            raise PlanInvariantError("failed ranks must grow monotonically")
