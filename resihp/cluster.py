"""Multi-node control plane: one agent per node, one controller for the whole run.

:mod:`resihp.launch` is the single-host entrypoint: it is the parent of every rank, so
``Popen.poll`` is all it needs to know who is still running. Across nodes that parent
relationship is gone -- a controller on node 0 cannot wait on a process living on
node 7 -- and that is the *only* thing multi-node breaks. Everything else already
works unchanged, because the run's control plane was never a pipe between a parent and
its children: it is the supervisor's ``TCPStore``, which every rank already reaches
over the network by ``RESIHP_STORE_HOST`` / ``RESIHP_STORE_PORT``
(:mod:`resihp.membership`).

So this module adds exactly one hop and no second protocol:

* an **agent** runs on each node. It spawns that node's share of the ranks, is their
  parent, and publishes each one's exit status into the same store the run already
  uses -- which is the one channel a dead rank cannot block, and now also the one
  channel a remote rank cannot block.
* a **controller** runs on node 0 (a compute node -- the login node has no container
  runtime and must not host the run). It hosts the store, holds the process table, and
  is not a rank: no process group, no collective, no GPU.
* :class:`RemoteProcess` is what the two have in common. It answers ``poll`` exactly as
  ``Popen`` does, so :class:`resihp.membership.Supervisor` -- the run's liveness
  authority, its boundary rendezvous, and its consistent-stop bookkeeping -- is reused
  without a single change.

**Ranks are laid out node-major**: ``rank = node_id * ranks_per_node + local_rank``.
That is not cosmetic. :mod:`resihp.plan` lays a plan out as
``rank = ((replica * PP + stage) * TP + tp_local)``, so each ``(replica, stage)`` owns a
contiguous block of ``TP`` ranks; node-major placement therefore keeps every TP group
inside one node (where its ``all_reduce`` is a local interconnect hop) and spends the
fabric only on pipeline boundaries, which is where the scatter/gather transfer wants it.

**Device binding is local.** Each worker is handed ``LOCAL_RANK`` in ``[0,
ranks_per_node)`` and ``resihp.train._select_device`` binds that index. A global rank is
never a device index: on an eight-card node rank 8 has no card 8.

Usage, one task per node (see ``scripts/launch_dcu.sh``)::

    python3 -m resihp.cluster controller --config ... --failures ... \
        --host $HEAD_IP --rendezvous-dir $NEW_ATTEMPT_DIR
    python3 -m resihp.cluster agent --config ... --failures ... \
        --host $HEAD_IP --rendezvous-dir $NEW_ATTEMPT_DIR --node-id $SLURM_NODEID --ranks-per-node 8 \
        --log-dir $RUN_DIR/logs
"""

import argparse
import errno
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import membership, rendezvous
from .config import load_config
from .launch import DEFAULT_TIMEOUT, cleanup_children, summarize, terminate
from .membership import Supervisor


#: Where an agent publishes what the operating system told it about one of its children,
#: and where the controller asks for a stuck run to be torn down. Both are plain store
#: keys, under names no process group uses, so neither can be blocked by a dead rank.
EXIT_KEY = "agent/{rank}/exit"
KILL_KEY = "agent/{rank}/kill"


class RemoteProcess:
    """One rank running under another node's agent, as the process table sees it.

    :meth:`poll` answers what ``Popen.poll`` answers -- ``None`` while the process is
    running, its exit status once it is gone -- which is the whole interface
    :meth:`resihp.membership.Supervisor._reap` asks of a child. The status is still the
    operating system's verdict, just carried one hop: the agent is the real parent and
    reports only what waiting on the process told it, so a live rank still cannot be
    declared dead and a dead one is still noticed within a poll interval.

    The status is cached once read. A store key is write-once here, so re-reading it
    would cost a round trip per poll per rank -- at sixty-four ranks, every poll.

    There is deliberately no ``pid``. A remote pid means nothing on this host, and one
    that happened to match a local process could be signalled by mistake; the controller
    asks the owning agent to do the killing instead (:meth:`kill`).
    """

    def __init__(self, store, rank: int):
        self.store = store
        self.rank = int(rank)
        self._code: int | None = None

    def poll(self) -> int | None:
        if self._code is None:
            key = EXIT_KEY.format(rank=self.rank)
            if self.store.check([key]):
                self._code = int(self.store.get(key).decode())
        return self._code

    def kill(self) -> None:
        """Ask this rank's agent to kill it. Not part of the failure model."""
        self.store.set(KILL_KEY.format(rank=self.rank), "1")


# --- the per-node agent -------------------------------------------------------------


def node_ranks(node_id: int, ranks_per_node: int, world_size: int) -> list[int]:
    """The plan ranks this node owns, node-major and contiguous.

    The last node is short when ``world_size`` is not a multiple of ``ranks_per_node``;
    a node past the end owns nothing, which is a configuration error the caller reports
    rather than a state this returns silently.
    """
    first = node_id * ranks_per_node
    return [rank for rank in range(first, first + ranks_per_node) if rank < world_size]


def agent(
    *,
    host: str,
    port: int,
    node_id: int,
    ranks_per_node: int,
    config_path: Path,
    failures_path: Path,
    log_dir: Path,
) -> dict[int, int]:
    """Spawn this node's ranks, be their parent, publish what happens to them.

    Each worker's output goes to its own file rather than to a shared stream: sixty-four
    ranks writing one pipe interleave, and the acceptance records have to stay parseable
    after the run. A killed rank simply stops writing, which is exactly the account its
    file should give.
    """
    world_size = load_config(config_path, failures_path).train.world_size
    ranks = node_ranks(node_id, ranks_per_node, world_size)
    if not ranks:
        raise SystemExit(
            f"node {node_id} owns no rank of a {world_size}-rank run "
            f"at {ranks_per_node} ranks per node"
        )

    store = membership.connect(host, port)
    log_dir = Path(log_dir)
    chain = os.environ.get("RESIHP_CHAIN_RUN")
    if not chain:
        log_dir.mkdir(parents=True, exist_ok=True)

    children: dict[int, subprocess.Popen] = {}
    try:
        for rank in ranks:
            cache_env = {}
            if chain or os.environ.get("RESIHP_RUN_DIR"):
                cache_env = {"TRITON_CACHE_DIR": f"/tmp/resihp-rank-{rank}/triton",
                             "TORCHINDUCTOR_CACHE_DIR": f"/tmp/resihp-rank-{rank}/inductor"}
            with (log_dir / f"rank_{rank}.out").open("w", encoding="utf-8") as stream:
                children[rank] = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "resihp.train",
                        "--config",
                        str(config_path),
                        "--failures",
                        str(failures_path),
                    ],
                    env={
                        **os.environ,
                        **cache_env,
                        membership.HOST_ENV: str(host),
                        membership.PORT_ENV: str(port),
                        "RANK": str(rank),
                        "LOCAL_RANK": str(rank - ranks[0]),
                        "WORLD_SIZE": str(world_size),
                    },
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )

        running = dict(children)
        while running:
            exited = []
            for rank, child in list(running.items()):
                code = child.poll()
                if code is not None:
                    if chain:
                        exited.append((rank, child.pid, code))
                    elif os.environ.get("RESIHP_RUN_DIR"):
                        with (log_dir / f"exit-{rank}.json").open("w") as f:
                            json.dump(dict(rank=rank, pid=child.pid, code=code), f)
                    store.set(EXIT_KEY.format(rank=rank), str(int(code)))
                    del running[rank]
                elif store.check([KILL_KEY.format(rank=rank)]):
                    child.kill()
            # For a whole-node cut publish all ranks before any NFS receipts.
            for rank, pid, code in exited:
                with (log_dir / f"exit-{rank}.json").open("x") as f:
                    json.dump(dict(rank=rank, pid=pid, code=code), f)
            time.sleep(membership.POLL_SECONDS)
    finally:
        cleanup_children(children.values())
    return {rank: int(child.returncode) for rank, child in children.items()}


# --- the controller -----------------------------------------------------------------


def controller(
    *,
    host: str,
    port: int,
    config_path: Path,
    failures_path: Path,
    timeout: float = DEFAULT_TIMEOUT,
    rendezvous_dir: Path | None = None,
    bootstrap_host: str | None = None,
    nodes: int | None = None,
) -> tuple[dict[int, int], list[int]]:
    """Host the store, hold the process table, serve the boundaries, report the verdict.

    The supervisor is reused exactly as the single-host launcher uses it; only the kind
    of child differs. ``host`` must be an address the other nodes can reach -- the store
    binds here and every rank in the run connects to it -- so it is required rather than
    defaulted: a controller that silently published a loopback address would hang the
    job at the first rendezvous with nothing to point at.
    """
    loaded = load_config(config_path, failures_path)
    world_size = loaded.train.world_size
    scheduled = sorted(r for event in loaded.failures for r in event.failed_ranks)

    clock = None
    if getattr(loaded.train, "chain", False):
        clock = membership.ChainClock(loaded)
    elif loaded.train.model_family == "qwen3":
        from .observe import ControllerClock
        clock = ControllerClock(loaded.failures, loaded.train.iterations)
    if clock:
        clock.events.write("controller_start")
    try:
        supervisor = Supervisor(range(world_size), host=host, port=port)
    except (RuntimeError, OSError) as exc:
        # Only coordinated launches can tell clients that a requested port changed.
        busy = (getattr(exc, "errno", None) == errno.EADDRINUSE
                or "EADDRINUSE" in str(exc) or "address already in use" in str(exc).lower())
        if not (port and rendezvous_dir and busy):
            raise
        print(f"TCPStore port {port} occupied, requesting a dynamic port", flush=True)
        supervisor = Supervisor(range(world_size), host=host, port=0)
    try:
        for rank in range(world_size):
            supervisor.register(rank, RemoteProcess(supervisor.store, rank))
        if rendezvous_dir is not None:
            print(f"TCPStore listening on {host}:{supervisor.port}", flush=True)
            if nodes is not None:
                receipt = rendezvous.announce(rendezvous_dir, bootstrap_host or host, host,
                                              supervisor.port, nodes, timeout=min(120, timeout))
                print(f"TCP bootstrap complete: {receipt}", flush=True)
            else:
                rendezvous.publish(rendezvous_dir, host, supervisor.port)
        codes = supervisor.serve(timeout=timeout, clock=clock)
        if clock:
            clock.events.write("exit_codes", codes=codes)
            return codes, clock.targets
        return codes, scheduled
    finally:
        supervisor.close()
        if nodes is not None:
            print(f"TCPStore released {host}:{supervisor.port}", flush=True)


# --- command line -------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="ResiHP multi-node control plane")
    parser.add_argument("role", choices=("controller", "agent"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--failures", required=True, type=Path)
    parser.add_argument("--host", required=True, help="head address known to all node agents")
    parser.add_argument("--store-host", help="controller: actual training interface address")
    parser.add_argument("--nodes", type=int, help="exchange the endpoint over TCP with N agents")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--rendezvous-dir", type=Path)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--node-id", type=int, help="agent: this node's index in the node list")
    parser.add_argument("--ranks-per-node", type=int, help="agent: ranks this node hosts")
    parser.add_argument("--log-dir", type=Path, help="agent: where per-rank output is written")
    args = parser.parse_args(argv)
    if not args.port and not args.rendezvous_dir:
        parser.error("dynamic TCPStore port requires --rendezvous-dir")
    if args.nodes is not None and (args.nodes < 1 or not args.rendezvous_dir):
        parser.error("TCP bootstrap requires positive --nodes and --rendezvous-dir")
    if args.role == "agent":
        missing = [
            name
            for name in ("node_id", "ranks_per_node", "log_dir")
            if getattr(args, name) is None
        ]
        if missing:
            parser.error(f"agent requires: {sorted(missing)}")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.role == "agent":
        if args.nodes is not None:
            args.host, args.port = rendezvous.receive(args.rendezvous_dir, args.host, args.node_id)
        elif args.rendezvous_dir:
            args.port = rendezvous.wait_port(args.rendezvous_dir, args.host)
        agent(
            host=args.host,
            port=args.port,
            node_id=args.node_id,
            ranks_per_node=args.ranks_per_node,
            config_path=args.config,
            failures_path=args.failures,
            log_dir=args.log_dir,
        )
        return 0

    exit_codes, scheduled = controller(
        host=args.store_host or args.host,
        bootstrap_host=args.host,
        nodes=args.nodes,
        port=args.port,
        config_path=args.config,
        failures_path=args.failures,
        timeout=args.timeout,
        rendezvous_dir=args.rendezvous_dir,
    )
    record, ok = summarize(exit_codes, scheduled)
    print(json.dumps({"launch": record}, ensure_ascii=False), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    raise SystemExit(main())
