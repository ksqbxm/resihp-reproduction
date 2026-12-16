"""Store-backed membership: the one channel a killed rank cannot block.

A real fail-stop kills the process. From the moment it dies, every process group the
dead rank belonged to is unusable -- a collective issued on one blocks forever -- so
neither the detection of the failure nor the agreement on who is left can ride a
process group. Both live outside torch.distributed entirely:

* the **supervisor** is the parent process that spawned the ranks. It owns the run's
  ``TCPStore`` and is the run's only authority on who is still running: a rank is gone
  when the operating system says its process has exited. That is ground truth, so
  nothing here polls a rank for signs of life, times it, or infers anything about a
  process that is still running -- and no live rank can ever be declared dead.
* the **boundary rendezvous** runs once per iteration over that store. Every live rank
  announces its arrival and blocks until the supervisor publishes the membership of
  that boundary. A rank killed at a safe point never announces, so the membership the
  survivors read already excludes it -- which is exactly what keeps any training
  collective from ever being issued with a dead peer.

Ranks are named by their **plan rank**: the identity they are launched with, stable
for the whole run. A rank's torch rank is its index in the current membership and
changes every time the world is re-formed; :class:`~resihp.control.ControlPlane` owns
that translation.
"""

import json
import os
import sys
import time
import traceback
from datetime import timedelta


#: Store keys. ``arrivals`` is a counter rather than one key per rank: the membership
#: comes from the supervisor's own process table, so all the rendezvous needs to know
#: is that everyone still alive has reached the boundary.
_ARRIVALS = "boundary/{iteration}/arrivals"
_MEMBERS = "boundary/{iteration}/members"
#: Every re-formed world rendezvouses under its own prefix, so a new world can never
#: read a key the world it replaced left behind.
PG_PREFIX = "world/{epoch}/"

#: Environment the supervisor hands every worker.
HOST_ENV = "RESIHP_STORE_HOST"
PORT_ENV = "RESIHP_STORE_PORT"

DEFAULT_TIMEOUT = timedelta(seconds=300)
#: How often the supervisor re-reads the arrival counter and the process table.
POLL_SECONDS = 0.02


def connect(host: str, port: int, timeout: timedelta = DEFAULT_TIMEOUT):
    """A worker's client handle on the supervisor's store."""
    from torch.distributed import TCPStore

    return TCPStore(host, int(port), is_master=False, timeout=timeout, use_libuv=os.name != "nt")


def boundary(store, iteration: int, *, timeout: timedelta = DEFAULT_TIMEOUT):
    """Announce arrival at ``iteration``'s safe point; return that boundary's membership.

    The returned tuple is the supervisor's verdict, identical on every rank that reads
    it, so the survivors cannot disagree about who was lost. A rank that arrives here
    is by definition still alive, and one that was killed before arriving is already
    missing from the tuple.
    """
    store.add(_ARRIVALS.format(iteration=iteration), 1)
    key = _MEMBERS.format(iteration=iteration)
    store.wait([key], timeout)
    return tuple(json.loads(store.get(key)))


class Supervisor:
    """Parent-side process manager, store server, and liveness authority.

    Owns the ``TCPStore`` every rank talks to, and the run's process table. It is not
    a rank: it holds no process group, runs no collective, and survives any number of
    worker deaths, which is what lets it be the one authority on who is still running.
    What it knows about a rank is exactly what ``wait``-ing on a child process tells
    it -- running, or exited with this status.

    A child is any spawned process object exposing ``pid`` and an exit code, so the
    same supervisor drives the launcher's ``subprocess.Popen`` workers and the tests'
    ``multiprocessing.Process`` workers.
    """

    def __init__(self, ranks, *, host: str = "127.0.0.1", port: int | None = None):
        from torch.distributed import TCPStore

        self.host = host
        self.ranks = tuple(sorted(ranks))
        # Bind once and keep the listener. On Linux libuv's uv_tcp_bind sets
        # SO_REUSEADDR before bind; port 0 lets the kernel allocate it atomically.
        self.store = TCPStore(
            self.host,
            0 if port is None else int(port),
            is_master=True,
            wait_for_workers=False,
            use_libuv=os.name != "nt",
            timeout=DEFAULT_TIMEOUT,
        )
        self.port = int(self.store.port)
        self._children: dict[int, object] = {}
        self.exit_codes: dict[int, int] = {}

    # --- process table -------------------------------------------------------------

    def env(self) -> dict[str, str]:
        """Store coordinates for a worker's environment."""
        return {HOST_ENV: self.host, PORT_ENV: str(self.port)}

    def register(self, rank: int, child) -> None:
        self._children[int(rank)] = child

    def close(self) -> None:
        """Release the store, including its references held by remote children."""
        from .rendezvous import verify_released

        if self.store is not None:
            self._children.clear()
            # A failed clock.poll(store) can keep the listener alive through a
            # traceback argument even after all children have gone.
            tb = sys.exc_info()[2]
            if tb is not None:
                traceback.clear_frames(tb)
            self.store = None
            verify_released(self.host, self.port)

    @property
    def alive(self) -> tuple[int, ...]:
        return tuple(rank for rank in self.ranks if rank not in self.exit_codes)

    def _reap(self) -> None:
        """Record every child the operating system says has exited.

        ``Popen.poll`` and ``Process.exitcode`` are the same question asked of the two
        kinds of child; both return ``None`` while the process is running.
        """
        for rank in self.alive:
            child = self._children[rank]
            code = child.poll() if hasattr(child, "poll") else child.exitcode
            if code is not None:
                # Windows TerminateProcess returns the unsigned DWORD for -9.
                self.exit_codes[rank] = -9 if os.name == "nt" and code == 0xFFFFFFF7 else int(code)

    # --- the rendezvous ------------------------------------------------------------

    def serve(self, *, timeout: float, clock=None) -> dict[int, int]:
        """Publish one membership per boundary until every worker has exited.

        A boundary is published as soon as everyone still running has arrived: the
        supervisor never waits on a process the operating system has already reaped,
        so a killed rank costs the survivors nothing beyond one poll interval. The
        ``timeout`` is a bug catcher, not part of the failure model -- reaching it
        means a live worker is stuck, so every child is killed and the wait is
        reported rather than left to hang.
        """
        deadline = time.monotonic() + timeout
        iteration = 1
        while True:
            if clock:
                clock.poll(self.store)
            self._reap()
            if clock and any(
                code != (-9 if rank in clock.targets else 0)
                or (code == 0 and iteration <= clock.iterations)
                for rank, code in self.exit_codes.items()
            ):
                clock.events.write("exit_codes", codes=dict(self.exit_codes))
                self.kill_all()
                raise RuntimeError(f"worker failed: {self.exit_codes}")
            if not self.alive:
                return dict(self.exit_codes)
            arrived = self.store.add(_ARRIVALS.format(iteration=iteration), 0)
            if arrived >= len(self.alive):
                self.store.set(
                    _MEMBERS.format(iteration=iteration), json.dumps(list(self.alive))
                )
                iteration += 1
                continue
            if time.monotonic() > deadline:
                if clock:
                    clock.events.write("exit_codes", codes=dict(self.exit_codes))
                self.kill_all()
                raise TimeoutError(
                    f"boundary {iteration}: {arrived} of {len(self.alive)} live ranks "
                    f"arrived within {timeout}s (alive={list(self.alive)})"
                )
            time.sleep(POLL_SECONDS)

    def serve_checkpoint(self, *, timeout, clock, mid_step=False):
        """Detect an injected exit once and reap the whole job, without boundaries."""
        from . import component_clock

        deadline = time.monotonic() + timeout
        stopping = False
        try:
            while self.alive:
                clock.poll(self.store)
                self._reap()
                if clock.schedule and not stopping and self.exit_codes:
                    event, = clock.schedule
                    targets = list(event.failed_ranks)
                    if mid_step:
                        if (self.store.check([component_clock.EARLY])
                                or not self.store.check([component_clock.DEATH])):
                            raise RuntimeError(f"unexpected pre-injection worker exit: {self.exit_codes}")
                        evidence = json.loads(self.store.get(component_clock.DEATH))
                        if [evidence["fault_rank"]] != targets or evidence["exit_code"] != -9:
                            raise RuntimeError("invalid agent exit report")
                        notify_start = component_clock.send("supervisor", agent=evidence)
                        notify_end = time.monotonic_ns()
                        clock.targets.extend(targets)
                        clock.events.write("injection", event_id=event.event_id,
                                           iteration=event.after_iteration, failed_ranks=targets, targets=targets)
                    elif clock.targets != targets or self.exit_codes != {r: -9 for r in targets}:
                        raise RuntimeError(f"unexpected worker exit: {self.exit_codes}")
                    clock.events.write("failure_detected", event_id=event.event_id,
                                       iteration=event.after_iteration, targets=targets)
                    stopping = True
                    if mid_step:
                        kill_start = time.monotonic_ns()
                    self.kill_all()
                if mid_step and stopping:
                    bad = any(code == 0 or (rank in clock.targets and code != -9)
                              for rank, code in self.exit_codes.items())
                else:
                    bad = any(code != (-9 if stopping else 0) for code in self.exit_codes.values())
                if bad:
                    raise RuntimeError(f"worker failed: {self.exit_codes}")
                if not self.alive:
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError(f"workers did not exit: {self.alive}")
                time.sleep(POLL_SECONDS)
            if mid_step and stopping and self.store.check([component_clock.EARLY]):
                raise RuntimeError("peer process exited before agent detection")
            if mid_step and stopping:
                clock.reap_timing = dict(notify_ns=[notify_start, notify_end],
                                         evidence_ns=[notify_end, kill_start],
                                         kill_reap_ns=[kill_start, time.monotonic_ns()])
            if not stopping:
                # Rank 0 can signal its last commit between poll() and _reap().
                clock.poll(self.store)
                if clock.markers:
                    raise RuntimeError("workers exited without verified progress")
            return dict(self.exit_codes)
        except BaseException:
            if not stopping:
                self.kill_all()
            clock.events.write("exit_codes", codes=dict(self.exit_codes))
            raise

    def kill_all(self) -> None:
        """Last resort for a stuck run: nothing here is part of the failure model.

        Asking the child to kill itself rather than signalling its pid is what lets the
        same supervisor drive a rank on another node: ``Popen.kill`` and
        ``Process.kill`` both send ``SIGKILL``, and
        :class:`resihp.cluster.RemoteProcess` forwards the request to the agent that is
        the real parent. A remote pid would mean nothing here, and one that happened to
        match a local process would be signalled by mistake.
        """
        for rank in self.alive:
            if rank not in self._children:
                continue
            try:
                self._children[rank].kill()
            except (ProcessLookupError, PermissionError, OSError):
                pass
