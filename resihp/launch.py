"""The run's single entrypoint: spawn the ranks, host the store, outlive the dead.

``torchrun`` cannot launch this reproduction. Its elastic agent treats a worker that
dies from a signal as a job failure and tears down or restarts every sibling -- which
is precisely the behaviour a fail-stop reproduction must not have, because ResiHP's
recovery is an *in-place* reconfiguration of the survivors, not a restart of the job.
So the launcher is here instead, and it is deliberately small:

* it hosts the run's ``TCPStore`` -- in the launcher rather than in rank 0, so that no
  rank's death can take the rendezvous down with it;
* it spawns one worker process per rank and leaves the survivors strictly alone when
  one of them dies;
* it is the run's authority on which ranks are still running, by the only mechanism
  that cannot be wrong: the operating system reported the child's exit
  (:class:`resihp.membership.Supervisor`).

Usage::

    python3 -m resihp.launch --config configs/train.json --failures configs/failures.json

The world size is ``tp * pp * dp`` from the training config -- one process per rank,
one GPU per process. The launcher exits non-zero unless every rank the failure schedule
names was really killed and every rank it does not name exited cleanly.
"""

import argparse
from contextlib import ExitStack, suppress
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

from .config import load_config
from .membership import Supervisor


#: Bug catcher for the whole job. Nothing in the failure model reaches it: a killed
#: rank is reaped within one poll interval, so hitting this means a live worker is stuck.
DEFAULT_TIMEOUT = 900.0
#: What ``Popen.poll`` reports for a process that died on ``SIGKILL`` (signal 9).
KILLED = -9
#: How many cards this host holds, when that is fewer than the run has ranks. A global
#: rank is never a device index -- on an eight-card node rank 8 has no card 8 -- so
#: ``resihp.train`` binds ``LOCAL_RANK``, and this is what keeps the two apart.
LOCAL_WORLD_SIZE_ENV = "RESIHP_LOCAL_WORLD_SIZE"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="ResiHP fail-stop launcher")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--failures", required=True, type=Path)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    return parser.parse_args(argv)


def terminate(signum, _frame):
    """Unwind the launcher's cleanup stack on SIGTERM."""
    raise SystemExit(128 + signum)


def cleanup_children(children):
    """Kill any remaining local workers, then reap every successful spawn."""
    def stop(child):
        if child.poll() is None:
            with suppress(ProcessLookupError):
                child.kill()

    # Run all stops before any wait, even if one cleanup raises.
    with ExitStack() as cleanup:
        for child in children:
            cleanup.callback(child.wait)
        for child in children:
            cleanup.callback(stop, child)


def launch(config_path: Path, failures_path: Path, *, timeout: float = DEFAULT_TIMEOUT):
    """Run the whole job and return ``(exit codes by rank, ranks the schedule killed)``."""
    loaded = load_config(config_path, failures_path)
    world_size = loaded.train.world_size

    # One host, so a rank's device index is its rank -- unless the caller declares the
    # host holds fewer cards than the run has ranks. Left unset, ``local_world_size`` is
    # ``world_size`` and the modulo is the identity, which is what every single-host run
    # has always done.
    local_world_size = int(os.environ.get(LOCAL_WORLD_SIZE_ENV, world_size))
    supervisor = Supervisor(range(world_size))
    children = []
    with ExitStack() as cleanup:
        cleanup.callback(supervisor.close)
        cleanup.callback(cleanup_children, children)
        for rank in range(world_size):
            environ = {
                **os.environ,
                **supervisor.env(),
                "RANK": str(rank),
                "LOCAL_RANK": str(rank % local_world_size),
                "WORLD_SIZE": str(world_size),
            }
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "resihp.train",
                    "--config",
                    str(config_path),
                    "--failures",
                    str(failures_path),
                ],
                env=environ,
            )
            children.append(child)
            supervisor.register(rank, child)
        if loaded.train.model_family == "qwen3":
            from .observe import ControllerClock
            if loaded.train.chain:
                from .membership import ChainClock
                clock = ChainClock(loaded)
            else:
                clock = ControllerClock(loaded.failures, loaded.train.iterations)
            codes = supervisor.serve(timeout=timeout, clock=clock)
            clock.events.write("exit_codes", codes=codes)
            return codes, clock.targets
        scheduled = sorted(r for event in loaded.failures for r in event.failed_ranks)
        return supervisor.serve(timeout=timeout), scheduled


def summarize(exit_codes, scheduled) -> tuple[dict, bool]:
    """The run's verdict, and the record that shows how it was reached.

    Shared with :mod:`resihp.cluster` so the single-host and the multi-node launcher
    cannot drift apart on what a passing run is: every rank the schedule named really
    died on ``SIGKILL``, and every rank it did not name exited cleanly.
    """
    scheduled = sorted(scheduled)
    killed = sorted(rank for rank, code in exit_codes.items() if code == KILLED)
    survivors = {rank: code for rank, code in exit_codes.items() if rank not in set(scheduled)}
    ok = killed == scheduled and set(survivors.values()) <= {0}
    return (
        {
            "world_size": len(exit_codes),
            "killed_ranks": killed,
            "scheduled_kills": scheduled,
            "exit_codes": {str(rank): exit_codes[rank] for rank in sorted(exit_codes)},
        },
        ok,
    )


def main(argv=None) -> int:
    args = parse_args(argv)
    exit_codes, scheduled = launch(args.config, args.failures, timeout=args.timeout)
    record, ok = summarize(exit_codes, scheduled)
    print(json.dumps({"launch": record}, ensure_ascii=False), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    raise SystemExit(main())
