"""Per-process JSONL events and controller-clock recovery intervals."""

import json
import os
import socket
import time
from contextlib import contextmanager
from pathlib import Path


def root():
    return Path(os.environ["RESIHP_RUN_DIR"])


@contextmanager
def timed(spans, name):
    """Host intervals only. Never synchronize the device to take a timestamp."""
    if spans is None:
        yield
        return
    start = time.monotonic_ns()
    yield
    spans[name] = [start, time.monotonic_ns()]


class Events:
    def __init__(self, rank, *, deferred=False):
        self.rank, self.sequence = rank, 0
        self.attempt = int(os.environ.get("RESIHP_ATTEMPT", 0))
        self.generation = self.attempt
        self.pending = [] if deferred else None
        self.spans = {} if deferred else None
        if not deferred:
            self._open()

    def _open(self):
        directory = root() / "attempts" / str(self.attempt) / "events"
        directory.mkdir(parents=True, exist_ok=True)
        self.fp = (directory / f"rank-{self.rank}.jsonl").open("x", encoding="utf-8")

    def flush_deferred(self):
        if self.pending is None:
            return
        start = time.monotonic_ns()
        self._open()
        for row in self.pending:
            self.fp.write(json.dumps(row, allow_nan=False) + "\n")
        self.fp.flush()
        self.pending = None
        self.write("restart_timing", spans_ns=self.spans, flush_ns=[start, time.monotonic_ns()],
                   spawn_ns=int(os.environ["RESIHP_SPAWN_NS"]))

    def write(self, event, **data):
        self.sequence += 1
        row = dict(
            run=root().name,
            attempt=self.attempt,
            generation=self.generation,
            rank=self.rank,
            event=event,
            sequence=self.sequence,
            monotonic_ns=time.monotonic_ns(),
            pid=os.getpid(),
            host=socket.gethostname(),
            **data,
        )
        if self.pending is not None:
            self.pending.append(row)
            return
        self.fp.write(json.dumps(row, allow_nan=False) + "\n")
        self.fp.flush()


class ControllerClock:
    def __init__(self, schedule, iterations):
        self.iterations = iterations
        self.schedule = list(schedule)
        self.i, self.start = 0, None
        self.events = Events("controller")
        self.targets = []
        self.markers = ["train_ready", "last_commit"]

    def poll(self, store):
        while self.markers and store.check([f"experiment/{self.markers[0]}"]):
            self.events.write("observed_" + self.markers.pop(0))
        if self.i >= len(self.schedule):
            return
        prefix = f"experiment/{self.i}"
        if self.start is None and store.check([prefix + "/request"]):
            event = self.schedule[self.i]
            request = json.loads(store.get(prefix + "/request"))
            targets = request["targets"]
            if (
                request["iteration"] != event.after_iteration
                or request["failed_ranks"] != list(event.failed_ranks)
                or not set(targets) <= set(event.failed_ranks)
            ):
                raise ValueError("injection request differs from schedule")
            self.targets.extend(targets)
            self.start = time.monotonic_ns()
            self.events.write("injection", event_id=self.i, **request)
            store.set(prefix + "/release", "1")
        if self.start is not None and store.check([prefix + "/returned"]):
            self.events.write(
                "returned", event_id=self.i, wall_s=(time.monotonic_ns() - self.start) / 1e9
            )
            self.i += 1
            self.start = None
