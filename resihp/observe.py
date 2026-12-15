"""Per-process JSONL events and controller-clock recovery intervals."""

import json
import os
import socket
import time
from pathlib import Path


def root():
    return Path(os.environ.get("RESIHP_CHAIN_RUN") or os.environ["RESIHP_RUN_DIR"])


class Events:
    def __init__(self, rank):
        self.rank, self.sequence = rank, 0
        if os.environ.get("RESIHP_CHAIN_RUN"):
            path = (root() / "logs/controller.jsonl" if rank == "controller" else
                    root() / "measurements" / f"rank_{rank}.jsonl")
        else:
            directory = root() / "attempts/0/events"
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"rank-{rank}.jsonl"
        self.fp = path.open("x", encoding="utf-8")
        self.generation = 0

    def write(self, event, **data):
        self.sequence += 1
        row = dict(
            run=root().name,
            attempt=0,
            generation=self.generation,
            rank=self.rank,
            event=event,
            sequence=self.sequence,
            monotonic_ns=time.monotonic_ns(),
            pid=os.getpid(),
            host=socket.gethostname(),
            **data,
        )
        if os.environ.get("RESIHP_CHAIN_RUN"):
            row["clock_id"] = f"{row['host']}:{row['pid']}"
        self.fp.write(json.dumps(row, allow_nan=False) + "\n")
        self.fp.flush()

    def close(self):
        self.fp.close()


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
