"""Full-job checkpoint restart on complete nodes from the original allocation."""

import json
import os
from pathlib import Path
import sys

from .config import load_config


def survivors(config, failed=(13,)):
    """Dense worker index -> original physical rank. Each node has eight slots."""
    damaged = {rank // 8 for rank in failed}
    intact = [r for r in range(config.world_size) if r // 8 not in damaged]
    width = config.tp * config.pp
    for dp in range(len(intact) // width, 0, -1):
        if config.batch_size % dp == 0:
            return intact[:dp * width]
    raise ValueError("no complete surviving replica for the global batch")


def attempt(loaded):
    if os.environ.get("RESIHP_METHOD") != "ckpt_restart":
        return loaded.train.world_size, loaded.failures
    if loaded.failures and (
        len(loaded.failures) != 1 or loaded.failures[0].failed_ranks != (13,)
        or loaded.failures[0].after_iteration != 2
    ):
        raise ValueError("invalid checkpoint restart fault")
    index = int(os.environ.get("RESIHP_ATTEMPT", 0))
    if index == 0:
        return loaded.train.world_size, loaded.failures
    if index != 1 or not loaded.failures:
        raise ValueError("invalid checkpoint restart attempt")
    return len(survivors(loaded.train)), ()


def restart_nodes(run):
    """After the first srun drains, accept only the planned whole-job stop."""
    loaded = load_config(run / "configs/train.json", run / "configs/faults.json")
    if not loaded.failures:
        return []
    old = run / "attempts/0"
    nodes = (old / "nodelist.txt").read_text().splitlines()
    events = [json.loads(line) for line in (old / "events/rank-controller.jsonl").read_text().splitlines()]
    if (not events or events[-1]["event"] != "exit_codes"
            or events[-1]["codes"] != {str(r): -9 for r in range(loaded.train.world_size)}
            or [e["targets"] for e in events if e["event"] == "failure_detected"] != [[13]]):
        raise RuntimeError("previous generation has no verified full stop")
    return [nodes[r // 8] for r in survivors(loaded.train)[::8]]


if __name__ == "__main__":
    print(",".join(restart_nodes(Path(sys.argv[1]))))
