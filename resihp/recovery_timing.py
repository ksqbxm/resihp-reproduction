"""Disjoint host-wall intervals on one survivor's injection-to-commit clock."""

import math
import time


# The first eight parents retain SOFT semantics. Resume preparation was
# previously a gap between the safe point and the first training call.
PARTS = {
    "detect_s": ("prefix_drain", "fault_log", "injection_wait", "observe_exit"),
    "decide_s": ("decision",),
    "abort_s": ("comm_abort",),
    "world_rebuild_s": ("world_init",),
    "group_build_s": ("training_groups",),
    "barrier_s": ("plan_agreement", "state_agreement"),
    "state_transfer_s": (
        "donor_routes", "model_rebuild", "optimizer_rebuild", "pipeline_rebuild", "sample_cache_open",
        "adam_state_alloc", "packet_schedule", "transfer_buffer_alloc", "local_copy",
        "pre_transfer_agreement", "peer_exchange", "transfer_device_drain", "transfer_check",
        "restore_return", "install_and_release_old",
    ),
    "resume_setup_s": ("restored_check", "restored_log", "memory_report", "layout_prepare", "layout_report"),
    "recovery_step_wall_s": ("training_step", "step_device_drain", "commit_collective",
                             "commit_checks", "sample_verify", "commit_finish"),
}
HARNESS = ("fault_log", "restored_log", "memory_report", "layout_report", "sample_verify")


class RecoveryClock:
    def __init__(self, injection):
        self.last = injection
        self.parts = {}

    def mark(self, name):
        now = time.perf_counter()
        if name in self.parts:
            raise ValueError(f"duplicate recovery interval {name}")
        self.parts[name] = now - self.last
        self.last = now
        return now


def totals(parts):
    expected = {name for names in PARTS.values() for name in names}
    if set(parts) != expected or not all(math.isfinite(t) and t >= 0 for t in parts.values()):
        raise ValueError("invalid or incomplete recovery breakdown")
    return {key: math.fsum(parts[name] for name in names) for key, names in PARTS.items()}
