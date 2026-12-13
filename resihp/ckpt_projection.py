"""Single-fault projections on paired ResiHP v4 observations."""

import json
import math
import subprocess
import sys

from .atomic_traces import REFERENCE_MTBF, intervals
from .eval_contract import SOFT_COMMIT


def project(reference, single):
    """Match SOFT's credit/first-ordinary cadence, then add lifecycle costs once."""
    world = single["world_size"]
    batch = single["contract"]["gbs"]
    t0, cost = (reference["stages"][0][k] for k in ("t_s", "save_s"))
    post = single["stages"][1]["t_s"]
    rec, = single["recoveries"]
    init, exit_s = (reference["lifecycle"][k] for k in ("init_s", "teardown_s"))
    for d, delta in zip(REFERENCE_MTBF, intervals(world)):
        total = delta + init + exit_s
        raw = max(1.0, math.sqrt(2 * cost * delta) / t0)
        rounded = round(raw)
        for variant, period in (("Restart-p", rounded), ("SOFT-unrounded", raw),
                                ("Per-iteration", 1), ("Replacement", rounded),
                                ("Fixed-50", 50), ("Fixed-100", 100)):
            ideal = variant == "Per-iteration"
            step = t0 if variant == "Replacement" else post
            save = 0.0 if ideal else cost
            rollback = 0.0 if ideal else period / 2 * step
            stride = step + save / period
            # The replacement changes steady compute only. Preserve measured
            # startup and first-step warmup, with no replacement scheduling time.
            wall = rec["wall_s"] + (step - post)
            ordinary = step if variant == "Replacement" else rec["first_ordinary_step_s"]
            if ideal:
                wall = sum(rec[k] for k in ("detection_s", "teardown_s", "restart_init_s",
                                            "load_s", "recovery_step_s"))
                ordinary = step
            resume = wall + rollback
            commits = int(resume <= delta)
            first = resume + ordinary
            if first <= delta:
                commits += 1 + math.floor((delta - first) / stride)
            rate = commits * batch / delta
            ettr = rate * (delta / total) * t0 / batch
            window_ettr = rate * t0 / batch
            yield dict(
                variant=variant, world_size=world, gbs=batch, t0_s=t0, reference_interval_s=d, interval_s=delta,
                projection_checkpoint_interval=period, save_s=save, save_per_step_s=save / period,
                save_time_fraction=(save / period) / stride,
                expected_rollback_steps=0.0 if ideal else period / 2, projected_rollback_s=rollback,
                post_t_s=step, ordinary_samples_per_s=batch / stride,
                recovery_wall_s=wall, first_ordinary_step_s=ordinary, committed_steps=commits,
                samples_per_s=rate * (delta / total), window_samples_per_s=rate, total_time_s=total,
                init_s=init, teardown_s=exit_s, init_fraction=init / total, teardown_fraction=exit_s / total,
                ettr=ettr, window_ettr=window_ettr, window_minus_main_pp=100 * (window_ettr - ettr),
            )


# Import the pinned modules in an isolated interpreter, with no checkout,
# file extraction, or bytecode writes. Never use a working-tree module.
_PREVIEW = """
import json, os, subprocess, sys, types

repo, sha = sys.argv[1:]
os.environ["GIT_NO_LAZY_FETCH"] = "1"
for name in ('config', 'evidence', 'report', 'simulate', 'atomic_projection'):
    module = sys.modules[name] = types.ModuleType(name)
    module.__file__ = 'experiments/e2e_eval/' + name + '.py'
    source = subprocess.check_output(['git', '--no-replace-objects', '--no-optional-locks', '-C', repo,
                                      'cat-file', 'blob', sha + ':' + module.__file__])
    exec(compile(source, module.__file__, 'exec'), vars(module))

from atomic_projection import timed_projection
from config import actual_intervals
from simulate import simulate
ref, single = json.load(sys.stdin)
print(json.dumps([dict(atomic=timed_projection(single, ref, delta),
                       window=simulate(single, delta))
                  for delta in actual_intervals(single['world_size'])], allow_nan=False))
"""


def preview(soft_repo, reference, single):
    out = subprocess.check_output([sys.executable, "-I", "-B", "-c", _PREVIEW, str(soft_repo), SOFT_COMMIT],
                                  input=json.dumps([reference, single]).encode())
    return json.loads(out)


def differences(rows, previews=None):
    """Show both the rounding effect and residual disagreement with the original code."""
    for index, d in enumerate(REFERENCE_MTBF):
        by_name = {r["variant"]: r for r in rows if r["reference_interval_s"] == d}
        main, raw = by_name["Restart-p"], by_name["SOFT-unrounded"]
        fields = ("projection_checkpoint_interval", "save_per_step_s", "save_time_fraction",
                  "projected_rollback_s", "committed_steps", "ordinary_samples_per_s",
                  "samples_per_s", "window_samples_per_s", "ettr", "window_ettr", "total_time_s")
        target = raw
        if previews is not None:
            atomic, window = previews[index]["atomic"], previews[index]["window"]
            if any(r["status"] != "ok" or r["interval_s"] != main["interval_s"]
                   or r["world_size"] != main["world_size"] for r in (atomic, window)):
                raise ValueError("SOFT preview unavailable or interval mismatch")
            seg, = window["segments"]
            period = window["projection_checkpoint_interval"]
            amortized = main["save_s"] / period
            target = dict(
                projection_checkpoint_interval=period, save_per_step_s=amortized,
                save_time_fraction=amortized / (main["post_t_s"] + amortized),
                projected_rollback_s=seg["projected_rollback_s"],
                committed_steps=sum(event.get("count", 1) for event in window["timeline"]
                                    if event["event"] == "commit"),
                ordinary_samples_per_s=seg["ordinary_samples_per_s"], samples_per_s=atomic["samples_per_s"],
                window_samples_per_s=window["samples_per_s"], ettr=atomic["ettr"],
                window_ettr=window["samples_per_s"] * main["t0_s"] / main["gbs"],
                total_time_s=atomic["total_time_s"],
            )
        unexpected = [k for k in fields if not math.isclose(raw[k], target[k], rel_tol=1e-12, abs_tol=1e-12)]
        reasons = []
        if main["projection_checkpoint_interval"] != raw["projection_checkpoint_interval"]:
            reasons.append("p 取整改变每步保存摊销、期望回滚时间和稳态吞吐")
        if main["committed_steps"] != raw["committed_steps"]:
            reasons.append("提交时刻跨过窗口边界，完整提交数变化导致吞吐及 ETTR 变化")
        if unexpected:
            reasons.append("未取整复算仍有差异，待排查 " + ", ".join(unexpected))
        yield dict(reference_interval_s=d, interval_s=main["interval_s"],
                   main_minus_comparison={k: main[k] - target[k] for k in fields},
                   unrounded_minus_comparison={k: raw[k] - target[k] for k in fields},
                   unexplained=unexpected, reasons=reasons or ["一致"])
