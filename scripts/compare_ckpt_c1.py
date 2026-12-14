"""Compare only the two pinned ResiHP C1 observations with the supplied Megatron costs."""

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.report_ckpt_restart import measurement


C1 = "aab2667506498562c0cae83e16112265ad03cc38"
MEGATRON = dict(detection_and_cleanup=8.4, restart_init=72.3, load=28.45, warmup=23., save=50.86)


def compare_c1(nofault, single):
    base, base_src = measurement(nofault, 32, "no_fault")
    fault, fault_src = measurement(single, 32, "single_gpu")
    if (base["evidence_identity"] != fault["evidence_identity"]
            or any(r["resihp_commit"] != C1 or r["launch_status"].get("synthetic") for r in (base, fault))):
        raise ValueError("expected matching cluster measurements from aab2667")
    rec, = fault["recoveries"]
    observed = dict(detection_and_cleanup=rec["detection_s"]+rec["teardown_s"],
                    restart_init=rec["restart_init_s"], load=rec["load_s"], warmup=rec["warmup_s"],
                    save=fault["steps"][1]["save_s"])
    if not all(math.isfinite(t) and t >= 0 for t in observed.values()):
        raise ValueError("invalid C1 timing")
    rows = {k: dict(measured_s=observed[k], megatron_s=v, difference_s=observed[k]-v,
                    ratio=observed[k]/v) for k, v in MEGATRON.items()}
    return dict(commit=C1, sources=[base_src, fault_src], components=rows,
                inspect_order_of_magnitude=[k for k, row in rows.items() if not 0.1 < row["ratio"] < 10],
                t0_s=base["stages"][0]["t_s"], post_s=rec["post_t_s"], recovery=rec,
                note="C1 detection ends at supervisor receipt. Cleanup ends at worker exit. "
                     "Check residual time, actual bytes and slow ranks before attributing a difference.",
                io=fault["checkpoint_io"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nofault", required=True, type=Path)
    parser.add_argument("--single", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = compare_c1(args.nofault, args.single)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
    print(json.dumps(report["components"], indent=2))
    if report["inspect_order_of_magnitude"]:
        raise SystemExit(f"Investigate before comparing: {report['inspect_order_of_magnitude']}")
