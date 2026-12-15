"""Launch one stage of the Qwen3-14B component experiment in a running allocation."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from resihp.component_contract import SCALES, STAGES
from resihp.native_components import NATIVE
from resihp.component_run import allocation_args, run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["m5", *NATIVE, *STAGES, "m4"])
    parser.add_argument("--world-size", type=int, choices=SCALES, default=256)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output-root", required=True, type=Path)
    allocation_args(parser)
    parser.add_argument("--shared-cache-dir", type=Path, help="14B directory containing cache.json")
    parser.add_argument("--cache-sha256", help="trusted SHA-256 of the shared cache.json")
    parser.add_argument("--dry-run", action="store_true", help="offline contract/cache check only")
    run(parser.parse_args())
