"""Assemble or independently recheck a measurements-only bundle on CPU."""

import argparse
import json
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from resihp.component_results import assemble
from resihp.eval import read, external
from resihp.sample_cache import file_hash


def verify(root, publish=False):
    root = external(root)
    target = root / "ckpt_components.json"
    receipt = root / "validation.json"
    result = assemble(root)
    if publish:
        files = [target, receipt] + [root / item["file"] for item in result["provenance"]["sources"].values()]
        archive = root / "ckpt_components.tar.gz"
        checksum = root / "ckpt_components.tar.gz.sha256"
        if any(path.exists() or path.is_symlink() for path in (target, receipt, archive, checksum)):
            raise FileExistsError("previous result exists, use verification mode")
        with target.open("x", encoding="utf-8") as f:
            json.dump(result, f, allow_nan=False, ensure_ascii=False, indent=2)
    if read(target) != result:
        raise ValueError("components differ from the independently recomputed measurements")
    proof = dict(result["validation"], commit=result["provenance"]["commit"],
                 training_fingerprint=result["training_fingerprint"], sha256=file_hash(target))
    if publish:
        with receipt.open("x", encoding="utf-8") as f:
            json.dump(proof, f, indent=2)
        with tarfile.open(archive, "x:gz") as tar:
            for path in files:
                if path.is_symlink() or path.resolve() != path or not path.is_file():
                    raise ValueError("unexpected archive source")
                tar.add(path, arcname=path.relative_to(root).as_posix(), recursive=False)
        with checksum.open("x", encoding="utf-8") as f:
            print(file_hash(archive), " " + archive.name, file=f)
    elif read(receipt) != proof:
        raise ValueError("verification receipt differs from bundle")
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--assemble", action="store_true", help="write new JSON, receipt and measurements-only archive")
    args = parser.parse_args()
    print(json.dumps(verify(args.output_root, args.assemble)))
