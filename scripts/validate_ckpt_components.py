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


def archive_dir(root, proof):
    if proof["scope"] == "small":
        return root / ("small-" + "-".join(proof["included"]))
    return root


def verify(root, publish=False, *, small=False):
    root = external(root)
    if not publish:
        small = read(root / "validation.json")["scope"] == "small"
    result = assemble(root, small=small)
    output = archive_dir(root, result["validation"]) if publish else root
    if publish and small:
        output.mkdir(mode=0o700)
    target = output / "ckpt_components.json"
    receipt = output / "validation.json"
    if publish:
        files = [target, receipt] + [root / item["file"] for item in result["provenance"]["sources"].values()]
        archive = output / "ckpt_components.tar.gz"
        checksum = output / "ckpt_components.tar.gz.sha256"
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
                name = path.name if path in (target, receipt) else path.relative_to(root).as_posix()
                tar.add(path, arcname=name, recursive=False)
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
    if args.assemble:
        from resihp.component_run import check_disk
        check_disk("pack")
    print(json.dumps(verify(args.output_root, args.assemble)))
