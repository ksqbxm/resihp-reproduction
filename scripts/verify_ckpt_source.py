"""Verify the same committed source tree after a fetch or a bundle import."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def source_sha256():
    # Git blobs, not checkout bytes: CRLF conversion must not change the digest.
    tree = subprocess.check_output(["git", "ls-tree", "-rz", "HEAD"], cwd=ROOT)
    digest = hashlib.sha256()
    for entry in tree.rstrip(b"\0").split(b"\0"):
        fields, path = entry.split(b"\t", 1)
        mode, kind, oid = fields.split()
        if kind != b"blob":
            raise ValueError(f"unexpected Git object {path!r}")
        data = subprocess.check_output(["git", "cat-file", "blob", oid.decode()], cwd=ROOT)
        digest.update(mode + b" " + path + b"\0" + hashlib.sha256(data).digest())
    return digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    actual = source_sha256()
    if actual != args.sha256:
        raise SystemExit(f"source SHA-256 mismatch: {actual}")
    from scripts.run_ckpt_matrix import verify_checkout

    verify_checkout(args.commit)
    print("Verified checkout", args.commit, "source SHA-256", actual)
