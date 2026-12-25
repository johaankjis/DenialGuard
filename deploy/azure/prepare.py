"""Make a scoring code bundle from a package with an independently reviewed manifest."""

import argparse
from pathlib import Path
import re
import shutil

from scoring.dg_package_integrity import sha256, write_inventory


def prepare(model: Path, manifest: Path, expected_digest: str, output: Path) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", expected_digest) or sha256(manifest) != expected_digest:
        raise ValueError("The package manifest must match the reviewed SHA-256")
    # Import the verifier from the reviewed release checkout, before importing any model code.
    from denialguard.serving.package import verify_package

    verify_package(model, manifest)
    output.mkdir()
    source = Path(__file__).resolve().parent / "scoring"
    for name in ("score.py", "dg_package_integrity.py"):
        shutil.copyfile(source / name, output / name)
    return write_inventory(model, output / "model-inventory.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.model, args.manifest, args.manifest_sha256, args.output))
