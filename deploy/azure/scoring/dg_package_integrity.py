"""File inventory shared by release preparation and the scoring process."""

import hashlib
import json
from pathlib import Path
import re


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(model_dir: Path) -> dict[str, str]:
    if model_dir.is_symlink() or not (model_dir / "MLmodel").is_file():
        raise ValueError("Expected a local MLflow model directory")
    files = {}
    for path in sorted(model_dir.rglob("*")):
        if path.is_symlink():
            raise ValueError("Symlinks are forbidden in the MLflow model")
        if path.is_file():
            files[path.relative_to(model_dir).as_posix()] = sha256(path)
        elif not path.is_dir():
            raise ValueError("Unexpected file type in the MLflow model")
    return files


def write_inventory(model_dir: Path, destination: Path) -> str:
    destination.write_text(json.dumps(inventory(model_dir), sort_keys=True) + "\n", encoding="utf-8")
    return sha256(destination)


def verify_inventory(model_dir: Path, manifest: Path, digest: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Expected the reviewed model inventory SHA-256")
    content = manifest.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError("The model inventory does not match the deployment digest")
    if inventory(model_dir) != json.loads(content):
        raise ValueError("The model files do not match the model inventory")
