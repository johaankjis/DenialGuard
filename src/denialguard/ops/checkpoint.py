"""Portable, integrity-checked state for retraining on ephemeral runners.

A checkpoint directory holds ``manifest.json`` and ``state/``: the replay ledger
and the isolated MLflow store. The manifest lists the size and SHA-256 of every
file, where the checkpoint came from, and a description of the ledger state.

MLflow packages are pickles, so restoring a checkpoint means running its code.
``select_checkpoint`` therefore accepts only artifacts that the retraining
workflow uploaded from the default branch of the same repository, and
``restore_checkpoint`` requires the manifest to name that same run and commit.
"""

from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
from typing import Any

from ..tracking import report_text

FORMAT = "denialguard-retrain-checkpoint"
VERSION = 1
ARTIFACT_NAME = "denialguard-retrain-checkpoint"
WORKFLOW_PATH = ".github/workflows/retrain.yml"
TRUSTED_EVENTS = ("schedule", "workflow_dispatch")
LEDGER_FILE = "ledger/replay.sqlite3"
TRACKING_FILE = "mlflow/tracking.db"
ARTIFACT_DIR = "mlflow/mlartifacts"
_MANIFEST_KEYS = {
    "format", "version", "synthetic", "source", "parent", "dataset", "state", "files",
}


class CheckpointError(RuntimeError):
    """A checkpoint is missing, damaged, or not trusted."""


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def create_checkpoint(
    state_dir: Path, destination: Path, *, source: dict, parent: dict | None,
    dataset: dict, state: dict,
) -> dict:
    """Write a checkpoint of a stopped store, replacing ``destination`` when complete."""
    staging = destination.with_name(destination.name + ".partial")
    shutil.rmtree(staging, ignore_errors=True)
    payload = staging / "state"
    for name in (LEDGER_FILE, TRACKING_FILE):
        (payload / name).parent.mkdir(parents=True, exist_ok=True)
        _copy_database(state_dir / name, payload / name)
    if (state_dir / ARTIFACT_DIR).exists():
        shutil.copytree(state_dir / ARTIFACT_DIR, payload / ARTIFACT_DIR, symlinks=True)
    manifest = {
        "format": FORMAT, "version": VERSION, "synthetic": True, "source": source,
        "parent": parent, "dataset": dataset, "state": state, "files": _inventory(payload),
    }
    (staging / "manifest.json").write_text(report_text(manifest), encoding="utf-8")
    shutil.rmtree(destination, ignore_errors=True)
    staging.rename(destination)
    return manifest


def read_manifest(directory: Path) -> dict:
    """Return a manifest of the supported format, without checking its files."""
    path = directory / "manifest.json"
    if path.is_symlink() or not path.is_file():
        raise CheckpointError("The checkpoint has no manifest.json")
    try:
        manifest = json.loads(path.read_bytes())
    except ValueError as error:
        raise CheckpointError(f"The checkpoint manifest is not valid JSON: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise CheckpointError("This is not a DenialGuard retraining checkpoint")
    if type(manifest.get("version")) is not int or manifest["version"] != VERSION:
        raise CheckpointError(f"Unsupported checkpoint version {manifest.get('version')!r}")
    if set(manifest) != _MANIFEST_KEYS or manifest["synthetic"] is not True:
        raise CheckpointError("The checkpoint manifest has unexpected or missing fields")
    return manifest


def restore_checkpoint(directory: Path, state_dir: Path, *, expected_source: dict) -> dict:
    """Copy a verified checkpoint to ``state_dir``, which must not exist yet.

    ``expected_source`` holds the source fields the caller trusts. The copy is
    what gets verified, and it appears at ``state_dir`` only if it is intact.
    """
    if state_dir.exists():
        raise CheckpointError(f"State already exists: {state_dir}")
    manifest = read_manifest(directory)
    source = manifest["source"]
    if not isinstance(source, dict):
        raise CheckpointError("The checkpoint manifest has no source record")
    for key, value in expected_source.items():
        if source.get(key) != value:
            raise CheckpointError(f"The checkpoint source has a different {key}")
    if {item.name for item in directory.iterdir()} != {"manifest.json", "state"}:
        raise CheckpointError("The checkpoint contains unlisted files")
    staging = state_dir.with_name(state_dir.name + ".partial")
    shutil.rmtree(staging, ignore_errors=True)
    # Symbolic links are copied as links, which the inventory then rejects.
    shutil.copytree(directory / "state", staging, symlinks=True)
    try:
        files = _inventory(staging)
        if files != manifest["files"]:
            listed = manifest["files"] if isinstance(manifest["files"], dict) else {}
            changed = sorted(
                name for name in files.keys() | listed.keys() if files.get(name) != listed.get(name)
            )
            raise CheckpointError(f"Checkpoint files do not match the manifest: {changed[:5]}")
        if not {LEDGER_FILE, TRACKING_FILE} <= files.keys():
            raise CheckpointError("The checkpoint has no ledger or tracking database")
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    staging.rename(state_dir)
    return manifest


def select_checkpoint(
    repository: str, ref: str, *, api: Callable[[str], Any] | None = None
) -> dict | None:
    """Return the newest trusted checkpoint artifact, or None if there has never been one.

    ``api`` maps a GitHub REST path to parsed JSON. An expired newest checkpoint
    is an error, because falling back to an older one would fork the history.
    """
    api = api or _github_api
    details = api(f"repos/{repository}")
    branch = details["default_branch"]
    if ref != f"refs/heads/{branch}":
        raise CheckpointError(f"Retraining must run from the default branch, not {ref}")
    artifacts, page = [], 1
    while True:
        batch = api(
            f"repos/{repository}/actions/artifacts?name={ARTIFACT_NAME}&per_page=100&page={page}"
        )["artifacts"]
        artifacts += batch
        if len(batch) < 100:
            break
        page += 1
    for artifact in sorted(
        artifacts, key=lambda item: (item["created_at"], item["id"]), reverse=True
    ):
        origin = artifact.get("workflow_run") or {}
        if (
            artifact["name"] != ARTIFACT_NAME
            or origin.get("head_branch") != branch
            or origin.get("repository_id") != details["id"]
            or origin.get("head_repository_id") != details["id"]
        ):
            continue
        run = api(f"repos/{repository}/actions/runs/{origin['id']}")
        if run["path"].partition("@")[0] != WORKFLOW_PATH or run["event"] not in TRUSTED_EVENTS:
            continue
        if artifact["expired"]:
            raise CheckpointError(
                f"The latest checkpoint, from run {origin['id']}, has expired. "
                "Champion history cannot be restored automatically"
            )
        return {
            "artifact_id": str(artifact["id"]),
            "run_id": str(origin["id"]),
            "commit": run["head_sha"],
        }
    return None


def _github_api(path: str) -> Any:
    result = subprocess.run(["gh", "api", path], capture_output=True, text=True)
    if result.returncode:
        raise CheckpointError(f"GitHub API request failed for {path}: {result.stderr.strip()}")
    return json.loads(result.stdout)


def _copy_database(source: Path, destination: Path) -> None:
    """Copy SQLite with its own backup, so that a write-ahead log is included."""
    if not source.is_file():
        raise CheckpointError(f"Missing database: {source.name}")
    reader, writer = sqlite3.connect(source), sqlite3.connect(destination)
    try:
        reader.backup(writer)
        if writer.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise CheckpointError(f"{source.name} failed its integrity check")
    finally:
        writer.close()
        reader.close()


def _inventory(directory: Path) -> dict[str, dict]:
    files = {}
    for path in sorted(directory.rglob("*")):
        name = path.relative_to(directory).as_posix()
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise CheckpointError(f"Checkpoints may hold only regular files: {name}")
        if path.is_file():
            files[name] = {"sha256": file_sha256(path), "bytes": path.stat().st_size}
    return files
