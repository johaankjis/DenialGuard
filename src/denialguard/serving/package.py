"""Build and verify the MLflow package that scores raw claims with the champion.

The package is saved to a new local directory. No tracking store is opened and no
model version is registered. Module imports are limited to the standard library so
that ``verify_package`` can run before anything is unpickled.
"""

import argparse
from dataclasses import asdict, dataclass
from datetime import date, timedelta
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import quote

MANIFEST_NAME = "package-manifest.json"
MODEL_DIR_NAME = "model"
MANIFEST_VERSION = 1
# Project files needed at inference, relative to the denialguard directory.
SERVING_CODE_FILES = (
    "features/__init__.py",
    "features/_claims.py",
    "features/build.py",
    "features/splits.py",
    "serving/__init__.py",
    "serving/contract.py",
    "serving/explain.py",
    "serving/lookups.py",
    "serving/model.py",
)


class PackageError(RuntimeError):
    """The package could not be built from, or does not match, the expected files."""


@dataclass(frozen=True)
class Release:
    """The accepted model version, pinned in source, that may be packaged."""

    model_uri: str
    run_id: str
    candidate_sha256: str
    claims_sha256: str
    development_end: int
    as_of_day: int

    @property
    def version(self) -> str:
        return self.model_uri.rsplit("/", 1)[1]

    @property
    def first_day(self) -> int:
        return self.development_end + 1


ACCEPTED = Release(
    model_uri="models:/denialguard-xgboost-calibrated/3",
    run_id="409ac0bc18a64d1b9d43602a4010b55b",
    candidate_sha256="e4aa2f12badc6aa33e55aca5398750cf4f168236fb823a63dc965d38170028df",
    claims_sha256="721eb7422964a11dfe3535677d2435ba5e8e17c901017cb70848b03e64476587",
    development_end=498,
    as_of_day=549,
)


def verify_package(model_dir: str | Path, manifest_path: str | Path) -> dict[str, Any]:
    """Return the manifest, or raise on any missing, extra, or changed file.

    Run this before loading. Importing a package writes ``__pycache__`` files into
    it, and those count as extra files, so load from a copy or without bytecode.
    """
    root = Path(model_dir)
    try:
        manifest = json.loads(Path(manifest_path).read_bytes())
        expected = manifest["files"]
        if manifest["manifest_version"] != MANIFEST_VERSION or not expected:
            raise ValueError
        expected = dict(expected)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PackageError("The package manifest is missing or invalid") from error
    actual = _hash_tree(root)
    problems = [
        f"{label}: {', '.join(names)}"
        for label, names in (
            ("missing", sorted(expected.keys() - actual.keys())),
            ("extra", sorted(actual.keys() - expected.keys())),
            ("changed", sorted(
                name for name in expected.keys() & actual.keys() if expected[name] != actual[name]
            )),
        ) if names
    ]
    if problems:
        raise PackageError(f"The package does not match its manifest ({'; '.join(problems)})")
    return manifest


def _hash_tree(root: Path) -> dict[str, str]:
    if root.is_symlink() or not root.is_dir():
        raise PackageError("The model directory is missing or is a symbolic link")

    def fail(error: OSError) -> None:
        raise PackageError("The model directory could not be read") from error

    hashes = {}
    for directory, folders, files in os.walk(root, onerror=fail):
        for name in (*folders, *files):
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise PackageError(f"The package holds a link or special file: {relative}")
            if path.is_file():
                hashes[relative] = _sha256(path.read_bytes())
    return hashes


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _read_pinned(path: Path, expected: str, name: str) -> bytes:
    """Return the bytes that were hashed, so that nothing else can be used later."""
    content = path.read_bytes()
    if _sha256(content) != expected:
        raise PackageError(f"The {name} does not match its pinned SHA-256")
    return content


def _check_champion(journal: Path, release: Release) -> dict[str, Any]:
    connection = sqlite3.connect(f"file:{quote(str(journal.resolve()))}?mode=ro", uri=True)
    try:
        row = connection.execute("SELECT value FROM state WHERE id = 1").fetchone()
    except sqlite3.Error as error:
        raise PackageError("The replay journal could not be read") from error
    finally:
        connection.close()
    champion = json.loads(row[0])["champion"] if row else {}
    expected = {
        "model_uri": release.model_uri, "run_id": release.run_id,
        "development_end": release.development_end, "effective_day": release.as_of_day,
    }
    if any(champion.get(key) != value for key, value in expected.items()):
        raise PackageError("The replay journal names a different champion")
    return expected


def build_package(
    source_model: Path,
    run_lineage: Path,
    dataset_dir: Path,
    journal: Path,
    output_dir: Path,
    *,
    release: Release = ACCEPTED,
) -> dict[str, Any]:
    """Write ``model/`` and its manifest to a new directory and return the manifest.

    Every input is checked against ``release`` before the candidate is unpickled.
    """
    import yaml

    candidate_bytes = _read_pinned(
        source_model / "data" / "candidate.joblib", release.candidate_sha256, "candidate"
    )
    claims_bytes = _read_pinned(
        dataset_dir / "claims.parquet", release.claims_sha256, "claims dataset"
    )
    champion = _check_champion(journal, release)
    source = yaml.safe_load((source_model / "MLmodel").read_text(encoding="utf-8"))
    if source["run_id"] != release.run_id:
        raise PackageError("The source model belongs to a different run")
    decision_bytes = run_lineage.read_bytes()
    decision = json.loads(decision_bytes)
    dataset_manifest_bytes = (dataset_dir / "manifest.json").read_bytes()
    dataset_manifest = json.loads(dataset_manifest_bytes)
    if (
        decision["decision"] != "promote"
        or decision["as_of_day"] != release.as_of_day
        or decision["lineage"]["claims_sha256"] != release.claims_sha256
        or decision["lineage"]["manifest_sha256"] != _sha256(dataset_manifest_bytes)
    ):
        raise PackageError("The run lineage does not match the release or the dataset")

    lineage = {
        "champion": champion,
        "candidate_sha256": release.candidate_sha256,
        "claims_sha256": release.claims_sha256,
        "dataset_manifest_sha256": _sha256(dataset_manifest_bytes),
        "run_lineage_sha256": _sha256(decision_bytes),
        "source_mlmodel_sha256": _sha256((source_model / "MLmodel").read_bytes()),
        "generator_configs": decision["lineage"]["generator_configs"],
    }
    output_dir.mkdir(parents=True)  # Fails if it exists, so nothing is overwritten.
    try:
        with TemporaryDirectory(prefix="denialguard-serving-") as temp:
            _save_model(
                Path(temp), output_dir / MODEL_DIR_NAME, release, candidate_bytes, claims_bytes,
                date.fromisoformat(dataset_manifest["simulation_start"]),
                source["metadata"]["calibration"], lineage,
            )
        manifest = {
            "manifest_version": MANIFEST_VERSION,
            "synthetic": True,
            "model_directory": MODEL_DIR_NAME,
            "release": asdict(release),
            "lineage": lineage,
            "files": dict(sorted(_hash_tree(output_dir / MODEL_DIR_NAME).items())),
        }
        (output_dir / MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except BaseException:
        shutil.rmtree(output_dir)
        raise
    return manifest


def _save_model(
    temp: Path, model_dir: Path, release: Release, candidate_bytes: bytes, claims_bytes: bytes,
    simulation_start: date, calibration: dict[str, Any], lineage: dict[str, Any],
) -> None:
    import pandas as pd

    from denialguard.models.packaging import CODE_FILES
    from denialguard.tracking import _mlflow_session, _requirements

    from . import contract, model
    from .lookups import COLD_START_RATE, SMOOTHING, WINDOW_DAYS, build_lookups, write_lookups

    data = temp / "scoring"
    data.mkdir()
    (data / model.CANDIDATE_FILE).write_bytes(candidate_bytes)
    claims = pd.read_parquet(io.BytesIO(claims_bytes), columns=[
        "provider_id", "payer_id", "procedure_group", "billed_amount",
        "submitted_date", "adjudicated_date", "denied",
    ])
    write_lookups(
        build_lookups(
            claims, simulation_start=simulation_start,
            first_day=release.first_day, as_of_day=release.as_of_day,
        ),
        data / model.LOOKUPS_FILE,
    )
    (data / model.PACKAGE_FILE).write_text(json.dumps({
        "model_version": release.version,
        "files": {
            name: _sha256((data / name).read_bytes())
            for name in (model.CANDIDATE_FILE, model.LOOKUPS_FILE)
        },
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # The candidate hash was checked, so it can be unpickled to prove that it scores.
    scorer = model._load_pyfunc(str(data))
    fitted = scorer.candidate.calibrator
    if (calibration["slope"], calibration["intercept"]) != (
        float(fitted.coef_[0, 0]), float(fitted.intercept_[0])
    ):
        raise PackageError("The recorded calibration differs from the candidate")
    example = example_claims(simulation_start + timedelta(days=release.as_of_day))
    scorer.predict(example)

    as_of_date = scorer.lookups.as_of_date.isoformat()
    metadata = {
        "synthetic": True,
        "candidate": scorer.candidate.name,
        "model_version": release.version,
        "source_model_uri": release.model_uri,
        "source_run_id": release.run_id,
        "contract_version": contract.CONTRACT_VERSION,
        "calibration": calibration,
        "selected_rounds": int(scorer.candidate.xgboost.best_iteration) + 1,
        "risk_bands": {
            "medium_from": contract.MEDIUM_RISK_FROM,
            "high_from": contract.HIGH_RISK_FROM,
            "status": "provisional; needs owner review before use",
        },
        "lookups": {
            "as_of_day": release.as_of_day,
            "as_of_date": as_of_date,
            "first_submission_day": release.first_day,
            "last_exact_submission_day": release.as_of_day + 1,
            "last_accepted_submission_day": release.as_of_day + contract.MAX_LOOKUP_AGE_DAYS,
            "rate_window_days": WINDOW_DAYS,
            "smoothing": SMOOTHING,
            "cold_start_rate": COLD_START_RATE,
        },
        "explanations": (
            "TreeSHAP values on the uncalibrated XGBoost log odds, summed by source feature. "
            "They are not percentage points and do not say why a payer would deny a claim."
        ),
        "lineage": lineage,
    }
    code = temp / "denialguard"
    project = Path(__file__).resolve().parents[1]
    for name in (*CODE_FILES, *SERVING_CODE_FILES):
        destination = code / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project / name, destination)

    # Saving needs no store. The temporary URI guarantees that none is opened by default.
    with _mlflow_session(f"sqlite:///{temp / 'unused.db'}") as mlflow:
        mlflow.pyfunc.save_model(
            path=str(model_dir),
            loader_module="denialguard.serving.model",
            data_path=str(data),
            code_paths=[str(code)],
            pip_requirements=_requirements(),
            signature=_signature(),
            input_example=example,
            metadata=metadata,
        )


def _signature():
    from mlflow.models import ModelSignature
    from mlflow.types import ColSpec, DataType, Schema
    from mlflow.types.schema import Array, Object, Property

    from .contract import (
        BOOLEAN_COLUMNS, DATE_COLUMNS, RAW_COLUMNS, RESPONSE_COLUMNS, STRING_COLUMNS,
    )

    inputs = {
        **dict.fromkeys((*STRING_COLUMNS, *DATE_COLUMNS), DataType.string),
        **dict.fromkeys(BOOLEAN_COLUMNS, DataType.boolean),
        "billed_amount": DataType.double,
        "missing_field_count": DataType.long,
    }
    outputs = {
        **dict.fromkeys(RESPONSE_COLUMNS, DataType.string),
        "denial_probability": DataType.double,
        "factors": Array(Object([
            Property("feature", DataType.string),
            Property("message", DataType.string),
            Property("log_odds_contribution", DataType.double),
        ])),
        "warnings": Array(DataType.string),
    }
    return ModelSignature(
        inputs=Schema([ColSpec(inputs[name], name) for name in RAW_COLUMNS]),
        outputs=Schema([ColSpec(outputs[name], name) for name in RESPONSE_COLUMNS]),
    )


def example_claims(submitted: date):
    """Return two invented claims. They are not rows of any dataset."""
    import pandas as pd

    from .contract import RAW_COLUMNS

    def earlier(days: int) -> str:
        return (submitted - timedelta(days=days)).isoformat()

    return pd.DataFrame(
        [
            ("PAYER_A", "PRV_0001", "office_visit", "diabetes", "office",
             150.0, earlier(10), earlier(0), True, 0, False),
            ("PAYER_B", "PRV_0002", "advanced_imaging", "back_pain", "outpatient",
             1850.0, earlier(24), earlier(1), False, 1, False),
        ],
        columns=list(RAW_COLUMNS),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-model", type=Path, required=True,
                        help="stored artifacts directory of the accepted model version")
    parser.add_argument("--run-lineage", type=Path, required=True,
                        help="lineage.json of the accepted run")
    parser.add_argument("--dataset-dir", type=Path, required=True,
                        help="directory with claims.parquet and manifest.json")
    parser.add_argument("--journal", type=Path, required=True,
                        help="replay.sqlite3, opened read-only")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="new directory for the model and its manifest")
    args = parser.parse_args()
    try:
        manifest = build_package(
            args.source_model, args.run_lineage, args.dataset_dir, args.journal, args.output_dir
        )
        verify_package(args.output_dir / MODEL_DIR_NAME, args.output_dir / MANIFEST_NAME)
    except (PackageError, OSError) as error:
        parser.exit(1, f"Packaging failed: {error}\n")
    print(json.dumps({
        "model": str(args.output_dir / MODEL_DIR_NAME),
        "manifest": str(args.output_dir / MANIFEST_NAME),
        "manifest_sha256": _sha256((args.output_dir / MANIFEST_NAME).read_bytes()),
        "files": len(manifest["files"]),
    }, indent=2))


if __name__ == "__main__":
    main()
