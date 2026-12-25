"""Optional MLflow tracking and candidate registration for the synthetic experiment.

Only a loopback HTTP server that proxies its own artifacts is accepted, so no
data leaves the machine. MLflow is imported on use and is not needed otherwise.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from http.client import HTTPConnection, HTTPException
from importlib.metadata import PackageNotFoundError, version
import ipaddress
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urlsplit
import warnings

import numpy as np
import pandas as pd

from denialguard.model_contract import MODEL_NAMES
from denialguard.models.packaging import (
    CODE_FILES,
    OUTPUT_COLUMN,
    candidate_metadata,
    candidate_model,
    example_features,
    save_candidate,
)
from denialguard.models.train import SEARCH_SPACE, ModelBundle

DEFAULT_EXPERIMENT_NAME = "denialguard-synthetic"
REGISTERED_NAMES = {name: f"denialguard-{name.replace('_', '-')}" for name in MODEL_NAMES}
RELOAD_ATOL = 1e-8
RELOAD_RTOL = 1e-7
# Bump when the training procedure changes. The logged hash covers its parameters.
TRAINING_CONFIG_VERSION = "1.0"

_PACKAGE_DIR = Path(__file__).resolve().parent
_NOT_RECORDED = "not recorded"


class TrackingError(RuntimeError):
    """Tracking was requested but could not be completed."""


@dataclass(frozen=True)
class TrackingTarget:
    """A checked server and experiment, with the source revision being run."""

    uri: str
    experiment_id: str
    git_sha: str
    git_dirty: bool


def report_text(report: dict) -> str:
    return json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"


def prepare_tracking(uri: str, experiment_name: str) -> TrackingTarget:
    """Check everything tracking needs before training, and create the experiment."""
    uri = _loopback_uri(uri)
    if not experiment_name.strip():
        raise ValueError("The MLflow experiment name must not be empty")
    git_sha, git_dirty = _source_revision()
    _check_server(uri)
    with _mlflow_session(uri) as mlflow:
        if mlflow.active_run() is not None:
            raise TrackingError("End the active MLflow run before starting an experiment")
        client = mlflow.MlflowClient()
        experiment = client.get_experiment_by_name(experiment_name)
        if experiment is None:
            experiment = client.get_experiment(
                client.create_experiment(experiment_name, tags={"synthetic": "true"})
            )
        if experiment.lifecycle_stage != "active":
            raise TrackingError(f"MLflow experiment {experiment_name!r} is deleted")
        location = urlsplit(experiment.artifact_location)
        if location.scheme != "mlflow-artifacts" or location.netloc:
            raise TrackingError(
                f"MLflow experiment {experiment_name!r} does not store artifacts through the "
                "tracking server; start the server with proxied artifacts or use a new experiment"
            )
    return TrackingTarget(uri, experiment.experiment_id, git_sha, git_dirty)


def track_experiment(
    target: TrackingTarget,
    report: dict,
    bundle: ModelBundle,
    *,
    holdout_features: pd.DataFrame,
    predictions: pd.DataFrame,
    timings: dict[str, float],
    artifacts: tuple[Path, ...],
) -> dict:
    """Log the comparison, register the candidates, and return the extended report.

    The parent run holds the comparison and each nested run holds one candidate.
    ``holdout_features`` and ``predictions`` are only used in this process, to
    check the registered models. On failure the open runs are marked FAILED and
    the model versions registered by this call are deleted.
    """
    registered: list[tuple[str, str]] = []
    with _mlflow_session(target.uri) as mlflow:
        client = mlflow.MlflowClient()
        try:
            source_tags = _source_tags(target, report)
            parent_id = _create_run(client, target, "synthetic-comparison", {
                **source_tags,
                "run_role": "comparison",
                "oracle_use": "evaluation only; never a model input or a registered model",
            })
            with mlflow.start_run(run_id=parent_id, log_system_metrics=False):
                mlflow.log_params(_comparison_params(report))
                mlflow.log_metrics({
                    **_holdout_metrics(report["metrics"]),
                    **{f"timing.{name}_seconds": value for name, value in timings.items()},
                })
                for step, trial in enumerate(report["training"]["xgboost"]["candidates"]):
                    mlflow.log_metrics({
                        f"xgboost_search.{key}": trial[key] for key in
                        ("validation_average_precision", "validation_aucpr", "selected_rounds")
                    }, step=step)
                for path in artifacts:
                    mlflow.log_artifact(str(path))

                candidates, reload_checks = {}, {}
                for name in MODEL_NAMES:
                    candidates[name], reload_checks[name] = _track_candidate(
                        mlflow, target, report, bundle, name, parent_id, source_tags,
                        holdout_features, predictions[name], registered,
                    )
                report = {
                    **report,
                    "mlflow": {
                        "experiment_id": target.experiment_id,
                        "run_id": parent_id,
                        "candidates": candidates,
                    },
                    "mlflow_reload": reload_checks,
                }
                mlflow.log_text(report_text(report), "evaluation.json")
        except BaseException:
            for name, model_version in registered:
                try:
                    client.delete_model_version(name, model_version)
                except Exception as error:
                    print(f"Could not delete unverified {name} version {model_version}: {error}",
                          file=sys.stderr)
            raise
    return report


def _track_candidate(
    mlflow, target, report, bundle, name, parent_id, source_tags,
    holdout_features, expected, registered,
) -> tuple[dict, dict]:
    client = mlflow.MlflowClient()
    registered_name = REGISTERED_NAMES[name]
    metadata = candidate_metadata(bundle, name)
    run_id = _create_run(client, target, name, {
        **source_tags, "run_role": "candidate", "candidate": name,
        "mlflow.parentRunId": parent_id,
    })
    with (
        mlflow.start_run(run_id=run_id, nested=True, log_system_metrics=False),
        TemporaryDirectory(prefix="denialguard-package-") as temp,
    ):
        mlflow.log_params(_candidate_params(report, name))
        mlflow.log_metrics(_holdout_metrics(report["metrics"], only=name))

        model = candidate_model(bundle, name)
        model_path = Path(temp) / "candidate.joblib"
        save_candidate(model, model_path)
        example = example_features()
        with warnings.catch_warnings():
            # Integer features cannot be missing: build_features always supplies them.
            warnings.filterwarnings("ignore", message=".*integer column.*")
            signature = mlflow.models.infer_signature(example, model.predict(example))
        info = mlflow.pyfunc.log_model(
            name="model",
            loader_module="denialguard.models.packaging",
            data_path=str(model_path),
            code_paths=[str(_copy_code(Path(temp)))],
            pip_requirements=_requirements(),
            signature=signature,
            input_example=example,
            metadata=metadata,
            tags=source_tags,
            registered_model_name=registered_name,
        )
        model_version = str(info.registered_model_version)
        registered.append((registered_name, model_version))
        client.update_model_version(
            registered_name, model_version,
            description=f"Synthetic data only. {metadata['input_boundary']}",
        )
        for key, value in {
            "synthetic": "true",
            "candidate": name,
            "git_sha": target.git_sha,
            "claims_sha256": report["inputs"]["claims_sha256"],
        }.items():
            client.set_model_version_tag(registered_name, model_version, key, value)

        uri = f"models:/{registered_name}/{model_version}"
        reloaded = mlflow.pyfunc.load_model(uri).predict(holdout_features)
        if not reloaded.index.equals(expected.index):
            raise TrackingError(f"{uri} returned rows that do not match the holdout")
        check = _compare(expected, reloaded[OUTPUT_COLUMN])
        mlflow.log_dict({"synthetic": True, "model_uri": uri, **check}, "reload-verification.json")
        if not check["within_tolerance"]:
            raise TrackingError(f"{uri} does not reproduce the holdout predictions: {check}")
        mlflow.log_metrics({
            f"reload.{key}": check[key]
            for key in ("max_absolute_difference", "max_relative_difference")
        })
    return {"run_id": run_id, "name": registered_name, "version": model_version}, check


def _compare(expected: pd.Series, actual: pd.Series) -> dict:
    """Compare predictions elementwise with |actual - expected| <= atol + rtol * |expected|."""
    original = expected.to_numpy(dtype=float)
    difference = np.abs(actual.to_numpy(dtype=float) - original)
    relative = difference / np.maximum(np.abs(original), np.finfo(float).tiny)
    return {
        "claims": len(original),
        "atol": RELOAD_ATOL,
        "rtol": RELOAD_RTOL,
        "max_absolute_difference": float(difference.max()),
        "max_relative_difference": float(relative.max()),
        "within_tolerance": bool(
            (difference <= RELOAD_ATOL + RELOAD_RTOL * np.abs(original)).all()
        ),
    }


def _create_run(client, target: TrackingTarget, name: str, tags: dict[str, str]) -> str:
    # The client adds no tags from the environment, unlike mlflow.start_run.
    run = client.create_run(target.experiment_id, tags=tags, run_name=name)
    return run.info.run_id


def _source_tags(target: TrackingTarget, report: dict) -> dict[str, str]:
    """Provenance tags. These also replace MLflow's user, path, and remote defaults."""
    return {
        "synthetic": "true",
        "data_source": "denialguard synthetic claims simulator",
        "claims_sha256": report["inputs"]["claims_sha256"],
        "git_sha": target.git_sha,
        "git_dirty": str(target.git_dirty).lower(),
        "mlflow.user": _NOT_RECORDED,
        "mlflow.source.name": "denialguard-train",
        "mlflow.source.type": "LOCAL",
        "mlflow.source.git.commit": target.git_sha,
        "mlflow.source.git.branch": _NOT_RECORDED,
        "mlflow.source.git.repoURL": _NOT_RECORDED,
    }


def _shared_params(report: dict) -> dict[str, Any]:
    inputs, training = report["inputs"], report["training"]
    procedure = {
        "half_life_days": training["half_life_days"],
        "feature_columns": training["feature_columns"],
        "logistic_regression": training["logistic_regression"]["params"],
        "xgboost_fixed": training["xgboost"]["fixed_params"],
        "xgboost_search": SEARCH_SPACE,
        "selection_metric": training["xgboost"]["selection_metric"],
        "calibration": {key: training["calibration"][key] for key in ("method", "input")},
    }
    params = {
        "seed": report["seed"],
        "as_of_day": report["as_of_day"],
        "as_of_date": report["as_of_date"],
        "simulation_start": report["simulation_start"],
        "latest_mature_submission_day": report["latest_mature_submission_day"],
        "claims_sha256": inputs["claims_sha256"],
        "dataset_seed": inputs["dataset_seed"],
        "simulator_seed": inputs["simulator_seed"],
        "training_config.version": TRAINING_CONFIG_VERSION,
        "training_config.sha256": hashlib.sha256(
            json.dumps(procedure, sort_keys=True).encode()
        ).hexdigest(),
        "half_life_days": training["half_life_days"],
        "feature_columns": json.dumps(training["feature_columns"]),
    }
    for config, details in inputs["configs"].items():
        params[f"{config}_config.version"] = details["version"]
        params[f"{config}_config.sha256"] = details["sha256"]
    for split, details in report["splits"].items():
        params |= {f"split.{split}.{key}": value for key, value in details.items()}
    return params


def _logistic_params(training: dict) -> dict[str, Any]:
    logistic = training["logistic_regression"]
    return {f"logistic_regression.{key}": value for key, value in
            {**logistic["params"], "iterations": logistic["iterations"]}.items()}


def _xgboost_params(training: dict) -> dict[str, Any]:
    xgboost = training["xgboost"]
    details = {
        **xgboost["fixed_params"],
        **xgboost["selected_params"],
        **{key: xgboost[key] for key in
           ("selection_metric", "selected_candidate", "best_iteration", "selected_rounds")},
    }
    return {f"xgboost.{key}": value for key, value in details.items()}


def _calibration_params(training: dict) -> dict[str, Any]:
    return {f"calibration.{key}": value for key, value in training["calibration"].items()}


def _comparison_params(report: dict) -> dict[str, Any]:
    training = report["training"]
    return {
        **_shared_params(report),
        "oracle_sha256": report["inputs"]["oracle_sha256"],
        **_logistic_params(training),
        **_xgboost_params(training),
        **_calibration_params(training),
        **{f"xgboost_search.{trial['candidate']:02d}": json.dumps(trial["params"], sort_keys=True)
           for trial in training["xgboost"]["candidates"]},
    }


def _candidate_params(report: dict, name: str) -> dict[str, Any]:
    training = report["training"]
    params = _shared_params(report)
    if name == "logistic_regression":
        return params | _logistic_params(training)
    params |= _xgboost_params(training)
    return params | _calibration_params(training) if name == "xgboost_calibrated" else params


def _holdout_metrics(metrics: dict, only: str | None = None) -> dict[str, float]:
    """Flatten aggregate and payer results. Undefined values stay in evaluation.json only."""
    cohorts = {"overall": metrics["overall"]}
    cohorts |= {f"payer.{payer}": cohort for payer, cohort in metrics["per_payer"].items()}
    flat = {}
    for cohort_name, cohort in cohorts.items():
        prefix = f"synthetic_holdout.{cohort_name}"
        for key in ("n_claims", "n_denials", "denial_rate", "top_10pct_count"):
            flat[f"{prefix}.{key}"] = cohort[key]
        for model, values in cohort["models"].items():
            if only not in (None, model):
                continue
            model_prefix = prefix if only else f"{prefix}.{model}"
            flat |= {
                f"{model_prefix}.{key}": value for key, value in values.items()
                if key != "calibration_bins" and value is not None
            }
    return flat


def _copy_code(directory: Path) -> Path:
    package = directory / "denialguard"
    for name in CODE_FILES:
        destination = package / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_PACKAGE_DIR / name, destination)
    return package


def _requirements() -> list[str]:
    names = ["mlflow", "joblib", "numpy", "pandas", "scikit-learn"]
    requirements = [f"{name}=={version(name)}" for name in names]
    try:
        return [*requirements, f"xgboost-cpu=={version('xgboost-cpu')}"]
    except PackageNotFoundError:
        return [*requirements, f"xgboost=={version('xgboost')}"]


def _loopback_uri(uri: str) -> str:
    # Messages omit the URI because a rejected one may contain credentials.
    try:
        parts = urlsplit(uri)
        host, _ = parts.hostname, parts.port
        loopback = host == "localhost" or ipaddress.ip_address(host or "").is_loopback
    except ValueError:
        loopback = False
    if (
        not loopback
        or parts.scheme != "http"
        or parts.username is not None
        or parts.password is not None
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
    ):
        raise ValueError(
            "The MLflow tracking URI must be a loopback HTTP address without credentials, "
            "such as http://127.0.0.1:5000"
        )
    return f"http://{parts.netloc}"


def _check_server(uri: str) -> None:
    """Fail quickly on an unreachable server, ignoring proxies and redirects."""
    parts = urlsplit(uri)
    connection = HTTPConnection(parts.hostname, parts.port, timeout=5)
    try:
        connection.request("GET", "/health")
        status = connection.getresponse().status
    except (HTTPException, OSError) as error:
        raise TrackingError(f"No MLflow server is reachable at {uri}: {error}") from error
    finally:
        connection.close()
    if status != 200:
        raise TrackingError(f"The MLflow server at {uri} is not healthy (HTTP {status})")


def _source_revision() -> tuple[str, bool]:
    """Return the commit of the checkout this package runs from, and whether it is modified."""
    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments], cwd=_PACKAGE_DIR, check=True, capture_output=True, text=True
        ).stdout.strip()

    try:
        # An installed copy may sit inside an unrelated repository.
        git("ls-files", "--error-unmatch", "model_contract.py")
        return git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError) as error:
        raise TrackingError(
            "MLflow tracking records the Git commit, so run it from a DenialGuard Git checkout"
        ) from error


@contextmanager
def _mlflow_session(uri: str) -> Iterator[Any]:
    """Yield MLflow bound to one server, restoring its global settings afterwards.

    MLflow errors are raised as ``TrackingError``.
    """
    host = urlsplit(uri).hostname
    bypass = ",".join(filter(None, (os.environ.get("no_proxy") or os.environ.get("NO_PROXY"), host)))
    settings = {
        "NO_PROXY": bypass,
        "no_proxy": bypass,
        "MLFLOW_ALLOW_HTTP_REDIRECTS": "false",
        "MLFLOW_DISABLE_TELEMETRY": "true",
        "MLFLOW_DISABLE_AGENT_HINT": "1",
        "MLFLOW_HTTP_REQUEST_MAX_RETRIES": os.environ.get("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "3"),
        # Keep MLflow's run links off stdout, which carries the JSON report.
        "MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT": "true",
        # Otherwise MLflow copies pyproject.toml and uv.lock from the working directory.
        "MLFLOW_UV_AUTO_DETECT": "false",
    }
    # MLflow mirrors explicitly set URIs in these variables, so they are restored as well.
    uri_variables = ("MLFLOW_TRACKING_URI", "MLFLOW_REGISTRY_URI")
    previous = {name: os.environ.get(name) for name in (*settings, *uri_variables)}
    import_path, import_entries = sys.path, list(sys.path)
    os.environ.update(settings)
    try:
        try:
            import mlflow
            import mlflow.pyfunc
            from mlflow.telemetry import set_telemetry_client
        except ImportError as error:
            raise TrackingError(
                "MLflow tracking needs the optional dependency: uv sync --extra tracking"
            ) from error
        set_telemetry_client()  # Drops a client created by an earlier import.
        mlflow.set_tracking_uri(uri)
        mlflow.set_registry_uri(uri)
        try:
            yield mlflow
        except TrackingError:
            raise
        except Exception as error:
            raise TrackingError(f"MLflow tracking failed: {error}") from error
        finally:
            # None restores the MLflow default.
            mlflow.set_tracking_uri(previous["MLFLOW_TRACKING_URI"])
            mlflow.set_registry_uri(previous["MLFLOW_REGISTRY_URI"])
    finally:
        # Loading a model puts its temporary code directory on a new sys.path list.
        import_path[:] = import_entries
        sys.path = import_path
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
