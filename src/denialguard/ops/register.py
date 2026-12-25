"""Record replay events and challengers in MLflow, keyed by caller-supplied event IDs.

Repeating a call with the same event ID and content continues or confirms the
earlier attempt and never creates a second run, model, or version. Reusing an ID
with different content is an error. This assumes one writer per experiment.

Runs carry a ``denialguard.lifecycle`` tag. Event runs go from ``started`` to
``complete``. Challenger runs go from ``started`` to ``model_logged``,
``model_verified``, ``registered`` (promotions only), and ``complete``. A run
that stops early is left FAILED or RUNNING until the call is repeated.

Existing registered versions are never changed. A new version is ``pending``
until it reproduces the expected predictions and is then tagged ``verified``.
Registration alone does not make a champion: the caller's ledger decides that.
"""

from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Any
import warnings

import pandas as pd

from denialguard.models.packaging import (
    OUTPUT_COLUMN,
    candidate_metadata,
    candidate_model,
    example_features,
    save_candidate,
)
from denialguard.models.train import ModelBundle
from denialguard.tracking import (
    _NOT_RECORDED,
    REGISTERED_NAMES,
    TrackingError,
    _calibration_params,
    _compare,
    _copy_code,
    _mlflow_session,
    _requirements,
    _xgboost_params,
    prepare_tracking,
    report_text,
)

CANDIDATE = "xgboost_calibrated"
REGISTERED_NAME = REGISTERED_NAMES[CANDIDATE]
EVENT_TAG = "denialguard.event_id"
KIND_TAG = "denialguard.event_kind"
CONTENT_TAG = "denialguard.content_sha256"
LIFECYCLE_TAG = "denialguard.lifecycle"
_EVENT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}")


class Registry:
    """MLflow access for one replay experiment on a loopback server.

    Construction checks the server and creates the experiment when it is absent.
    """

    def __init__(self, tracking_uri: str, experiment_name: str):
        self._target = prepare_tracking(tracking_uri, experiment_name)

    @property
    def tracking_uri(self) -> str:
        return self._target.uri

    def load(self, model_uri: str) -> Any:
        """Return the pyfunc model at a ``models:/`` URI. Models are trusted pickles."""
        if not model_uri.startswith("models:/"):
            raise ValueError("model_uri must be a models:/ URI")
        with _mlflow_session(self._target.uri) as mlflow:
            return mlflow.pyfunc.load_model(model_uri)

    def log_event(self, event_id: str, record: dict) -> str:
        """Store ``record`` as ``event.json`` in the event's run and return the run ID."""
        _check_event_id(event_id)
        text = report_text(record)
        with (
            _mlflow_session(self._target.uri) as mlflow,
            self._event_run(mlflow, event_id, "event", text) as (run_id, complete),
        ):
            if not complete:
                mlflow.log_text(text, "event.json")
        return run_id

    def log_challenger(
        self,
        event_id: str,
        bundle: ModelBundle,
        features: pd.DataFrame,
        expected: pd.Series,
        lineage: dict,
        *,
        promote: bool,
    ) -> dict:
        """Log the calibrated challenger, and register a version only if ``promote``.

        The logged model, and then the registered version, must reproduce
        ``expected`` on ``features``. ``lineage`` must be JSON-compatible and is
        stored as given. Returns ``run_id``, ``model_uri``, ``registered_version``
        (None without promotion), and ``reload_check``.
        """
        _check_event_id(event_id)
        if features.empty or not features.index.equals(expected.index):
            raise ValueError("features and expected must hold the same claims in the same order")
        promote = bool(promote)
        content = report_text({"lineage": lineage, "promote": promote})
        with (
            _mlflow_session(self._target.uri) as mlflow,
            self._event_run(mlflow, event_id, "challenger", content) as (run_id, complete),
        ):
            client = mlflow.MlflowClient()

            def advance(state: str) -> None:
                if not complete:
                    client.set_tag(run_id, LIFECYCLE_TAG, state)

            if not complete:
                training = bundle.training_summary
                mlflow.log_params({
                    "promote": promote,
                    "seed": training["seed"],
                    "half_life_days": training["half_life_days"],
                    **_xgboost_params(training),
                    **_calibration_params(training),
                })
                mlflow.log_text(report_text(lineage), "lineage.json")
                mlflow.log_text(report_text(training), "training.json")

            model_uri = self._logged_model(client, run_id)
            if model_uri is None:
                if complete:
                    raise TrackingError(f"The model logged for event {event_id!r} is missing")
                model_uri = self._log_model(mlflow, event_id, bundle)
            advance("model_logged")
            check = _verify(mlflow, model_uri, features, expected)
            advance("model_verified")

            version = None
            if promote:
                version = self._registered_version(client, event_id)
                if version is None:
                    if complete:
                        raise TrackingError(f"The version for event {event_id!r} is missing")
                    version = str(mlflow.register_model(model_uri, REGISTERED_NAME, tags={
                        "synthetic": "true",
                        "candidate": CANDIDATE,
                        "git_sha": self._target.git_sha,
                        EVENT_TAG: event_id,
                        LIFECYCLE_TAG: "pending",
                    }).version)
                advance("registered")
                model_uri = f"models:/{REGISTERED_NAME}/{version}"
                check = _verify(mlflow, model_uri, features, expected)
                if not complete:
                    client.set_model_version_tag(
                        REGISTERED_NAME, version, LIFECYCLE_TAG, "verified"
                    )
            if not complete:
                mlflow.log_text(
                    report_text({"synthetic": True, "model_uri": model_uri, **check}),
                    "reload-verification.json",
                )
        return {
            "run_id": run_id,
            "model_uri": model_uri,
            "registered_version": version,
            "reload_check": check,
        }

    @contextmanager
    def _event_run(
        self, mlflow, event_id: str, kind: str, content: str
    ) -> Iterator[tuple[str, bool]]:
        """Yield the event's run ID and whether an earlier call already completed it.

        An incomplete run is active inside the block and complete after it. The
        identifying tags are part of run creation, so no run lacks them.
        """
        digest = hashlib.sha256(content.encode()).hexdigest()
        client = mlflow.MlflowClient()
        experiment_id = self._target.experiment_id
        # A retried request may have created a duplicate run, so always use the first.
        runs = client.search_runs(
            [experiment_id],
            f"tags.`{EVENT_TAG}` = '{event_id}' AND tags.`{KIND_TAG}` = '{kind}'",
            order_by=["attributes.start_time ASC", "attributes.run_id ASC"],
            max_results=1,
        )
        run = runs[0] if runs else client.create_run(
            experiment_id, run_name=event_id, tags={
                EVENT_TAG: event_id,
                KIND_TAG: kind,
                CONTENT_TAG: digest,
                LIFECYCLE_TAG: "started",
                "synthetic": "true",
                "git_sha": self._target.git_sha,
                "git_dirty": str(self._target.git_dirty).lower(),
                # These replace the user, path, and remote that MLflow records by default.
                "mlflow.user": _NOT_RECORDED,
                "mlflow.source.name": "denialguard-replay",
                "mlflow.source.type": "LOCAL",
                "mlflow.source.git.commit": self._target.git_sha,
                "mlflow.source.git.branch": _NOT_RECORDED,
                "mlflow.source.git.repoURL": _NOT_RECORDED,
            },
        )
        run_id, tags = run.info.run_id, run.data.tags
        if tags.get(CONTENT_TAG) != digest:
            raise TrackingError(f"Event {event_id!r} was already logged with different content")
        if tags.get(LIFECYCLE_TAG) == "complete":
            if run.info.status != "FINISHED":  # Interrupted just before the run was closed.
                client.set_terminated(run_id)
            yield run_id, True
            return
        with mlflow.start_run(run_id=run_id, log_system_metrics=False):
            yield run_id, False
            client.set_tag(run_id, LIFECYCLE_TAG, "complete")

    def _logged_model(self, client, run_id: str) -> str | None:
        """Return the run's usable model URI, closing any upload that was interrupted."""
        ready = []
        for model in client.search_logged_models(
            [self._target.experiment_id], f"source_run_id = '{run_id}'"
        ):
            if str(model.status) == "READY":
                ready.append(model)
            elif str(model.status) == "PENDING":
                client.finalize_logged_model(model.model_id, "FAILED")
        if not ready:
            return None
        first = min(ready, key=lambda model: (model.creation_timestamp, model.model_id))
        return f"models:/{first.model_id}"

    def _log_model(self, mlflow, event_id: str, bundle: ModelBundle) -> str:
        model = candidate_model(bundle, CANDIDATE)
        example = example_features()
        with TemporaryDirectory(prefix="denialguard-package-") as temp:
            model_path = Path(temp) / "candidate.joblib"
            save_candidate(model, model_path)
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
                metadata=candidate_metadata(bundle, CANDIDATE),
                tags={
                    "synthetic": "true",
                    "git_sha": self._target.git_sha,
                    EVENT_TAG: event_id,
                },
            )
        return f"models:/{info.model_id}"

    @staticmethod
    def _registered_version(client, event_id: str) -> str | None:
        """Return the version already created for this event, if any."""
        versions = client.search_model_versions(
            f"name = '{REGISTERED_NAME}' AND tag.`{EVENT_TAG}` = '{event_id}'"
        )
        return str(min(int(item.version) for item in versions)) if versions else None


def _check_event_id(event_id: str) -> None:
    """Allow only characters that are safe in an MLflow filter string."""
    if not isinstance(event_id, str) or not _EVENT_ID.fullmatch(event_id):
        raise ValueError(
            "event_id must be 1 to 200 letters, digits, or ._:/- characters, "
            "starting with a letter or digit"
        )


def _verify(mlflow, model_uri: str, features: pd.DataFrame, expected: pd.Series) -> dict:
    """Reload a model from the server and require the expected probabilities."""
    reloaded = mlflow.pyfunc.load_model(model_uri).predict(features)
    if not reloaded.index.equals(expected.index):
        raise TrackingError(f"{model_uri} returned rows that do not match the features")
    check = _compare(expected, reloaded[OUTPUT_COLUMN])
    if not check["within_tolerance"]:
        raise TrackingError(f"{model_uri} does not reproduce the expected predictions: {check}")
    return check
