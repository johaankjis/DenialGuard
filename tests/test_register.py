"""Registry lifecycle tests against an isolated temporary MLflow server."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_models import make_slice
from test_tracking import client, server  # noqa: F401

from denialguard.models.packaging import OUTPUT_COLUMN, candidate_model
from denialguard.models.train import calibrate_xgboost, fit_models
from denialguard.ops.register import (
    EVENT_TAG, LIFECYCLE_TAG, REGISTERED_NAME, Registry,
)
from denialguard.tracking import TrackingError

LINEAGE = {"replay": "test", "day": 381, "holdout": [330, 350]}


@pytest.fixture(scope="module")
def challenger():
    X, y = make_slice("T", 300, 1)
    bundle = calibrate_xgboost(
        fit_models(X, y, *make_slice("V", 150, 2),
                   training_days=pd.Series(np.arange(300) % 270, index=X.index), seed=42),
        *make_slice("K", 150, 3),
    )
    features = make_slice("H", 60, 4)[0]
    return bundle, features, candidate_model(bundle, "xgboost_calibrated").predict(features)[
        OUTPUT_COLUMN
    ]


@pytest.fixture
def registry(server, request):  # noqa: F811
    return Registry(server, request.node.name)


@pytest.fixture
def versions(client):  # noqa: F811
    def read():
        return {
            str(item.version): (item.source, item.run_id, item.status, dict(item.tags),
                           item.last_updated_timestamp)
            for item in client.search_model_versions(f"name = '{REGISTERED_NAME}'")
        }
    return read


def _runs(client, registry):  # noqa: F811
    return client.search_runs([registry._target.experiment_id])


def _models(client, registry):  # noqa: F811
    return client.search_logged_models([registry._target.experiment_id])


def _fail_once(monkeypatch, owner, name, *, after=False, when=lambda *args, **kwargs: True):
    original = getattr(owner, name)
    pending = [True]

    def wrapper(*args, **kwargs):
        if pending and when(*args, **kwargs):
            pending.clear()
            if after:
                original(*args, **kwargs)
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, wrapper)


def test_events_are_logged_once(registry, client, tmp_path):  # noqa: F811
    record = {"day": 381, "signals": ["psi"], "ap": None}
    run_id = registry.log_event("replay/381/monitor", record)
    assert registry.log_event("replay/381/monitor", record) == run_id
    assert registry.log_event("replay/382/monitor", record) != run_id
    assert len(_runs(client, registry)) == 2
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.tags[LIFECYCLE_TAG] == "complete"
    assert run.data.tags["mlflow.user"] == "not recorded"
    path = client.download_artifacts(run_id, "event.json", str(tmp_path))
    assert json.loads(Path(path).read_text()) == record
    with pytest.raises(TrackingError, match="different content"):
        registry.log_event("replay/381/monitor", {**record, "day": 382})


@pytest.mark.parametrize("event_id", ["", "a' OR '1' = '1", "a`b", "x" * 201, None])
def test_unsafe_event_ids_are_rejected(registry, client, event_id):  # noqa: F811
    with pytest.raises(ValueError, match="event_id"):
        registry.log_event(event_id, {})
    assert not _runs(client, registry)


@pytest.mark.parametrize("tag_state", ["before", "after"])
def test_an_interrupted_event_is_completed_in_the_same_run(
    registry, client, monkeypatch, tag_state  # noqa: F811
):
    import mlflow

    event = f"interrupted-{tag_state}"
    _fail_once(monkeypatch, mlflow.MlflowClient, "set_tag", after=tag_state == "after",
               when=lambda self, run_id, key, value, *a, **k: value == "complete")
    with pytest.raises(KeyboardInterrupt):
        registry.log_event(event, {"day": 1})
    (run,) = _runs(client, registry)
    assert run.info.status == "FAILED"
    assert registry.log_event(event, {"day": 1}) == run.info.run_id
    (run,) = _runs(client, registry)
    assert (run.info.status, run.data.tags[LIFECYCLE_TAG]) == ("FINISHED", "complete")


def test_a_rejected_challenger_is_logged_without_registration(
    registry, client, versions, challenger  # noqa: F811
):
    before = versions()
    result = registry.log_challenger("rejected", *challenger, LINEAGE, promote=False)
    assert registry.log_challenger("rejected", *challenger, LINEAGE, promote=False) == result
    assert versions() == before
    assert result["registered_version"] is None
    assert result["reload_check"]["within_tolerance"] is True
    (model,) = _models(client, registry)
    assert result["model_uri"] == f"models:/{model.model_id}"
    assert model.source_run_id == result["run_id"]
    scores = registry.load(result["model_uri"]).predict(challenger[1])[OUTPUT_COLUMN]
    np.testing.assert_allclose(scores, challenger[2], atol=1e-8)
    assert {item.path for item in client.list_artifacts(result["run_id"])} == {
        "lineage.json", "training.json", "reload-verification.json",
    }
    with pytest.raises(TrackingError, match="different content"):
        registry.log_challenger("rejected", *challenger, LINEAGE, promote=True)
    # An event record may share the challenger's event ID.
    assert registry.log_event("rejected", {}) != result["run_id"]


def test_promotion_registers_one_verified_version_and_keeps_the_others(
    registry, client, versions, challenger  # noqa: F811
):
    first = registry.log_challenger("promoted-1", *challenger, LINEAGE, promote=True)
    before = versions()
    second = registry.log_challenger("promoted-2", *challenger, LINEAGE, promote=True)
    assert registry.log_challenger("promoted-2", *challenger, LINEAGE, promote=True) == second
    after = versions()
    assert {key: after[key] for key in before} == before
    assert len(after) == len(before) + 1
    assert first["model_uri"] != second["model_uri"]
    assert second["model_uri"] == f"models:/{REGISTERED_NAME}/{second['registered_version']}"
    version = client.get_model_version(REGISTERED_NAME, second["registered_version"])
    assert version.run_id == second["run_id"]
    assert (version.tags[EVENT_TAG], version.tags[LIFECYCLE_TAG]) == ("promoted-2", "verified")
    assert not client.get_registered_model(REGISTERED_NAME).aliases


@pytest.mark.parametrize("after", [False, True])
@pytest.mark.parametrize("stage", ["log_model", "register_model"])
def test_an_interrupted_promotion_resumes_without_duplicates(
    registry, client, versions, challenger, monkeypatch, stage, after  # noqa: F811
):
    import mlflow

    event = f"resume-{stage}-{after}"
    before = versions()
    owner = mlflow.pyfunc if stage == "log_model" else mlflow
    _fail_once(monkeypatch, owner, stage, after=after)
    with pytest.raises(KeyboardInterrupt):
        registry.log_challenger(event, *challenger, LINEAGE, promote=True)
    (run,) = _runs(client, registry)
    assert run.info.status == "FAILED"
    result = registry.log_challenger(event, *challenger, LINEAGE, promote=True)
    assert result["run_id"] == run.info.run_id
    assert len(_runs(client, registry)) == len(_models(client, registry)) == 1
    assert set(versions()) - set(before) == {result["registered_version"]}
    (run,) = _runs(client, registry)
    assert (run.info.status, run.data.tags[LIFECYCLE_TAG]) == ("FINISHED", "complete")


def test_an_upload_cut_off_midway_is_closed_and_replaced(
    registry, client, challenger, monkeypatch  # noqa: F811
):
    import mlflow

    def killed(*args, **kwargs):
        mlflow.initialize_logged_model(name="model")  # A hard kill leaves this PENDING.
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(mlflow.pyfunc, "log_model", killed)
        with pytest.raises(KeyboardInterrupt):
            registry.log_challenger("cut-off", *challenger, LINEAGE, promote=False)
    (partial,) = _models(client, registry)
    result = registry.log_challenger("cut-off", *challenger, LINEAGE, promote=False)
    statuses = {model.model_id: str(model.status) for model in _models(client, registry)}
    assert statuses.pop(partial.model_id) == "FAILED"
    assert statuses == {result["model_uri"].removeprefix("models:/"): "READY"}


def test_a_model_that_does_not_round_trip_is_never_registered(
    registry, client, versions, challenger  # noqa: F811
):
    bundle, features, expected = challenger
    before = versions()
    with pytest.raises(TrackingError, match="does not reproduce"):
        registry.log_challenger("bad", bundle, features, expected + 0.01, LINEAGE, promote=True)
    assert versions() == before
    (run,) = _runs(client, registry)
    assert (run.info.status, run.data.tags[LIFECYCLE_TAG]) == ("FAILED", "model_logged")
    with pytest.raises(ValueError, match="same order"):
        registry.log_challenger("bad", bundle, features, expected[::-1], LINEAGE, promote=True)


def test_only_registry_model_uris_can_be_loaded(registry):
    with pytest.raises(ValueError, match="models:/"):
        registry.load("s3://bucket/model")
