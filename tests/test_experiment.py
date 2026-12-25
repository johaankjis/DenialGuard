import argparse
import hashlib
import json
from pathlib import Path

import joblib
import pytest
import yaml

import denialguard.experiment as experiment
from denialguard.data.cli import _generate
from denialguard.model_contract import FEATURE_COLUMNS


ROOT = Path(__file__).resolve().parents[1]


def test_experiment_publishes_a_reviewable_holdout_and_replayable_model(tmp_path, monkeypatch):
    settings = yaml.safe_load((ROOT / "configs/simulator.yaml").read_text(encoding="utf-8"))
    settings["claim_count"] = 5000
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    dataset = tmp_path / "dataset"
    _generate(
        argparse.Namespace(
            simulator_config=settings_path,
            payer_rules=ROOT / "configs/payer_rules.yaml",
            output_dir=dataset,
            seed=42,
        )
    )

    steps = []
    holdout_feature_calls = []
    build_features = experiment.build_features

    def check_holdout_feature_boundary(claims, *, history=None):
        if history is not None:
            assert {"denied", "denial_reason", "adjudicated_date", "patient_id", "p_denied"}.isdisjoint(
                claims.columns
            )
            assert {"denied", "adjudicated_date"} <= set(history.columns)
            assert set(claims["claim_id"]).isdisjoint(history["claim_id"])
            assert history["submitted_date"].max() < claims["submitted_date"].min()
            holdout_feature_calls.append(len(claims))
            return build_features(claims, history=history)
        return build_features(claims)

    monkeypatch.setattr(experiment, "build_features", check_holdout_feature_boundary)

    def record_step(name, operation):
        def recorded(*args, **kwargs):
            result = operation(*args, **kwargs)
            steps.append(name)
            return result
        return recorded

    for name in ("_read_claims", "fit_models", "calibrate_xgboost", "predict_models", "evaluate_predictions"):
        monkeypatch.setattr(experiment, name, record_step(name, getattr(experiment, name)))
    verify_input = experiment._verify_input

    def verify_oracle_after_prediction(path, manifest):
        if path.name == "oracle.parquet":
            assert steps[-1] == "predict_models"
            steps.append("oracle")
        return verify_input(path, manifest)

    monkeypatch.setattr(experiment, "_verify_input", verify_oracle_after_prediction)

    output = tmp_path / "output"
    report = experiment.run_experiment(dataset, output, as_of_day=360, seed=42)
    assert steps == [
        "_read_claims", "fit_models", "calibrate_xgboost", "_read_claims",
        "predict_models", "oracle", "evaluate_predictions",
    ]
    assert report == json.loads((output / "evaluation.json").read_bytes())
    assert report["synthetic"] is True
    assert report["latest_mature_submission_day"] == 330
    assert holdout_feature_calls == [report["splits"]["holdout"]["claims"]]
    assert {
        name: (split["first_day"], split["last_day"])
        for name, split in report["splits"].items()
    } == {"train": (12, 281), "validation": (282, 295), "calibration": (296, 309), "holdout": (310, 330)}
    assert set(report["artifacts"]) == {"model.joblib", "precision-recall.png", "calibration.png"}
    for name, artifact in report["artifacts"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == artifact["sha256"]

    saved = joblib.load(output / "model.joblib")
    assert saved["feature_columns"] == FEATURE_COLUMNS
    assert saved["as_of_day"] == 360
    assert saved["bundle"].training_summary == report["training"]
    for name in ("precision-recall.png", "calibration.png"):
        assert (output / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    (dataset / "oracle.parquet").write_bytes(b"invalid synthetic oracle")
    rejected = tmp_path / "rejected"
    with pytest.raises(ValueError, match="oracle.parquet does not match"):
        experiment.run_experiment(dataset, rejected, as_of_day=360, seed=42)
    assert not rejected.exists()
