"""Run and publish the pre-policy-change synthetic model experiment."""

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import precision_recall_curve

from denialguard.features.build import build_features
from denialguard.features.splits import split_claim_ids, split_windows
from denialguard.model_contract import FEATURE_COLUMNS, MODEL_NAMES
from denialguard.models.evaluate import evaluate_predictions
from denialguard.models.train import calibrate_xgboost, fit_models, predict_models
from denialguard.tracking import (
    DEFAULT_EXPERIMENT_NAME,
    TrackingError,
    prepare_tracking,
    report_text,
    track_experiment,
)

_SCORING_ONLY = ("patient_id", "denied", "denial_reason", "adjudicated_date")
_PLOT_LABELS = {
    "logistic_regression": "Logistic regression",
    "xgboost_raw": "XGBoost",
    "xgboost_calibrated": "XGBoost calibrated",
    "oracle": "Synthetic oracle",
}
_COLORS = ("#16697a", "#bd4f00", "#6a4c93", "#333333")


@contextmanager
def _timed(timings: dict[str, float], name: str) -> Iterator[None]:
    started = perf_counter()
    yield
    timings[name] = perf_counter() - started


def _read_claims(path: Path, filters: list[tuple]) -> pd.DataFrame:
    return pq.read_table(path, filters=filters).to_pandas()


def _hash_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _verify_input(path: Path, manifest: dict) -> str:
    digest = _hash_file(path)
    if digest != manifest["files"][path.name]["sha256"]:
        raise ValueError(f"{path.name} does not match the dataset manifest SHA-256")
    return digest


def _precision_recall_plot(
    labels: pd.Series, scores: pd.DataFrame, metrics: dict, output: Path
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    try:
        for (name, probability), color in zip(scores.items(), _COLORS, strict=True):
            precision, recall, _ = precision_recall_curve(labels, probability)
            ap = metrics[name]["average_precision"]
            summary = f"AP {ap:.3f}" if ap is not None else "AP undefined"
            ax.step(recall, precision, where="post", color=color, linewidth=1.7,
                    label=f"{_PLOT_LABELS[name]} ({summary})")
        ax.axhline(labels.mean(), color="#777777", linestyle=":",
                   label=f"Holdout prevalence ({labels.mean():.1%})")
        ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
               title="Precision–recall on the synthetic holdout")
        ax.legend(loc="upper right", frameon=False)
        ax.grid(alpha=0.2)
        fig.savefig(output, dpi=160)
    finally:
        plt.close(fig)


def _calibration_plot(metrics: dict, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    try:
        ax.plot([0, 1], [0, 1], color="#777777", linestyle=":", label="Perfect calibration")
        for (name, values), color in zip(metrics.items(), _COLORS, strict=True):
            points = [point for point in values["calibration_bins"] if point["count"]]
            ax.plot([point["mean_predicted"] for point in points],
                    [point["observed_rate"] for point in points], "o-", color=color,
                    linewidth=1.7, markersize=4, label=_PLOT_LABELS[name])
        ax.set(xlabel="Mean predicted probability", ylabel="Observed denial fraction",
               xlim=(0, 1), ylim=(0, 1.02), title="Calibration on the synthetic holdout")
        ax.legend(loc="upper left", frameon=False)
        ax.grid(alpha=0.2)
        fig.savefig(output, dpi=160)
    finally:
        plt.close(fig)


def run_experiment(
    dataset_dir: Path,
    output_dir: Path,
    *,
    as_of_day: int,
    seed: int,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
) -> dict:
    """Fit once on chronological slices and evaluate the final holdout once.

    With ``tracking_uri``, a loopback MLflow server also records the experiment
    and registers each candidate, and the report gains ``mlflow`` and
    ``mlflow_reload``. If tracking fails, no output directory is published.
    """
    if output_dir.exists():
        raise ValueError(f"Output directory already exists: {output_dir}")
    if not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")

    tracking = None if tracking_uri is None else prepare_tracking(tracking_uri, experiment_name)
    timings: dict[str, float] = {}

    manifest = json.loads((dataset_dir / "manifest.json").read_bytes())
    start = date.fromisoformat(manifest["simulation_start"])
    if as_of_day >= manifest["simulation_days"]:
        raise ValueError("as_of_day is outside the synthetic dataset timeline")
    windows = split_windows(as_of_day)
    as_of_date = start + timedelta(days=as_of_day)
    holdout_start = start + timedelta(days=windows["holdout"][0])
    holdout_end = start + timedelta(days=windows["holdout"][1])
    claims_path = dataset_dir / "claims.parquet"
    claims_hash = _verify_input(claims_path, manifest)

    development = _read_claims(claims_path, [("submitted_date", "<", holdout_start)])
    splits = split_claim_ids(development, simulation_start=start, as_of_day=as_of_day)
    if any(splits[name].empty for name in ("train", "validation", "calibration")):
        raise ValueError("Each development window must contain mature claims")
    indexed = development.set_index("claim_id")
    with _timed(timings, "development_features"):
        development_X = build_features(development)
    train, validation, calibration = (splits[name] for name in ("train", "validation", "calibration"))
    training_days = indexed.loc[train, "submitted_date"].map(lambda submitted: (submitted - start).days)

    with _timed(timings, "fit_and_search"):
        model = fit_models(
            development_X.loc[train], indexed.loc[train, "denied"],
            development_X.loc[validation], indexed.loc[validation, "denied"],
            training_days=training_days, seed=seed,
        )
    with _timed(timings, "calibration"):
        model = calibrate_xgboost(
            model, development_X.loc[calibration], indexed.loc[calibration, "denied"]
        )

    holdout = _read_claims(
        claims_path, [("submitted_date", ">=", holdout_start), ("submitted_date", "<=", holdout_end)]
    )
    splits["holdout"] = split_claim_ids(
        holdout, simulation_start=start, as_of_day=as_of_day
    )["holdout"]
    if splits["holdout"].empty:
        raise ValueError("Holdout window must contain mature claims")
    holdout = holdout.set_index("claim_id", drop=False).loc[splits["holdout"]]
    scoring_rows = holdout.drop(columns=list(_SCORING_ONLY)).reset_index(drop=True)
    with _timed(timings, "holdout_features"):
        holdout_X = build_features(scoring_rows, history=development)
    with _timed(timings, "holdout_prediction"):
        predictions = predict_models(model, holdout_X)
    if tuple(predictions.columns) != MODEL_NAMES or not predictions.index.equals(holdout.index):
        raise ValueError("Model predictions must align with the holdout claims and model names")

    oracle_path = dataset_dir / "oracle.parquet"
    oracle_hash = _verify_input(oracle_path, manifest)
    oracle = pq.ParquetFile(oracle_path).read(columns=["claim_id", "p_denied"]).to_pandas()
    predictions["oracle"] = oracle.set_index("claim_id", verify_integrity=True).loc[
        holdout.index, "p_denied"
    ]
    labels = holdout["denied"]
    with _timed(timings, "evaluation"):
        metrics = evaluate_predictions(labels, predictions, holdout["payer_id"].astype(str))

    evaluation = {
        "synthetic": True,
        "seed": seed,
        "as_of_day": as_of_day,
        "as_of_date": as_of_date.isoformat(),
        "simulation_start": start.isoformat(),
        "latest_mature_submission_day": as_of_day - 30,
        "inputs": {
            "claims_sha256": claims_hash,
            "oracle_sha256": oracle_hash,
            "dataset_seed": manifest["seed"],
            "simulator_seed": manifest["simulator_seed"],
            "configs": manifest["configs"],
        },
        "splits": {
            name: {
                "first_day": first,
                "last_day": last,
                "first_date": (start + timedelta(days=first)).isoformat(),
                "last_date": (start + timedelta(days=last)).isoformat(),
                "claims": len(splits[name]),
                "denials": int((labels if name == "holdout" else indexed.loc[splits[name], "denied"]).sum()),
            }
            for name, (first, last) in windows.items()
        },
        "training": model.training_summary,
        "metrics": metrics,
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".denialguard-training-", dir=output_dir.parent) as temp:
        stage = Path(temp) / "output"
        stage.mkdir()
        model_path = stage / "model.joblib"
        joblib.dump(
            {"bundle": model, "feature_columns": FEATURE_COLUMNS, "seed": seed,
             "as_of_day": as_of_day, "simulation_start": start.isoformat()},
            model_path, compress=3,
        )
        overall_metrics = metrics["overall"]["models"]
        _precision_recall_plot(labels, predictions, overall_metrics, stage / "precision-recall.png")
        _calibration_plot(overall_metrics, stage / "calibration.png")
        evaluation["artifacts"] = {
            name: {"sha256": _hash_file(stage / name)}
            for name in ("model.joblib", "precision-recall.png", "calibration.png")
        }
        if tracking is not None:
            evaluation = track_experiment(
                tracking, evaluation, model,
                holdout_features=holdout_X, predictions=predictions[list(MODEL_NAMES)],
                timings=timings,
                artifacts=(stage / "precision-recall.png", stage / "calibration.png"),
            )
        (stage / "evaluation.json").write_text(report_text(evaluation), encoding="utf-8")
        stage.rename(output_dir)
    return evaluation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Milestone 1 dataset directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory")
    parser.add_argument("--as-of-day", type=int, default=360)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tracking-uri",
        help="Track the run on this loopback MLflow server, such as http://127.0.0.1:5000",
    )
    parser.add_argument(
        "--experiment-name", default=DEFAULT_EXPERIMENT_NAME,
        help="MLflow experiment, used with --tracking-uri (default: %(default)s)",
    )
    args = parser.parse_args()
    try:
        report = run_experiment(
            args.dataset_dir, args.output_dir, as_of_day=args.as_of_day, seed=args.seed,
            tracking_uri=args.tracking_uri, experiment_name=args.experiment_name,
        )
    except (KeyError, OSError, TrackingError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
