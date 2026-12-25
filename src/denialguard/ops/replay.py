"""Run the point-in-time synthetic replay against a local MLflow registry."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from datetime import date, timedelta
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..data.validate import CLAIMS_SCHEMA, validate_claims
from ..experiment import _verify_input
from ..features.build import build_features
from ..features.splits import split_windows
from ..model_contract import FEATURE_COLUMNS
from ..models.packaging import OUTPUT_COLUMN, candidate_model
from .contract import REFERENCE_URI, SETTINGS
from .drift import fit_reference, measure_drift
from .ledger import canonical, open_ledger
from .monitoring import mature_claims, performance

EXPERIMENT = "denialguard-milestone-4-replay"
FROZEN_REFS = (
    REFERENCE_URI,
    "models:/denialguard-xgboost-raw/1",
    "models:/denialguard-xgboost-calibrated/1",
)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def source_digest():
    package = Path(__file__).resolve().parents[1]
    sources = {
        str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in package.rglob("*.py")
    }
    return digest(sources)


def prediction(model, features):
    if features.empty:
        return pd.Series(index=features.index, dtype=float, name=OUTPUT_COLUMN)
    schema = getattr(getattr(model, "metadata", None), "get_input_schema", lambda: None)()
    columns = schema.input_names() if schema else list(FEATURE_COLUMNS)
    if list(columns) != list(FEATURE_COLUMNS):
        raise ValueError("Registered model input schema differs from the available feature contract")
    scores = model.predict(features.loc[:, columns])
    if not scores.index.equals(features.index) or list(scores.columns) != [OUTPUT_COLUMN]:
        raise ValueError("Prediction schema or claim ordering mismatch")
    values = scores[OUTPUT_COLUMN].to_numpy(dtype=float)
    if not (np.isfinite(values) & (values >= 0) & (values <= 1)).all():
        raise ValueError("Invalid denial probability")
    return scores[OUTPUT_COLUMN]


class ReplayData:
    def __init__(self, directory, last_day):
        manifest = json.loads((directory / "manifest.json").read_bytes())
        self.start = date.fromisoformat(manifest["simulation_start"])
        if last_day > manifest["simulation_days"]:
            raise ValueError("Replay clock exceeds dataset coverage")
        path = directory / "claims.parquet"
        self.lineage = {
            "claims_sha256": _verify_input(path, manifest),
            "manifest_sha256": hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest(),
            "generator_configs": manifest["configs"],
        }
        # Read only submissions present through the requested clock horizon.
        if not pq.read_schema(path).equals(CLAIMS_SCHEMA):
            raise ValueError("Claims schema differs from the accepted Arrow contract")
        table = pq.read_table(path, filters=[("submitted_date", "<=", self.start + timedelta(days=last_day))])
        validate_claims(table, start_date=self.start, simulation_days=manifest["simulation_days"],
                        expected_count=len(table))
        claims = table.to_pandas()
        self.claims = claims.set_index("claim_id")
        self.days = (pd.to_datetime(self.claims["submitted_date"]) - pd.Timestamp(self.start)).dt.days
        # The builder consumes amounts and labels strictly before each row's own
        # submission. Later rows cannot affect earlier features in this cache.
        self.features = build_features(claims)

    def mature(self, day, bounds):
        return mature_claims(self.claims, simulation_start=self.start, as_of_day=day,
                             start_day=bounds[0], end_day=bounds[1])

    def splits(self, day, windows):
        return {name: self.mature(day, bounds).index for name, bounds in windows.items()}


def trigger_names(day, settings, manual_days, drift, metrics):
    triggers = []
    if (day - settings.first_day) % settings.monthly_days == 0:
        triggers.append("monthly")
    if day in manual_days:
        triggers.append("manual")
    if drift["triggered"]:
        triggers.append("input_drift")
    if metrics["triggered"]:
        triggers.append("performance_decline")
    return triggers


def emit(registry, ledger, record):
    event_id = record["event_id"]
    ledger.intent(event_id, record)
    return {**record, "run_id": registry.log_event(event_id, record)}


def retrain(registry, ledger, data, state, monitor, settings, champion_scores):
    from .challenger import train_challenger
    from .gate import evaluate_gate

    day = monitor["as_of_day"]
    windows = split_windows(day)
    splits = data.splits(day, windows)
    holdout = data.claims.loc[splits["holdout"]]
    if windows["holdout"][0] <= max(state["champion"]["development_end"], state["last_gate_end"]):
        raise RuntimeError("Gate holdout is not chronologically fresh")
    development_splits = {name: splits[name] for name in ("train", "validation", "calibration")}
    development_ids = splits["train"].append([splits["validation"], splits["calibration"]])
    bundle = train_challenger(
        data.features.loc[development_ids], data.claims.loc[development_ids], development_splits,
        submission_days=data.days.loc[development_ids], settings=settings,
    )
    features = data.features.loc[holdout.index]
    scores = prediction(candidate_model(bundle, "xgboost_calibrated"), features)
    gate = evaluate_gate(
        holdout, champion_scores.loc[holdout.index], scores,
        expected_payers=state["expected_payers"], settings=settings,
        checks={"claims_and_feature_schema": True, "aligned_finite_probabilities": True,
                "chronological_holdout": True, "mature_observed_labels": True},
    )
    event_id = monitoring_id(state, day, "retraining")
    event = {
        **monitor,
        "event_id": event_id,
        "kind": "retraining",
        "triggers": list(state["pending_triggers"]),
        "trigger_first_seen": dict(state["trigger_first_seen"]),
        "windows": windows,
        "split_counts": {name: len(ids) for name, ids in splits.items()},
        "gate": gate,
        "decision": "promote" if gate["promote"] else "keep_champion",
        "challenger_performance": performance(holdout, scores, reference_ap=None, settings=settings),
    }
    ledger.intent(event_id, event)
    model_ref = registry.log_challenger(event_id, bundle, features, scores, event, promote=gate["promote"])
    event["challenger"] = model_ref
    event["champion_after"] = state["champion"]
    if gate["promote"]:
        next_champion = {
            "model_uri": model_ref["model_uri"], "run_id": model_ref["run_id"],
            "development_end": windows["calibration"][1],
            "reference_ap": event["challenger_performance"]["ap"],
            "reference_window": windows["holdout"],
            "effective_day": day, "baseline": False,
        }
        event["champion_after"] = next_champion
    # The intent above is the pre-registration record, so publish the completed
    # record under the same event identity and atomically commit state afterward.
    tracked_event = {**event, "run_id": registry.log_event(event_id, event)}
    if gate["promote"]:
        transition(state, event["champion_after"], day, "promotion")
    state["pending_triggers"] = []
    state["trigger_first_seen"] = {}
    state["last_gate_end"] = windows["holdout"][1]
    return tracked_event


def transition(state, champion, day, reason):
    old = state["champion"]
    state["history"].append({"as_of_day": day, "reason": reason, "previous": old, "current": champion})
    state["champion"] = champion


def monitoring_id(state, day, kind):
    return f'{state["identity"]}-{day}-{kind}'


def run_replay(dataset_dir, output_dir, registry, *, settings=SETTINGS, manual_days=(),
               namespace=EXPERIMENT, through_day=None):
    through_day = settings.last_day if through_day is None else through_day
    if not settings.first_day <= through_day <= settings.last_day:
        raise ValueError("Requested as-of day is outside the replay clock")
    manual_days = sorted(set(manual_days))
    if any(not settings.first_day <= day <= settings.last_day for day in manual_days):
        raise ValueError("Manual trigger is outside the replay")
    if not np.isfinite(settings.half_life_days) or settings.half_life_days <= 0:
        raise ValueError("Recency half-life must be positive and finite")
    data = ReplayData(dataset_dir, through_day)
    config = {
        "settings": asdict(settings), "manual_days": manual_days, "namespace": namespace,
        "source_sha256": source_digest(),
    }
    config["tracking_uri"] = registry.tracking_uri
    identity = digest({"data": data.lineage, "config": config})[:24]
    lineage = {**data.lineage, "config": config, "config_sha256": digest(config)}
    load = cache(registry.load)

    with open_ledger(output_dir) as ledger:
        state = ledger.state()
        if state and state["identity"] != identity:
            raise ValueError("Existing ledger belongs to a different replay configuration or dataset")
        if state is None:
            bounds = split_windows(settings.first_day)["holdout"]
            cohort = data.mature(settings.first_day, bounds)
            features = data.features.loc[cohort.index]
            seed_scores = prediction(load(REFERENCE_URI), features)
            seed_metrics = performance(cohort, seed_scores, reference_ap=None, settings=settings)
            champion = {
                "model_uri": REFERENCE_URI, "run_id": "e90af0fca4e241d096cbff6470e55a80",
                "development_end": 309, "reference_ap": seed_metrics["ap"],
                "reference_window": bounds, "effective_day": settings.first_day, "baseline": True,
            }
            state = {
                "identity": identity, "last_day": settings.first_day - 1, "champion": champion,
                "expected_payers": sorted(cohort["payer_id"].unique()),
                "last_gate_end": bounds[1], "drift_reference": fit_reference(features, settings=settings),
                "history": [], "pending_triggers": [], "trigger_first_seen": {}, "lineage": lineage,
            }
            state["history"].append({
                "as_of_day": settings.first_day, "reason": "reference_seed",
                "previous": None, "current": champion,
            })
            record = emit(registry, ledger, {
                "event_id": monitoring_id(state, settings.first_day, "seed"), "kind": "seed",
                "as_of_day": settings.first_day, "champion": champion, "challenger_gate_passed": False,
                "lineage": lineage, "reference_performance": seed_metrics,
                "drift_reference": state["drift_reference"],
                "frozen_day_360_candidates": list(FROZEN_REFS),
                "frozen_day_360_comparison_run": "bde1290283a9493286d42ae326a1fa7e",
            })
            ledger.commit(state, [record])

        for day in range(state["last_day"] + 1, through_day + 1):
            windows = split_windows(day)
            holdout = data.mature(day, windows["holdout"])
            features = data.features.loc[holdout.index]
            champion = state["champion"]
            champion_scores = prediction(load(champion["model_uri"]), features)
            baseline_scores = prediction(load(REFERENCE_URI), features)
            metrics = performance(holdout, champion_scores, reference_ap=champion["reference_ap"], settings=settings)
            baseline = performance(holdout, baseline_scores,
                                   reference_ap=state["history"][0]["current"]["reference_ap"], settings=settings)
            input_bounds = (day - settings.monitoring_days + 1, day)
            observed = data.claims.index[data.days.between(*input_bounds)]
            drift = measure_drift(state["drift_reference"], data.features.loc[observed], settings=settings)
            triggers = trigger_names(day, settings, manual_days, drift, metrics)
            for trigger in triggers:
                if trigger not in state["pending_triggers"]:
                    state["pending_triggers"].append(trigger)
                    state["trigger_first_seen"][trigger] = day
            ready = windows["holdout"][0] > state["last_gate_end"]
            monitor = {
                "event_id": monitoring_id(state, day, "monitoring"), "kind": "monitoring",
                "as_of_day": day, "as_of_date": (data.start + timedelta(days=day)).isoformat(),
                "latest_mature_submission_day": day - settings.maturity_days,
                "latest_available_adjudication_day": day,
                "lineage": lineage, "champion": champion, "challenger": None,
                "triggers": triggers, "pending_triggers": list(state["pending_triggers"]),
                "holdout_window": windows["holdout"], "input_window": input_bounds,
                "input_count": len(observed), "drift": drift, "performance": metrics,
                "frozen_baseline_performance": baseline, "fresh_holdout_available": ready,
            }
            records = [emit(registry, ledger, monitor)]
            if state["pending_triggers"] and ready:
                records.append(retrain(registry, ledger, data, state, monitor, settings, champion_scores))
            state["last_day"] = day
            ledger.commit(state, records)
        return state, ledger.events()


def rollback(output_dir, registry, *, operation_id):
    """Restore a previous champion by its recorded immutable model version."""
    if not operation_id.strip():
        raise ValueError("Rollback operation ID is required")
    with open_ledger(output_dir) as ledger:
        state = ledger.state()
        if not state:
            raise ValueError("Replay ledger has no champion")
        day = state["last_day"]
        event_id = monitoring_id(state, day, f"rollback-{digest(operation_id)[:16]}")
        for record in ledger.events():
            if record["event_id"] == event_id:
                return record
        previous = state["history"][-1]["previous"]
        if previous is None or previous == state["champion"]:
            raise ValueError("No previous promoted champion is available")
        registry.load(previous["model_uri"])
        record = emit(registry, ledger, {
            "event_id": event_id, "kind": "rollback", "as_of_day": day,
            "champion": state["champion"], "champion_after": previous,
            "lineage": state["lineage"],
        })
        transition(state, previous, day, "rollback")
        ledger.commit(state, [record])
        return record


def main():
    from .register import Registry
    from .report import write_reports

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    parser.add_argument("--experiment-name", default=EXPERIMENT)
    parser.add_argument("--as-of-day", type=int, help="Stop after this clock tick, then resume in the same ledger")
    parser.add_argument("--manual-day", action="append", default=[], type=int)
    parser.add_argument("--half-life-days", type=float, default=SETTINGS.half_life_days)
    parser.add_argument("--frozen-comparison", type=Path)
    parser.add_argument("--rollback-id")
    args = parser.parse_args()
    if not args.rollback_id and not args.dataset_dir:
        parser.error("--dataset-dir is required for replay")
    registry = Registry(args.tracking_uri, args.experiment_name)
    if args.rollback_id:
        print(canonical(rollback(args.output_dir, registry, operation_id=args.rollback_id)))
    else:
        state, events = run_replay(
            args.dataset_dir, args.output_dir, registry, manual_days=args.manual_day,
            settings=replace(SETTINGS, half_life_days=args.half_life_days),
            namespace=args.experiment_name, through_day=args.as_of_day,
        )
        write_reports(args.output_dir, state, events, args.frozen_comparison)


if __name__ == "__main__":
    main()
