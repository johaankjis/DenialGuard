"""Decide whether a challenger may replace the champion on one fresh holdout.

``evaluate_gate`` returns JSON-compatible values. Each entry of ``gates`` is
"pass", "fail", or "insufficient", and only a pass everywhere promotes:

    checks        every caller-supplied check is true, and there is at least one
    inputs        labels, payers, and both sets of predictions are valid
    ap_delta      average precision gain of at least ``min_ap_delta``
    ap_interval   paired bootstrap lower bound strictly above zero
    calibration   challenger calibration error of at most ``max_ece``
    payer_recall  no expected payer loses more than ``max_payer_recall_loss`` of
                  recall in its top 10%, with enough claims to judge each one

Invalid data blocks promotion with a reason instead of raising, so a replay can
record the failure. The metrics are then None.
"""

from collections.abc import Collection, Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from denialguard.models._checks import align_series
from denialguard.models.evaluate import evaluate_predictions
from denialguard.ops.contract import SETTINGS, ReplaySettings

PASS, FAIL, INSUFFICIENT = "pass", "fail", "insufficient"
_MODELS = ("champion", "challenger")
# Inclusive limits must hold in floating point: 1.0 - 0.95 is slightly above 0.05.
_ROUNDING = 1e-12


def evaluate_gate(
    claims: pd.DataFrame,
    champion: pd.Series,
    challenger: pd.Series,
    *,
    expected_payers: Collection[str],
    checks: Mapping[str, bool],
    settings: ReplaySettings = SETTINGS,
) -> dict[str, Any]:
    """Compare paired probabilities on the same claims; see the module docstring.

    ``claims`` is indexed by claim ID with ``denied`` and ``payer_id``. Rows are
    matched on claim ID, so input order cannot change the result. Payers outside
    ``expected_payers`` are reported but do not have a gate of their own.
    """
    if isinstance(expected_payers, str) or not expected_payers:
        raise ValueError("expected_payers must be a non-empty collection of payer IDs")
    expected = sorted(set(expected_payers))
    # Only true booleans count, so a value such as "false" cannot pass.
    checks = {
        name: isinstance(value, (bool, np.bool_)) and bool(value) for name, value in checks.items()
    }
    reasons = [f"Check failed: {name}" for name, passed in checks.items() if not passed]
    if not checks:
        reasons.append("No data, schema, or prediction checks were supplied")
    result: dict[str, Any] = {
        "settings_version": settings.version,
        "promote": False,
        "n_claims": len(claims),
        "n_denials": None,
        "champion_ap": None,
        "challenger_ap": None,
        "ap_delta": None,
        "ap_delta_interval": None,
        "champion_ece": None,
        "challenger_ece": None,
        "bootstrap": {
            "samples": settings.bootstrap_samples,
            "seed": settings.bootstrap_seed,
            "confidence": settings.bootstrap_confidence,
            "degenerate_samples": None,
        },
        "checks": checks,
        "gates": {
            "checks": PASS if checks and all(checks.values()) else FAIL,
            "inputs": PASS,
            "ap_delta": INSUFFICIENT,
            "ap_interval": INSUFFICIENT,
            "calibration": INSUFFICIENT,
            "payer_recall": INSUFFICIENT,
        },
        "payers": {},
        "unexpected_payers": [],
        "reasons": reasons,
    }
    gates = result["gates"]

    try:
        predictions = pd.DataFrame({
            name: align_series(scores, claims.index, name)
            for name, scores in zip(_MODELS, (champion, challenger), strict=True)
        }).sort_index()
        metrics = evaluate_predictions(claims["denied"], predictions, claims["payer_id"])
    except (TypeError, ValueError) as error:
        gates["inputs"] = FAIL
        reasons.append(f"Invalid gate inputs: {error}")
        return result

    overall = metrics["overall"]
    scores = overall["models"]
    result["n_denials"] = overall["n_denials"]
    for name in _MODELS:
        result[f"{name}_ap"] = scores[name]["average_precision"]
        result[f"{name}_ece"] = scores[name]["expected_calibration_error"]

    if result["challenger_ece"] <= settings.max_ece + _ROUNDING:
        gates["calibration"] = PASS
    else:
        gates["calibration"] = FAIL
        reasons.append(
            f"Challenger calibration error {result['challenger_ece']:.4f} exceeds {settings.max_ece}"
        )

    if 0 < overall["n_denials"] < overall["n_claims"]:
        delta = result["challenger_ap"] - result["champion_ap"]
        result["ap_delta"] = delta
        if delta >= settings.min_ap_delta - _ROUNDING:
            gates["ap_delta"] = PASS
        else:
            gates["ap_delta"] = FAIL
            reasons.append(
                f"Average precision gain {delta:.4f} is below {settings.min_ap_delta}"
            )
        outcomes = claims["denied"].reindex(predictions.index).to_numpy(dtype=int)
        interval, degenerate = _bootstrap_interval(outcomes, predictions, settings)
        result["bootstrap"]["degenerate_samples"] = degenerate
        result["ap_delta_interval"] = interval
        if interval is None:
            reasons.append(f"{degenerate} bootstrap samples contain a single outcome class")
        elif interval[0] > 0:
            gates["ap_interval"] = PASS
        else:
            gates["ap_interval"] = FAIL
            reasons.append(f"Bootstrap lower bound {interval[0]:.4f} is not above zero")
    else:
        reasons.append("The holdout does not contain both outcome classes")

    for payer in sorted({*expected, *metrics["per_payer"]}):
        result["payers"][payer] = _payer_comparison(
            metrics["per_payer"].get(payer), payer in expected, settings
        )
    result["unexpected_payers"] = [p for p in result["payers"] if p not in expected]
    statuses = set()
    for payer in expected:
        cohort = result["payers"][payer]
        statuses.add(cohort["status"])
        if cohort["status"] == INSUFFICIENT:
            reasons.append(
                f"{payer} has insufficient evidence: {cohort['n_claims']} claims, "
                f"{cohort['n_denials']} denials"
            )
        elif cohort["status"] == FAIL:
            reasons.append(
                f"{payer} top 10% recall falls by {cohort['recall_loss']:.4f}, "
                f"more than {settings.max_payer_recall_loss}"
            )
    gates["payer_recall"] = next(s for s in (FAIL, INSUFFICIENT, PASS) if s in statuses)

    result["promote"] = all(status == PASS for status in gates.values())
    return result


def _bootstrap_interval(
    outcomes: np.ndarray, predictions: pd.DataFrame, settings: ReplaySettings
) -> tuple[list[float] | None, int]:
    """Return the percentile interval of the paired gain and the degenerate sample count.

    Rows must be in claim ID order. Any single-class sample voids the interval,
    since dropping such samples would bias it.
    """
    champion, challenger = (predictions[name].to_numpy(dtype=float) for name in _MODELS)
    generator = np.random.Generator(np.random.PCG64(settings.bootstrap_seed))
    size = len(outcomes)
    deltas = []
    for _ in range(settings.bootstrap_samples):
        rows = generator.integers(0, size, size=size)
        sample = outcomes[rows]
        if 0 < sample.sum() < size:
            deltas.append(
                average_precision_score(sample, challenger[rows])
                - average_precision_score(sample, champion[rows])
            )
    degenerate = settings.bootstrap_samples - len(deltas)
    if degenerate:
        return None, degenerate
    tail = (1 - settings.bootstrap_confidence) / 2
    return [float(bound) for bound in np.quantile(deltas, [tail, 1 - tail])], 0


def _payer_comparison(
    cohort: dict[str, Any] | None, expected: bool, settings: ReplaySettings
) -> dict[str, Any]:
    claims = cohort["n_claims"] if cohort else 0
    denials = cohort["n_denials"] if cohort else 0
    comparison: dict[str, Any] = {
        "expected": expected,
        "status": INSUFFICIENT,
        "n_claims": claims,
        "n_denials": denials,
        "top_10pct_count": cohort["top_10pct_count"] if cohort else 0,
        "recall_loss": None,
    }
    for name in _MODELS:
        scores = cohort["models"][name] if cohort else {}
        comparison[name] = {
            key: scores.get(key) for key in
            ("average_precision", "recall_at_top_10pct", "expected_calibration_error")
        }
    if denials:
        comparison["recall_loss"] = (
            comparison["champion"]["recall_at_top_10pct"]
            - comparison["challenger"]["recall_at_top_10pct"]
        )
    if (
        claims >= settings.min_payer_claims
        and denials >= settings.min_payer_positives
        and claims - denials >= settings.min_payer_negatives
    ):
        within = comparison["recall_loss"] <= settings.max_payer_recall_loss + _ROUNDING
        comparison["status"] = PASS if within else FAIL
    return comparison
