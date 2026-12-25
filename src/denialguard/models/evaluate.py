"""Evaluate denial probabilities overall and within each payer.

``evaluate_predictions`` returns this JSON-compatible structure::

    {
      "overall": COHORT,
      "per_payer": {payer_id: COHORT, ...}        # payer IDs sorted
    }

    COHORT = {
      "n_claims": int,
      "n_denials": int,
      "denial_rate": float,
      "top_10pct_count": int,                     # ceil(0.1 * n_claims)
      "models": {prediction_column: METRICS, ...} # input column order
    }

    METRICS = {
      "average_precision": float | None,
      "precision_at_top_10pct": float,
      "recall_at_top_10pct": float | None,
      "top_10pct_denials": int,
      "brier_score": float,
      "expected_calibration_error": float,
      "calibration_bins": [                       # always ten, ascending
        {"lower": float, "upper": float, "count": int,
         "mean_predicted": float | None, "observed_rate": float | None}, ...
      ]
    }

Nulls. With no denials in a cohort, average precision and recall are undefined
and are None. Precision is then 0.0, and Brier score and calibration error keep
their usual values. An empty calibration bin has None for both means and adds
nothing to the calibration error. A payer with no claims has no entry. Missing
inputs and an empty cohort are errors, never silently dropped.

Ties. The top 10% is ranked by probability descending, then claim ID ascending
as a string, so exactly ``top_10pct_count`` claims are selected. Average
precision is scikit-learn's noninterpolated form, which treats tied scores as
one threshold and so does not depend on claim ID.

Bins. Edges are 0.0, 0.1, ..., 1.0. Each bin includes its lower edge, and the
last bin also includes 1.0. Calibration error is the count-weighted mean of
|mean_predicted - observed_rate|. Per-payer values bin only that payer's claims.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from denialguard.models._checks import (
    align_series,
    binary_labels,
    check_claim_index,
    numeric_array,
)

CALIBRATION_BINS = 10


def evaluate_predictions(
    labels: pd.Series, predictions: pd.DataFrame, payer_ids: pd.Series
) -> dict[str, Any]:
    """Return metrics for every prediction column; see the module docstring.

    The inputs must hold the same claim IDs and are matched on them, so row
    order does not matter. Every prediction must be a probability in [0, 1].
    """
    if not isinstance(predictions, pd.DataFrame):
        raise TypeError("predictions must be a pandas DataFrame")
    if predictions.empty:
        raise ValueError("predictions must have at least one row and one column")
    names = list(predictions.columns)
    if not all(isinstance(name, str) for name in names) or len(set(names)) != len(names):
        raise ValueError("prediction columns must be unique strings")
    check_claim_index(predictions.index, "predictions")

    # Claim ID order makes a stable sort on score break ties by claim ID.
    predictions = predictions.sort_index()
    outcomes = binary_labels(labels, predictions.index, "labels")
    payers = align_series(payer_ids, predictions.index, "payer_ids").to_numpy(dtype=object)
    if not all(isinstance(payer, str) for payer in payers):
        raise ValueError("payer_ids must be non-null strings")
    scores = {name: numeric_array(predictions[name], name) for name in names}
    for name, values in scores.items():
        if ((values < 0) | (values > 1)).any():
            raise ValueError(f"{name} must contain probabilities between 0 and 1")

    return {
        "overall": _cohort_metrics(outcomes, scores),
        "per_payer": {
            payer: _cohort_metrics(
                outcomes[payers == payer],
                {name: values[payers == payer] for name, values in scores.items()},
            )
            for payer in sorted(set(payers))
        },
    }


def _cohort_metrics(outcomes: np.ndarray, scores: dict[str, np.ndarray]) -> dict[str, Any]:
    top_count = (len(outcomes) + 9) // 10  # Integer ceil avoids rounding in 0.1 * n.
    return {
        "n_claims": len(outcomes),
        "n_denials": int(outcomes.sum()),
        "denial_rate": float(outcomes.mean()),
        "top_10pct_count": top_count,
        "models": {
            name: _score_metrics(outcomes, values, top_count) for name, values in scores.items()
        },
    }


def _score_metrics(outcomes: np.ndarray, scores: np.ndarray, top_count: int) -> dict[str, Any]:
    denials = int(outcomes.sum())
    top = np.argsort(-scores, kind="stable")[:top_count]
    top_denials = int(outcomes[top].sum())
    bins, calibration_error = _calibration(outcomes, scores)
    return {
        "average_precision": (
            float(average_precision_score(outcomes, scores)) if denials else None
        ),
        "precision_at_top_10pct": top_denials / top_count,
        "recall_at_top_10pct": top_denials / denials if denials else None,
        "top_10pct_denials": top_denials,
        "brier_score": float(np.mean((scores - outcomes) ** 2)),
        "expected_calibration_error": calibration_error,
        "calibration_bins": bins,
    }


def _calibration(outcomes: np.ndarray, scores: np.ndarray) -> tuple[list[dict[str, Any]], float]:
    edges = np.arange(CALIBRATION_BINS + 1) / CALIBRATION_BINS
    assigned = np.searchsorted(edges[1:-1], scores, side="right")
    bins = []
    error = 0.0
    for index in range(CALIBRATION_BINS):
        members = assigned == index
        count = int(members.sum())
        predicted = float(scores[members].mean()) if count else None
        observed = float(outcomes[members].mean()) if count else None
        if count:
            error += count / len(scores) * abs(predicted - observed)
        bins.append(
            {
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "count": count,
                "mean_predicted": predicted,
                "observed_rate": observed,
            }
        )
    return bins, error
