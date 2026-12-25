import json

import numpy as np
import pandas as pd
import pytest

from denialguard.models.evaluate import evaluate_predictions


def make_inputs(outcomes, scores, payers=None):
    index = pd.Index([f"C{i:03d}" for i in range(len(outcomes))], name="claim_id")
    return (
        pd.Series(outcomes, index=index),
        pd.DataFrame({"model": scores}, index=index, dtype=float),
        pd.Series(payers or ["P"] * len(outcomes), index=index),
    )


def overall(outcomes, scores):
    result = evaluate_predictions(*make_inputs(outcomes, scores))["overall"]
    return result, result["models"]["model"]


def test_hand_computed_metrics():
    cohort, metrics = overall([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1])
    assert (cohort["n_claims"], cohort["n_denials"], cohort["denial_rate"]) == (4, 2, 0.5)
    assert cohort["top_10pct_count"] == 1
    assert metrics["average_precision"] == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)
    assert metrics["precision_at_top_10pct"] == 1.0
    assert metrics["recall_at_top_10pct"] == 0.5
    assert metrics["brier_score"] == pytest.approx((0.01 + 0.64 + 0.09 + 0.01) / 4)
    assert metrics["expected_calibration_error"] == pytest.approx((0.1 + 0.8 + 0.3 + 0.1) / 4)


@pytest.mark.parametrize("size, expected", [(1, 1), (9, 1), (10, 1), (11, 2), (30, 3), (31, 4)])
def test_top_decile_count_rounds_up(size, expected):
    cohort, _ = overall([1] * size, [0.5] * size)
    assert cohort["top_10pct_count"] == expected


def test_top_decile_ties_use_claim_id_regardless_of_row_order():
    labels, predictions, payers = make_inputs([1, 0] + [0] * 8 + [1], [0.5] * 11)
    first = evaluate_predictions(labels, predictions, payers)
    # C000 and C001 are selected, holding one of the two denials.
    assert first["overall"]["models"]["model"]["top_10pct_denials"] == 1
    assert first["overall"]["models"]["model"]["recall_at_top_10pct"] == 0.5
    # Shuffling each input separately also proves alignment by claim ID.
    shuffled = evaluate_predictions(
        labels.sample(frac=1, random_state=1),
        predictions.sample(frac=1, random_state=2),
        payers.sample(frac=1, random_state=3),
    )
    assert json.dumps(shuffled) == json.dumps(first)


def test_calibration_bin_edges():
    _, metrics = overall([0, 0, 1, 1, 1], [0.0, 0.1, 0.3, 0.95, 1.0])
    bins = metrics["calibration_bins"]
    assert [b["count"] for b in bins] == [1, 1, 0, 1, 0, 0, 0, 0, 0, 2]
    assert bins[2]["mean_predicted"] is None and bins[2]["observed_rate"] is None
    assert bins[9]["mean_predicted"] == pytest.approx(0.975)
    # The last bin averages before comparing: 2/5 * |0.975 - 1|.
    assert metrics["expected_calibration_error"] == pytest.approx((0.1 + 0.7) / 5 + 0.4 * 0.025)


def test_no_denials_gives_nulls_and_keeps_calibration_metrics():
    _, metrics = overall([0, 0], [0.2, 0.4])
    assert metrics["average_precision"] is None
    assert metrics["recall_at_top_10pct"] is None
    assert metrics["precision_at_top_10pct"] == 0.0
    assert metrics["brier_score"] == pytest.approx(0.1)
    assert metrics["expected_calibration_error"] == pytest.approx(0.3)


def test_all_denied():
    _, metrics = overall([1, 1], [0.2, 0.4])
    assert metrics["average_precision"] == 1.0
    assert metrics["recall_at_top_10pct"] == 0.5


def test_each_payer_is_evaluated_as_its_own_cohort():
    outcomes, scores = [1, 0, 1, 0, 0], [0.2, 0.9, 0.8, 0.3, 0.1]
    labels, predictions, payers = make_inputs(outcomes, scores, ["B", "B", "A", "A", "C"])
    predictions["oracle"] = [0.7, 0.1, 0.8, 0.2, 0.1]
    result = evaluate_predictions(labels, predictions, payers)
    assert list(result["per_payer"]) == ["A", "B", "C"]
    for payer, cohort in result["per_payer"].items():
        rows = payers == payer
        alone = evaluate_predictions(labels[rows], predictions[rows], payers[rows])
        assert cohort == alone["overall"]
        assert list(cohort["models"]) == ["model", "oracle"]
    assert result["per_payer"]["C"]["models"]["oracle"]["average_precision"] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("bad", [-0.01, 1.01, np.nan, np.inf])
def test_rejects_invalid_probabilities(bad):
    with pytest.raises(ValueError):
        overall([0, 1], [0.5, bad])


@pytest.mark.parametrize("bad", [2, np.nan])
def test_rejects_invalid_labels(bad):
    with pytest.raises(ValueError, match="labels"):
        overall([0, bad], [0.5, 0.5])


def test_rejects_mismatched_duplicate_null_and_empty_inputs():
    labels, predictions, payers = make_inputs([0, 1], [0.1, 0.9])
    with pytest.raises(ValueError, match="do not match"):
        evaluate_predictions(labels.rename({"C000": "X"}), predictions, payers)
    with pytest.raises(ValueError, match="do not match"):
        evaluate_predictions(labels, predictions, payers.iloc[:1])
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_predictions(labels, predictions.rename({"C000": "C001"}), payers)
    with pytest.raises(ValueError, match="payer_ids"):
        evaluate_predictions(labels, predictions, payers.where(payers.index != "C000"))
    with pytest.raises(ValueError, match="at least one"):
        evaluate_predictions(labels.iloc[:0], predictions.iloc[:0], payers.iloc[:0])
