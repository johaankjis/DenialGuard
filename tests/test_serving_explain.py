from datetime import date
from functools import cache

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
import xgboost

from denialguard.features.build import build_features
from denialguard.model_contract import CATEGORICAL_FEATURES, FEATURE_COLUMNS
from denialguard.models.packaging import CandidateModel
from denialguard.models.train import _feature_arrays, _margin, _tree_matrix
from denialguard.serving import explain
from denialguard.serving.explain import describe, top_factors, tree_contributions
from denialguard.serving.lookups import History
from test_serving_lookups import make_claims

HISTORY = History(1.5, 0.2, 0.2, 0.1, True, 500, 40, 30, date(2025, 7, 2))
CLAIM = {
    "payer_id": "PAYER_B", "provider_id": "PRV_1", "procedure_group": "lab_test",
    "diagnosis_group": "back_pain", "place_of_service": "office", "billed_amount": 1234.5,
    "service_date": "2025-06-01", "submitted_date": "2025-06-11", "auth_on_file": False,
    "missing_field_count": 2, "possible_duplicate": True,
}
STILL = "still scored this as raising risk"


@cache
def small_candidate():
    """Fit a quick early-stopped model that keeps trees past its selected round."""
    claims = make_claims()
    features = build_features(claims)
    categories, numbers = _feature_arrays(features, "features")
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(categories)
    matrix, labels = _tree_matrix(encoder, categories, numbers), claims["denied"].to_numpy()
    model = xgboost.XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.2, early_stopping_rounds=15,
        eval_metric="aucpr", n_jobs=1, random_state=0,
    )
    model.fit(matrix[:1500], labels[:1500], eval_set=[(matrix[1500:], labels[1500:])], verbose=False)
    margin = model.predict(matrix[1500:], output_margin=True).astype(float).reshape(-1, 1)
    calibrator = LogisticRegression().fit(margin, labels[1500:])
    return CandidateModel(
        "xgboost_calibrated", {"encoder": encoder, "xgboost": model, "calibrator": calibrator}
    )


def matrix_for(candidate, features):
    return _tree_matrix(candidate.encoder, *_feature_arrays(features, "features"))


def test_contributions_and_bias_equal_the_scored_margin():
    candidate = small_candidate()
    features = build_features(make_claims())
    contributions, bias = tree_contributions(candidate, features)
    margin = _margin(candidate, matrix_for(candidate, features))
    assert tuple(contributions.columns) == FEATURE_COLUMNS
    np.testing.assert_allclose(contributions.sum(axis=1) + bias, margin, rtol=0, atol=1e-5)
    # The margin in turn gives the probability that is returned.
    fitted = candidate.calibrator
    expected = 1 / (1 + np.exp(-(margin * fitted.coef_[0, 0] + fitted.intercept_[0])))
    np.testing.assert_allclose(candidate.predict(features).iloc[:, 0], expected, rtol=1e-12)


def test_the_round_limit_matters():
    candidate = small_candidate()
    booster = candidate.xgboost.get_booster()
    assert booster.num_boosted_rounds() > candidate.xgboost.best_iteration + 1
    matrix = matrix_for(candidate, build_features(make_claims()))
    every_round = booster.predict(xgboost.DMatrix(matrix), pred_contribs=True).sum(axis=1)
    assert np.abs(every_round - _margin(candidate, matrix)).max() > 0.01


def test_contributions_that_do_not_add_up_are_refused(monkeypatch):
    monkeypatch.setattr(explain, "_margin", lambda *_: np.full(len(make_claims()), 99.0))
    with pytest.raises(RuntimeError, match="add up"):
        tree_contributions(small_candidate(), build_features(make_claims()))


def test_one_hot_columns_are_summed_even_for_unseen_categories():
    candidate = small_candidate()
    features = build_features(make_claims()).head(50).copy()
    features["payer_id"] = "NEW_PAYER"
    contributions, _ = tree_contributions(candidate, features)
    matrix = matrix_for(candidate, features)
    payers = len(candidate.encoder.categories_[0])
    assert not matrix[:, :payers].any()
    raw = candidate.xgboost.get_booster().predict(
        xgboost.DMatrix(matrix), pred_contribs=True,
        iteration_range=(0, candidate.xgboost.best_iteration + 1),
    ).astype(float)
    np.testing.assert_allclose(contributions["payer_id"], raw[:, :payers].sum(axis=1), atol=1e-12)
    assert contributions["payer_id"].abs().max() > 0


def test_factors_are_positive_limited_and_ordered():
    values = dict.fromkeys(FEATURE_COLUMNS, 0.0)
    assert top_factors(values, CLAIM, HISTORY, frozenset()) == []
    values |= {"possible_duplicate": 0.5, "auth_on_file": 0.5, "payer_id": 0.1,
               "missing_field_count": 0.9, "days_to_submit": -3.0}
    factors = top_factors(values, CLAIM, HISTORY, frozenset())
    assert [factor["feature"] for factor in factors] == [
        "missing_field_count", "auth_on_file", "possible_duplicate"
    ]
    assert set(factors[0]) == {"feature", "message", "log_odds_contribution"}


@pytest.mark.parametrize(("feature", "changes", "expected", "still"), [
    ("auth_on_file", {"auth_on_file": False}, "No authorization is on file.", False),
    ("auth_on_file", {"auth_on_file": True}, "An authorization is on file.", True),
    ("missing_field_count", {"missing_field_count": 0}, "No fields are missing.", True),
    ("missing_field_count", {"missing_field_count": 1}, "1 field is missing.", False),
    ("missing_field_count", {"missing_field_count": 4}, "4 fields are missing.", False),
    ("possible_duplicate", {"possible_duplicate": True}, "is flagged as a possible duplicate", False),
    ("possible_duplicate", {"possible_duplicate": False}, "is not flagged", True),
    ("days_to_submit", {"submitted_date": "2025-06-01"}, "on the service date", False),
    ("days_to_submit", {"submitted_date": "2025-06-02"}, "1 day after", False),
    ("days_to_submit", {}, "10 days after", False),
    ("log_billed_amount", {}, "is $1,234.50.", False),
    ("log_billed_amount", {"billed_amount": 99.999}, "is about $100.00.", False),
    ("log_billed_amount", {"billed_amount": 0.001}, "is less than $0.01.", False),
    ("payer_id", {}, "The payer is PAYER_B.", False),
    ("procedure_group", {}, "The procedure group is lab test.", False),
])
def test_messages_state_the_value_of_the_claim(feature, changes, expected, still):
    message = describe(feature, {**CLAIM, **changes}, HISTORY)
    assert expected in message
    assert (STILL in message) is still


@pytest.mark.parametrize(("changes", "expected", "still"), [
    ({"amount_vs_typical": 1.8}, "about 1.80 times the typical amount", False),
    ({"amount_vs_typical": 0.5}, "about 0.50 times the typical amount", True),
    ({"amount_vs_typical": 0.0001}, "less than 0.01 times the typical amount", True),
    ({"amount_vs_typical": 1.0}, "close to the typical amount", True),
    ({"amount_vs_typical": 1.0, "has_typical_amount": False}, "No typical amount is available", True),
])
def test_amount_messages(changes, expected, still):
    message = describe("amount_vs_typical", CLAIM, HISTORY._replace(**changes))
    assert expected in message and (STILL in message) is still


@pytest.mark.parametrize(("feature", "rate", "count"), [
    ("provider_denial_rate_90d", "provider_rate", "provider_decisions"),
    ("payer_procedure_denial_rate_90d", "payer_procedure_rate", "payer_procedure_decisions"),
])
def test_rate_messages(feature, rate, count):
    above = describe(feature, CLAIM, HISTORY)
    assert "20.0% in the 90 days through 2025-07-02" in above and "10.0% overall" in above
    assert STILL not in above
    assert STILL in describe(feature, CLAIM, HISTORY._replace(**{rate: 0.05}))
    fallback = describe(feature, CLAIM, HISTORY._replace(**{rate: 0.1, count: 0}))
    assert "had no claim decisions" in fallback and "overall denial rate of 10.0%" in fallback
    cold = describe(feature, CLAIM, HISTORY._replace(**{rate: 0.1, count: 0, "overall_decisions": 0}))
    assert "default denial rate of 10.0%" in cold


@pytest.mark.parametrize("feature", CATEGORICAL_FEATURES)
def test_unseen_categories_are_described_as_unknown(feature):
    message = describe(feature, CLAIM, HISTORY, frozenset({feature}))
    assert "was not trained on this" in message
    assert str(CLAIM[feature]) not in message


def test_no_message_predicts_a_payer_decision():
    reassuring = {**CLAIM, "auth_on_file": True, "missing_field_count": 0, "possible_duplicate": False}
    for claim in (CLAIM, reassuring):
        for feature in FEATURE_COLUMNS:
            message = describe(feature, claim, HISTORY).lower()
            for phrase in ("because", "will deny", "will be denied", "likely", "caused"):
                assert phrase not in message
