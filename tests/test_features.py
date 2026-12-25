from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from denialguard.features.build import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    build_features,
)
from denialguard.model_contract import FEATURE_COLUMNS as SHARED_FEATURE_COLUMNS

_SCORE_DAY = date(2025, 1, 1)
_PROVIDER_RATE = "provider_denial_rate_90d"
_PAYER_PROCEDURE_RATE = "payer_procedure_denial_rate_90d"


def _claim(claim_id, submitted, *, adjudicated=None, denied=None, **overrides):
    return {
        "claim_id": claim_id,
        "provider_id": "provider",
        "payer_id": "payer",
        "procedure_group": "imaging",
        "diagnosis_group": "back pain",
        "place_of_service": "office",
        "billed_amount": 100.0,
        "service_date": _SCORE_DAY + timedelta(days=submitted - 3),
        "submitted_date": _SCORE_DAY + timedelta(days=submitted),
        "adjudicated_date": (
            None if adjudicated is None else _SCORE_DAY + timedelta(days=adjudicated)
        ),
        "auth_on_file": True,
        "missing_field_count": 2,
        "possible_duplicate": False,
        "denied": denied,
        **overrides,
    }


def test_rates_use_exact_adjudication_window_and_valid_observed_outcomes():
    claims = pd.DataFrame([
        _claim("score", 0, adjudicated=14, denied=0),
        _claim("edge", -110, adjudicated=-90, denied=1, payer_id="other"),
        _claim("late", -115, adjudicated=-1, denied=0, provider_id="other"),
        _claim("overall", -20, adjudicated=-2, denied=1, procedure_group="other"),
        _claim("old", -120, adjudicated=-91, denied=0),
        _claim("same-day", -20, adjudicated=0, denied=0),
        _claim("future", -12, adjudicated=1, denied=0),
        _claim("invalid", 1, adjudicated=-4, denied=0),
        _claim("no-label", -20, adjudicated=-2),
        _claim("unadjudicated", -20, denied=0),
        _claim("next-day-score", 1),
    ])
    features = build_features(claims)
    prior = 2 / 3
    assert features.loc["score", _PROVIDER_RATE] == pytest.approx((2 + 20 * prior) / 22)
    assert features.loc["score", _PAYER_PROCEDURE_RATE] == pytest.approx(20 * prior / 21)
    assert features.loc["next-day-score", _PROVIDER_RATE] == pytest.approx((1 + 20 / 3) / 22)
    assert features.loc["next-day-score", _PAYER_PROCEDURE_RATE] == pytest.approx(20 / 3 / 22)


def test_expanding_medians_use_strictly_earlier_submissions():
    claims = pd.DataFrame([
        _claim("second", 0, billed_amount=240),
        _claim("old", -200, billed_amount=10),
        _claim("next", 1, billed_amount=60),
        _claim("first", 0, billed_amount=120),
        _claim("new-procedure", 0, billed_amount=990, procedure_group="labs"),
        _claim("future", 2, billed_amount=999),
        _claim("pending", -1, billed_amount=80),
        _claim("earlier", -4, billed_amount=20),
        _claim("decided-later", -6, billed_amount=100, adjudicated=8, denied=1),
    ], index=[8, 8, 5, 3, 0, 2, 9, 7, 1])
    features = build_features(claims)
    assert features.index.tolist() == claims["claim_id"].tolist()
    assert features.loc["first", "amount_vs_typical"] == 120 / 50
    assert features.loc["second", "amount_vs_typical"] == 240 / 50
    assert features.loc["next", "amount_vs_typical"] == 60 / 90
    assert features.loc["new-procedure", "amount_vs_typical"] == 1
    assert features.loc["old", "amount_vs_typical"] == 1


def test_configured_smoothing_cold_start_and_unseen_groups():
    claims = pd.DataFrame([
        _claim("old", -200, adjudicated=-190, denied=1),
        _claim("denied", -30, adjudicated=-15, denied=1),
        _claim("allowed", -30, adjudicated=-15, denied=0, payer_id="other", provider_id="other"),
        _claim("score", 0),
        _claim("new", 0, payer_id="new", provider_id="new"),
    ])
    features = build_features(claims, smoothing=2, cold_start_rate=0.23)
    assert features.loc["old", [_PROVIDER_RATE, _PAYER_PROCEDURE_RATE]].tolist() == [0.23, 0.23]
    assert features.loc["new", [_PROVIDER_RATE, _PAYER_PROCEDURE_RATE]].tolist() == [0.5, 0.5]
    assert features.loc["score", [_PROVIDER_RATE, _PAYER_PROCEDURE_RATE]].tolist() == [2 / 3, 2 / 3]
    unsmoothed = build_features(claims, smoothing=0)
    assert unsmoothed.loc["score", _PROVIDER_RATE] == 1
    assert unsmoothed.loc["new", _PROVIDER_RATE] == 0.5


def test_batch_and_serving_match_and_only_emit_allowlisted_features():
    claims = pd.DataFrame([
        _claim("score-z", 0, adjudicated=20, denied=1, billed_amount=250),
        _claim("past", -40, adjudicated=-20, denied=1),
        _claim("score-a", 0, adjudicated=20, denied=0),
        _claim("future", 1, adjudicated=21, denied=0),
    ]).assign(
        patient_id="patient",
        denial_reason="reason",
        p_denied=0.7,
        payer_requires_auth=True,
        sensitive_extra="secret",
    )
    for column in ("procedure_group", "diagnosis_group", "place_of_service"):
        claims[column] = claims[column].astype("category")
    scoring_ids = ["score-z", "score-a"]
    scoring = claims[claims["claim_id"].isin(scoring_ids)]
    payload = pd.DataFrame(scoring.drop(columns=["adjudicated_date", "denied"]).to_dict("records"))
    history = claims[claims["claim_id"].eq("past")]

    batch = build_features(claims)
    serving = build_features(payload, history=history)
    pd.testing.assert_frame_equal(serving, batch.loc[scoring_ids], check_exact=True)
    pd.testing.assert_frame_equal(
        serving, build_features(scoring, history=history), check_exact=True
    )
    assert FEATURE_COLUMNS is SHARED_FEATURE_COLUMNS
    assert tuple(serving.columns) == CATEGORICAL_FEATURES + NUMERIC_FEATURES
    assert serving.index.name == "claim_id"
    assert serving.loc["score-z", list(CATEGORICAL_FEATURES)].tolist() == [
        "payer", "imaging", "back pain", "office"
    ]
    assert serving.loc["score-z", "log_billed_amount"] == pytest.approx(np.log(250))
    assert serving.loc["score-z", [
        "auth_on_file", "missing_field_count", "possible_duplicate", "days_to_submit"
    ]].tolist() == [1, 2, 0, 3]

    # Explicit history excludes even scoring rows whose decisions precede other scores.
    no_history = build_features(claims, history=pd.DataFrame())
    assert no_history[_PROVIDER_RATE].eq(0.10).all()
    assert no_history["amount_vs_typical"].eq(1).all()


def test_timestamps_are_scored_as_simultaneous_within_a_utc_calendar_day():
    claims = pd.DataFrame([
        _claim("early", 0, submitted_date="2025-01-01T02:00:00Z", billed_amount=200),
        _claim("late", 0, submitted_date="2025-01-01T18:00:00Z", billed_amount=300),
        _claim("same-utc-day", -20, adjudicated=0, denied=1,
               adjudicated_date="2024-12-31T23:00:00-02:00"),
    ])
    features = build_features(claims)
    assert features.loc[["early", "late"], "amount_vs_typical"].tolist() == [2, 3]
    assert features.loc[["early", "late"], _PROVIDER_RATE].tolist() == [0.10, 0.10]


def test_duplicate_claim_ids_are_rejected():
    claims = pd.DataFrame([_claim("duplicate", 0), _claim("duplicate", 1)])
    with pytest.raises(ValueError, match="unique"):
        build_features(claims)
