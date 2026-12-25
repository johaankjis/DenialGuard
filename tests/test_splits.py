from datetime import date, timedelta

import pandas as pd
import pytest

from denialguard.features.splits import split_claim_ids, split_windows

_START = date(2024, 1, 1)


def _claim(claim_id, submitted, adjudicated, denied=0):
    return {
        "claim_id": claim_id,
        "submitted_date": _START + timedelta(days=submitted),
        "adjudicated_date": (
            None if adjudicated is None else _START + timedelta(days=adjudicated)
        ),
        "denied": denied,
    }


def test_split_windows_at_day_360():
    windows = split_windows(360)
    assert list(windows.items()) == [
        ("train", (12, 281)),
        ("validation", (282, 295)),
        ("calibration", (296, 309)),
        ("holdout", (310, 330)),
    ]
    assert split_windows(348)["train"][0] == 0
    with pytest.raises(ValueError, match="Insufficient calendar history"):
        split_windows(347)


def test_routing_observed_mature_claims_and_stable_order():
    claims = pd.DataFrame([
        _claim("holdout-z", 330, 360, 1),
        _claim("old", 11, 30),
        _claim("holdout-a", 330, 359),
        _claim("validation-last", 295, 315),
        _claim("calibration-first", 296, 310),
        _claim("missing-label", 329, 350, None),
        _claim("train-last", 281, 300),
        _claim("immature", 331, 350),
        _claim("holdout-first", 310, 339),
        _claim("invalid-chronology", 320, 319),
        _claim("train-first", 12, 32),
        _claim("validation-first", 282, 300),
        _claim("pending", 326, None),
        _claim("calibration-last", 309, 336),
        _claim("after-run", 330, 361),
    ])
    expected = {
        "train": ["train-first", "train-last"],
        "validation": ["validation-first", "validation-last"],
        "calibration": ["calibration-first", "calibration-last"],
        "holdout": ["holdout-first", "holdout-a", "holdout-z"],
    }
    for frame in (claims, claims.sample(frac=1, random_state=42)):
        actual = split_claim_ids(frame, simulation_start=_START.isoformat(), as_of_day=360)
        assert list(actual) == list(expected)
        for name, ids in expected.items():
            pd.testing.assert_index_equal(actual[name], pd.Index(ids, name="claim_id"))


def test_empty_cohorts_still_return_named_indexes():
    claims = pd.DataFrame([_claim("late", 331, 350)])
    actual = split_claim_ids(claims, simulation_start=pd.Timestamp(_START), as_of_day=360)
    for ids in actual.values():
        pd.testing.assert_index_equal(ids, pd.Index([], dtype=object, name="claim_id"))
