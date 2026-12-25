from dataclasses import replace

import pandas as pd
import pytest
from test_models import make_slice

from denialguard.models.packaging import candidate_model
from denialguard.models.train import calibrate_xgboost, fit_models
from denialguard.ops.challenger import train_challenger
from denialguard.ops.contract import SETTINGS


@pytest.fixture(scope="module")
def inputs():
    slices = {
        "train": make_slice("T", 300, 1), "validation": make_slice("V", 150, 2),
        "calibration": make_slice("K", 150, 3), "holdout": make_slice("H", 50, 4),
    }
    starts = {"train": (0, 270), "validation": (270, 14), "calibration": (284, 14),
              "holdout": (298, 21)}
    features = pd.concat([X for X, _ in slices.values()])
    claims = pd.concat([y for _, y in slices.values()]).to_frame("denied")
    days = pd.concat([
        pd.Series([starts[name][0] + i % starts[name][1] for i in range(len(y))], index=y.index)
        for name, (_, y) in slices.items()
    ])
    return features, claims, {name: y.index for name, (_, y) in slices.items()}, days


def test_the_challenger_is_the_accepted_pipeline_and_ignores_the_holdout(inputs):
    features, claims, splits, days = inputs
    hidden = claims["denied"].astype(float).mask(claims.index.isin(splits["holdout"]))
    bundle = train_challenger(
        features, hidden.to_frame(), splits, submission_days=days,
        settings=replace(SETTINGS, half_life_days=30.0),
    )
    train, validation, calibration = (splits[k] for k in ("train", "validation", "calibration"))
    y = claims["denied"]
    accepted = calibrate_xgboost(
        fit_models(features.loc[train], y[train], features.loc[validation], y[validation],
                   training_days=days[train], seed=42, half_life_days=30.0),
        features.loc[calibration], y[calibration],
    )
    assert bundle.training_summary == accepted.training_summary
    pd.testing.assert_frame_equal(*(
        candidate_model(item, "xgboost_calibrated").predict(features.loc[splits["holdout"]])
        for item in (bundle, accepted)
    ))


def test_splits_must_be_chronological_and_complete(inputs):
    features, claims, splits, days = inputs
    swapped = {**splits, "validation": splits["calibration"], "calibration": splits["validation"]}
    with pytest.raises(ValueError, match="calibration split must start after"):
        train_challenger(features, claims, swapped, submission_days=days)
    with pytest.raises(ValueError, match="validation split has no claims"):
        train_challenger(features, claims, {**splits, "validation": pd.Index([])},
                         submission_days=days)
