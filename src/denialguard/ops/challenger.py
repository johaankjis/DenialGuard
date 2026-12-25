"""Train the calibrated XGBoost challenger with the accepted pipeline."""

from collections.abc import Mapping

import pandas as pd

from denialguard.models.train import ModelBundle, calibrate_xgboost, fit_models
from denialguard.ops.contract import SETTINGS, ReplaySettings

_DEVELOPMENT = ("train", "validation", "calibration")


def train_challenger(
    features: pd.DataFrame,
    claims: pd.DataFrame,
    splits: Mapping[str, pd.Index],
    *,
    submission_days: pd.Series,
    settings: ReplaySettings = SETTINGS,
) -> ModelBundle:
    """Fit, tune, and calibrate on the train, validation, and calibration splits.

    ``features`` and ``claims`` are indexed by claim ID, and ``submission_days``
    holds the simulation day of every claim in those three splits. The splits must
    be in strict chronological order. The holdout split is never read.
    """
    previous_end = None
    for name in _DEVELOPMENT:
        if len(splits[name]) == 0:
            raise ValueError(f"The {name} split has no claims")
        days = submission_days.loc[splits[name]]
        if days.isna().any():
            raise ValueError(f"The {name} split has claims without a submission day")
        if previous_end is not None and days.min() <= previous_end:
            raise ValueError(f"The {name} split must start after the preceding split ends")
        previous_end = days.max()

    train, validation, calibration = (splits[name] for name in _DEVELOPMENT)
    bundle = fit_models(
        features.loc[train], claims.loc[train, "denied"],
        features.loc[validation], claims.loc[validation, "denied"],
        training_days=submission_days.loc[train],
        seed=settings.training_seed,
        half_life_days=settings.half_life_days,
    )
    return calibrate_xgboost(
        bundle, features.loc[calibration], claims.loc[calibration, "denied"]
    )
