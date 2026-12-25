"""MLflow pyfunc that scores raw claims with the packaged champion.

This module ships inside the package, so it must not import MLflow, and every
project module it imports must be listed in ``package.CODE_FILES``.
"""

from datetime import date
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from denialguard.features.build import build_features
from denialguard.model_contract import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from denialguard.models.packaging import (
    OUTPUT_COLUMN,
    CandidateModel,
    _load_pyfunc as load_candidate,
)

from .contract import (
    MAX_LOOKUP_AGE_DAYS,
    RESPONSE_COLUMNS,
    RequestError,
    risk_band,
    validate_claims,
)
from .explain import top_factors, tree_contributions
from .lookups import History, Lookups

CANDIDATE_FILE = "candidate.joblib"
LOOKUPS_FILE = "lookups.json"
PACKAGE_FILE = "package.json"
# pandas cannot represent dates before late 1677.
_EARLIEST_SERVICE_DATE = date(1678, 1, 1)
_NO_HISTORY = pd.DataFrame(columns=[
    "submitted_date", "adjudicated_date", "denied", "billed_amount",
    "provider_id", "payer_id", "procedure_group",
])


class DenialModel:
    """Score raw claims and explain which details raised the score."""

    def __init__(self, candidate: CandidateModel, lookups: Lookups, model_version: str):
        if candidate.name != "xgboost_calibrated":
            raise ValueError("Serving needs the calibrated XGBoost candidate")
        # Otherwise a factor that raises the raw score would lower the probability.
        if not candidate.calibrator.coef_[0, 0] > 0:
            raise ValueError("The calibration must preserve the raw ranking")
        self.candidate = candidate
        self.lookups = lookups
        self.model_version = model_version
        self._categories = {
            name: frozenset(values)
            for name, values in zip(
                CATEGORICAL_FEATURES, candidate.encoder.categories_, strict=True
            )
        }

    def predict(self, claims: pd.DataFrame) -> pd.DataFrame:
        """Return ``RESPONSE_COLUMNS`` in input row order, or raise without any score."""
        claims = validate_claims(claims)
        if claims.empty:
            raise RequestError("At least one claim is required")
        features, histories, days = self._features(claims)
        probabilities = self.candidate.predict(features)[OUTPUT_COLUMN]
        contributions, _ = tree_contributions(self.candidate, features)
        rows = [
            self._response(claim, history, day, probability, contribution)
            for claim, history, day, probability, contribution in zip(
                claims.to_dict("records"), histories, days, probabilities,
                contributions.to_dict("records"), strict=True,
            )
        ]
        return pd.DataFrame(rows, columns=list(RESPONSE_COLUMNS))

    def features(self, claims: pd.DataFrame) -> pd.DataFrame:
        """Return the engineered features that ``predict`` scores."""
        return self._features(validate_claims(claims))[0]

    def _features(self, claims: pd.DataFrame) -> tuple[pd.DataFrame, list[History], list[int]]:
        days = [self.lookups.day(date.fromisoformat(value)) for value in claims["submitted_date"]]
        last_day = self.lookups.as_of_day + MAX_LOOKUP_AGE_DAYS
        for row, day in enumerate(days):
            if not self.lookups.first_day <= day <= last_day:
                raise RequestError(
                    f"Row {row}: submitted_date is outside the period this model can score"
                )
            if date.fromisoformat(claims.at[row, "service_date"]) < _EARLIEST_SERVICE_DATE:
                raise RequestError(f"Row {row}: service_date is too early to score")
        # The accepted builder computes the direct features. Its history features are
        # constants here, because it gets no history, and the lookups replace them.
        features = build_features(
            claims.assign(claim_id=[str(row) for row in range(len(claims))]), history=_NO_HISTORY
        )
        histories = [
            self.lookups.history(
                day, provider=claim.provider_id, payer=claim.payer_id,
                procedure=claim.procedure_group, billed_amount=claim.billed_amount,
            )
            for day, claim in zip(days, claims.itertuples(index=False), strict=True)
        ]
        features["amount_vs_typical"] = [item.amount_vs_typical for item in histories]
        features["provider_denial_rate_90d"] = [item.provider_rate for item in histories]
        features["payer_procedure_denial_rate_90d"] = [
            item.payer_procedure_rate for item in histories
        ]
        # XGBoost works in float32. Only an extreme amount can overflow it.
        with np.errstate(over="ignore"):
            finite = np.isfinite(
                features[list(NUMERIC_FEATURES)].to_numpy(dtype=float).astype(np.float32)
            ).all(axis=1)
        if not finite.all():
            raise RequestError(f"Row {int(np.argmin(finite))}: billed_amount is too large to score")
        return features, histories, days

    def _response(
        self, claim: dict[str, Any], history: History, day: int, probability: float,
        contributions: dict[str, float],
    ) -> dict[str, Any]:
        unseen = [name for name, known in self._categories.items() if claim[name] not in known]
        warnings = [f"unseen_category:{name}" for name in unseen]
        if not history.provider_decisions:
            warnings.append("unseen_provider")
        # The day after the snapshot still uses complete history.
        if day > self.lookups.as_of_day + 1:
            warnings.append(f"lookup_stale:{day - self.lookups.as_of_day}")
        return {
            "denial_probability": float(probability),
            "risk_band": risk_band(probability),
            "factors": top_factors(contributions, claim, history, frozenset(unseen)),
            "warnings": warnings,
            "model_version": self.model_version,
            "lookup_as_of": self.lookups.as_of_date.isoformat(),
        }


def _load_pyfunc(path: str) -> DenialModel:
    """MLflow loader hook. The hashes catch a damaged package, not a malicious one.

    The candidate is a pickle, so load only a package that ``verify_package`` accepted.
    """
    directory = Path(path)
    package = json.loads((directory / PACKAGE_FILE).read_text(encoding="utf-8"))
    for name, expected in package["files"].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} does not match the package description")
    return DenialModel(
        load_candidate(str(directory / CANDIDATE_FILE)),
        Lookups.read(directory / LOOKUPS_FILE),
        package["model_version"],
    )
