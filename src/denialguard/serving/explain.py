"""TreeSHAP factors on the uncalibrated log odds, worded for billing specialists.

A factor says which claim detail raised the model's score. It is neither a
probability change nor a reason a payer would deny the claim. Messages state the
claim's own value, because a reassuring value can still raise the score.
"""

from typing import Any

import numpy as np
import pandas as pd
import xgboost

from denialguard.model_contract import CATEGORICAL_FEATURES, FEATURE_COLUMNS
from denialguard.models.packaging import CandidateModel
from denialguard.models.train import _feature_arrays, _margin, _tree_matrix

from .contract import MAX_FACTORS
from .lookups import WINDOW_DAYS, History

# Contributions and margins are float32 sums over about a hundred trees.
ADDITIVITY_TOLERANCE = 1e-4

_STILL = " The model still scored this as raising risk, given the claim's other details."
_CATEGORY_NAMES = {
    "payer_id": "payer",
    "procedure_group": "procedure group",
    "diagnosis_group": "diagnosis group",
    "place_of_service": "place of service",
}


def tree_contributions(
    candidate: CandidateModel, features: pd.DataFrame
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return contributions by source feature and the bias, in log odds.

    ``Booster.predict`` uses every stored tree unless told otherwise, while the
    scoring path stops at the selected round, so the range is set here. Raises if
    contributions and bias do not add up to the margin that was scored.
    """
    matrix = _tree_matrix(candidate.encoder, *_feature_arrays(features, "features"))
    raw = candidate.xgboost.get_booster().predict(
        xgboost.DMatrix(matrix),
        pred_contribs=True,
        iteration_range=(0, candidate.xgboost.best_iteration + 1),
    ).astype(float)
    if not np.allclose(
        raw.sum(axis=1), _margin(candidate, matrix), rtol=0, atol=ADDITIVITY_TOLERANCE
    ):
        raise RuntimeError("Contributions do not add up to the scored margin")
    # Every column of a category is summed, including those of categories the claim lacks.
    sources = [
        name
        for name, values in zip(CATEGORICAL_FEATURES, candidate.encoder.categories_, strict=True)
        for _ in values
    ]
    sources += FEATURE_COLUMNS[len(CATEGORICAL_FEATURES):]
    columns = np.array(sources)
    grouped = {name: raw[:, :-1][:, columns == name].sum(axis=1) for name in FEATURE_COLUMNS}
    return pd.DataFrame(grouped, index=features.index), raw[:, -1]


def top_factors(
    contributions: dict[str, float],
    claim: dict[str, Any],
    history: History,
    unseen: frozenset[str],
) -> list[dict[str, Any]]:
    """Return the largest strictly positive contributions with their messages."""
    positive = [name for name in FEATURE_COLUMNS if contributions[name] > 0]
    # The sort is stable, so ties keep the FEATURE_COLUMNS order.
    positive.sort(key=lambda name: -contributions[name])
    return [
        {
            "feature": name,
            "message": describe(name, claim, history, unseen),
            "log_odds_contribution": float(contributions[name]),
        }
        for name in positive[:MAX_FACTORS]
    ]


def describe(
    feature: str, claim: dict[str, Any], history: History, unseen: frozenset[str] = frozenset()
) -> str:
    """State the claim's value for a feature that raised the score."""
    if feature in CATEGORICAL_FEATURES:
        name = _CATEGORY_NAMES[feature]
        if feature in unseen:
            return f"The model was not trained on this {name}, so it was scored as unknown."
        value = claim[feature]
        return f"The {name} is {value if feature == 'payer_id' else value.replace('_', ' ')}."
    if feature == "log_billed_amount":
        return f"The billed amount is {_dollars(claim['billed_amount'])}."
    if feature == "auth_on_file":
        if claim["auth_on_file"]:
            return "An authorization is on file." + _STILL
        return "No authorization is on file."
    if feature == "missing_field_count":
        count = claim["missing_field_count"]
        if count == 0:
            return "No fields are missing." + _STILL
        return "1 field is missing." if count == 1 else f"{count} fields are missing."
    if feature == "possible_duplicate":
        if claim["possible_duplicate"]:
            return "The claim is flagged as a possible duplicate."
        return "The claim is not flagged as a possible duplicate." + _STILL
    if feature == "days_to_submit":
        days = (
            pd.Timestamp(claim["submitted_date"]) - pd.Timestamp(claim["service_date"])
        ).days
        if days == 0:
            return "The claim was submitted on the service date."
        return f"The claim was submitted {days} day{'' if days == 1 else 's'} after the service date."
    if feature == "amount_vs_typical":
        return _amount_message(history)
    if feature == "provider_denial_rate_90d":
        return _rate_message(
            "This provider", "This provider's denial rate",
            history.provider_rate, history.provider_decisions, history,
        )
    if feature == "payer_procedure_denial_rate_90d":
        return _rate_message(
            "This payer and procedure group", "This payer's denial rate for this procedure group",
            history.payer_procedure_rate, history.payer_procedure_decisions, history,
        )
    raise ValueError(f"Unknown feature {feature!r}")


def _dollars(amount: float) -> str:
    if amount < 0.01:
        return "less than $0.01"
    return f"{'' if round(amount, 2) == amount else 'about '}${amount:,.2f}"


def _amount_message(history: History) -> str:
    if not history.has_typical_amount:
        return (
            "No typical amount is available for this procedure group, "
            "so the billed amount was treated as typical." + _STILL
        )
    ratio = history.amount_vs_typical
    if 0.95 < ratio < 1.05:
        return "The billed amount is close to the typical amount for this procedure group." + _STILL
    multiple = f"about {ratio:,.2f}" if ratio >= 0.01 else "less than 0.01"
    message = f"The billed amount is {multiple} times the typical amount for this procedure group."
    return message if ratio > 1 else message + _STILL


def _rate_message(who: str, rate_name: str, rate: float, decisions: int, history: History) -> str:
    period = f"in the {WINDOW_DAYS} days through {history.window_end.isoformat()}"
    if not history.overall_decisions:
        return (
            f"No claim decisions are available {period}, "
            f"so a default denial rate of {rate:.1%} was used." + _STILL
        )
    if not decisions:
        return (
            f"{who} had no claim decisions {period}, "
            f"so the overall denial rate of {rate:.1%} was used." + _STILL
        )
    message = (
        f"{rate_name} was {rate:.1%} {period}, after adjusting for the number of decisions, "
        f"compared with {history.overall_rate:.1%} overall."
    )
    return message if rate > history.overall_rate else message + _STILL
