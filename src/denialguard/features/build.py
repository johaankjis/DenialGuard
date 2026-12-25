"""Build model inputs from claim fields and history available at submission."""

from collections import Counter, defaultdict, deque
from heapq import heappop, heappush
from itertools import groupby
from operator import itemgetter

import numpy as np
import pandas as pd

from denialguard.model_contract import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES

from ._claims import calendar_dates, claim_index, observed_outcomes

__all__ = ["CATEGORICAL_FEATURES", "NUMERIC_FEATURES", "FEATURE_COLUMNS", "build_features"]

_RATE_WINDOW = pd.Timedelta(days=90)
_HISTORY_COLUMNS = (
    "submitted_date", "adjudicated_date", "denied", "billed_amount",
    "provider_id", "payer_id", "procedure_group",
)


class _RunningMedian:
    def __init__(self):
        self.lower = []  # Max heap stored as negated amounts.
        self.upper = []

    def add(self, amount):
        if not self.lower or amount <= -self.lower[0]:
            heappush(self.lower, -amount)
        else:
            heappush(self.upper, amount)
        if len(self.lower) > len(self.upper) + 1:
            heappush(self.upper, -heappop(self.lower))
        elif len(self.upper) > len(self.lower):
            heappush(self.lower, -heappop(self.upper))

    def median(self):
        if len(self.lower) == len(self.upper):
            return -self.lower[0] / 2 + self.upper[0] / 2
        return -self.lower[0]


def _history_features(scoring, history, smoothing, cold_start_rate):
    history = history.reindex(columns=_HISTORY_COLUMNS)
    submitted = calendar_dates(history["submitted_date"])
    adjudicated = calendar_dates(history["adjudicated_date"])
    billed = history["billed_amount"].to_numpy(dtype=float, na_value=np.nan)
    amounts = zip(submitted, history["procedure_group"].astype(str), billed)
    amounts = sorted(
        (row for row in amounts if pd.notna(row[0]) and np.isfinite(row[2]) and row[2] > 0),
        key=itemgetter(0),
    )
    observed = observed_outcomes(submitted, adjudicated, history["denied"])
    outcomes = sorted(
        zip(
            adjudicated[observed],
            history.loc[observed, "provider_id"].astype(str),
            zip(
                history.loc[observed, "payer_id"].astype(str),
                history.loc[observed, "procedure_group"].astype(str),
            ),
            history.loc[observed, "denied"].astype(int),
        ),
        key=itemgetter(0),
    )

    amount_events = iter(amounts)
    outcome_events = iter(outcomes)
    next_amount = next(amount_events, None)
    next_outcome = next(outcome_events, None)
    medians = defaultdict(_RunningMedian)
    window = deque()
    counts = Counter()
    denials = Counter()
    total_denials = 0
    ratios = np.ones(len(scoring))
    provider_rates = np.empty(len(scoring))
    payer_procedure_rates = np.empty(len(scoring))

    rows = scoring.sort_values("submitted_date").itertuples()
    for day, day_rows in groupby(rows, key=lambda row: row.submitted_date):
        while next_amount is not None and next_amount[0] < day:
            _, procedure, amount = next_amount
            medians[procedure].add(amount)
            next_amount = next(amount_events, None)

        while next_outcome is not None and next_outcome[0] < day:
            _, provider, payer_procedure, denied = next_outcome
            window.append(next_outcome)
            counts.update((provider, payer_procedure))
            denials[provider] += denied
            denials[payer_procedure] += denied
            total_denials += denied
            next_outcome = next(outcome_events, None)

        earliest = day - _RATE_WINDOW
        while window and window[0][0] < earliest:
            _, provider, payer_procedure, denied = window.popleft()
            counts.subtract((provider, payer_procedure))
            denials[provider] -= denied
            denials[payer_procedure] -= denied
            total_denials -= denied

        overall_rate = total_denials / len(window) if window else cold_start_rate
        for row in day_rows:
            median = medians.get(row.procedure_group)
            if median is not None:
                ratios[row.Index] = row.billed_amount / median.median()
            for key, rates in (
                (row.provider_id, provider_rates),
                ((row.payer_id, row.procedure_group), payer_procedure_rates),
            ):
                count = counts[key]
                rates[row.Index] = (
                    (denials[key] + smoothing * overall_rate) / (count + smoothing)
                    if count else overall_rate
                )

    return ratios, provider_rates, payer_procedure_rates


def build_features(claims, *, history=None, smoothing=20.0, cold_start_rate=0.10):
    """Return allowlisted features in scoring order, indexed by claim ID.

    Use half-open adjudication windows and strictly earlier submissions for
    medians. With explicit history, only that table supplies either statistic.
    Pending decisions and adjudications that predate submission are excluded
    from denial rates. The billed amount is observable independently of the
    decision.
    """
    if not np.isfinite(smoothing) or smoothing < 0:
        raise ValueError("smoothing must be finite and nonnegative")
    if not 0 <= cold_start_rate <= 1:
        raise ValueError("cold_start_rate must be between zero and one")

    ids = claim_index(claims)
    submitted = calendar_dates(claims["submitted_date"])
    service = calendar_dates(claims["service_date"])
    if submitted.isna().any() or service.isna().any():
        raise ValueError("submitted_date and service_date must be present for scoring")
    billed = claims["billed_amount"].to_numpy(dtype=float, na_value=np.nan)
    if not (np.isfinite(billed) & (billed > 0)).all():
        raise ValueError("billed_amount must be positive and finite for scoring")

    categorical = {key: claims[key].astype(str).to_numpy() for key in CATEGORICAL_FEATURES}
    scoring = pd.DataFrame({
        "submitted_date": submitted.to_numpy(),
        "provider_id": claims["provider_id"].astype(str).to_numpy(),
        "payer_id": categorical["payer_id"],
        "procedure_group": categorical["procedure_group"],
        "billed_amount": billed,
    })
    ratios, provider_rates, payer_procedure_rates = _history_features(
        scoring, claims if history is None else history, smoothing, cold_start_rate
    )
    columns = {
        **categorical,
        "log_billed_amount": np.log(billed),
        "auth_on_file": claims["auth_on_file"].to_numpy(dtype=int),
        "missing_field_count": claims["missing_field_count"].to_numpy(dtype=int),
        "possible_duplicate": claims["possible_duplicate"].to_numpy(dtype=int),
        "days_to_submit": (submitted - service).dt.days.to_numpy(),
        "amount_vs_typical": ratios,
        "provider_denial_rate_90d": provider_rates,
        "payer_procedure_denial_rate_90d": payer_procedure_rates,
    }
    return pd.DataFrame(columns, index=ids, columns=FEATURE_COLUMNS)
