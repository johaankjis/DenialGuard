"""Route mature, observed claims into consecutive calendar windows."""

from operator import index

import pandas as pd

from ._claims import calendar_dates, claim_index, observed_outcomes

_WINDOW_LENGTHS = {"train": 270, "validation": 14, "calibration": 14, "holdout": 21}
_MATURITY_DAYS = 30


def split_windows(as_of_day):
    """Return inclusive bounds using zero-based simulation calendar days."""
    end = index(as_of_day) - _MATURITY_DAYS
    start = end - sum(_WINDOW_LENGTHS.values()) + 1
    if start < 0:
        raise ValueError("Insufficient calendar history for four complete split windows")

    windows = {}
    for name, length in _WINDOW_LENGTHS.items():
        windows[name] = (start, start + length - 1)
        start += length
    return windows


def split_claim_ids(claims, *, simulation_start, as_of_day):
    """Return observed claim IDs sorted by submission day and then claim ID."""
    windows = split_windows(as_of_day)
    origin = calendar_dates(pd.Series([simulation_start])).iloc[0]
    if pd.isna(origin):
        raise ValueError("simulation_start must be a calendar date")
    run_date = origin + pd.Timedelta(days=int(as_of_day))
    submitted = calendar_dates(claims["submitted_date"])
    adjudicated = calendar_dates(claims["adjudicated_date"])
    eligible = observed_outcomes(submitted, adjudicated, claims["denied"]) & adjudicated.le(run_date)
    routing = pd.DataFrame({
        "claim_id": claim_index(claims),
        "day": (submitted - origin).dt.days.to_numpy(),
    })
    routing = routing.loc[eligible.to_numpy()].sort_values(["day", "claim_id"])
    return {
        name: pd.Index(routing.loc[routing["day"].between(start, end), "claim_id"])
        for name, (start, end) in windows.items()
    }
