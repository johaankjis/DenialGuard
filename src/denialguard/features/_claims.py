"""Shared claim ID and calendar handling."""

import pandas as pd


def calendar_dates(values: pd.Series) -> pd.Series:
    """Use UTC calendar days for timestamps, and preserve date-only values."""
    return pd.to_datetime(values, format="mixed", utc=True).dt.tz_localize(None).dt.normalize()


def claim_index(claims: pd.DataFrame) -> pd.Index:
    values = claims["claim_id"]
    ids = pd.Index(values.astype(str), name="claim_id")
    if values.isna().any() or not ids.is_unique:
        raise ValueError("claim_id must contain unique, non-null IDs")
    return ids


def observed_outcomes(
    submitted: pd.Series, adjudicated: pd.Series, denied: pd.Series
) -> pd.Series:
    """Identify decisions with a binary label and valid calendar chronology."""
    return denied.isin((0, 1)) & adjudicated.ge(submitted)
