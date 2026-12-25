"""Mature-label monitoring for champion predictions."""

from operator import index

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ..features._claims import calendar_dates, observed_outcomes
from .contract import AFFECTED_PROCEDURES, SETTINGS


def mature_claims(claims, *, simulation_start, as_of_day, start_day, end_day):
    """Select observed claims in an inclusive window on the UTC simulation calendar."""
    as_of_day, start_day, end_day = map(index, (as_of_day, start_day, end_day))
    if start_day > end_day:
        raise ValueError("start_day must be on or before end_day")
    if not claims.index.is_unique or claims.index.hasnans:
        raise ValueError("claims must have unique, non-null claim IDs")

    origin = calendar_dates(pd.Series([simulation_start])).iloc[0]
    if pd.isna(origin):
        raise ValueError("simulation_start must be a calendar date")
    submitted = pd.to_datetime(claims["submitted_date"], format="mixed", utc=True)
    adjudicated = pd.to_datetime(claims["adjudicated_date"], format="mixed", utc=True)
    submitted_day = (submitted.dt.tz_localize(None).dt.normalize() - origin).dt.days
    tick = origin.tz_localize("UTC") + pd.Timedelta(days=as_of_day)
    latest_mature_day = min(end_day, as_of_day - SETTINGS.maturity_days)
    eligible = (
        submitted_day.between(start_day, latest_mature_day)
        & observed_outcomes(submitted, adjudicated, claims["denied"])
        & adjudicated.lt(tick + pd.Timedelta(days=1))
    )
    ordered = submitted.loc[eligible].sort_index().sort_values(kind="stable")
    return claims.loc[ordered.index]


def _metrics(cohort):
    n_claims = len(cohort)
    n_denials = int(cohort["denied"].sum())
    if n_denials:
        ap = float(average_precision_score(cohort["denied"].astype(int), cohort["score"]))
    else:
        ap = 0.0 if n_claims else None
    return {
        "ap": ap,
        "n_claims": n_claims,
        "n_denials": n_denials,
        "prevalence": n_denials / n_claims if n_claims else None,
    }


def performance(claims, scores: pd.Series, *, reference_ap: float | None, settings=SETTINGS) -> dict:
    """Measure overall and cohort AP using scores aligned by claim ID.

    The payer_b mapping contains affected and unaffected summaries, each with
    a by_procedure mapping. Absent affected procedures receive empty summaries.
    """
    if (
        not claims.index.is_unique
        or claims.index.hasnans
        or not scores.index.is_unique
        or len(scores) != len(claims)
        or not claims.index.isin(scores.index).all()
    ):
        raise ValueError("scores must match unique, non-null claim IDs")
    aligned = scores.reindex(claims.index).to_numpy(dtype=float, na_value=np.nan)
    if not (np.isfinite(aligned) & (aligned >= 0) & (aligned <= 1)).all():
        raise ValueError("scores must be finite probabilities")
    if not claims["denied"].isin((0, 1)).all():
        raise ValueError("performance requires observed binary outcomes")

    cohort = claims[["denied", "payer_id", "procedure_group"]].assign(score=aligned)
    overall = _metrics(cohort)
    ap = overall["ap"]
    triggered = (
        ap is not None
        and reference_ap is not None
        and ap < reference_ap * (1 - settings.relative_ap_decline)
    )
    payers = {
        payer: _metrics(rows) for payer, rows in cohort.groupby("payer_id", observed=True)
    }
    payer_b = cohort.loc[cohort["payer_id"].eq("PAYER_B")]
    affected = payer_b["procedure_group"].isin(AFFECTED_PROCEDURES)
    affected_rows = payer_b.loc[affected]
    unaffected_rows = payer_b.loc[~affected]
    return {
        **overall,
        "triggered": bool(triggered),
        "payers": payers,
        "payer_b": {
            "affected": {
                **_metrics(affected_rows),
                "by_procedure": {
                    procedure: _metrics(affected_rows.loc[affected_rows["procedure_group"].eq(procedure)])
                    for procedure in AFFECTED_PROCEDURES
                },
            },
            "unaffected": {
                **_metrics(unaffected_rows),
                "by_procedure": {
                    procedure: _metrics(rows)
                    for procedure, rows in unaffected_rows.groupby("procedure_group", observed=True)
                },
            },
        },
    }
