"""Summaries computed from adjudicated synthetic claims."""

from collections import Counter
from datetime import date

import pyarrow as pa

from denialguard.data.validate import DENIAL_REASONS


def summarize_claims(
    claims: pa.Table, *, start_date: date, payer_rules: dict
) -> dict:
    """Calculate observed outcomes using the simulator's submission-day clock."""
    change_day, affected_groups = _payer_b_change(payer_rules)
    columns = ["payer_id", "procedure_group", "submitted_date", "denied", "denial_reason"]
    totals = [0, 0]
    payers = {}
    reasons = Counter({code: 0 for code in DENIAL_REASONS})
    periods = {"before": [0, 0], "from_change": [0, 0]}
    groups = {group: {"before": [0, 0], "from_change": [0, 0]} for group in affected_groups}

    for row in claims.select(columns).to_pylist():
        denied = row["denied"]
        payer = row["payer_id"]
        totals[0] += 1
        totals[1] += denied
        payer_totals = payers.setdefault(payer, [0, 0])
        payer_totals[0] += 1
        payer_totals[1] += denied
        if denied:
            reasons[row["denial_reason"]] += 1

        if payer == "PAYER_B" and change_day is not None:
            day = (row["submitted_date"] - start_date).days
            period = "before" if day < change_day else "from_change"
            periods[period][0] += 1
            periods[period][1] += denied
            group_periods = groups.get(row["procedure_group"])
            if group_periods is not None:
                group_periods[period][0] += 1
                group_periods[period][1] += denied

    policy_change = None
    if change_day is not None:
        policy_change = {
            "day": change_day,
            "overall": {period: _rate(counts) for period, counts in periods.items()},
            "affected_procedure_groups": {
                group: {period: _rate(counts) for period, counts in group_periods.items()}
                for group, group_periods in groups.items()
            },
        }
    return {
        "overall": _rate(totals),
        "by_payer": {payer: _rate(counts) for payer, counts in payers.items()},
        "by_denial_reason": dict(reasons),
        "payer_b_policy_change": policy_change,
    }


def _payer_b_change(payer_rules: dict) -> tuple[int | None, list[str]]:
    """Find the first policy revision that adds required groups for PAYER_B."""
    history = payer_rules["payers"].get("PAYER_B", {}).get("auth_policy", [])
    for previous, current in zip(history, history[1:]):
        added = set(current["auth_required_groups"]) - set(previous["auth_required_groups"])
        if added:
            return current["effective_day"], sorted(added)
    return None, []


def _rate(counts: list[int]) -> dict:
    claims, denied = counts
    return {"claims": claims, "denied": denied, "rate": denied / claims if claims else None}
