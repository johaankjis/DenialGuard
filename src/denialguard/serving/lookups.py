"""Aggregate history as known at one cutoff day, joined to raw claims by submission date.

``build_features`` is the reference. For submission days from ``first_day`` to the
day after the cutoff, these tables give exactly its three history features. Later
claims use the values of the day after the cutoff. The tables hold no claim or
patient identifiers, although a provider's daily count can be as small as one.
"""

from collections import defaultdict
from datetime import date, timedelta
import json
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from denialguard.features._claims import calendar_dates, observed_outcomes

FORMAT_VERSION = 1
WINDOW_DAYS = 90
# The build_features defaults, which every accepted model was trained with.
SMOOTHING = 20.0
COLD_START_RATE = 0.10


class History(NamedTuple):
    """The history features of one claim and the evidence behind them."""

    amount_vs_typical: float
    provider_rate: float
    payer_procedure_rate: float
    overall_rate: float
    has_typical_amount: bool
    overall_decisions: int
    provider_decisions: int
    payer_procedure_decisions: int
    window_end: date


def build_lookups(
    claims: pd.DataFrame, *, simulation_start: date, first_day: int, as_of_day: int
) -> dict[str, Any]:
    """Aggregate what was known at the end of ``as_of_day`` into JSON-compatible tables.

    Submissions and decisions after ``as_of_day`` are dropped before anything is
    computed. A claim still pending on that day contributes only its amount.
    """
    if not 0 <= first_day <= as_of_day:
        raise ValueError("first_day must be between zero and as_of_day")
    start = pd.Timestamp(simulation_start)
    submitted = calendar_dates(claims["submitted_date"])
    adjudicated = calendar_dates(claims["adjudicated_date"])
    cutoff = start + pd.Timedelta(days=as_of_day)
    earliest = start + pd.Timedelta(days=first_day - WINDOW_DAYS)

    decided = (
        observed_outcomes(submitted, adjudicated, claims["denied"])
        & adjudicated.between(earliest, cutoff)
    )
    decisions = pd.DataFrame({
        "provider": claims.loc[decided, "provider_id"].astype(str),
        "payer": claims.loc[decided, "payer_id"].astype(str),
        "procedure": claims.loc[decided, "procedure_group"].astype(str),
        "day": (adjudicated[decided] - start).dt.days,
        "denied": claims.loc[decided, "denied"].astype(int),
    })

    def daily(*keys: str) -> list[list]:
        table = decisions.groupby([*keys, "day"], sort=True)["denied"].agg(["size", "sum"])
        return table.reset_index().astype(object).to_numpy().tolist()

    billed = claims["billed_amount"].to_numpy(dtype=float, na_value=np.nan)
    known = submitted.le(cutoff).to_numpy() & np.isfinite(billed) & (billed > 0)
    amounts = pd.DataFrame({
        "procedure": claims.loc[known, "procedure_group"].astype(str),
        "day": (submitted[known] - start).dt.days,
        "amount": billed[known],
    })
    medians = []
    for procedure, group in amounts.groupby("procedure", sort=True):
        days, values = group["day"].to_numpy(), group["amount"].to_numpy()
        for day in range(first_day, as_of_day + 2):
            earlier = np.sort(values[days < day])
            if len(earlier):
                middle = len(earlier) // 2
                # Halve before adding, as build_features does, for identical rounding.
                median = earlier[middle] if len(earlier) % 2 else (
                    earlier[middle - 1] / 2 + earlier[middle] / 2
                )
                medians.append([procedure, day, float(median)])
    return {
        "format_version": FORMAT_VERSION,
        "simulation_start": simulation_start.isoformat(),
        "first_day": first_day,
        "as_of_day": as_of_day,
        "window_days": WINDOW_DAYS,
        "smoothing": SMOOTHING,
        "cold_start_rate": COLD_START_RATE,
        # Rows end with adjudication day, decisions, and denials.
        "overall": daily(),
        "provider": daily("provider"),
        "payer_procedure": daily("payer", "procedure"),
        # Rows hold procedure, submission day, and the median of earlier submissions.
        "typical_amount": medians,
    }


def write_lookups(tables: dict[str, Any], path: Path) -> None:
    text = json.dumps(tables, sort_keys=True, separators=(",", ":"), allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


class Lookups:
    """Answer history lookups from the tables of ``build_lookups``."""

    def __init__(self, tables: dict[str, Any]):
        if tables["format_version"] != FORMAT_VERSION:
            raise ValueError("Unsupported lookup format")
        self.simulation_start = date.fromisoformat(tables["simulation_start"])
        self.first_day = tables["first_day"]
        self.as_of_day = tables["as_of_day"]
        self._window_days = tables["window_days"]
        self._smoothing = tables["smoothing"]
        self._cold_start_rate = tables["cold_start_rate"]
        self._first_decision_day = self.first_day - self._window_days
        self._typical_amount = {
            (procedure, day): amount for procedure, day, amount in tables["typical_amount"]
        }
        days = self.as_of_day - self._first_decision_day + 1
        # Each entry holds running decisions and denials, so a window is one subtraction.
        totals = defaultdict(lambda: np.zeros((days + 1, 2), dtype=np.int64))
        for kind in ("overall", "provider", "payer_procedure"):
            for *key, day, decisions, denials in tables[kind]:
                if not self._first_decision_day <= day <= self.as_of_day:
                    raise ValueError("A lookup decision is outside the lookup period")
                totals[(kind, *key)][day - self._first_decision_day + 1] = decisions, denials
        self._running = {key: daily.cumsum(axis=0) for key, daily in totals.items()}

    @classmethod
    def read(cls, path: Path) -> "Lookups":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    @property
    def as_of_date(self) -> date:
        return self.simulation_start + timedelta(days=self.as_of_day)

    def day(self, submitted: date) -> int:
        return (submitted - self.simulation_start).days

    def history(
        self, day: int, *, provider: str, payer: str, procedure: str, billed_amount: float
    ) -> History:
        """Look up one claim submitted on simulated ``day``.

        Decisions count from ``day - 90`` up to but not including ``day``.
        """
        if day < self.first_day:
            raise ValueError("The submission day precedes the lookup period")
        day = min(day, self.as_of_day + 1)
        total, denied = self._window(day, "overall")
        overall_rate = denied / total if total else self._cold_start_rate

        def rate(*key: str) -> tuple[float, int]:
            count, denials = self._window(day, *key)
            if not count:
                return overall_rate, 0
            smoothed = (denials + self._smoothing * overall_rate) / (count + self._smoothing)
            return smoothed, count

        provider_rate, provider_decisions = rate("provider", provider)
        pair_rate, pair_decisions = rate("payer_procedure", payer, procedure)
        typical = self._typical_amount.get((procedure, day))
        return History(
            amount_vs_typical=1.0 if typical is None else billed_amount / typical,
            provider_rate=provider_rate,
            payer_procedure_rate=pair_rate,
            overall_rate=overall_rate,
            has_typical_amount=typical is not None,
            overall_decisions=total,
            provider_decisions=provider_decisions,
            payer_procedure_decisions=pair_decisions,
            window_end=self.simulation_start + timedelta(days=day - 1),
        )

    def _window(self, day: int, *key: str) -> tuple[int, int]:
        running = self._running.get(key)
        if running is None:
            return 0, 0
        end = day - self._first_decision_day
        decisions, denials = running[end] - running[end - self._window_days]
        return int(decisions), int(denials)
