"""Frozen request, response, and risk band contract for scoring raw claims.

This file ships inside the model package and is shared by the pyfunc model and
the scoring script, so it must not import MLflow or Azure libraries. Error
messages name fields and rows but never repeat submitted values.
"""

from datetime import date
import math
from typing import Any

import pandas as pd

CONTRACT_VERSION = "1.0"

STRING_COLUMNS = (
    "payer_id", "provider_id", "procedure_group", "diagnosis_group", "place_of_service",
)
DATE_COLUMNS = ("service_date", "submitted_date")
BOOLEAN_COLUMNS = ("auth_on_file", "possible_duplicate")
RAW_COLUMNS = (
    *STRING_COLUMNS, "billed_amount", *DATE_COLUMNS,
    "auth_on_file", "missing_field_count", "possible_duplicate",
)
RESPONSE_COLUMNS = (
    "denial_probability", "risk_band", "factors", "warnings", "model_version", "lookup_as_of",
)
MAX_ROWS = 100
MAX_TEXT_LENGTH = 100
MAX_FACTORS = 3
# Rate lookups cover 90 days of decisions, so older snapshots share no evidence with the claim.
MAX_LOOKUP_AGE_DAYS = 90

# Provisional bands on the calibrated probability, fixed before any packaged
# prediction was examined. They are not validated against a billing workflow.
MEDIUM_RISK_FROM = 0.10
HIGH_RISK_FROM = 0.30


class RequestError(ValueError):
    """The request does not satisfy the scoring contract."""


def risk_band(probability: float) -> str:
    """Return low for [0, 0.10), medium for [0.10, 0.30), and high for [0.30, 1]."""
    if not 0 <= probability <= 1:
        raise ValueError("probability must be between zero and one")
    if probability < MEDIUM_RISK_FROM:
        return "low"
    return "medium" if probability < HIGH_RISK_FROM else "high"


def parse_request(payload: Any) -> pd.DataFrame:
    """Validate ``{"input_data": {"columns", "data", "index"?}}`` and return claims.

    This is the split-orient body that Azure ML uses for MLflow models. Columns
    may arrive in any order, but every raw column is required and no other
    column is accepted, so outcomes and patient identifiers cannot be sent.
    """
    if not isinstance(payload, dict) or set(payload) != {"input_data"}:
        raise RequestError("The body must be an object with only the key input_data")
    table = payload["input_data"]
    if not isinstance(table, dict) or not {"columns", "data"} <= set(table) <= {
        "columns", "data", "index",
    }:
        raise RequestError("input_data must hold columns, data, and optionally index")
    columns, rows = table["columns"], table["data"]
    if not isinstance(columns, list) or not all(isinstance(name, str) for name in columns):
        raise RequestError("columns must be a list of names")
    if len(set(columns)) != len(columns):
        raise RequestError("columns must not repeat")
    missing = [name for name in RAW_COLUMNS if name not in columns]
    if missing:
        raise RequestError(f"Missing required columns: {', '.join(missing)}")
    if len(columns) != len(RAW_COLUMNS):
        raise RequestError("The request has columns that are not part of the contract")
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_ROWS:
        raise RequestError(f"data must hold 1 to {MAX_ROWS} rows")
    if any(not isinstance(row, list) or len(row) != len(columns) for row in rows):
        raise RequestError("Every row must be a list with one value per column")
    index = table.get("index")
    if index is not None and (not isinstance(index, list) or len(index) != len(rows)):
        raise RequestError("index must be a list with one entry per row")
    # Responses keep row order, so caller-supplied index labels are not needed.
    return validate_claims(pd.DataFrame(rows, columns=columns, dtype=object))


def validate_claims(claims: pd.DataFrame) -> pd.DataFrame:
    """Return a typed copy in ``RAW_COLUMNS`` order with a fresh integer index."""
    if not isinstance(claims, pd.DataFrame) or set(claims.columns) != set(RAW_COLUMNS) or len(
        claims.columns
    ) != len(RAW_COLUMNS):
        raise RequestError("Claims must have exactly the contract columns")
    records = [
        _claim(dict(zip(RAW_COLUMNS, row, strict=True)), number)
        for number, row in enumerate(
            claims[list(RAW_COLUMNS)].astype(object).itertuples(index=False, name=None)
        )
    ]
    return pd.DataFrame(records, columns=list(RAW_COLUMNS)).astype({
        "billed_amount": "float64", "missing_field_count": "int64",
        **{name: "bool" for name in BOOLEAN_COLUMNS},
    })


def _claim(row: dict[str, Any], number: int) -> dict[str, Any]:
    def reject(name: str, rule: str) -> None:
        raise RequestError(f"Row {number}: {name} {rule}")

    for name in STRING_COLUMNS:
        value = row[name]
        if not isinstance(value, str) or not value.strip() or len(value) > MAX_TEXT_LENGTH:
            reject(name, f"must be a non-empty string of at most {MAX_TEXT_LENGTH} characters")
    dates = {}
    for name in DATE_COLUMNS:
        value = row[name]
        try:
            parsed = date.fromisoformat(value) if isinstance(value, str) else None
        except ValueError:
            parsed = None
        if parsed is None or parsed.isoformat() != value:
            reject(name, "must be a YYYY-MM-DD date")
        dates[name] = parsed
    if dates["service_date"] > dates["submitted_date"]:
        reject("service_date", "must not be after submitted_date")
    for name in BOOLEAN_COLUMNS:
        value = _plain(row[name])
        if not isinstance(value, bool):
            reject(name, "must be true or false")
        row[name] = value
    amount = _plain(row["billed_amount"])
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        reject("billed_amount", "must be a number")
    try:
        amount = float(amount)
    except OverflowError:
        amount = math.inf
    if not math.isfinite(amount) or amount <= 0:
        reject("billed_amount", "must be positive and finite")
    row["billed_amount"] = amount
    count = _plain(row["missing_field_count"])
    if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= 1000:
        reject("missing_field_count", "must be an integer from 0 to 1000")
    row["missing_field_count"] = count
    return row


def _plain(value: Any) -> Any:
    """Convert a NumPy scalar to the Python type it represents."""
    return value.item() if hasattr(value, "item") else value
