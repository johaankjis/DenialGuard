"""Physical Parquet contract and synthetic claims validation."""

import math
from datetime import date

import pyarrow as pa

_CATEGORY = pa.dictionary(pa.int32(), pa.string())

CLAIMS_SCHEMA = pa.schema(
    [
        pa.field("claim_id", pa.string(), nullable=False),
        pa.field("patient_id", pa.string(), nullable=False),
        pa.field("provider_id", pa.string(), nullable=False),
        pa.field("payer_id", pa.string(), nullable=False),
        pa.field("procedure_group", _CATEGORY, nullable=False),
        pa.field("diagnosis_group", _CATEGORY, nullable=False),
        pa.field("place_of_service", _CATEGORY, nullable=False),
        pa.field("billed_amount", pa.float64(), nullable=False),
        pa.field("service_date", pa.date32(), nullable=False),
        pa.field("submitted_date", pa.date32(), nullable=False),
        pa.field("adjudicated_date", pa.date32(), nullable=False),
        pa.field("auth_on_file", pa.bool_(), nullable=False),
        pa.field("missing_field_count", pa.int32(), nullable=False),
        pa.field("possible_duplicate", pa.bool_(), nullable=False),
        pa.field("denied", pa.int8(), nullable=False),
        pa.field("denial_reason", _CATEGORY),
    ]
)
ORACLE_SCHEMA = pa.schema(
    [
        pa.field("claim_id", pa.string(), nullable=False),
        pa.field("p_denied", pa.float64(), nullable=False),
    ]
)

DENIAL_REASONS = {
    "197": "Missing prior authorization",
    "29": "Late filing",
    "18": "Duplicate claim",
    "16": "Missing information",
    "50": "Medical necessity",
}
_PLACES_OF_SERVICE = {"office", "outpatient", "inpatient", "emergency"}
_TEXT_FIELDS = (
    "claim_id", "patient_id", "provider_id", "payer_id", "procedure_group", "diagnosis_group"
)


def to_table(records: list[dict], schema: pa.Schema) -> pa.Table:
    """Convert exact record fields to the declared Arrow types."""
    columns = set(schema.names)
    for index, record in enumerate(records):
        missing = columns - record.keys()
        extra = record.keys() - columns
        if missing or extra:
            raise ValueError(
                f"Record {index} has missing fields {sorted(missing)} and extra fields {sorted(extra)}"
            )
    return pa.Table.from_pylist(records, schema=schema)


def _check_schema(table: pa.Table, schema: pa.Schema, name: str) -> None:
    if not table.schema.equals(schema):
        raise ValueError(f"{name} schema does not match the expected fields, types and nullability")
    for field in schema:
        if not field.nullable and table[field.name].null_count:
            raise ValueError(f"{name}.{field.name} contains nulls")


def validate_claims(
    claims: pa.Table, *, start_date: date, simulation_days: int, expected_count: int
) -> None:
    """Validate the claims table, including the submission and adjudication clocks."""
    _check_schema(claims, CLAIMS_SCHEMA, "claims")
    if expected_count < 1 or claims.num_rows != expected_count:
        raise ValueError(f"Expected {expected_count} claims, found {claims.num_rows}")
    if simulation_days < 1:
        raise ValueError("simulation_days must be positive")

    claim_ids = set()
    seen_claim_keys = set()
    previous_submission = start_date
    for row in claims.to_pylist():
        claim_id = row["claim_id"]
        if any(not row[field].strip() for field in _TEXT_FIELDS):
            raise ValueError(f"Claim {claim_id!r} has an empty identifier or group")
        if claim_id in claim_ids:
            raise ValueError(f"Duplicate claim_id {claim_id!r}")
        claim_ids.add(claim_id)

        if row["place_of_service"] not in _PLACES_OF_SERVICE:
            raise ValueError(f"Claim {claim_id} has an invalid place_of_service")
        if not math.isfinite(row["billed_amount"]) or row["billed_amount"] <= 0:
            raise ValueError(f"Claim {claim_id} must have a positive finite billed_amount")
        if row["missing_field_count"] < 0:
            raise ValueError(f"Claim {claim_id} has a negative missing_field_count")

        service = row["service_date"]
        submitted = row["submitted_date"]
        adjudicated = row["adjudicated_date"]
        if not 0 <= (submitted - start_date).days < simulation_days:
            raise ValueError(f"Claim {claim_id} was submitted outside the simulation window")
        if submitted < previous_submission or service > submitted:
            raise ValueError(f"Claim {claim_id} has inconsistent service or submission chronology")
        if not 14 <= (adjudicated - submitted).days <= 30:
            raise ValueError(f"Claim {claim_id} has an adjudication delay outside 14–30 days")
        previous_submission = submitted

        key = (row["patient_id"], row["provider_id"], row["procedure_group"], service)
        if row["possible_duplicate"] != (key in seen_claim_keys):
            raise ValueError(f"Claim {claim_id} has an inconsistent possible_duplicate flag")
        seen_claim_keys.add(key)

        denied = row["denied"]
        reason = row["denial_reason"]
        if denied not in (0, 1):
            raise ValueError(f"Claim {claim_id} has a non-binary denied value")
        if (denied == 1 and reason not in DENIAL_REASONS) or (denied == 0 and reason is not None):
            raise ValueError(f"Claim {claim_id} has a denial_reason inconsistent with its outcome")


def validate_oracle(oracle: pa.Table, claims: pa.Table) -> None:
    """Require one finite probability for each claim in the separate oracle table."""
    _check_schema(oracle, ORACLE_SCHEMA, "oracle")
    claim_ids = set(claims["claim_id"].to_pylist())
    oracle_ids = set(oracle["claim_id"].to_pylist())
    if oracle.num_rows != claims.num_rows or oracle_ids != claim_ids:
        raise ValueError("Oracle must contain exactly one row for each claim_id")
    if any(not 0 <= value <= 1 for value in oracle["p_denied"].to_pylist()):
        raise ValueError("Oracle probabilities must be finite and between zero and one")
