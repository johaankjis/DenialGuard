"""Pure Python generator of synthetic, pre-adjudication claims.

Nothing here reads payer rules or varies with the submission day, so a payer
policy change alters outcomes only, never the generated inputs.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta
from typing import Any

PLACES_OF_SERVICE = ("office", "outpatient", "inpatient", "emergency")

PRE_ADJUDICATION_COLUMNS = (
    "claim_id",
    "patient_id",
    "provider_id",
    "payer_id",
    "procedure_group",
    "diagnosis_group",
    "place_of_service",
    "billed_amount",
    "service_date",
    "submitted_date",
    "auth_on_file",
    "missing_field_count",
    "possible_duplicate",
)


# Settings readers, shared with the simulator. All raise ValueError naming the
# full dotted path of the offending setting.


def read_setting(settings: Any, path: str) -> Any:
    """Return the value at a dotted path such as ``population.patient_count``."""
    value = settings
    for key in path.split("."):
        if not isinstance(value, Mapping) or key not in value:
            raise ValueError(f"missing required setting: {path}")
        value = value[key]
    return value


def read_number(
    settings: Any, path: str, low: float = -math.inf, high: float = math.inf
) -> float:
    value = read_setting(settings, path)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not low <= value <= high
    ):
        raise ValueError(
            f"{path} must be a finite number in [{low}, {high}], got {value!r}"
        )
    return float(value)


def read_int(settings: Any, path: str, low: int, high: float = math.inf) -> int:
    value = read_setting(settings, path)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{path} must be an integer in [{low}, {high}], got {value!r}")
    return value


def read_names(settings: Any, path: str) -> list[str]:
    """Return a list of unique, non-empty strings (possibly an empty list)."""
    value = read_setting(settings, path)
    if (
        not isinstance(value, list)
        or not all(isinstance(name, str) and name for name in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(f"{path} must be a list of unique non-empty strings, got {value!r}")
    return value


def read_mapping(settings: Any, path: str) -> Mapping[str, Any]:
    value = read_setting(settings, path)
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{path} must be a non-empty mapping")
    if not all(isinstance(key, str) and key for key in value):
        raise ValueError(f"{path} keys must be non-empty strings")
    return value


def read_start_date(settings: Any) -> date:
    value = read_setting(settings, "start_date")
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    elif isinstance(value, date) and not isinstance(value, datetime):
        return value  # unquoted YAML dates arrive already parsed
    raise ValueError(f"start_date must be an ISO date such as '2024-01-01', got {value!r}")


def check_seed(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    return seed


def _check_weights(weights: Sequence[float], path: str) -> None:
    if sum(weights) <= 0:
        raise ValueError(f"{path} must contain at least one positive weight")


def _read_procedure(settings: Any, name: str, diagnoses: list[str]) -> dict[str, Any]:
    path = f"procedures.{name}"
    # Names are sorted before drawing so YAML key order cannot change the data.
    places = sorted(read_mapping(settings, f"{path}.place_of_service"))
    unknown_places = [place for place in places if place not in PLACES_OF_SERVICE]
    if unknown_places:
        raise ValueError(f"{path}.place_of_service has unknown categories: {unknown_places}")
    place_weights = [
        read_number(settings, f"{path}.place_of_service.{place}", 0) for place in places
    ]
    _check_weights(place_weights, f"{path}.place_of_service")

    supported = sorted(read_names(settings, f"{path}.supported_diagnoses"))
    if not supported:
        raise ValueError(f"{path}.supported_diagnoses must not be empty")
    unknown = [name for name in supported if name not in diagnoses]
    if unknown:
        raise ValueError(
            f"{path}.supported_diagnoses has names not in diagnosis_groups: {unknown}"
        )
    median = read_number(settings, f"{path}.billed_median", 0)
    if median == 0:
        raise ValueError(f"{path}.billed_median must be greater than 0")
    return {
        "places": places,
        "place_weights": place_weights,
        "supported": supported,
        "weak": [name for name in diagnoses if name not in supported],
        "billed_mu": math.log(median),
        "billed_sigma": read_number(settings, f"{path}.billed_sigma", 0, 3),
        "auth_rate": read_number(settings, f"{path}.auth_on_file_rate", 0, 1),
    }


def _flag_duplicates(claims: list[dict[str, Any]]) -> None:
    """Flag rows matching an earlier row. ``claims`` must be in submission order."""
    seen: set[tuple[Any, ...]] = set()
    for claim in claims:
        key = (
            claim["patient_id"],
            claim["provider_id"],
            claim["procedure_group"],
            claim["service_date"],
        )
        claim["possible_duplicate"] = key in seen
        seen.add(key)


def generate_claims(settings: Mapping[str, Any], *, seed: int) -> list[dict[str, Any]]:
    """Return exactly ``claim_count`` claims in submission order.

    ``claim_id`` follows (submitted_date, stable generation order), so it is also
    the tie-breaker defining "earlier" for ``possible_duplicate``. The flag covers
    both deliberate repeats and natural collisions. ``seed`` is authoritative;
    ``settings['seed']`` is not read.
    """
    check_seed(seed)
    start = read_start_date(settings)
    claim_count = read_int(settings, "claim_count", 1)
    last_day = read_int(settings, "simulation_days", 1) - 1
    patient_count = read_int(settings, "population.patient_count", 1)
    provider_count = read_int(settings, "population.provider_count", 1)
    per_patient = read_int(settings, "population.providers_per_patient", 1, provider_count)

    payers = sorted(read_mapping(settings, "payers"))
    payer_weights = [read_number(settings, f"payers.{name}.share", 0) for name in payers]
    _check_weights(payer_weights, "payers.*.share")
    auth_factors = {
        name: read_number(settings, f"payers.{name}.auth_on_file_factor", 0, 1)
        for name in payers
    }

    diagnoses = sorted(read_names(settings, "diagnosis_groups"))
    procedure_names = sorted(read_mapping(settings, "procedures"))
    procedures = {
        name: _read_procedure(settings, name, diagnoses) for name in procedure_names
    }
    procedure_weights = [
        read_number(settings, f"procedures.{name}.share", 0) for name in procedure_names
    ]
    _check_weights(procedure_weights, "procedures.*.share")
    weak_rate = read_number(settings, "weak_pairing_rate", 0, 1)

    routine_median = read_number(settings, "submission_delay_days.routine_median", 0)
    if routine_median == 0:
        raise ValueError("submission_delay_days.routine_median must be greater than 0")
    routine_mu = math.log(routine_median)
    routine_sigma = read_number(settings, "submission_delay_days.routine_sigma", 0, 3)
    late_share = read_number(settings, "submission_delay_days.late_share", 0, 1)
    late_min = read_int(settings, "submission_delay_days.late_min", 0)
    delay_max = read_int(settings, "submission_delay_days.max", late_min)

    repeat_rate = read_number(settings, "repeat_submissions.rate", 0, 1)
    if repeat_rate == 1:
        raise ValueError("repeat_submissions.rate must be less than 1")
    repeat_min = read_int(settings, "repeat_submissions.min_days_after", 1)
    repeat_max = read_int(settings, "repeat_submissions.max_days_after", repeat_min)

    missing_weights = read_setting(settings, "missing_field_count_weights")
    if not isinstance(missing_weights, list) or not all(
        isinstance(w, (int, float)) and not isinstance(w, bool) and 0 <= w < math.inf
        for w in missing_weights
    ):
        raise ValueError(
            "missing_field_count_weights must be a list of finite numbers >= 0"
        )
    _check_weights(missing_weights, "missing_field_count_weights")
    missing_counts = range(len(missing_weights))

    # String seeds are hashed with SHA-512, so named streams are independent and
    # stable across processes (unlike the built-in hash()).
    population_rng = random.Random(f"{seed}:population")
    claim_rng = random.Random(f"{seed}:claims")
    repeat_rng = random.Random(f"{seed}:repeats")

    patients = [
        (
            f"PAT_{number:06d}",
            population_rng.choices(payers, payer_weights)[0],
            [
                f"PRV_{index + 1:04d}"
                for index in population_rng.sample(range(provider_count), per_patient)
            ],
        )
        for number in range(1, patient_count + 1)
    ]

    def new_claim() -> tuple[int, dict[str, Any]]:
        rng = claim_rng
        patient_id, payer_id, providers = rng.choice(patients)
        procedure_group = rng.choices(procedure_names, procedure_weights)[0]
        procedure = procedures[procedure_group]
        weak = rng.random() < weak_rate and bool(procedure["weak"])
        submitted_day = rng.randint(0, last_day)
        if rng.random() < late_share:
            delay = rng.randint(late_min, delay_max)
        else:
            delay = round(min(rng.lognormvariate(routine_mu, routine_sigma), delay_max))
        billed = rng.lognormvariate(procedure["billed_mu"], procedure["billed_sigma"])
        auth_rate = procedure["auth_rate"] * auth_factors[payer_id]
        return submitted_day, {
            "patient_id": patient_id,
            "provider_id": rng.choice(providers),
            "payer_id": payer_id,
            "procedure_group": procedure_group,
            "diagnosis_group": rng.choice(procedure["weak" if weak else "supported"]),
            "place_of_service": rng.choices(
                procedure["places"], procedure["place_weights"]
            )[0],
            "billed_amount": max(0.01, round(billed, 2)),
            "service_date": start + timedelta(days=submitted_day - delay),
            "auth_on_file": rng.random() < auth_rate,
            "missing_field_count": rng.choices(missing_counts, missing_weights)[0],
        }

    repeat_target = min(round(claim_count * repeat_rate), claim_count - 1)
    rows = [new_claim() for _ in range(claim_count - repeat_target)]
    eligible = [row for row in rows if row[0] + repeat_min <= last_day]
    for day, claim in repeat_rng.sample(eligible, min(repeat_target, len(eligible))):
        repeat_day = repeat_rng.randint(day + repeat_min, min(day + repeat_max, last_day))
        rows.append((repeat_day, dict(claim)))
    # Tiny windows may have too few claims to repeat; keep the row count exact.
    rows.extend(new_claim() for _ in range(claim_count - len(rows)))

    rows.sort(key=lambda row: row[0])  # stable within a submission day
    claims = [
        {
            "claim_id": f"CLM_{number:08d}",
            **claim,
            "submitted_date": start + timedelta(days=day),
        }
        for number, (day, claim) in enumerate(rows, start=1)
    ]
    _flag_duplicates(claims)
    return [{name: claim[name] for name in PRE_ADJUDICATION_COLUMNS} for claim in claims]
