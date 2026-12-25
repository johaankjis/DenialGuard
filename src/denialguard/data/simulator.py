"""Probabilistic payer adjudication for synthetic claims.

Each trigger raises the log-odds of denial; none guarantees it, and claims with
no trigger keep a background risk.

Denial reason rule (deterministic): a denied claim gets the active trigger with
the largest log-odds contribution, ties resolved in ``CARC_CODES`` order. A
denied claim with no active trigger gets CARC 50 as a residual attribution so
that reason counts reconcile with denials. CARC 50 therefore does not always
mean the diagnosis/procedure pairing was weak.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping
from datetime import date, datetime, timedelta
from typing import Any

from denialguard.data.fallback_generator import (
    PRE_ADJUDICATION_COLUMNS,
    check_seed,
    read_int,
    read_mapping,
    read_names,
    read_number,
    read_setting,
    read_start_date,
)

# Trigger name -> claim adjustment reason code. Names match
# denial_model.coefficients in simulator.yaml.
CARC_CODES = {
    "auth_required_but_missing": "197",
    "past_filing_limit": "29",
    "duplicate": "18",
    "missing_field": "16",
    "weak_diagnosis_pairing": "50",
}
BACKGROUND_REASON = "50"

CLAIM_COLUMNS = (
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
    "adjudicated_date",
    "auth_on_file",
    "missing_field_count",
    "possible_duplicate",
    "denied",
    "denial_reason",
)


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    scaled = math.exp(value) if value > -700 else 0.0
    return scaled / (1.0 + scaled)


def _read_payer(
    payer_rules: Mapping[str, Any], payer_id: str, procedures: Iterable[str]
) -> dict[str, Any]:
    path = f"payers.{payer_id}"
    entries = read_setting(payer_rules, f"{path}.auth_policy")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}.auth_policy must be a non-empty list")
    policy: list[tuple[int, frozenset[str]]] = []
    for index, entry in enumerate(entries):
        where = f"{path}.auth_policy[{index}]"
        try:
            day = read_int(entry, "effective_day", 0)
            groups = read_names(entry, "auth_required_groups")
        except ValueError as error:
            raise ValueError(f"{where}: {error}") from None
        if index == 0 and day != 0:
            raise ValueError(f"{where}: the first effective_day must be 0, got {day}")
        if policy and day <= policy[-1][0]:
            raise ValueError(f"{where}: effective_day values must strictly increase")
        unknown = sorted(set(groups) - set(procedures))
        if unknown:
            raise ValueError(f"{where}: unknown procedure groups {unknown}")
        policy.append((day, frozenset(groups)))
    return {
        "filing_limit": read_int(payer_rules, f"{path}.filing_limit_days", 0),
        "effect": read_number(payer_rules, f"{path}.denial_effect"),
        "policy": policy,
    }


def _check_claim(claim: Mapping[str, Any], index: int) -> None:
    missing = [name for name in PRE_ADJUDICATION_COLUMNS if name not in claim]
    if missing:
        raise ValueError(f"claim at index {index} is missing fields: {missing}")
    where = f"claim {claim['claim_id']!r}"
    for name in ("claim_id", "patient_id", "provider_id"):
        if not isinstance(claim[name], str) or not claim[name]:
            raise ValueError(f"{where}: {name} must be a non-empty string")
    for name in ("service_date", "submitted_date"):
        if not isinstance(claim[name], date) or isinstance(claim[name], datetime):
            raise ValueError(f"{where}: {name} must be a datetime.date")
    if claim["service_date"] > claim["submitted_date"]:
        raise ValueError(f"{where}: service_date is after submitted_date")
    for name in ("auth_on_file", "possible_duplicate"):
        if not isinstance(claim[name], bool):
            raise ValueError(f"{where}: {name} must be a bool")
    count = claim["missing_field_count"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(f"{where}: missing_field_count must be an integer >= 0")
    amount = claim["billed_amount"]
    if (
        isinstance(amount, bool)
        or not isinstance(amount, (int, float))
        or not 0 < amount < math.inf
    ):
        raise ValueError(f"{where}: billed_amount must be positive and finite")


def simulate_claims(
    claims: Iterable[Mapping[str, Any]],
    settings: Mapping[str, Any],
    payer_rules: Mapping[str, Any],
    *,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Adjudicate claims and return ``(adjudicated_claims, oracle_records)``.

    Both lists follow input order. Oracle rows hold only ``claim_id`` and
    ``p_denied``, the exact probability used for the Bernoulli draw. Inputs are
    not mutated. ``possible_duplicate`` is trusted as supplied, since a subset of
    claims may not include the earlier match.

    Random draws are keyed by seed and claim_id (or provider_id), so a claim's
    noise does not depend on its position, its date or the other claims. Changing
    one input is therefore a controlled counterfactual.
    """
    check_seed(seed)
    start = read_start_date(settings)
    simulation_days = read_int(settings, "simulation_days", 1)
    delay_min = read_int(settings, "adjudication_delay_days.min", 14, 30)
    delay_max = read_int(settings, "adjudication_delay_days.max", delay_min, 30)
    supported = {
        name: frozenset(read_names(settings, f"procedures.{name}.supported_diagnoses"))
        for name in read_mapping(settings, "procedures")
    }
    diagnoses = frozenset(read_names(settings, "diagnosis_groups"))
    intercept = read_number(settings, "denial_model.intercept")
    coefficients = {
        name: read_number(settings, f"denial_model.coefficients.{name}", 0)
        for name in CARC_CODES
    }
    provider_sd = read_number(settings, "denial_model.provider_effect_sd", 0)
    noise_sd = read_number(settings, "denial_model.noise_sd", 0)
    payers = {
        payer_id: _read_payer(payer_rules, payer_id, supported)
        for payer_id in read_mapping(payer_rules, "payers")
    }

    provider_effects: dict[str, float] = {}
    seen_ids: set[str] = set()
    adjudicated: list[dict[str, Any]] = []
    oracle: list[dict[str, Any]] = []

    for index, claim in enumerate(claims):
        _check_claim(claim, index)
        claim_id = claim["claim_id"]
        if claim_id in seen_ids:
            raise ValueError(f"claim {claim_id!r}: claim_id is not unique")
        seen_ids.add(claim_id)
        payer = payers.get(claim["payer_id"])
        if payer is None:
            raise ValueError(
                f"claim {claim_id!r}: payer {claim['payer_id']!r} is not in payer rules"
            )
        procedure = claim["procedure_group"]
        if procedure not in supported:
            raise ValueError(f"claim {claim_id!r}: unknown procedure_group {procedure!r}")
        if claim["diagnosis_group"] not in diagnoses:
            raise ValueError(
                f"claim {claim_id!r}: unknown diagnosis_group {claim['diagnosis_group']!r}"
            )
        day = (claim["submitted_date"] - start).days
        if not 0 <= day < simulation_days:
            raise ValueError(
                f"claim {claim_id!r}: submission day {day} is outside "
                f"0..{simulation_days - 1}"
            )

        # The latest policy entry already in effect on the submission day.
        auth_groups = next(
            groups for effective, groups in reversed(payer["policy"]) if effective <= day
        )
        days_to_submit = (claim["submitted_date"] - claim["service_date"]).days
        # Units per trigger: 0 is inactive; missing fields count individually.
        units = {
            "auth_required_but_missing": int(
                procedure in auth_groups and not claim["auth_on_file"]
            ),
            "past_filing_limit": int(days_to_submit > payer["filing_limit"]),
            "duplicate": int(claim["possible_duplicate"]),
            "missing_field": claim["missing_field_count"],
            "weak_diagnosis_pairing": int(
                claim["diagnosis_group"] not in supported[procedure]
            ),
        }
        active = {
            name: coefficients[name] * count for name, count in units.items() if count
        }

        provider_id = claim["provider_id"]
        if provider_id not in provider_effects:
            provider_rng = random.Random(f"{seed}:provider:{provider_id}")
            provider_effects[provider_id] = provider_rng.gauss(0.0, provider_sd)

        rng = random.Random(f"{seed}:claim:{claim_id}")
        adjudication_delay = rng.randint(delay_min, delay_max)
        noise = rng.gauss(0.0, noise_sd)
        p_denied = _sigmoid(
            intercept
            + sum(active.values())
            + payer["effect"]
            + provider_effects[provider_id]
            + noise
        )
        denied = int(rng.random() < p_denied)

        reason = None
        if denied:
            # max() keeps the first of equal values, i.e. CARC_CODES order.
            reason = CARC_CODES[max(active, key=active.get)] if active else BACKGROUND_REASON

        result = {
            **{name: claim[name] for name in PRE_ADJUDICATION_COLUMNS},
            "adjudicated_date": claim["submitted_date"] + timedelta(days=adjudication_delay),
            "denied": denied,
            "denial_reason": reason,
        }
        adjudicated.append({name: result[name] for name in CLAIM_COLUMNS})
        oracle.append({"claim_id": claim_id, "p_denied": p_denied})

    return adjudicated, oracle
