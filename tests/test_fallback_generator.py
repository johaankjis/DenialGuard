import copy
from datetime import date, timedelta
from pathlib import Path

import pytest
import yaml

from denialguard.data.fallback_generator import (
    PLACES_OF_SERVICE,
    PRE_ADJUDICATION_COLUMNS,
    generate_claims,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def settings():
    loaded = yaml.safe_load((CONFIGS / "simulator.yaml").read_text())
    loaded["claim_count"] = 3000
    return loaded


def expected_flags(claims):
    seen, flags = set(), []
    for claim in claims:
        key = tuple(
            claim[name]
            for name in ("patient_id", "provider_id", "procedure_group", "service_date")
        )
        flags.append(key in seen)
        seen.add(key)
    return flags


def test_same_seed_is_identical_and_settings_are_untouched(settings):
    before = copy.deepcopy(settings)
    first = generate_claims(settings, seed=7)
    assert first == generate_claims(settings, seed=7)
    assert first != generate_claims(settings, seed=8)
    assert settings == before


def test_mapping_order_does_not_change_data(settings):
    reordered = copy.deepcopy(settings)
    for name in ("payers", "procedures"):
        reordered[name] = dict(reversed(reordered[name].items()))
    assert generate_claims(settings, seed=7) == generate_claims(reordered, seed=7)


def test_record_contract(settings):
    claims = generate_claims(settings, seed=7)
    start = date(2024, 1, 1)
    assert len(claims) == 3000
    assert len({claim["claim_id"] for claim in claims}) == 3000
    order = [(claim["submitted_date"], claim["claim_id"]) for claim in claims]
    assert order == sorted(order)
    for claim in claims:
        assert tuple(claim) == PRE_ADJUDICATION_COLUMNS
        assert type(claim["service_date"]) is type(claim["submitted_date"]) is date
        assert claim["service_date"] <= claim["submitted_date"]
        assert 0 <= (claim["submitted_date"] - start).days <= 729
        assert type(claim["billed_amount"]) is float and claim["billed_amount"] > 0
        assert type(claim["auth_on_file"]) is bool
        assert type(claim["possible_duplicate"]) is bool
        assert type(claim["missing_field_count"]) is int
        assert claim["place_of_service"] in PLACES_OF_SERVICE


def test_genuine_repeats_are_flagged_after_their_original(settings):
    claims = generate_claims(settings, seed=7)
    flags = [claim["possible_duplicate"] for claim in claims]
    assert flags == expected_flags(claims)
    assert sum(flags) >= round(3000 * settings["repeat_submissions"]["rate"])


def test_natural_collisions_are_flagged_without_deliberate_repeats(settings):
    settings["claim_count"] = 200
    settings["simulation_days"] = 5
    settings["repeat_submissions"]["rate"] = 0.0
    settings["population"] = {
        "patient_count": 2,
        "provider_count": 1,
        "providers_per_patient": 1,
    }
    claims = generate_claims(settings, seed=7)
    flags = [claim["possible_duplicate"] for claim in claims]
    assert any(flags) and not all(flags)
    assert flags == expected_flags(claims)


@pytest.mark.parametrize("count, days", [(1, 1), (2, 1), (5, 1), (5, 2), (40, 730)])
def test_small_runs_keep_exact_count(settings, count, days):
    settings["claim_count"], settings["simulation_days"] = count, days
    settings["repeat_submissions"]["rate"] = 0.5
    claims = generate_claims(settings, seed=7)
    assert len(claims) == count
    last = date(2024, 1, 1) + timedelta(days=days - 1)
    assert all(claim["submitted_date"] <= last for claim in claims)


@pytest.mark.parametrize(
    "path, value, message",
    [
        ("claim_count", 0, "claim_count"),
        ("claim_count", True, "claim_count"),
        ("start_date", "01/01/2024", "start_date"),
        ("weak_pairing_rate", 1.5, "weak_pairing_rate"),
        ("weak_pairing_rate", float("nan"), "weak_pairing_rate"),
        ("missing_field_count_weights", [0, 0], "missing_field_count_weights"),
        ("population.providers_per_patient", 999, "providers_per_patient"),
        ("procedures.lab_test.supported_diagnoses", ["typo"], "typo"),
        ("procedures.lab_test.place_of_service", {"moon": 1}, "moon"),
    ],
)
def test_malformed_settings_are_rejected(settings, path, value, message):
    *parents, leaf = path.split(".")
    target = settings
    for key in parents:
        target = target[key]
    target[leaf] = value
    with pytest.raises(ValueError, match=message):
        generate_claims(settings, seed=7)


def test_missing_setting_names_its_path(settings):
    del settings["population"]["patient_count"]
    with pytest.raises(ValueError, match="population.patient_count"):
        generate_claims(settings, seed=7)
