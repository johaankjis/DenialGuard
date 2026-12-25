import copy
import math
from datetime import date, timedelta
from pathlib import Path

import pytest
import yaml

from denialguard.data.fallback_generator import generate_claims
from denialguard.data.simulator import CLAIM_COLUMNS, simulate_claims

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
START = date(2024, 1, 1)
DRIFT_GROUPS = ["advanced_imaging", "outpatient_surgery", "physical_therapy"]


@pytest.fixture
def settings():
    return yaml.safe_load((CONFIGS / "simulator.yaml").read_text())


@pytest.fixture
def rules():
    return yaml.safe_load((CONFIGS / "payer_rules.yaml").read_text())


def make_claim(day=100, delay=10, **changes):
    """A claim with no active trigger unless changed."""
    submitted = START + timedelta(days=day)
    claim = {
        "claim_id": "CLM_1",
        "patient_id": "PAT_1",
        "provider_id": "PRV_1",
        "payer_id": "PAYER_A",
        "procedure_group": "advanced_imaging",
        "diagnosis_group": "back_pain",
        "place_of_service": "outpatient",
        "billed_amount": 1000.0,
        "service_date": submitted - timedelta(days=delay),
        "submitted_date": submitted,
        "auth_on_file": True,
        "missing_field_count": 0,
        "possible_duplicate": False,
    }
    return {**claim, **changes}


def run_one(claim, settings, rules, seed=5):
    claims, oracle = simulate_claims([claim], settings, rules, seed=seed)
    return claims[0], oracle[0]["p_denied"]


def logit(p):
    return math.log(p / (1 - p))


def always_deny(settings):
    settings["denial_model"]["intercept"] = 100.0


TRIGGERS = [
    ({"auth_on_file": False}, 2.6, "197"),
    ({"delay": 121}, 3.0, "29"),
    ({"possible_duplicate": True}, 2.4, "18"),
    ({"missing_field_count": 2}, 1.8, "16"),
    ({"diagnosis_group": "diabetes"}, 1.5, "50"),
]


@pytest.mark.parametrize("changes, effect, code", TRIGGERS)
def test_each_trigger_adds_its_effect_and_carc(settings, rules, changes, effect, code):
    _, base = run_one(make_claim(), settings, rules)
    _, triggered = run_one(make_claim(**changes), settings, rules)
    assert logit(triggered) - logit(base) == pytest.approx(effect)
    always_deny(settings)
    claim, _ = run_one(make_claim(**changes), settings, rules)
    assert (claim["denied"], claim["denial_reason"]) == (1, code)


def test_filing_limit_is_strict(settings, rules):
    _, base = run_one(make_claim(), settings, rules)
    _, at_limit = run_one(make_claim(delay=120), settings, rules)
    _, past_limit = run_one(make_claim(delay=121), settings, rules)
    assert base == at_limit < past_limit


def test_reason_is_largest_active_contribution(settings, rules):
    always_deny(settings)
    claim = make_claim(auth_on_file=False, possible_duplicate=True)
    assert run_one(claim, settings, rules)[0]["denial_reason"] == "197"
    claim["missing_field_count"] = 3  # 3 * 0.9 exceeds 2.6
    assert run_one(claim, settings, rules)[0]["denial_reason"] == "16"


def test_background_denial_and_paid_reasons(settings, rules):
    always_deny(settings)
    claim, _ = run_one(make_claim(), settings, rules)
    assert (claim["denied"], claim["denial_reason"]) == (1, "50")
    settings["denial_model"]["intercept"] = -100.0
    claim, _ = run_one(make_claim(auth_on_file=False), settings, rules)
    assert (claim["denied"], claim["denial_reason"]) == (0, None)


@pytest.mark.parametrize("group", DRIFT_GROUPS)
def test_payer_b_policy_boundary_counterfactual(settings, rules, group):
    def probability(day, auth):
        claim = make_claim(
            day, payer_id="PAYER_B", procedure_group=group, auth_on_file=auth
        )
        return run_one(claim, settings, rules)[1]

    # Same claim ID, delay and inputs: only the submission day differs.
    assert probability(449, False) == probability(449, True)
    assert probability(449, True) == probability(450, True)
    assert logit(probability(450, False)) - logit(probability(449, False)) == (
        pytest.approx(2.6)
    )


def test_policy_change_affects_only_configured_payer_and_groups(settings, rules):
    policy = rules["payers"]["PAYER_B"]["auth_policy"]
    assert [entry["effective_day"] for entry in policy] == [0, 450]
    assert policy[0]["auth_required_groups"] == []
    assert sorted(policy[1]["auth_required_groups"]) == DRIFT_GROUPS
    for payer in rules["payers"]:
        for group in settings["procedures"]:
            changes = dict(payer_id=payer, procedure_group=group, auth_on_file=False)
            _, before = run_one(make_claim(449, **changes), settings, rules)
            _, after = run_one(make_claim(450, **changes), settings, rules)
            assert (after != before) == (payer == "PAYER_B" and group in DRIFT_GROUPS)


def test_deterministic_and_inputs_preserved(settings, rules):
    settings["claim_count"] = 1000
    claims = generate_claims(settings, seed=7)
    before = copy.deepcopy((claims, settings, rules))
    first = simulate_claims(claims, settings, rules, seed=8)
    assert (claims, settings, rules) == before
    assert first == simulate_claims(claims, settings, rules, seed=8)
    assert first != simulate_claims(claims, settings, rules, seed=9)
    # Draws are keyed by ID, so input order changes only the output order.
    flipped = simulate_claims(claims[::-1], settings, rules, seed=8)
    assert (flipped[0][::-1], flipped[1][::-1]) == first


def test_output_contract_and_bounds(settings, rules):
    settings["claim_count"] = 5000
    generated = generate_claims(settings, seed=7)
    claims, oracle = simulate_claims(generated, settings, rules, seed=8)
    assert [c["claim_id"] for c in claims] == [o["claim_id"] for o in oracle]
    delays = set()
    for source, claim, record in zip(generated, claims, oracle, strict=True):
        assert tuple(claim) == CLAIM_COLUMNS
        assert {name: claim[name] for name in source} == source
        assert set(record) == {"claim_id", "p_denied"}
        assert 0 < record["p_denied"] < 1
        assert type(claim["denied"]) is int and claim["denied"] in (0, 1)
        if claim["denied"]:
            assert claim["denial_reason"] in {"197", "29", "18", "16", "50"}
        else:
            assert claim["denial_reason"] is None
        delays.add((claim["adjudicated_date"] - claim["submitted_date"]).days)
    assert delays == set(range(14, 31))
    # Labels are draws from the oracle probabilities (well over 4 std errors).
    observed = sum(claim["denied"] for claim in claims) / len(claims)
    expected = sum(record["p_denied"] for record in oracle) / len(oracle)
    assert observed == pytest.approx(expected, abs=0.02)


def test_empty_input(settings, rules):
    assert simulate_claims([], settings, rules, seed=1) == ([], [])


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"payer_id": "PAYER_X"}, "PAYER_X"),
        ({"procedure_group": "typo"}, "procedure_group"),
        ({"diagnosis_group": "typo"}, "diagnosis_group"),
        ({"delay": -1}, "service_date"),
        ({"day": 730}, "submission day 730"),
        ({"missing_field_count": -1}, "missing_field_count"),
        ({"auth_on_file": "yes"}, "auth_on_file"),
        ({"billed_amount": math.inf}, "billed_amount"),
    ],
)
def test_malformed_claims_are_rejected(settings, rules, changes, message):
    with pytest.raises(ValueError, match=message):
        simulate_claims([make_claim(**changes)], settings, rules, seed=1)


def test_repeated_claim_id_is_rejected(settings, rules):
    with pytest.raises(ValueError, match="not unique"):
        simulate_claims([make_claim(), make_claim()], settings, rules, seed=1)


def test_malformed_policy_and_delays_are_rejected(settings, rules):
    entry = rules["payers"]["PAYER_B"]["auth_policy"][1]
    entry["effective_day"] = 0
    with pytest.raises(ValueError, match="strictly increase"):
        simulate_claims([], settings, rules, seed=1)
    entry.update(effective_day=450, auth_required_groups=["typo"])
    with pytest.raises(ValueError, match="typo"):
        simulate_claims([], settings, rules, seed=1)
    entry["auth_required_groups"] = DRIFT_GROUPS
    settings["adjudication_delay_days"]["max"] = 31
    with pytest.raises(ValueError, match="adjudication_delay_days.max"):
        simulate_claims([], settings, rules, seed=1)
