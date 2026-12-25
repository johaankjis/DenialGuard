import hashlib
import json

import pytest

from denialguard.ops.release import ReleaseError, main, verify_environment, verify_release

CHAMPION = "models:/denialguard-logistic-regression/1"
CANDIDATE = "models:/denialguard-xgboost-calibrated/2"
SHA = "a" * 40
PROTECTED = {
    "name": "production",
    "protection_rules": [{"type": "required_reviewers", "reviewers": [{"type": "User"}]}],
}


def _decision(**changes):
    return {
        "synthetic": True, "outcome": "promoted", "source": {"commit": SHA},
        "gate": {"promote": True, "gates": {
            "checks": "pass", "inputs": "pass", "ap_delta": "pass",
            "ap_interval": "pass", "calibration": "pass", "payer_recall": "pass",
        }},
        "champion_before": {"model_uri": CHAMPION}, "champion_after": {"model_uri": CANDIDATE},
        **changes,
    }


def _verify(decision, **changes):
    content = json.dumps(decision).encode()
    return verify_release(content, **{
        "sha256": hashlib.sha256(content).hexdigest(), "source_sha": SHA,
        "champion_ref": CHAMPION, "candidate_ref": CANDIDATE, **changes,
    })


def test_a_promotion_with_matching_references_is_accepted():
    assert _verify(_decision())["outcome"] == "promoted"


@pytest.mark.parametrize(("decision", "changes"), [
    ({}, {"sha256": "0" * 64}),
    ({}, {"source_sha": "b" * 40}),
    ({}, {"candidate_ref": "models:/denialguard-xgboost-calibrated/3"}),
    ({}, {"champion_ref": "models:/denialguard-xgboost-calibrated/1"}),
    ({}, {"champion_ref": CANDIDATE}),
    ({"outcome": "champion_retained"}, {}),
    ({"synthetic": False}, {}),
    ({"gate": None}, {}),
    ({"gate": {"promote": True, "gates": {}}}, {}),
    ({"gate": {"promote": True, "gates": {"checks": "pass"}}}, {}),
    ({"gate": {"promote": True, "gates": {"checks": "pass", "ap_delta": "insufficient"}}}, {}),
    ({"gate": {"promote": False, "gates": {"checks": "pass"}}}, {}),
])
def test_anything_else_is_refused(decision, changes):
    with pytest.raises(ReleaseError):
        _verify(_decision(**decision), **changes)


@pytest.mark.parametrize("environment", [
    {},
    {"name": "production"},
    {"name": "production", "protection_rules": []},
    {"name": "production", "protection_rules": [{"type": "wait_timer", "wait_timer": 5}]},
    {"name": "production", "protection_rules": [{"type": "required_reviewers", "reviewers": []}]},
    PROTECTED | {"name": "staging"},
])
def test_an_unprotected_environment_is_refused(environment):
    with pytest.raises(ReleaseError, match="required reviewers"):
        verify_environment(environment)


def test_command_exit_codes(tmp_path, capsys):
    decision, environment = tmp_path / "decision.json", tmp_path / "environment.json"
    decision.write_text(json.dumps(_decision()))
    arguments = [
        "--decision", str(decision), "--source-sha", SHA,
        "--decision-sha256", hashlib.sha256(decision.read_bytes()).hexdigest(),
        "--environment-json", str(environment),
        "--champion-ref", CHAMPION, "--candidate-ref", CANDIDATE,
    ]
    assert main(arguments) == 1  # The environment description is missing.
    environment.write_text(json.dumps(PROTECTED))
    assert main(arguments) == 0
    environment.write_text("[]")
    assert main(arguments) == 1
    assert "Release refused" in capsys.readouterr().err
