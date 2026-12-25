"""Static checks of the retraining and release workflows."""

from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "actions/checkout": "3d3c42e5aac5ba805825da76410c181273ba90b1",
    "actions/upload-artifact": "cf430e030ddbb5b0abf93d22962f4752f3646cd9",
    "actions/download-artifact": "9000827ccba6bdab643e8b6fd33ac0654aef8333",
    "astral-sh/setup-uv": "36300bab3f61b84e19f32b6bd26b7897f3c7e951",
}


def _load(name):
    text = (ROOT / ".github/workflows" / name).read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    return text, workflow, workflow[True]  # YAML 1.1 reads the key "on" as true.


def _steps(workflow):
    return [step for job in workflow["jobs"].values() for step in job.get("steps", [])]


def test_actions_are_pinned_and_expressions_stay_out_of_scripts():
    for name in ("retrain.yml", "deploy.yml"):
        text, workflow, _ = _load(name)
        assert workflow["permissions"] == {}
        assert "secrets" not in text and "azure" not in text.lower()
        assert ": write" not in text
        for step in _steps(workflow):
            if "uses" in step:
                action, _, commit = step["uses"].partition("@")
                assert PINS[action] == commit
            else:
                assert "${{" not in step["run"]
            if step.get("uses", "").startswith("astral-sh/setup-uv"):
                assert step["with"]["python-version"] == "3.11.18"
            if step.get("uses", "").startswith("actions/checkout"):
                assert step["with"]["persist-credentials"] is False
        for command in re.findall(r"uv (?:run|sync) .*", text):
            assert "--locked --extra tracking" in command


def test_retraining_is_explicit_and_serialized():
    text, workflow, triggers = _load("retrain.yml")
    assert set(triggers) == {"workflow_dispatch"}
    inputs = triggers["workflow_dispatch"]["inputs"]
    assert inputs["as_of_day"]["required"] is True and "default" not in inputs["as_of_day"]
    assert inputs["bootstrap"]["default"] is False
    job = workflow["jobs"]["retrain"]
    assert job["concurrency"] == {
        "group": "denialguard-retrain", "cancel-in-progress": False, "queue": "max",
    }
    assert "vars.DENIALGUARD_SCHEDULE_AS_OF_DAY" in job["env"]["AS_OF_DAY"]
    assert "github.sha" in job["steps"][0]["with"]["ref"]
    names = [step.get("name") for step in job["steps"]]
    assert names.index("Decide") < names.index("Publish the checkpoint")
    assert names.index("Publish the checkpoint") < names.index("Publish the decision")
    assert "continue-on-error" not in text


def test_release_follows_only_a_promotion():
    _, workflow, _ = _load("retrain.yml")
    release = workflow["jobs"]["release"]
    assert release["needs"] == "retrain"
    for condition in (
        "needs.retrain.result == 'success'",
        "needs.retrain.outputs.outcome == 'promoted'",
        "needs.retrain.outputs.release == 'true'",
    ):
        assert condition in release["if"]
    assert "||" not in release["if"] and "always()" not in release["if"]
    _, deploy, triggers = _load("deploy.yml")
    assert release["uses"] == "./.github/workflows/deploy.yml"
    assert set(triggers) == {"workflow_call"}
    inputs = triggers["workflow_call"]["inputs"]
    assert all(item["required"] for item in inputs.values())
    assert set(release["with"]) == set(inputs)


def test_release_needs_a_protected_environment_and_cannot_claim_a_deployment():
    text, workflow, triggers = _load("deploy.yml")
    verify, production = workflow["jobs"]["verify"], workflow["jobs"]["production"]
    assert "environment" not in verify
    assert "environments/production" in verify["steps"][-1]["run"]
    assert production["needs"] == "verify" and "if" not in production
    assert production["environment"] == {"name": "production", "deployment": False}
    assert "NOT DEPLOYED" in production["steps"][0]["run"]
    assert triggers["workflow_call"]["outputs"]["deployed"]["value"] == "false"
