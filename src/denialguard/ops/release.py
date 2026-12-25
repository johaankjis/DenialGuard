"""Check a promotion before release. No deployment target exists yet.

The command ties a reusable-workflow call to the exact promotion decision and
requires a reviewer-protected environment. It contacts no service and deploys
nothing.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys


REQUIRED_GATES = {"checks", "inputs", "ap_delta", "ap_interval", "calibration", "payer_recall"}


class ReleaseError(RuntimeError):
    """The release request does not match a verified promotion."""


def verify_release(
    content: bytes, *, sha256: str, source_sha: str, champion_ref: str, candidate_ref: str
) -> dict:
    """Return the decision if it promoted ``candidate_ref`` over ``champion_ref``."""
    if hashlib.sha256(content).hexdigest() != sha256:
        raise ReleaseError("The decision file does not match its expected SHA-256")
    decision = json.loads(content)
    gate = decision.get("gate") or {}
    gates = gate.get("gates") or {}
    if (
        decision.get("synthetic") is not True
        or decision.get("outcome") != "promoted"
        or gate.get("promote") is not True
        or set(gates) != REQUIRED_GATES
        or set(gates.values()) != {"pass"}
    ):
        raise ReleaseError("The decision is not a promotion that passed every gate")
    if decision["source"]["commit"] != source_sha:
        raise ReleaseError("The decision was made by a different source commit")
    if candidate_ref == champion_ref:
        raise ReleaseError("The candidate is already the champion")
    if (
        decision["champion_after"]["model_uri"] != candidate_ref
        or decision["champion_before"]["model_uri"] != champion_ref
    ):
        raise ReleaseError("The champion or candidate reference differs from the decision")
    return decision


def verify_environment(environment: dict, *, name: str = "production") -> None:
    """Require at least one named reviewer, given GitHub's description of the environment."""
    reviewers = [
        reviewer
        for rule in environment.get("protection_rules") or []
        if rule.get("type") == "required_reviewers"
        for reviewer in rule.get("reviewers") or []
    ]
    if environment.get("name") != name or not reviewers:
        raise ReleaseError(f"The {name} environment must exist with required reviewers")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--decision-sha256", required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--environment-json", type=Path, required=True)
    parser.add_argument("--champion-ref", required=True)
    parser.add_argument("--candidate-ref", required=True)
    args = parser.parse_args(argv)
    try:
        verify_environment(json.loads(args.environment_json.read_bytes()))
        verify_release(
            args.decision.read_bytes(), sha256=args.decision_sha256, source_sha=args.source_sha,
            champion_ref=args.champion_ref, candidate_ref=args.candidate_ref,
        )
    except (AttributeError, KeyError, OSError, ReleaseError, TypeError, ValueError) as error:
        print(f"Release refused: {error}", file=sys.stderr)
        return 1
    print(f"Verified the promotion of {args.candidate_ref} over {args.champion_ref}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
