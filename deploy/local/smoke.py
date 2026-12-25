"""Exercise the synthetic scoring contract through an HTTP endpoint."""

import argparse
from datetime import date, timedelta
import json
import math
import os
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


CLAIM = {
    "payer_id": "PAYER_B",
    "provider_id": "PRV_0142",
    "procedure_group": "advanced_imaging",
    "diagnosis_group": "back_pain",
    "place_of_service": "outpatient",
    "billed_amount": 1850,
    "service_date": "2025-06-10",
    "submitted_date": "2025-07-03",
    "auth_on_file": False,
    "missing_field_count": 0,
    "possible_duplicate": False,
}
UNSEEN = "DG_SYNTHETIC_UNSEEN_PAYER"
PRIVATE_MARKER = "DG_SMOKE_REDACTION_MARKER"


class SmokeError(RuntimeError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def require(condition, message):
    if not condition:
        raise SmokeError(message)


def claim_on(day):
    """Return the synthetic claim submitted on an ISO date the model can score."""
    submitted = date.fromisoformat(day)
    return {**CLAIM, "submitted_date": day, "service_date": (submitted - timedelta(days=23)).isoformat()}


def claim_body(*claims):
    return {"input_data": {"columns": list(CLAIM), "data": [[row[key] for key in CLAIM] for row in claims]}}


def request(url, body=None, *, deployment=None, token=None):
    target = urlsplit(url)
    require(
        not (target.username or target.password or target.query or target.fragment)
        and (target.scheme == "https" or (
            target.scheme == "http" and target.hostname == "127.0.0.1" and not token
        )),
        "Use HTTPS for Azure and unauthenticated loopback HTTP for local serving",
    )
    headers = {}
    if body is not None:
        headers["Content-Type"] = "application/json"
        if not isinstance(body, bytes):
            body = json.dumps(body, allow_nan=False).encode("utf-8")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if deployment:
        headers["azureml-model-deployment"] = deployment
    try:
        response = build_opener(NoRedirect).open(Request(url, data=body, headers=headers), timeout=15)
    except HTTPError as error:
        response = error
    with response:
        status = response.status
        if (status == 424 and target.scheme == "https"
                and response.headers.get("ms-azureml-model-error-statuscode") == "400"):
            status = 400
        return status, response.read(1024 * 1024)


def predict(url, payload, *, deployment=None, token=None):
    status, data = request(url, payload, deployment=deployment, token=token)
    require(status == 200, f"Scoring request returned HTTP {status}")
    body = json.loads(data)
    require(set(body) == {"predictions"}, "Prediction envelope mismatch")
    return body["predictions"]


def validate_prediction(item, expected_version, lookup_as_of):
    require(set(item) == {
        "denial_probability", "risk_band", "factors", "warnings", "model_version", "lookup_as_of",
    }, "Prediction fields differ from the contract")
    require(item["model_version"] == expected_version, "Model version differs from the expected version")
    require(item["lookup_as_of"] == lookup_as_of, "Lookup date differs from the expected date")
    probability = item["denial_probability"]
    require(type(probability) in (float, int) and 0 <= probability <= 1, "Probability outside [0, 1]")
    band = "low" if probability < 0.10 else "medium" if probability < 0.30 else "high"
    require(item["risk_band"] == band, "Risk band mismatch")
    factors = item["factors"]
    require(isinstance(factors, list) and len(factors) <= 3, "Expected at most three factors")
    contributions = []
    for factor in factors:
        require(set(factor) == {
            "feature", "message", "log_odds_contribution",
        }, "Factor fields differ from the contract")
        value = factor["log_odds_contribution"]
        require(type(value) in (float, int) and math.isfinite(value) and value > 0, "Invalid contribution")
        require(all(isinstance(factor[key], str) and factor[key] for key in ("feature", "message")),
                "Factor must identify a feature and carry a message")
        contributions.append(value)
    require(contributions == sorted(contributions, reverse=True), "Factors are out of order")
    require(isinstance(item["warnings"], list) and all(isinstance(w, str) for w in item["warnings"]),
            "Warnings must be a list of strings")


def smoke(url, version, *, deployment=None, token=None, lookup_as_of="2025-07-03", check_health=False):
    kwargs = {"deployment": deployment, "token": token}
    if check_health:
        health_url = url.rsplit("/", 1)[0] + "/"
        status, body = request(health_url)
        require(status == 200 and body.strip() == b"Healthy", "Local health probe failed")

    # Every model version scores claims submitted on its own lookup date.
    claim = claim_on(lookup_as_of)
    after = (date.fromisoformat(lookup_as_of) + timedelta(days=1)).isoformat()
    payload = claim_body(claim, {**claim, "payer_id": UNSEEN})
    rows = predict(url, payload, **kwargs)
    require(isinstance(rows, list) and len(rows) == 2, "Expected two predictions")
    for item in rows:
        validate_prediction(item, version, lookup_as_of)
    require("unseen_category:payer_id" in rows[1]["warnings"], "Unseen payer warning missing")
    require(rows == predict(url, payload, **kwargs), "Repeated prediction was different")

    missing = claim_body(claim)
    missing["input_data"]["columns"].pop(0)
    missing["input_data"]["data"][0].pop(0)
    invalid = claim_body({**claim, "billed_amount": PRIVATE_MARKER})
    cases = [
        (missing, "payer_id"),
        (invalid, "billed_amount"),
        (claim_body({**claim, "auth_on_file": 1}), "auth_on_file"),
        (claim_body({**claim, "service_date": after}), "service_date"),
        (b'{"input_data": {}, "input_data": {}}', "JSON"),
        (b'{"input_data": NaN}', "JSON"),
    ]
    for bad_body, field in cases:
        status, raw = request(url, bad_body, **kwargs)
        require(status == 400, f"Expected model HTTP 400 for invalid {field}, got {status}")
        error = json.loads(raw)
        require(set(error) == {"error"} and error["error"]["code"] == "invalid_request",
                "Invalid response did not meet the contract")
        require(field in error["error"]["message"] and PRIVATE_MARKER.encode() not in raw,
                "Invalid response should identify the rule without echoing values")
    checks = ["contract", "version", "probability", "factors", "unseen payer", "determinism", "invalid input"]
    if check_health:
        checks.append("health")
    print("Passed HTTP smoke checks for model " + version + " (" + ", ".join(checks) + ")")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Full scoring URI ending in /score")
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--lookup-as-of", default="2025-07-03")
    parser.add_argument("--deployment", choices=("blue", "green"))
    parser.add_argument("--check-health", action="store_true", help="Also GET the local inference server root")
    args = parser.parse_args()
    smoke(args.url, args.model_version, deployment=args.deployment, token=os.environ.get("DG_SCORE_TOKEN"),
          lookup_as_of=args.lookup_as_of, check_health=args.check_health)
