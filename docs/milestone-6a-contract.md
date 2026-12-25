# Milestone 6A shared contract

Frozen by the integration manager before worker launch and before any packaged
prediction was examined. The executable form is `denialguard.serving.contract`.
Everything here concerns synthetic claims. Nothing in Milestone 6A provisions,
deploys, pushes, or activates a workflow.

## Source model

| Item | Value |
|---|---|
| Accepted champion | `models:/denialguard-xgboost-calibrated/3` |
| Run | `409ac0bc18a64d1b9d43602a4010b55b` |
| Stored model | `artifacts/mlflow/mlartifacts/2/models/m-5bb68432103a4b878e856878a35a6efa/artifacts` |
| Development data | through simulated day 498 |
| Decision and lookup date | simulated day 549, 2025-07-03 |
| Holdout | simulated days 499 to 519, 1,737 claims |
| Claims SHA-256 | `721eb7422964a11dfe3535677d2435ba5e8e17c901017cb70848b03e64476587` |

`data/candidate.joblib` is copied byte for byte. Its SHA-256 is checked against
a value pinned in source before it is unpickled. The accepted tracking database,
artifacts, registry, replay journal and dataset are opened read-only. Packaging
saves to a local directory and creates no registry version.

## Request

```json
{"input_data": {"columns": ["payer_id", "..."], "data": [["PAYER_B", "..."]]}}
```

This is the body Azure ML uses for MLflow models. All eleven columns are
required and no others are accepted.

| Column | JSON type |
|---|---|
| `payer_id`, `provider_id`, `procedure_group`, `diagnosis_group`, `place_of_service` | non-empty string |
| `billed_amount` | positive finite number |
| `service_date`, `submitted_date` | `YYYY-MM-DD`, service not after submission |
| `auth_on_file`, `possible_duplicate` | boolean |
| `missing_field_count` | integer from 0 to 1000 |

A request holds 1 to 100 rows. Contract violations return HTTP 400 with
`{"error": {"code": "invalid_request", "message": "..."}}`. Messages name fields
and rows and never repeat values. An unexpected failure returns HTTP 500 with a
generic message. No failure returns a score.

## Response

```json
{"predictions": [{
  "denial_probability": 0.0,
  "risk_band": "low",
  "factors": [{"feature": "auth_on_file", "message": "...", "log_odds_contribution": 0.0}],
  "warnings": ["unseen_category:payer_id"],
  "model_version": "3",
  "lookup_as_of": "2025-07-03"
}]}
```

The numbers above are placeholders. The pyfunc returns the same fields as
DataFrame columns, and the scoring script adds the `predictions` envelope.

* `factors` has zero to three entries with strictly positive contributions,
  largest first, with ties in `FEATURE_COLUMNS` order. One-hot columns are summed
  into their source feature.
* `log_odds_contribution` is a TreeSHAP value on the uncalibrated XGBoost log
  odds. It is not a percentage point, and it does not establish why a payer would
  deny the claim. Interfaces should title the list "Factors raising the model's risk
  score".
* `warnings` contains `unseen_category:<column>` for a model category without an
  encoding, `unseen_provider` for a provider without a decision in the rate
  window, and `lookup_stale:<days>` when the claim postdates the snapshot.

## Provisional risk bands

| Band | Calibrated probability |
|---|---|
| low | below 0.10 |
| medium | 0.10 up to, not including, 0.30 |
| high | 0.30 and above |

Rationale fixed in advance: the calibration window denied 163 of 1,163 claims
(14 percent). The low band sits below that rate and the high band starts at about
twice it. These thresholds are not derived from holdout results or billing
workload and need owner review before use.

## Lookups and point-in-time rule

The package carries aggregate tables as known at the end of day 549. They hold no
claim or patient identifiers. For submission date D:

* rates use valid decisions adjudicated in `[D-90, D)`, smoothed with weight 20
* typical amounts are medians over claims submitted strictly before D
* D from day 499 through day 550 reproduces `build_features` exactly
* after day 550, day 550 values are used and `lookup_stale:<days>` is reported,
  counted from day 549, so the first value is `lookup_stale:2` on day 551
* D more than 90 days after day 549, or before day 499, is a `RequestError`
* service dates before 1678 and amounts beyond XGBoost's float32 range are also
  a `RequestError`

## Interfaces

Worker A provides:

* `denialguard.serving.model._load_pyfunc`, the MLflow loader. The loaded model's
  `predict(claims)` accepts `RAW_COLUMNS`, calls `validate_claims`, and returns
  `RESPONSE_COLUMNS`.
* `python -m denialguard.serving.package --help`, which builds an MLflow model
  directory and writes `package-manifest.json` beside the model directory with a
  SHA-256 for every file and the lineage.
* `denialguard.serving.package.verify_package(model_dir, manifest_path)`, which
  raises on any missing, extra or changed file. It runs before unpickling and
  uses only the standard library.
* `code_paths` that include the `denialguard.serving` files needed at inference.

Worker B provides `deploy/azure/scoring/score.py` with `init()` and `run(raw)`. It
finds the one directory containing `MLmodel` below `AZUREML_MODEL_DIR`, loads it
with `mlflow.pyfunc`, and then imports `denialguard.serving.contract` from the
package. It never imports this repository's source tree.

## Ownership

| Owner | Paths |
|---|---|
| Manager | `docs/milestone-6a-contract.md`, `docs/milestone-6a.md`, `src/denialguard/serving/{__init__,contract}.py`, `tests/test_serving_contract.py`, `README.md`, `pyproject.toml`, `uv.lock` |
| Worker A | other files in `src/denialguard/serving/`, `tests/test_serving_{lookups,explain,model,package}.py`, `docs/milestone-6a-model.md` |
| Worker B | `deploy/`, `tests/test_deploy_*.py`, `docs/milestone-6a-azure.md` |

No one edits accepted modules, existing tests, existing documents or
`.github/workflows/`. A needed change to a path owned by someone else is reported
to the manager.

## Decisions on platform compatibility

* Deployment uses the registered MLflow model with an explicit scoring script and
  environment. Azure ML supports this, and it allows the scoring path to run
  locally. Microsoft does not support local endpoints for no-code MLflow
  deployment.
* `azureml-mlflow` 1.62.0.post7 requires `mlflow-skinny<=3.18.0`, and the accepted
  environment uses 3.19.0. Registration goes through the Azure ML CLI, so
  `azureml-mlflow` is not installed in the accepted or inference environments.
* Deployments name an explicit model version. Tags record roles. Aliases and
  stages carry no authority.
* TreeSHAP comes from XGBoost's `pred_contribs`, limited to the selected boosting
  rounds, with a separate comparison against `shap.TreeExplainer`.
