# DenialGuard

DenialGuard is a reproducible machine learning project for **estimating healthcare claim denial risk before adjudication**. It simulates claims and payer decisions, builds features from information available at submission, compares calibrated classifiers, and tests when a retrained model should replace the current one. A local scoring package returns a probability, a provisional risk band, and a short explanation for each claim.

The default experiment spans **60,000 synthetic claims**, **730 simulated submission days**, and **four fictional payers**. Every reported result comes from simulation. The project uses no real patient records, and its results do not establish performance on real claims.

```mermaid
flowchart LR
    A["Simulate claims and adjudications"] --> B["Build point-in-time features"]
    B --> C["Train, validate, and calibrate"]
    C --> D["Evaluate on a chronological holdout"]
    D --> E["Track and version models"]
    E --> F["Monitor and retrain in simulated time"]
    F --> G{"Promotion checks pass?"}
    G -->|Yes| H["Promote challenger"]
    G -->|No| I["Retain current model"]
    H --> J["Score and explain synthetic claims"]
    I --> J
```

## Run the baseline experiment

Install [uv](https://docs.astral.sh/uv/), then run these commands from the root of a fresh clone. Choose new output directories when repeating an experiment.

```bash
uv sync --locked --python 3.11.18

uv run --locked --python 3.11.18 denialguard generate \
  --output-dir artifacts/synthetic-claims --seed 42

uv run --locked --python 3.11.18 denialguard-train \
  --dataset-dir artifacts/synthetic-claims \
  --output-dir artifacts/day-360 --as-of-day 360 --seed 42
```

| Output | Contents |
| --- | --- |
| `claims.parquet` | One row per synthetic claim, with submission and adjudication dates and the simulated outcome |
| `oracle.parquet` | Simulator probabilities reserved for evaluation |
| `manifest.json` | Seeds, configuration versions, file hashes, and observed denial statistics |
| `evaluation.json` | Training settings, split boundaries, and overall and payer-level metrics |
| `precision-recall.png`, `calibration.png` | Holdout ranking and probability reliability figures |
| `model.joblib` | Fitted transforms, models, sigmoid calibrator, and feature contract. Load only trusted artifacts. |

Generated datasets, serialized models, and local tracking state live under the Git-ignored `artifacts/` directory. The figures below are checked-in aggregate results.

## Simulation and temporal evaluation

The simulator draws denial outcomes from a logistic probability. Synthetic drivers include late filing, missing authorization, duplicate claims, incomplete fields, and weak diagnosis–procedure pairings. Seed 42 produced **7,283 denials out of 60,000 claims (12.14%)**. Payer B adds prior authorization requirements for advanced imaging, outpatient surgery, and physical therapy starting on submission day 450. The input generation process stays the same across the policy change.

Models use fields available at submission plus three historical features. These are the amount relative to the procedure's typical charge, the provider's recent denial rate, and the payer–procedure pair's recent denial rate. Rate features use earlier adjudications within a 90-day lookback. Typical amounts use earlier submissions. Identifiers used as lookup keys, future outcomes, simulator rules, and oracle probabilities are excluded from the model feature matrix.

Labels are eligible when the claim was submitted at least 30 days before the simulated clock and the outcome was adjudicated by that clock tick. At day 360, the last mature submission day is 330.

| Day-360 split | Inclusive submission days | Purpose |
| --- | ---: | --- |
| Training | 12–281 | Fit preprocessing and model parameters |
| Validation | 282–295 | Select XGBoost hyperparameters and stop boosting |
| Calibration | 296–309 | Fit the sigmoid probability calibrator |
| Holdout | 310–330 | Compare predictors on shared unseen claims |

[Simulator configuration](configs/simulator.yaml) · [Payer rules](configs/payer_rules.yaml) · [Feature and split contract](docs/milestone-2-contract.md)

## Baseline holdout results

The day-360 holdout contains **1,731 claims**, with **11.09% denial prevalence**. Average precision (AP) summarizes how well a model ranks denials ahead of other claims. Recall at the top 10% measures the share of denials captured when a team reviews only the highest-risk tenth of claims.

| Predictor | AP ↑ | Top-decile recall ↑ | Brier score ↓ | Calibration error ↓ |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | **0.3398** | 34.38% | 0.0867 | 0.0091 |
| Raw XGBoost | 0.3357 | **35.42%** | **0.0866** | **0.0074** |
| Calibrated XGBoost | 0.3357 | **35.42%** | 0.0869 | 0.0137 |
| Synthetic oracle, evaluation reference | 0.4010 | 41.15% | 0.0819 | 0.0201 |

Logistic regression had the highest AP among trained models on this holdout and seeded the replay as the reference model. The XGBoost variants tied on ranking metrics. Sigmoid calibration changed the probabilities and did not improve either reported calibration measure on this window.

![Precision–recall curves on the synthetic day-360 holdout for logistic regression, both XGBoost variants, and the oracle](docs/figures/day-360-precision-recall.png)

![Calibration curves showing predicted probabilities and observed denial rates on the same holdout](docs/figures/day-360-calibration.png)

## Track experiments and replay retraining

Start a loopback MLflow server in a separate terminal with a fresh store.

```bash
UV_PYTHON=3.11.18 scripts/mlflow_server.sh --storage-dir artifacts/tracking-demo --port 5000
```

The first tracked experiment in that store registers the logistic reference and both XGBoost variants as version 1.

```bash
uv run --locked --python 3.11.18 --extra tracking denialguard-train \
  --dataset-dir artifacts/synthetic-claims \
  --output-dir artifacts/day-360-tracked --as-of-day 360 --seed 42 \
  --tracking-uri http://127.0.0.1:5000 --experiment-name denialguard-synthetic

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --locked --python 3.11.18 --extra tracking python -m denialguard.ops.replay \
  --dataset-dir artifacts/synthetic-claims \
  --output-dir artifacts/replay-demo \
  --tracking-uri http://127.0.0.1:5000 \
  --frozen-comparison artifacts/day-360-tracked/evaluation.json
```

MLflow records dataset lineage, split dates, metrics, plots, and versioned models. The replay monitors input drift with the population stability index (PSI) and performance with AP on mature labels. A monthly simulated tick, a manual request, PSI above 0.2, or a greater-than-10% relative AP decline can trigger retraining. Challengers use a configurable recency half-life of 60 days by default.

Promotion requires an AP gain of at least 0.01 on a fresh common holdout, a positive lower bound on a paired 95% bootstrap interval, calibration error at most 0.05, acceptable payer-level recall, and passing data and prediction checks. Insufficient cohort evidence blocks promotion. The replay journal records decisions, pending triggers, and prior model versions for recovery and rollback.

## Measured replay results

The day 360–730 replay recorded **371 monitoring days, 17 decisions, 15 rejections, and two promotions**.

| Simulated day | Decision | Current model AP | Challenger AP | Paired 95% interval for gain |
| ---: | --- | ---: | ---: | ---: |
| 486 | Promote calibrated XGBoost v2 | 0.3182 | 0.3452 | +0.0043 to +0.0464 |
| 549 | Promote calibrated XGBoost v3 | 0.4724 | 0.4995 | +0.0099 to +0.0473 |

![Synthetic replay timeline comparing prevalence, average precision, and model decisions across days 360 to 730](docs/figures/day-360-to-730-replay.png)

Over days 550–730, v3 averaged **0.4511 AP** versus **0.3942** for frozen day-360 logistic regression on the same windows. For affected Payer B procedures, the respective averages were **0.6385** and **0.5865**. The first AP alert after changed-policy labels matured arrived on day 483, but the rule had already alerted earlier. PSI exceeded its threshold every day, so neither signal isolated the policy change. The daily windows overlap, and the gate intervals have no sequential testing correction. The replay showed relative improvement in this simulation. Causal or sustained recovery remains unestablished.

[Local MLflow guide](docs/milestone-3-mlflow.md) · [Replay settings](docs/milestone-4-contract.md) · [All 17 decisions and measured results](docs/milestone-4-results.md)

## Score and explain synthetic claims

The local scoring contract accepts 11 raw claim fields, including payer, procedure, amount, dates, authorization status, and claim quality flags. The version 3 package retains the fitted XGBoost model, sigmoid calibrator, and versioned history lookups. It returns calibrated denial probability, a provisional risk band, the model version and lookup date, and up to three positive TreeSHAP factors.

For example, one synthetic imaging claim scored **44.09%**, placing it in the **high** band. The factors shown were the payer–procedure denial history, one missing field, and missing authorization. Contributions explain the uncalibrated model score in log odds. They do not represent percentage-point changes or establish why a payer would deny a claim.

The provisional bands are **low** below 10%, **medium** from 10% up to 30%, and **high** from 30% onward. The package matched the original v3 probabilities exactly on **1,737 synthetic holdout claims over local HTTP**. The bundled history covers a fixed simulated period, and stale lookups are flagged. Serving artifacts are generated locally from verified inputs.

[Raw-claim scoring contract](docs/milestone-6a-contract.md) · [Model packaging and verification](docs/milestone-6a-model.md)

## Run checks

```bash
uv lock --check --python 3.11.18
uv run --locked --python 3.11.18 --extra tracking pytest -q
mkdir -p artifacts
uv run --locked --python 3.11.18 --extra tracking python scripts/ci_training_smoke.py \
  --diagnostic artifacts/training-smoke.json
```

The smoke test creates its own 5,000-claim fixture. The regression suite covers temporal leakage, feature compatibility, calibration, model reloads, checkpoint recovery, promotion, rollback, and inference validation. Reference-artifact parity checks require the locally generated files described in the [model verification guide](docs/milestone-6a-model.md#evidence-and-tests). GitHub Actions includes pull-request checks and manual retraining with explicit simulated days.

## Repository layout

| Path | Responsibility |
| --- | --- |
| `configs/` | Versioned simulator and payer assumptions |
| `src/denialguard/data/` | Generation, adjudication, validation, and dataset provenance |
| `src/denialguard/features/` | Point-in-time features and chronological splits |
| `src/denialguard/models/` | Training, calibration, evaluation, and model packaging |
| `src/denialguard/ops/` | Monitoring, replay, promotion gates, checkpoints, and rollback |
| `src/denialguard/serving/` | Raw-claim scoring, lookups, and explanations |
| `src/denialguard/external/` | Separate external data ingestion and audits |
| `tests/`, `.github/workflows/` | Regression tests and workflow automation |

CMS synthetic claims are staged separately and lack the denial labels this project requires. DenialIQ was audited separately and is outside the training and validation results. See the [external claims notes](docs/external-claims.md) for provenance, mapping, and source restrictions.
