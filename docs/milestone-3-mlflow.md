# Milestone 3 local MLflow tracking

Use Python 3.11 and the locked `tracking` extra, which pins MLflow 3.19.0. Start the server from the repository root in a dedicated terminal.

```bash
UV_PYTHON=3.11 scripts/mlflow_server.sh --storage-dir artifacts/mlflow --port 5000
```

Open `http://127.0.0.1:5000`. The launcher binds to loopback and keeps the server's host validation enabled. For approved remote access, forward the remote loopback port over SSH and use the forwarded local port. The launcher stores metadata and registry versions in `artifacts/mlflow/tracking.db` and stores proxied artifacts in `artifacts/mlflow/mlartifacts/`. Stop the server with Ctrl+C and restart with the same storage directory to retain both. Keep the entire ignored storage directory together when backing it up.

In another terminal, run the existing day-360 experiment with tracking enabled. Use the verified Milestone 1 dataset and a new output directory for each reproduction.

```bash
uv run --locked --python 3.11 --extra tracking denialguard-train \
  --dataset-dir /home/node/projects/DenialGuard-m1-integration/artifacts/milestone-1-verified \
  --output-dir artifacts/milestone-3-day-360 --as-of-day 360 --seed 42 \
  --tracking-uri http://127.0.0.1:5000 --experiment-name denialguard-synthetic
```

The inclusive submission windows are days 12–281 for training, 282–295 for validation, 296–309 for calibration, and 310–330 for holdout. Day 330 is the last mature submission day as of day 360. The original holdout comparison covers logistic regression, raw XGBoost, calibrated XGBoost, and the synthetic oracle evaluation reference. The three fitted candidate families have separate registry names. Promotion is a Milestone 4 decision.

The comparison run logs Git and dataset lineage, configuration versions and digests, chronological boundaries, training settings, and elapsed seconds for each measured phase. Fitting and validation search share one timer. The complete `evaluation.json` includes overall and per-payer results and calibration bins. The comparison run also holds `precision-recall.png` and `calibration.png`. Run IDs and registry versions are in the report's `mlflow` block.

Each `models:/<name>/<version>` package accepts the engineered feature columns in its signature and returns a `denial_probability` column in input row order. Load with `mlflow.pyfunc.load_model` while both the tracking and registry URIs point to the loopback server. The model metadata documents the feature lookups and the calibrated candidate includes its fitted sigmoid. Each package includes a fabricated example. Load only trusted packages because the fitted objects use joblib serialization. The run checks the reloaded scores on the complete holdout using `abs(reloaded - original) <= 1e-8 + 1e-7 * abs(original)`. See `mlflow_reload` in the report for the measured differences.

All performance measures describe synthetic data. CMS verified external staging remains separate from labeled denial data. DenialIQ is outside validation. Oracle probabilities are reserved for evaluation. The caller supplies operational history to build point-in-time features and should use the model input schema to prepare the registered candidate's feature matrix.

```bash
uv lock --check --python 3.11
uv run --locked --python 3.11 --extra tracking pytest -q
```

## MLflow references

- [Self-hosted tracking server](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/)
- [Model registry workflow](https://mlflow.org/docs/latest/ml/model-registry/workflow/)
- [Model signatures and input examples](https://mlflow.org/docs/latest/ml/model/signatures/)
