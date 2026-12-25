# Milestone 4 local replay

The replay uses the verified 60,000-row synthetic claims dataset and the
accepted MLflow registry. Keep the existing MLflow SQLite and artifact
directories together. See the [Milestone 3 tracking instructions](milestone-3-mlflow.md)
for starting the loopback server with the existing storage directory.

From the repository root, run Python 3.11 with the locked tracking extra.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked --python 3.11 --extra tracking \
  python -m denialguard.ops.replay \
  --dataset-dir /home/node/projects/DenialGuard-m1-integration/artifacts/milestone-1-verified \
  --output-dir artifacts/milestone-4-replay \
  --frozen-comparison artifacts/milestone-3-day-360/evaluation.json
```

The output directory contains the SQLite journal, the complete event export,
the daily CSV, the decision summary, and the plot. The same command resumes
an interrupted replay and re-exports reports for a completed replay. Preserve
the journal to preserve champion history. The writer lock prevents two local
processes from updating the same journal concurrently. A different config or
source digest requires a separate output directory. Use an explicit distinct
`--experiment-name` for an independent replay. Each job uses an immutable
numeric model version when selecting its champion.

Use `--as-of-day DAY` to run through a specific clock tick and resume later
with the same journal. Use `--manual-day DAY` to schedule an explicit manual trigger before replay
starts. Monthly triggers use days 360, 390, 420, …, 720. The fresh-holdout
requirement can defer a trigger. A finished gate records both the actual
execution date and the first date each pending trigger was observed.

The accepted day-360 logistic package seeds the reference. The replay
recomputes its reference AP using production-style point-in-time history
within the reference window. The original Milestone 3 comparison is preserved
with its original history boundary. The XGBoost version 1 packages remain
available as frozen candidates.

The submission date is the scoring date. Amount history includes earlier
submissions and outcome history includes decisions adjudicated strictly before
that date. The feature cache uses the same accepted builder over the ordered
claims. The training function receives only the three selected mature
development slices. Monitoring can compare input features before the labels of
those claims mature. Direct performance and gate labels are restricted by
both the 30-day maturity cutoff and the actual adjudication date.

To restore the prior champion, use a distinct operational rollback ID. A
retry with the same ID is idempotent. Run the replay command again to refresh
the exports after updating the local journal. The journal is the source of
truth for this simulation's champion. The referenced model versions remain in
MLflow, with event runs recording the previous and current references.

```bash
uv run --locked --python 3.11 --extra tracking python -m denialguard.ops.replay \
  --output-dir artifacts/milestone-4-replay --rollback-id local-rollback-1
```

All measurements concern synthetic claims. See the
[frozen statistical and replay contract](milestone-4-contract.md) for gate
thresholds and the evaluation design.
