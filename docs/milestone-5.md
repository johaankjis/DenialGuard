# Milestone 5 GitHub Actions scaffold

The published retraining workflow runs by manual dispatch. The planned
monthly cron remains commented out until the repository owner approves
recurring executions.

## Pull request CI

`.github/workflows/ci.yml` checks GitHub's pull request merge commit, uses Python
3.11 and the existing uv lock with the tracking extra, runs lint and the full
regression suite, and fits the ordinary training pipeline on 5,000 synthetic
claims. Its summary identifies the tested SHA. The failure artifact allowlist
consists of the pytest XML and training smoke diagnostic. The workflow uses
`pull_request` with read-only repository permissions and discards checkout
credentials. Treat code, logs and results from a pull request as untrusted.
Do not reuse PR job artifacts as retraining checkpoints or deployment evidence.

## Simulation and monitoring

Simulated days govern dataset visibility, label maturity and retraining requests.
A GitHub cron is a wall-clock wake-up and carries no simulation day semantics.
Milestone 4 uses 30 simulated days between monthly requests, a 30-day label
maturity lag and a fresh chronological evaluation window for each decision.
A request can remain pending until the simulation has sufficient labeled data.

The [accepted Milestone 4 contract](milestone-4-contract.md) defines the
statistical gate. The [accepted replay results](milestone-4-results.md) document
daily PSI alerts, AP false alerts, the absence of evidence for causal or
sustained recovery, and the absence of sequential multiplicity adjustment.
Milestone 5 inherits these limitations. Every training and evaluation result
reported by these workflows is synthetic.

## Retraining and checkpoint recovery

`.github/workflows/retrain.yml` accepts a manual simulated day from 360 to 730.
To enable the planned monthly cron after approval, set the repository variable
`DENIALGUARD_SCHEDULE_AS_OF_DAY` and uncomment the `schedule` trigger in
`.github/workflows/retrain.yml`. Advance the variable before each scheduled run.
Each new request must specify a day later than the last recorded day. Each invocation monitors one simulated day
and reports skipped days. Monthly requests crossed between runs remain due.
Manually bootstrap once, with `bootstrap: true`, on the trusted default branch.
An expired checkpoint blocks automatic recovery.

The retrain job serializes selection, evaluation and checkpoint upload in one
concurrency group. The checkpoint is the simulation commit point. A repeated
run ID recovers the recorded decision. The checkpoint records the ledger,
completed holdouts, pending requests, prior and current champion references,
dataset and configuration identity, and the isolated synthetic registry files.
It contains executable model serialization. Only restore artifacts selected
from the same repository's trusted default branch and retraining workflow.
File hashes detect corruption relative to the manifest. They do not authenticate
a producer who can rewrite the manifest and files together. For local restore,
supply checkpoint directories from a trusted source only.

GitHub artifact storage is a bounded simulation checkpoint store. Retention is
90 days subject to repository settings. Loss or deletion of the newest artifact
can leave an older checkpoint visible. Preserve checkpoint artifacts and stop
scheduled execution if artifact history is in doubt. This design needs a durable
production registry and transactional promotion authority before live use.

Local examples use a clean checkout and disposable paths outside the repository.
Generate data with `uv run --locked --extra tracking denialguard generate
--output-dir "$WORK/dataset"`. Run `uv run --locked --extra tracking python -m
denialguard.ops.retraining run` with a work root, that dataset, a simulated day,
a trigger, a run ID, a repository name, and the exact source SHA. Use
`--bootstrap` for the first invocation. For subsequent invocations provide
`--checkpoint-dir`, `--checkpoint-run-id` and `--checkpoint-sha` from the
previous invocation. See `run --help` for argument names. The work root contains
`output/decision.json`, `output/summary.md` and the checkpoint when created.
Typical summary headlines are “Champion kept” on day 381 and “Challenger promoted”
on day 486 when restored from day 381. The data validation guard requires a
mature denial rate between 1% and 50% inclusive for this simulation.

## Deployment approval and future Azure integration

`.github/workflows/deploy.yml` is reusable and only called after a successful
promotion. It verifies the exact decision digest, source SHA, candidate and
replaced champion, and passing statistical gates. It checks that the
`production` environment already exists and has required reviewers before
requesting approval. Configure required reviewers and restrict deployment
branches to the protected default branch. Enable prevention of self-review and
disable administrator bypass where available. Missing or unreadable protection
fails the verification job. Approval yields a **NOT DEPLOYED** summary and
`deployed=false`.

Before a future live release, recheck the champion after approval under a durable
promotion authority and implement health checks and rollback to the recorded
previous champion. Configure Azure workload identity federation scoped to the
repository's `production` environment and grant `id-token: write` only to the
approved deployment job. Use minimal Azure role assignments. The scaffold grants
no OIDC permission and supplies no Azure deployment step.

[GitHub deployment environments](https://docs.github.com/en/actions/how-tos/managing-workflow-runs-and-deployments/managing-deployments/managing-environments-for-deployment) ·
[Azure OIDC with GitHub Actions](https://docs.github.com/en/actions/how-tos/secure-your-work/security-harden-deployments/oidc-in-azure)
