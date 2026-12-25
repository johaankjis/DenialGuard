# Milestone 4 measured synthetic replay

The day 360–730 replay recorded 371 monitoring events and 17 retraining
decisions. Fifteen challenges retained the current champion. Calibrated
XGBoost versions 2 and 3 passed all gates on days 486 and 549. Version 3
finished as champion. The replay used the frozen settings in
[the Milestone 4 contract](milestone-4-contract.md). The code execution
started from commit `d9c77d3`. The results and local reproduction instructions
are part of the integration commit submitted for review.

## Gate decisions

Each row uses one fresh 21-day mature evaluation window. AP is average
precision. The paired interval is for the challenger minus champion AP.
Retain rows identify all failed gates. The structured summary and MLflow
artifacts include payer-level comparisons, individual gate results,
trigger dates, and chronological boundaries.

| Day | Date | Champion AP | Challenger AP | Delta | Paired 95% CI | ECE | Decision |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| 381 | 2025-01-16 | 0.3354 | 0.3543 | +0.0188 | [-0.0142, +0.0500] | 0.0100 | Retain (CI) |
| 402 | 2025-02-06 | 0.3156 | 0.3254 | +0.0098 | [-0.0333, +0.0466] | 0.0165 | Retain (AP gain, CI) |
| 423 | 2025-02-27 | 0.3604 | 0.3337 | -0.0267 | [-0.0555, +0.0032] | 0.0101 | Retain (AP gain, CI, payer recall) |
| 444 | 2025-03-20 | 0.3660 | 0.3508 | -0.0152 | [-0.0504, +0.0232] | 0.0083 | Retain (AP gain, CI) |
| 465 | 2025-04-10 | 0.3210 | 0.3317 | +0.0107 | [-0.0209, +0.0440] | 0.0141 | Retain (CI) |
| 486 | 2025-05-01 | 0.3182 | 0.3452 | +0.0270 | [+0.0043, +0.0464] | 0.0186 | Promote v2 |
| 507 | 2025-05-22 | 0.3726 | 0.3682 | -0.0044 | [-0.0325, +0.0176] | 0.0152 | Retain (AP gain, CI) |
| 528 | 2025-06-12 | 0.4044 | 0.3709 | -0.0334 | [-0.0513, -0.0143] | 0.0312 | Retain (AP gain, CI) |
| 549 | 2025-07-03 | 0.4724 | 0.4995 | +0.0271 | [+0.0099, +0.0473] | 0.0185 | Promote v3 |
| 570 | 2025-07-24 | 0.5106 | 0.5125 | +0.0019 | [-0.0228, +0.0286] | 0.0189 | Retain (AP gain, CI) |
| 591 | 2025-08-14 | 0.4345 | 0.4336 | -0.0009 | [-0.0233, +0.0238] | 0.0196 | Retain (AP gain, CI) |
| 612 | 2025-09-04 | 0.4124 | 0.4513 | +0.0389 | [-0.0049, +0.0768] | 0.0334 | Retain (CI, payer recall) |
| 633 | 2025-09-25 | 0.4486 | 0.4348 | -0.0138 | [-0.0354, +0.0091] | 0.0200 | Retain (AP gain, CI, payer recall) |
| 654 | 2025-10-16 | 0.4714 | 0.4721 | +0.0006 | [-0.0346, +0.0312] | 0.0207 | Retain (AP gain, CI) |
| 675 | 2025-11-06 | 0.4552 | 0.4567 | +0.0015 | [-0.0301, +0.0320] | 0.0188 | Retain (AP gain, CI) |
| 696 | 2025-11-27 | 0.4444 | 0.4226 | -0.0218 | [-0.0569, +0.0132] | 0.0181 | Retain (AP gain, CI, payer recall) |
| 717 | 2025-12-18 | 0.4197 | 0.4252 | +0.0055 | [-0.0390, +0.0491] | 0.0160 | Retain (AP gain, CI, payer recall) |

Payer recall determined rejections on days 423, 612, 633, and 696 for
Payer D and on day 717 for Payer A, alongside other gate failures. The
2025-12-21 scheduled trigger (day 720) was still pending at replay end
because another fresh gate holdout would not be available until day 738.
No manual retraining trigger was supplied in this replay.

## Policy shift, alerts, and model performance

Payer B's change started on submission day 450. The earliest changed-policy
labels could enter monitoring on day 480. The first subsequent AP alert was
day 483, three days after that maturity boundary. Logistic v1 measured
0.3003 AP against a 0.3399 reference. The same AP rule had already triggered
on 12 days before policy labels matured, first on day 386. PSI exceeded
0.2 on all 371 days. The historical payer/procedure denial-rate feature had
the highest PSI throughout. These alerts did not isolate the change.

The first passing model was promoted on day 486, six days after the maturity
boundary. Its development ended on day 435, before the policy change. Its
gate window was days 436–456. It demonstrates a valid model improvement on
that window. The second passing model's development extended through day
498 and its gate window was days 499–519, entirely after the change.

| Rolling-window mean AP, days 550–730 | Champion v3 | Frozen logistic v1 |
| --- | ---: | ---: |
| All claims | 0.4511 | 0.3942 |
| Payer B affected procedures | 0.6385 | 0.5865 |
| Payer B unaffected procedures | 0.3853 | 0.3647 |

Average observed Payer B affected-procedure prevalence was 9.22% over
monitoring days 360–479 and 33.34% over days 500–730, when every mature
window was fully post-change. The corresponding unaffected prevalence
was 11.81% and 10.83%. On day 730, overall champion AP was 0.4108 versus
0.3805 for frozen logistic v1. It also remained below the version 3 promotion
reference of 0.4995 and triggered the performance rule. The replay
establishes relative improvement against the frozen baseline on these
synthetic windows. The causal magnitude of retraining recovery and a
sustained return to the promotion AP are unestablished.

The original day-360 Milestone 3 comparison measured AP 0.3398 for logistic,
0.3357 for both XGBoost variants, and 0.4010 for the synthetic oracle.
The replay seed reference of 0.3399 uses operational feature histories.
Logistic v1 seeded the champion and never passed a challenger gate.

For a controlled follow-up, use separately generated matched scenarios
with and without the policy shift, preregister a policy-specific detection
and recovery endpoint, and evaluate on untouched post-change windows.
Leave the accepted generator, dataset and replay evidence intact.

The daily metrics use overlapping windows. Each bootstrap interval uses
paired claim resampling and measures uncertainty conditional on its fitted
models and holdout. It does not model patient or time clustering or correct
for sequential testing across the 17 decisions.

## Tracking and verification

The loopback MLflow experiment `2`, `denialguard-milestone-4-replay`,
contains 406 replay runs. These are 389 journal event runs and 17 challenger
model runs. In `denialguard-xgboost-calibrated`, version 2 is from run
`4d6fcff67b5a48138fab41f8fd225553` and version 3 is from run
`409ac0bc18a64d1b9d43602a4010b55b`. All three accepted version 1 run IDs
and the Milestone 3 comparison run were checked against the registry.

A repeat invocation returned the identical event export checksum and left
the replay run count unchanged. The journal tracks the previous model
version in each promotion transaction. A separate copy of the completed journal rolled back version 3 to version 2.
The duplicate rollback request returned the same MLflow run
`237d7ccf5e2e4819909efc8915b87243`. The measured replay retained version 3.
The production-style round-trip
check matched every challenger package against its holdout predictions at
the accepted tolerances. Locked dependency validation and 283 tests plus
7 subtests passed.

Local artifacts are under `artifacts/milestone-4-replay` and
`artifacts/milestone-4-rollback`. Run the commands in the
[local replay instructions](milestone-4-replay.md) to reproduce the results.
