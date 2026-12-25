# Milestone 4 pre-replay contract

Use section 10 of the original handoff and the accepted Milestone 3 pipeline.
The original attachment is in the Build Synthetic Claims Data Pipeline thread
at the user message for Pasted text(20261223-180141).txt.

The daily simulated clock runs from 360 through 730 inclusive. The 730 day
source describes service generation. Replay day 730 is a clock tick and its
latest mature submission day is 700. Monthly jobs are due every 30 days from
day 360. Manual triggers are explicit simulation day inputs. A pending job
runs once a fresh 21-day holdout is available, with at most one job per clock
tick. Repeated active monitoring signals may trigger new jobs subject to this
same limit. Seed logistic regression version 1 with a reference from days
310–330, explicitly outside challenger approval. The first possible gate is
day 381. No claim is used in multiple gate holdouts or in both the seed
reference and a gate holdout. Later fitting may use labels from earlier gates.

Maturity requires submission at least 30 days before the clock tick and an
observed adjudication on or before the tick. Use accepted 270/14/14/21 day
train/validation/calibration/holdout boundaries. Historical features follow
accepted point-in-time lookups at each submission, including known earlier
adjudications and earlier submitted charges. No oracle or policy-rule input.

Monitor 21 days of raw engineered inputs as submitted against fixed bins
from the seed window. Use numeric reference deciles with open outer bounds
and a missing bucket, and categorical reference values with missing and
unseen buckets. Add 0.5 to counts in each bucket. Any PSI above 0.2 triggers.
Mature-label AP is compared with that champion's promotion-holdout AP and
triggers at a relative decrease strictly greater than 10 percent. Report
payer AP and Payer B affected and unaffected procedure results separately.

The gate uses calibrated XGBoost with a configurable 60-day recency
half-life. Train, tune and calibrate on their separate development periods.
Evaluate on the same chronologically fresh rows with each candidate's
own packaged model. Compute AP as sklearn average precision. Use 1,000 paired
claim-ID bootstrap resamples with replacement, PCG64 seed 4260, and the
two-sided percentile 95 percent interval. Mark degenerate resampling as
insufficient evidence. AP delta must be at least 0.01 and the lower bound
must be strictly positive. Use ten equal-width ECE bins and require at most
0.05. Compute recall among the highest ceil(10 percent) of each payer,
breaking ties by ascending claim ID. Maximum degradation is 0.05.
Eligibility requires 100 claims, 20 positives and 20 negatives per expected
payer. Any insufficient or absent expected payer blocks promotion and is
reported explicitly. Data, scoring schema and prediction checks must pass.

Use the MLflow event ID derived from replay identity, day and event kind.
Persist the local event intent before remote operations. One atomic local
ledger commit defines the current champion and its predecessor, with MLflow
events reconciled on restart. Preserve the seed versions and candidate runs.
Review the exact final integration commit.
