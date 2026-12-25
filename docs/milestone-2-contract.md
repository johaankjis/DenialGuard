# Milestone 2 interfaces

This contract derives from sections 5–7 of the full DenialGuard handoff. Dates are calendar dates and simulation day indices are zero-based. The shared experiment seed is 42.

## Feature and split interfaces

`denialguard.features.build.build_features(claims, *, history=None, smoothing=20.0, cold_start_rate=0.10)` accepts pandas DataFrames with claim columns and returns a pandas DataFrame indexed by unique string `claim_id` in scoring input order. With `history=None`, the claims table supplies both scoring inputs and point-in-time history. An explicit history table supplies only history, and scoring rows can omit all outcomes. No history outcomes come from the scoring table in this mode.

Emit these columns in order and export matching immutable tuples `CATEGORICAL_FEATURES`, `NUMERIC_FEATURES`, and `FEATURE_COLUMNS` from the feature module:

- Categorical strings: `payer_id`, `procedure_group`, `diagnosis_group`, `place_of_service`.
- Numeric: `log_billed_amount` (natural log), `auth_on_file` (0/1), `missing_field_count`, `possible_duplicate` (0/1), `days_to_submit`, `amount_vs_typical`, `provider_denial_rate_90d`, `payer_procedure_denial_rate_90d`.

A scoring date D uses historical outcomes adjudicated in [D−90, D) for rates. Smooth group rates against the overall rate in the same window. Use the configured 0.10 prior with no eligible overall history. Typical billed amount is the median for that procedure from claims submitted strictly before D. Use a neutral ratio of 1 when no such amounts exist. Treat every claim on the same day as simultaneous. Identifiers, dates, outcomes, oracle scores, and payer rules cannot become features. Provider ID is a history key. Claim ID is the index and never a feature.

`denialguard.features.splits.split_windows(as_of_day)` returns an ordered dict keyed by `train`, `validation`, `calibration`, `holdout`, with inclusive (start_day, end_day) integer bounds. `split_claim_ids(claims, *, simulation_start, as_of_day)` returns the same keys mapped to pandas Index objects of claim IDs in chronological order with claim ID as the tie breaker. Rows must have observed labels, submission day within the named window, and adjudication on or before the run date. The maturity cutoff is inclusive at as_of_day − 30. Fail if there is insufficient calendar history for all four complete windows. At day 360 the windows are 12–281, 282–295, 296–309, and 310–330.

## Model and evaluation interfaces

`denialguard.models.train.fit_models(train_X, train_y, validation_X, validation_y, *, training_days, seed, half_life_days=60.0)` returns a joblib-serializable model bundle with a JSON-compatible `training_summary` attribute recording parameters, validation selection, and early stopping. Indexed X, y, and training day objects align by claim ID. Fit the shared categorical encoder and any numeric transforms on train only. Reject unknown feature columns. Use train sample weights of 0.5 raised to the age divided by the half-life. Fit logistic regression and tune a small deterministic XGBoost search on validation only, with CPU, one job, binary logistic objective and aucpr early stopping. Keep the chosen early-stopped estimator trained on train only.

`denialguard.models.train.calibrate_xgboost(bundle, calibration_X, calibration_y)` returns the calibrated bundle. Fit a sigmoid/Platt calibrator on calibration rows only. `predict_models(bundle, X)` returns indexed columns `logistic_regression`, `xgboost_raw`, and `xgboost_calibrated` in that order. No train, calibration, or predict method accepts holdout outcomes or oracle probabilities.

`denialguard.models.evaluate.evaluate_predictions(labels, predictions, payer_ids)` accepts three index-aligned pandas objects and returns JSON-compatible overall and per-payer metrics for every prediction column. The experiment appends the oracle column only at this stage, after prediction. Use scikit-learn average precision as the noninterpolated summary of the precision–recall curve. Top 10% means ceil(0.1 × cohort size), with probability descending and claim ID ascending for ties. Use that definition within each payer as well. Report Brier mean squared error and ECE from ten equal-width probability bins, including score 1 in the last bin. Document behavior for a cohort with zero positive labels.

## Experiment boundary

The manager opens the claims Parquet and computes the split metadata. Fit and calibrate the models before materializing holdout features or reading oracle data. For the holdout, supply only claims submitted before the holdout starts as the history source, and still apply the strict per-score adjudication cutoff. Holdout labels are accessed only for final evaluation. All four predictors share identical holdout IDs, date range, and payer cohorts. The manager owns artifact serialization, plots, CLI, dependency lock, and end-to-end verification.
