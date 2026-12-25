"""Ordered allowlist shared by feature construction and the estimators."""

CATEGORICAL_FEATURES = (
    "payer_id",
    "procedure_group",
    "diagnosis_group",
    "place_of_service",
)
NUMERIC_FEATURES = (
    "log_billed_amount",
    "auth_on_file",
    "missing_field_count",
    "possible_duplicate",
    "days_to_submit",
    "amount_vs_typical",
    "provider_denial_rate_90d",
    "payer_procedure_denial_rate_90d",
)
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
MODEL_NAMES = ("logistic_regression", "xgboost_raw", "xgboost_calibrated")
