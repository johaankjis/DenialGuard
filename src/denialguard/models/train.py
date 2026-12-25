"""Fit, calibrate, and score the denial models.

Slices are used for one purpose each. Training rows fit the preprocessing and
both estimators, validation rows drive early stopping and the hyperparameter
choice, and calibration rows fit only the sigmoid. The chosen XGBoost estimator
is never refitted on validation or calibration rows.

All inputs are indexed by claim ID and matched on it, and rows are put in claim
ID order before fitting, so the input row order cannot change a fitted model.
"""

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from denialguard.model_contract import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    MODEL_NAMES,
    NUMERIC_FEATURES,
)
from denialguard.models._checks import (
    align_series,
    binary_labels,
    check_claim_index,
    numeric_array,
)

MAX_ROUNDS = 600
EARLY_STOPPING_ROUNDS = 40

_SEARCH_FIELDS = (
    "max_depth",
    "learning_rate",
    "min_child_weight",
    "subsample",
    "colsample_bytree",
    "reg_lambda",
    "reg_alpha",
)
# A fixed design rather than a random draw: every tuned value appears in at
# least two candidates, and shallower candidates come first so they win ties.
SEARCH_SPACE = tuple(
    dict(zip(_SEARCH_FIELDS, values, strict=True))
    for values in (
        (2, 0.10, 1.0, 0.8, 0.8, 1.0, 0.0),
        (2, 0.05, 5.0, 1.0, 1.0, 5.0, 0.0),
        (3, 0.10, 5.0, 0.8, 1.0, 5.0, 0.0),
        (3, 0.05, 1.0, 0.8, 0.8, 1.0, 0.0),
        (3, 0.03, 10.0, 1.0, 0.8, 10.0, 0.5),
        (4, 0.10, 10.0, 0.8, 0.8, 5.0, 0.5),
        (4, 0.05, 5.0, 0.8, 0.8, 1.0, 0.0),
        (4, 0.03, 1.0, 0.6, 1.0, 5.0, 0.0),
        (5, 0.05, 10.0, 0.6, 0.8, 10.0, 0.5),
        (5, 0.03, 5.0, 0.8, 0.8, 5.0, 0.0),
        (6, 0.05, 10.0, 0.8, 0.8, 10.0, 0.0),
        (6, 0.03, 5.0, 0.6, 0.8, 10.0, 0.5),
    )
)


@dataclass(frozen=True)
class ModelBundle:
    """Joblib-serializable preprocessing, estimators, and training record.

    ``calibrator`` is None until ``calibrate_xgboost`` returns a new bundle.
    ``training_summary`` holds only JSON-compatible values.
    """

    encoder: OneHotEncoder
    scaler: StandardScaler
    logistic: LogisticRegression
    xgboost: XGBClassifier
    training_summary: dict[str, Any]
    calibrator: LogisticRegression | None = None

    @property
    def encoded_feature_names(self) -> tuple[str, ...]:
        """Column names of the matrix passed to both estimators."""
        encoded = self.encoder.get_feature_names_out(list(CATEGORICAL_FEATURES))
        return tuple(encoded) + NUMERIC_FEATURES

    def xgboost_raw(self, X: pd.DataFrame) -> pd.Series:
        """Uncalibrated XGBoost probabilities, available before calibration."""
        categories, numbers = _feature_arrays(X, "X")
        if X.empty:
            return pd.Series(index=X.index, dtype=float, name="xgboost_raw")
        matrix = _tree_matrix(self.encoder, categories, numbers)
        return pd.Series(
            _positive_probability(self.xgboost, matrix), index=X.index, name="xgboost_raw"
        )


def recency_weights(training_days: np.ndarray, half_life_days: float) -> np.ndarray:
    """Return 0.5 ** (age / half_life), with age counted from the latest training day."""
    if not np.isfinite(half_life_days) or half_life_days <= 0:
        raise ValueError("half_life_days must be positive and finite")
    return 0.5 ** ((training_days.max() - training_days) / half_life_days)


def fit_models(
    train_X: pd.DataFrame,
    train_y: pd.Series,
    validation_X: pd.DataFrame,
    validation_y: pd.Series,
    *,
    training_days: pd.Series,
    seed: int,
    half_life_days: float = 60.0,
) -> ModelBundle:
    """Fit logistic regression and the best early-stopped XGBoost candidate.

    ``training_days`` holds numeric simulation days for the training rows. Each
    candidate stops on validation aucpr. The winner has the highest validation
    average precision, the metric reported at evaluation, with the earlier
    ``SEARCH_SPACE`` entry winning ties. Validation scoring is unweighted.
    """
    train_X, train_categories, train_numbers, train_labels = _prepare(train_X, train_y, "train")
    validation_X, validation_categories, validation_numbers, validation_labels = _prepare(
        validation_X, validation_y, "validation"
    )
    if train_X.index.isin(validation_X.index).any():
        raise ValueError("train and validation share claim IDs")
    days = numeric_array(
        align_series(training_days, train_X.index, "training_days"), "training_days"
    )
    weights = recency_weights(days, half_life_days)
    seed = int(seed)

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(train_categories)
    scaler = StandardScaler().fit(train_numbers)

    logistic = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=seed)
    logistic.fit(
        _linear_matrix(encoder, scaler, train_categories, train_numbers),
        train_labels,
        sample_weight=weights,
    )
    logistic_scores = _positive_probability(
        logistic, _linear_matrix(encoder, scaler, validation_categories, validation_numbers)
    )

    train_matrix = _tree_matrix(encoder, train_categories, train_numbers)
    validation_matrix = _tree_matrix(encoder, validation_categories, validation_numbers)
    fixed_params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "device": "cpu",
        "n_jobs": 1,
        "random_state": seed,
        "n_estimators": MAX_ROUNDS,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
    }
    best_model = None
    best_index = -1
    best_score = -np.inf
    candidates = []
    for index, params in enumerate(SEARCH_SPACE):
        model = XGBClassifier(**fixed_params, **params)
        model.fit(
            train_matrix,
            train_labels,
            sample_weight=weights,
            eval_set=[(validation_matrix, validation_labels)],
            verbose=False,
        )
        score = float(
            average_precision_score(
                validation_labels, _positive_probability(model, validation_matrix)
            )
        )
        candidates.append(
            {
                "candidate": index,
                "params": dict(params),
                "best_iteration": int(model.best_iteration),
                "selected_rounds": int(model.best_iteration) + 1,
                "validation_aucpr": float(model.best_score),
                "validation_average_precision": score,
            }
        )
        if score > best_score:
            best_model, best_index, best_score = model, index, score

    chosen = candidates[best_index]
    summary = {
        "seed": seed,
        "half_life_days": float(half_life_days),
        "weight_reference_day": float(days.max()),
        "feature_columns": list(FEATURE_COLUMNS),
        "train": _slice_summary(train_labels),
        "validation": _slice_summary(validation_labels),
        "logistic_regression": {
            "params": {"C": 1.0, "solver": "lbfgs", "max_iter": 2000},
            "iterations": int(logistic.n_iter_[0]),
            "validation_average_precision": float(
                average_precision_score(validation_labels, logistic_scores)
            ),
        },
        "xgboost": {
            "fixed_params": fixed_params,
            "selection_metric": "validation_average_precision",
            "selected_candidate": best_index,
            "selected_params": dict(chosen["params"]),
            "best_iteration": chosen["best_iteration"],
            "selected_rounds": chosen["selected_rounds"],
            "validation_aucpr": chosen["validation_aucpr"],
            "validation_average_precision": chosen["validation_average_precision"],
            "candidates": candidates,
        },
        "calibration": None,
    }
    return ModelBundle(encoder, scaler, logistic, best_model, summary)


def calibrate_xgboost(
    bundle: ModelBundle, calibration_X: pd.DataFrame, calibration_y: pd.Series
) -> ModelBundle:
    """Return a new bundle with a Platt sigmoid fitted on calibration rows only.

    The sigmoid maps the raw XGBoost log odds. Platt's smoothed targets keep it
    finite when the calibration classes separate perfectly. The input bundle and
    its raw scores are unchanged. A slope at or below zero means the raw ranking
    does not hold on this slice, and is recorded as ``rank_preserving: false``.
    The caller must supply rows from outside the train and validation slices.
    """
    _, categories, numbers, labels = _prepare(calibration_X, calibration_y, "calibration")
    margin = _margin(bundle, _tree_matrix(bundle.encoder, categories, numbers))
    positives = int(labels.sum())
    negatives = len(labels) - positives
    targets = np.where(labels == 1, (positives + 1) / (positives + 2), 1 / (negatives + 2))
    # A soft target t is a positive row of weight t plus a negative of weight 1 - t.
    calibrator = LogisticRegression(penalty=None, solver="lbfgs", tol=1e-8, max_iter=2000)
    calibrator.fit(
        np.concatenate([margin, margin]).reshape(-1, 1),
        np.repeat([1, 0], len(labels)),
        sample_weight=np.concatenate([targets, 1 - targets]),
    )
    slope = float(calibrator.coef_[0, 0])
    calibration = {
        "method": "sigmoid",
        "input": "xgboost_log_odds",
        **_slice_summary(labels),
        "slope": slope,
        "intercept": float(calibrator.intercept_[0]),
        "rank_preserving": slope > 0,
    }
    return replace(
        bundle,
        calibrator=calibrator,
        training_summary={**bundle.training_summary, "calibration": calibration},
    )


def predict_models(bundle: ModelBundle, X: pd.DataFrame) -> pd.DataFrame:
    """Return denial probabilities in ``MODEL_NAMES`` order, keeping the index of X.

    Categories not seen in training encode as all zeros. An empty X gives an
    empty result. Raises if the bundle has not been calibrated.
    """
    if bundle.calibrator is None:
        raise ValueError("bundle is not calibrated; call calibrate_xgboost first")
    categories, numbers = _feature_arrays(X, "X")
    if X.empty:
        return pd.DataFrame(index=X.index, columns=list(MODEL_NAMES), dtype=float)
    tree_matrix = _tree_matrix(bundle.encoder, categories, numbers)
    linear_matrix = _linear_matrix(bundle.encoder, bundle.scaler, categories, numbers)
    scores = (
        _positive_probability(bundle.logistic, linear_matrix),
        _positive_probability(bundle.xgboost, tree_matrix),
        _positive_probability(bundle.calibrator, _margin(bundle, tree_matrix).reshape(-1, 1)),
    )
    return pd.DataFrame(dict(zip(MODEL_NAMES, scores, strict=True)), index=X.index)


def _feature_arrays(X: pd.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Enforce the exact ordered allowlist and return categorical and numeric arrays."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame")
    if tuple(X.columns) != FEATURE_COLUMNS:
        unknown = [column for column in X.columns if column not in FEATURE_COLUMNS]
        missing = [column for column in FEATURE_COLUMNS if column not in X.columns]
        raise ValueError(
            f"{name} columns must equal FEATURE_COLUMNS in order; "
            f"unknown={unknown}, missing={missing}"
        )
    check_claim_index(X.index, name)
    categories = X[list(CATEGORICAL_FEATURES)].to_numpy(dtype=object)
    if not all(isinstance(value, str) for value in categories.ravel()):
        raise ValueError(f"{name} categorical features must be non-null strings")
    numbers = np.column_stack(
        [numeric_array(X[column], f"{name}.{column}") for column in NUMERIC_FEATURES]
    )
    return categories, numbers


def _prepare(
    X: pd.DataFrame, y: pd.Series, name: str
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Validate a labeled slice and return it in claim ID order."""
    _feature_arrays(X, f"{name}_X")
    X = X.sort_index()
    labels = binary_labels(y, X.index, f"{name}_y")
    if len(np.unique(labels)) != 2:
        raise ValueError(f"{name}_y must contain both classes")
    return X, *_feature_arrays(X, f"{name}_X"), labels


def _tree_matrix(encoder: OneHotEncoder, categories: np.ndarray, numbers: np.ndarray) -> np.ndarray:
    return np.hstack([encoder.transform(categories), numbers])


def _linear_matrix(
    encoder: OneHotEncoder, scaler: StandardScaler, categories: np.ndarray, numbers: np.ndarray
) -> np.ndarray:
    return np.hstack([encoder.transform(categories), scaler.transform(numbers)])


def _margin(bundle: ModelBundle, matrix: np.ndarray) -> np.ndarray:
    return bundle.xgboost.predict(matrix, output_margin=True).astype(float)


def _positive_probability(model: Any, matrix: np.ndarray) -> np.ndarray:
    return model.predict_proba(matrix)[:, 1].astype(float)


def _slice_summary(labels: np.ndarray) -> dict[str, int]:
    return {"n_claims": len(labels), "n_denials": int(labels.sum())}
