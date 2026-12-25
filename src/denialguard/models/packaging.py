"""Self-contained inference packages for the three candidate models.

Each package holds only the fitted objects its candidate needs. This module is
also the MLflow pyfunc loader, so it must not import MLflow, and everything it
imports from this project must be listed in ``CODE_FILES``.
"""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from denialguard.model_contract import FEATURE_COLUMNS, MODEL_NAMES
from denialguard.models.train import (
    ModelBundle,
    _feature_arrays,
    _linear_matrix,
    _margin,
    _positive_probability,
    _tree_matrix,
)

OUTPUT_COLUMN = "denial_probability"
# Project files bundled with a package, relative to the denialguard directory.
CODE_FILES = (
    "__init__.py",
    "model_contract.py",
    "models/__init__.py",
    "models/_checks.py",
    "models/packaging.py",
    "models/train.py",
)
_COMPONENTS = {
    "logistic_regression": ("encoder", "scaler", "logistic"),
    "xgboost_raw": ("encoder", "xgboost"),
    "xgboost_calibrated": ("encoder", "xgboost", "calibrator"),
}


class CandidateModel:
    """Score engineered features with one fitted candidate."""

    def __init__(self, name: str, components: dict[str, Any]):
        if name not in MODEL_NAMES or set(components) != set(_COMPONENTS[name]):
            raise ValueError(f"Invalid components for candidate {name!r}")
        self.name = name
        for component, fitted in components.items():
            setattr(self, component, fitted)

    def predict(self, model_input: pd.DataFrame) -> pd.DataFrame:
        """Return one probability column, keeping the row order and index of the input."""
        # Callers may use any index. The training checks require string claim IDs.
        features = model_input.set_axis([str(row) for row in range(len(model_input))], axis=0)
        categories, numbers = _feature_arrays(features, "model_input")
        if model_input.empty:
            scores = np.empty(0)
        elif self.name == "logistic_regression":
            matrix = _linear_matrix(self.encoder, self.scaler, categories, numbers)
            scores = _positive_probability(self.logistic, matrix)
        else:
            matrix = _tree_matrix(self.encoder, categories, numbers)
            if self.name == "xgboost_raw":
                scores = _positive_probability(self.xgboost, matrix)
            else:
                scores = _positive_probability(
                    self.calibrator, _margin(self, matrix).reshape(-1, 1)
                )
        return pd.DataFrame({OUTPUT_COLUMN: scores}, index=model_input.index)


def candidate_model(bundle: ModelBundle, name: str) -> CandidateModel:
    """Extract one candidate from a calibrated bundle."""
    if bundle.calibrator is None:
        raise ValueError("bundle is not calibrated; call calibrate_xgboost first")
    return CandidateModel(name, {part: getattr(bundle, part) for part in _COMPONENTS[name]})


def save_candidate(model: CandidateModel, path: Path) -> None:
    components = {part: getattr(model, part) for part in _COMPONENTS[model.name]}
    joblib.dump({"name": model.name, "components": components}, path, compress=3)


def _load_pyfunc(path: str) -> CandidateModel:
    """MLflow loader hook. The package is a pickle, so load only trusted models."""
    saved = joblib.load(path)
    return CandidateModel(saved["name"], saved["components"])


def example_features() -> pd.DataFrame:
    """Return invented rows with the column types produced by ``build_features``."""
    return pd.DataFrame(
        [
            ("PAYER_A", "office_visit", "diabetes", "office",
             5.0, 1, 0, 0, 10, 1.0, 0.10, 0.10),
            ("PAYER_B", "advanced_imaging", "back_pain", "outpatient",
             7.5, 0, 1, 0, 45, 1.25, 0.15, 0.20),
        ],
        columns=list(FEATURE_COLUMNS),
    )


def candidate_metadata(bundle: ModelBundle, name: str) -> dict[str, Any]:
    """Describe the input boundary, feature lookups, and calibration of a candidate."""
    return {
        "synthetic": True,
        "candidate": name,
        "components": list(_COMPONENTS[name]),
        "output": f"{OUTPUT_COLUMN}: probability that a synthetic claim is denied",
        "input_boundary": (
            "Rows of engineered features from denialguard.features.build.build_features. "
            "The model performs no lookups and holds no claim history, so the caller must "
            "supply point-in-time history. Raw claims, identifiers, outcomes, dates, payer "
            "rules, and oracle probabilities are not inputs."
        ),
        "feature_lookups": {
            "amount_vs_typical": (
                "Billed amount divided by the procedure's median billed amount over claims "
                "submitted strictly before the scoring date; 1 without history."
            ),
            "provider_denial_rate_90d": (
                "Provider denial rate over decisions adjudicated in [D-90, D) for scoring "
                "date D, smoothed with weight 20 toward the overall rate in that window; "
                "0.10 without any decisions."
            ),
            "payer_procedure_denial_rate_90d": (
                "The same smoothed rate for the payer and procedure group pair."
            ),
        },
        "unknown_categories": "encoded as all zeros",
        "calibration": (
            bundle.training_summary["calibration"] if name == "xgboost_calibrated" else None
        ),
    }
