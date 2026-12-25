"""Input checks shared by training and evaluation."""

import numpy as np
import pandas as pd


def check_claim_index(index: pd.Index, name: str) -> None:
    """Require a unique index of claim ID strings."""
    if not all(isinstance(value, str) for value in index):
        raise ValueError(f"{name} must be indexed by claim ID strings")
    if not index.is_unique:
        raise ValueError(f"{name} has duplicate claim IDs")


def align_series(values: pd.Series, index: pd.Index, name: str) -> pd.Series:
    """Reorder a Series to index, requiring exactly the same claim IDs."""
    if not isinstance(values, pd.Series):
        raise TypeError(f"{name} must be a pandas Series indexed by claim ID")
    check_claim_index(values.index, name)
    if len(values) != len(index) or not index.isin(values.index).all():
        raise ValueError(f"{name} claim IDs do not match")
    return values.reindex(index)


def numeric_array(values: pd.Series, name: str) -> np.ndarray:
    """Return finite float64 values, without parsing strings or dates."""
    if not pd.api.types.is_numeric_dtype(values.dtype):
        raise ValueError(f"{name} must be numeric, got {values.dtype}")
    array = values.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains missing or infinite values")
    return array


def binary_labels(values: pd.Series, index: pd.Index, name: str) -> np.ndarray:
    """Return aligned integer labels, requiring observed 0/1 outcomes."""
    array = numeric_array(align_series(values, index, name), name)
    if not np.isin(array, (0.0, 1.0)).all():
        raise ValueError(f"{name} must contain only 0 and 1")
    return array.astype(int)
