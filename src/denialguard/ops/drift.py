"""Seed-reference population stability monitoring for engineered features."""

import numpy as np
import pandas as pd

from .contract import SETTINGS


def _bucket_counts(values, spec):
    if spec["kind"] == "numeric":
        numbers = values.to_numpy(dtype=float, na_value=np.nan)
        cuts = spec["cuts"]
        buckets = np.searchsorted(cuts, numbers, side="right")
        buckets[np.isnan(numbers)] = len(cuts) + 1
        size = len(cuts) + 2
    else:
        categories = spec["categories"]
        codes = pd.Categorical(values, categories=categories).codes
        buckets = np.where(codes >= 0, codes, len(categories) + values.isna().to_numpy())
        size = len(categories) + 2
    return np.bincount(buckets, minlength=size)


def fit_reference(features: pd.DataFrame, *, settings=SETTINGS) -> dict:
    """Freeze numeric cut points, categorical values, and unsmoothed counts."""
    if features.empty or not features.columns.is_unique:
        raise ValueError("reference requires rows and unique feature columns")

    quantiles = np.arange(1, settings.psi_bins) / settings.psi_bins
    reference = {}
    for name, values in features.items():
        if pd.api.types.is_numeric_dtype(values.dtype) and not pd.api.types.is_bool_dtype(
            values.dtype
        ):
            numbers = values.to_numpy(dtype=float, na_value=np.nan)
            finite = numbers[np.isfinite(numbers)]
            cuts = np.unique(np.quantile(finite, quantiles)).tolist() if finite.size else []
            spec = {"kind": "numeric", "cuts": cuts}
        else:
            spec = {"kind": "categorical", "categories": values.dropna().unique().tolist()}
        spec["counts"] = _bucket_counts(values, spec).tolist()
        reference[name] = spec
    return reference


def measure_drift(reference, features: pd.DataFrame, *, settings=SETTINGS) -> dict:
    """Compare an observed window against the frozen buckets using smoothed PSI."""
    if not features.columns.is_unique or set(features.columns) != set(reference):
        raise ValueError("monitoring columns must match the reference")

    psi = {}
    for name, spec in reference.items():
        expected = np.asarray(spec["counts"]) + settings.psi_smoothing
        observed = _bucket_counts(features[name], spec) + settings.psi_smoothing
        expected /= expected.sum()
        observed /= observed.sum()
        psi[name] = (
            float(np.sum((observed - expected) * np.log(observed / expected)))
            if len(features)
            else 0.0
        )
    return {"psi": psi, "triggered": any(value > settings.psi_threshold for value in psi.values())}
