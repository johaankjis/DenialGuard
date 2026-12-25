import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from denialguard.ops.contract import SETTINGS
from denialguard.ops.drift import fit_reference, measure_drift
from denialguard.ops.monitoring import mature_claims, performance


def test_maturity_uses_inclusive_utc_days_and_orders_by_submission_then_id():
    claims = pd.DataFrame(
        [
            ("Z", "2024-01-01 08:00", "2024-01-21", 0),
            ("B", "2024-01-01 08:00", "2024-01-31 23:59", 1),
            ("C", "2024-01-01 07:00", "2024-01-20", 1),
            ("future", "2024-01-01", "2024-02-01", 1),
            ("young", "2024-01-02", "2024-01-03", 0),
            ("missing", "2024-01-01", None, 0),
            ("unlabelled", "2024-01-01", "2024-01-10", None),
            ("reversed", "2024-01-01 08:00", "2024-01-01 07:59", 0),
            ("outside", "2023-12-31", "2024-01-01", 1),
        ],
        columns=["claim_id", "submitted_date", "adjudicated_date", "denied"],
    ).set_index("claim_id")

    result = mature_claims(
        claims, simulation_start="2024-01-01", as_of_day=30, start_day=0, end_day=1
    )

    pd.testing.assert_frame_equal(result, claims.loc[["C", "B", "Z"]])


def test_psi_uses_separate_missing_unseen_and_open_numeric_buckets():
    baseline = pd.DataFrame(
        {"category": ["a"] * 8 + ["b", None], "amount": [*range(9), np.nan]}
    )
    live = pd.DataFrame(
        {
            "category": ["a"] * 5 + ["b", None, None, "new", "new"],
            "amount": [-100] * 4 + [100] * 4 + [np.nan] * 2,
        }
    )
    reference = json.loads(json.dumps(fit_reference(baseline), allow_nan=False))

    unchanged = measure_drift(reference, baseline)
    assert unchanged == {"psi": {"category": 0.0, "amount": 0.0}, "triggered": False}
    result = measure_drift(reference, live)

    # Bucket order is known categories, unseen, missing, and numeric intervals, missing.
    expected = {
        "category": ([8, 1, 0, 1], [5, 1, 2, 2]),
        "amount": ([1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1], [4] + [0] * 8 + [4, 2]),
    }
    for feature, (baseline_counts, live_counts) in expected.items():
        p = (np.array(baseline_counts) + 0.5) / (10 + 0.5 * len(baseline_counts))
        q = (np.array(live_counts) + 0.5) / (10 + 0.5 * len(live_counts))
        assert result["psi"][feature] == pytest.approx(np.sum((q - p) * np.log(q / p)))
    assert result["triggered"]
    threshold = replace(SETTINGS, psi_threshold=max(result["psi"].values()))
    assert not measure_drift(reference, live, settings=threshold)["triggered"]


def test_performance_strict_ap_limit_and_payer_b_procedures():
    claims = pd.DataFrame(
        {
            "denied": [1] * 9 + [0],
            "payer_id": ["PAYER_A"] * 6 + ["PAYER_B"] * 4,
            "procedure_group": ["office_visit"] * 6
            + ["advanced_imaging", "physical_therapy", "office_visit", "lab"],
        },
        index=pd.Index([f"C{i}" for i in range(10)], name="claim_id"),
    )
    scores = pd.Series(0.5, index=claims.index[::-1])
    exact = performance(claims, scores, reference_ap=1.0)
    assert exact["ap"] == pytest.approx(0.9)
    assert exact["prevalence"] == pytest.approx(0.9)
    assert not exact["triggered"]
    assert exact["payers"]["PAYER_B"]["ap"] == 0.75
    assert exact["payer_b"]["affected"]["ap"] == 1.0
    assert exact["payer_b"]["affected"]["by_procedure"]["outpatient_surgery"]["ap"] is None
    assert exact["payer_b"]["unaffected"]["ap"] == 0.5
    assert exact["payer_b"]["unaffected"]["by_procedure"]["lab"]["ap"] == 0.0

    scores.loc["C9"] = 0.9
    scores.loc["C0"] = 0.8
    assert performance(claims, scores, reference_ap=1.0)["triggered"]
    assert not performance(claims, scores, reference_ap=None)["triggered"]
    with pytest.raises(ValueError, match="claim IDs"):
        performance(claims, scores.iloc[:-1], reference_ap=1.0)
