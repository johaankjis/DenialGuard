"""Frozen local Milestone 4 statistical settings."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ReplaySettings:
    version: str = "milestone-4-v1"
    first_day: int = 360
    last_day: int = 730
    monthly_days: int = 30
    monitoring_days: int = 21
    maturity_days: int = 30
    psi_threshold: float = 0.2
    psi_bins: int = 10
    psi_smoothing: float = 0.5
    relative_ap_decline: float = 0.1
    training_seed: int = 42
    half_life_days: float = 60.0
    min_ap_delta: float = 0.01
    max_ece: float = 0.05
    max_payer_recall_loss: float = 0.05
    min_payer_claims: int = 100
    min_payer_positives: int = 20
    min_payer_negatives: int = 20
    bootstrap_seed: int = 4260
    bootstrap_samples: int = 1000
    bootstrap_confidence: float = 0.95


SETTINGS = ReplaySettings()
REFERENCE_URI = "models:/denialguard-logistic-regression/1"
AFFECTED_PROCEDURES = ("advanced_imaging", "outpatient_surgery", "physical_therapy")
