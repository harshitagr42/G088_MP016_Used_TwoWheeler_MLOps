import numpy as np

from twowheeler.drift_monitor import (
    calculate_psi,
    calculate_categorical_psi,
    drift_level,
)


def test_psi_identical_distributions_is_near_zero():
    reference = np.arange(1000)
    current = np.arange(1000)

    psi = calculate_psi(reference, current)

    assert psi is not None
    assert psi < 0.01


def test_psi_detects_distribution_shift():
    reference = np.random.default_rng(42).normal(10, 2, 1000)
    current = np.random.default_rng(43).normal(20, 2, 1000)

    psi = calculate_psi(reference, current)

    assert psi is not None
    assert psi >= 0.20
    assert drift_level(psi) == "high"


def test_categorical_psi_detects_category_shift():
    reference = ["A"] * 90 + ["B"] * 10
    current = ["A"] * 10 + ["B"] * 90

    psi = calculate_categorical_psi(reference, current)

    assert psi is not None
    assert psi >= 0.20


def test_drift_level_thresholds():
    assert drift_level(0.05) == "low"
    assert drift_level(0.15) == "moderate"
    assert drift_level(0.25) == "high"
    assert drift_level(None) == "unavailable"
