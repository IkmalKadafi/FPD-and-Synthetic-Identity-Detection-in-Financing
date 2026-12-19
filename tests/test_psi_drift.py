from __future__ import annotations

import math

import numpy as np

from monitoring.psi_drift_check import calculate_psi


def test_psi_identical_distribution_near_zero() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, size=5000)
    res = calculate_psi(ref, ref)
    assert res["psi"] < 0.01
    assert res["status"] == "STABLE"


def test_psi_shifted_distribution_triggers_alert() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, size=5000)
    inc = rng.normal(1.2, 1.3, size=5000)
    res = calculate_psi(ref, inc)
    assert res["psi"] > 0.2
    assert res["status"] == "CRITICAL_DRIFT_ALERT"


def test_psi_constant_feature_and_empty_bins_are_finite() -> None:
    ref = np.ones(1000)
    inc = np.ones(1000)
    res_const = calculate_psi(ref, inc)
    assert math.isfinite(res_const["psi"])

    ref_var = np.linspace(0.0, 10.0, 1000)
    inc_extreme = np.full(500, 999.0)
    res_ext = calculate_psi(ref_var, inc_extreme)
    assert math.isfinite(res_ext["psi"])
    assert res_ext["psi"] > 0.2
