from __future__ import annotations

import numpy as np

from src.cost_threshold import find_optimal_threshold
from src.features import MODEL_FEATURES
from src.reason_codes import REASON_CODE_MAP, extract_top_reason_codes


def test_find_optimal_threshold_prefers_lower_cutoff_when_fn_cost_dominates() -> None:
    rng = np.random.default_rng(123)
    n = 1000
    y_true = (rng.random(n) < 0.10).astype(int)
    # Well-separated probabilities with noise
    y_prob = np.clip(y_true * 0.45 + rng.normal(0.22, 0.14, size=n), 0.01, 0.99)

    res = find_optimal_threshold(
        y_true=y_true,
        y_prob=y_prob,
        fn_cost=12_750_000.0,
        fp_cost=1_800_000.0,
    )
    assert 0.0 < res.review_threshold < res.reject_threshold < 1.0
    assert res.reject_threshold < 0.50
    assert res.min_expected_loss_idr <= res.loss_at_05_idr
    assert res.savings_vs_05_idr >= 0.0
    assert 0.0 <= res.f2_score <= 1.0


def test_reason_code_map_covers_every_model_feature() -> None:
    missing = [f for f in MODEL_FEATURES if f not in REASON_CODE_MAP]
    assert not missing, f"Missing reason code mappings: {missing}"


def test_extract_top_reason_codes_sorts_positive_and_limits_to_top_3() -> None:
    names = ["loan_to_income_ratio", "device_apps_24h", "ext_source_mean", "age_years"]
    shap_vals = [0.42, 0.85, 0.25, -0.30]
    feat_vals = [6.5, 4.0, 0.21, 29.0]

    codes = extract_top_reason_codes(shap_vals, feat_vals, names, top_k=3)
    assert len(codes) == 3
    assert codes[0]["code"] == "ABNORMAL_DEVICE_VELOCITY_24H"
    assert codes[1]["code"] == "HIGH_LOAN_TO_INCOME_RATIO"
    assert codes[2]["code"] == "WEAK_EXTERNAL_CREDIT_SCORE"
    assert codes[0]["shap_value"] > codes[1]["shap_value"] > codes[2]["shap_value"] > 0.0


def test_extract_top_reason_codes_handles_all_negative_shap() -> None:
    names = ["loan_to_income_ratio", "device_apps_24h"]
    codes = extract_top_reason_codes([-0.5, -0.2], [1.2, 1.0], names, top_k=3)
    assert len(codes) == 1
    assert codes[0]["code"] == "LOW_COMPOSITE_RISK_PROFILE"
