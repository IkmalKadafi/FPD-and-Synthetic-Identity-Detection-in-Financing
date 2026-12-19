from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.features import MODEL_FEATURES, compute_online_features
from src.ingest_to_pg import attach_velocity_identifiers


def test_compute_online_features_exact_order_and_finite() -> None:
    payload = {
        "amt_income_total": 12_000_000.0,
        "amt_credit": 48_000_000.0,
        "amt_annuity": 2_200_000.0,
        "amt_goods_price": 45_000_000.0,
        "age_years": 31.0,
        "employment_years": 4.5,
        "is_unemployed_anomaly": 0,
        "id_publish_years": 5.0,
        "phone_change_days": 420.0,
        "cnt_fam_members": 3.0,
        "ext_source_1": 0.62,
        "ext_source_2": 0.58,
        "ext_source_3": 0.55,
        "bureau_enquiries_recent": 1.0,
        "bureau_enquiries_longterm": 2.0,
        "region_rating_client": 2,
        "flag_document_3": 1,
        "flag_work_phone": 1,
        "flag_phone": 1,
        "flag_email": 0,
        "device_apps_24h": 1.0,
        "device_apps_7d": 1.0,
        "phone_apps_7d": 1.0,
        "address_apps_30d": 1.0,
        "hours_since_prev_device_app": 999.0,
        "device_income_ratio_to_avg": 1.0,
    }
    feats = compute_online_features(payload)
    assert list(feats.keys()) == MODEL_FEATURES
    assert math.isclose(feats["loan_to_income_ratio"], 4.0, rel_tol=1e-6)
    assert math.isclose(feats["annuity_to_income_ratio"], 2_200_000.0 / 12_000_000.0, rel_tol=1e-6)
    assert math.isclose(feats["credit_to_goods_ratio"], 48.0 / 45.0, rel_tol=1e-6)
    assert feats["synthetic_identity_risk_flag"] == 0.0
    for k, v in feats.items():
        if v is not None:
            assert math.isfinite(v), f"Non-finite value for {k}: {v}"


def test_compute_online_features_zero_denominators_and_anomaly() -> None:
    payload = {
        "amt_income_total": 0.0,
        "amt_credit": 10_000_000.0,
        "amt_annuity": 0.0,
        "amt_goods_price": 0.0,
        "days_employed": 365243,
        "age_years": 64.0,
        "cnt_fam_members": 0.0,
        "ext_source_1": None,
        "ext_source_2": None,
        "ext_source_3": None,
        "device_apps_24h": 4.0,
        "device_apps_7d": 5.0,
        "phone_apps_7d": 3.0,
    }
    feats = compute_online_features(payload)
    assert feats["is_unemployed_anomaly"] == 1.0
    assert feats["employment_years"] is None
    assert feats["employment_to_age_ratio"] is None
    assert feats["loan_to_income_ratio"] is None
    assert feats["annuity_to_income_ratio"] is None
    assert feats["credit_to_goods_ratio"] is None
    assert feats["estimated_term_months"] is None
    assert feats["income_per_family_member"] is None
    assert feats["ext_source_missing_count"] == 3.0
    assert feats["synthetic_identity_risk_flag"] == 1.0
    for k, v in feats.items():
        if v is not None:
            assert math.isfinite(v), f"Non-finite value for {k}: {v}"


def test_attach_velocity_identifiers_deterministic_and_no_trivial_leakage() -> None:
    rng = np.random.default_rng(7)
    n = 1000
    base = pd.DataFrame(
        {
            "sk_id_curr": np.arange(100000, 100000 + n),
            "target": (rng.random(n) < 0.08).astype(int),
        }
    )
    a = attach_velocity_identifiers(base, seed=42)
    b = attach_velocity_identifiers(base, seed=42)

    assert a["device_hash"].equals(b["device_hash"])
    assert a["phone_hash"].equals(b["phone_hash"])
    assert a["application_ts"].equals(b["application_ts"])
    assert a["device_hash"].nunique() < n
    assert a["phone_hash"].nunique() < n

    # Both classes must share some devices (no 100% deterministic leakage)
    dev_counts = a.groupby("device_hash")["sk_id_curr"].transform("count")
    shared = a[dev_counts >= 2]
    assert (shared["target"] == 0).sum() > 0
    assert (shared["target"] == 1).sum() > 0
    # Shared devices should have meaningfully higher default rate than unique devices
    unique = a[dev_counts == 1]
    assert shared["target"].mean() > unique["target"].mean()
