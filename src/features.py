from __future__ import annotations

import math
from typing import Any

# Exact ordered feature list matching sql/feature_extraction.sql,
# artifacts/metadata.json, champion_model.onnx, and server_rust.
MODEL_FEATURES: list[str] = [
    "amt_income_total",
    "amt_credit",
    "amt_annuity",
    "amt_goods_price",
    "loan_to_income_ratio",
    "annuity_to_income_ratio",
    "credit_to_goods_ratio",
    "estimated_term_months",
    "income_per_family_member",
    "age_years",
    "employment_years",
    "employment_to_age_ratio",
    "is_unemployed_anomaly",
    "id_publish_years",
    "phone_change_days",
    "ext_source_mean",
    "ext_source_min",
    "ext_source_missing_count",
    "bureau_enquiries_recent",
    "bureau_enquiry_velocity_ratio",
    "region_rating_client",
    "flag_document_3",
    "flag_work_phone",
    "flag_phone",
    "flag_email",
    "device_apps_24h",
    "device_apps_7d",
    "phone_apps_7d",
    "address_apps_30d",
    "hours_since_prev_device_app",
    "device_income_ratio_to_avg",
    "synthetic_identity_risk_flag",
]


def _safe_float(value: Any, default: float | None = None) -> float | None:
    if value is None:
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return num


def _safe_div(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den <= 0.0:
        return None
    result = num / den
    return result if math.isfinite(result) else None


def compute_online_features(payload: dict[str, Any]) -> dict[str, float | None]:
    """Compute the exact MODEL_FEATURES vector from an API payload.

    Mirrors sql/feature_extraction.sql so training and real-time serving stay in parity.
    Zero/negative denominators and Home Credit's days_employed == 365243 anomaly are
    handled cleanly without producing NaN or Inf.
    """
    income_raw = _safe_float(payload.get("amt_income_total"), 0.0) or 0.0
    credit_raw = _safe_float(payload.get("amt_credit"), 0.0) or 0.0
    annuity_raw = _safe_float(payload.get("amt_annuity"), 0.0) or 0.0
    goods_raw = _safe_float(payload.get("amt_goods_price"), credit_raw) or 0.0

    income_clean = income_raw if income_raw > 0.0 else None
    credit_clean = credit_raw if credit_raw > 0.0 else None
    annuity_clean = annuity_raw if annuity_raw > 0.0 else None
    goods_clean = goods_raw if goods_raw > 0.0 else None

    fam_raw = _safe_float(payload.get("cnt_fam_members"), 1.0) or 0.0
    fam_clean = fam_raw if fam_raw > 0.0 else None

    age_years = _safe_float(payload.get("age_years"))
    if age_years is None:
        days_birth = _safe_float(payload.get("days_birth"))
        age_years = (-days_birth / 365.25) if days_birth is not None else 35.0
    age_years = max(age_years, 18.0)

    days_employed = _safe_float(payload.get("days_employed"))
    is_unemployed_anomaly = 1.0 if (
        days_employed == 365243 or bool(payload.get("is_unemployed_anomaly", False))
    ) else 0.0

    if is_unemployed_anomaly == 1.0:
        employment_years: float | None = None
        employment_to_age_ratio: float | None = None
    else:
        emp_input = _safe_float(payload.get("employment_years"))
        if emp_input is None and days_employed is not None:
            emp_input = max(-days_employed / 365.25, 0.0)
        employment_years = max(emp_input, 0.0) if emp_input is not None else None
        employment_to_age_ratio = _safe_div(employment_years, age_years)

    id_publish_years = max(_safe_float(payload.get("id_publish_years"), 5.0) or 0.0, 0.0)
    phone_change_days = max(_safe_float(payload.get("phone_change_days"), 365.0) or 0.0, 0.0)

    ext_vals = [
        _safe_float(payload.get("ext_source_1")),
        _safe_float(payload.get("ext_source_2")),
        _safe_float(payload.get("ext_source_3")),
    ]
    valid_ext = [v for v in ext_vals if v is not None]
    ext_source_mean = (sum(valid_ext) / len(valid_ext)) if valid_ext else None
    ext_source_min = min(valid_ext) if valid_ext else None
    ext_source_missing_count = float(3 - len(valid_ext))

    bureau_recent = max(_safe_float(payload.get("bureau_enquiries_recent"), 0.0) or 0.0, 0.0)
    bureau_longterm = max(_safe_float(payload.get("bureau_enquiries_longterm"), 0.0) or 0.0, 0.0)
    bureau_total = bureau_recent + bureau_longterm
    bureau_velocity_ratio = (bureau_recent / bureau_total) if bureau_total > 0.0 else 0.0

    device_apps_24h = max(_safe_float(payload.get("device_apps_24h"), 1.0) or 0.0, 1.0)
    device_apps_7d = max(_safe_float(payload.get("device_apps_7d"), device_apps_24h) or 0.0, device_apps_24h)
    phone_apps_7d = max(_safe_float(payload.get("phone_apps_7d"), 1.0) or 0.0, 1.0)
    address_apps_30d = max(_safe_float(payload.get("address_apps_30d"), 1.0) or 0.0, 1.0)
    hours_since_prev_device_app = max(
        _safe_float(payload.get("hours_since_prev_device_app"), 999.0) or 0.0,
        0.0,
    )
    device_income_ratio_to_avg = _safe_float(payload.get("device_income_ratio_to_avg"), 1.0)
    if device_income_ratio_to_avg is None or device_income_ratio_to_avg <= 0.0:
        device_income_ratio_to_avg = 1.0

    synthetic_flag = 1.0 if (device_apps_7d >= 3.0 or phone_apps_7d >= 3.0) else 0.0

    feature_map: dict[str, float | None] = {
        "amt_income_total": max(income_raw, 0.0),
        "amt_credit": max(credit_raw, 0.0),
        "amt_annuity": max(annuity_raw, 0.0),
        "amt_goods_price": max(goods_raw, 0.0),
        "loan_to_income_ratio": _safe_div(credit_clean, income_clean),
        "annuity_to_income_ratio": _safe_div(annuity_clean, income_clean),
        "credit_to_goods_ratio": _safe_div(credit_clean, goods_clean),
        "estimated_term_months": _safe_div(credit_clean, annuity_clean),
        "income_per_family_member": _safe_div(income_clean, fam_clean),
        "age_years": age_years,
        "employment_years": employment_years,
        "employment_to_age_ratio": employment_to_age_ratio,
        "is_unemployed_anomaly": is_unemployed_anomaly,
        "id_publish_years": id_publish_years,
        "phone_change_days": phone_change_days,
        "ext_source_mean": ext_source_mean,
        "ext_source_min": ext_source_min,
        "ext_source_missing_count": ext_source_missing_count,
        "bureau_enquiries_recent": bureau_recent,
        "bureau_enquiry_velocity_ratio": bureau_velocity_ratio,
        "region_rating_client": _safe_float(payload.get("region_rating_client"), 2.0) or 2.0,
        "flag_document_3": 1.0 if bool(payload.get("flag_document_3", 1)) else 0.0,
        "flag_work_phone": 1.0 if bool(payload.get("flag_work_phone", 0)) else 0.0,
        "flag_phone": 1.0 if bool(payload.get("flag_phone", 1)) else 0.0,
        "flag_email": 1.0 if bool(payload.get("flag_email", 0)) else 0.0,
        "device_apps_24h": device_apps_24h,
        "device_apps_7d": device_apps_7d,
        "phone_apps_7d": phone_apps_7d,
        "address_apps_30d": address_apps_30d,
        "hours_since_prev_device_app": hours_since_prev_device_app,
        "device_income_ratio_to_avg": device_income_ratio_to_avg,
        "synthetic_identity_risk_flag": synthetic_flag,
    }
    return {name: feature_map[name] for name in MODEL_FEATURES}
