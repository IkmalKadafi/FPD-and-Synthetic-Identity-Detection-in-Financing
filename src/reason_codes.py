from __future__ import annotations

from typing import Any

# Every feature in MODEL_FEATURES mapped to (REASON_CODE, human title, explanation template).
REASON_CODE_MAP: dict[str, tuple[str, str, str]] = {
    "loan_to_income_ratio": (
        "HIGH_LOAN_TO_INCOME_RATIO",
        "Elevated Loan-to-Income Leverage",
        "Requested principal is {val:.2f}x applicant income, increasing first-payment default exposure.",
    ),
    "annuity_to_income_ratio": (
        "EXCESSIVE_INSTALLMENT_BURDEN",
        "High Debt-Service Burden (DTI)",
        "Monthly installment consumes {val:.1%} of stated income, signaling repayment stress.",
    ),
    "credit_to_goods_ratio": (
        "OVER_FINANCED_GOODS_VALUE",
        "Credit Exceeds Collateral / Goods Value",
        "Loan-to-goods ratio of {val:.2f}x exceeds typical financing coverage.",
    ),
    "estimated_term_months": (
        "ABNORMAL_LOAN_TENOR",
        "Unusual Implied Financing Tenor",
        "Implied repayment term of {val:.1f} months deviates from standard product curves.",
    ),
    "income_per_family_member": (
        "LOW_DISPOSABLE_INCOME_PER_CAPITA",
        "Low Income per Household Member",
        "Household-adjusted income of {val:,.0f} limits payment cushion.",
    ),
    "amt_income_total": (
        "STATED_INCOME_ANOMALY",
        "Income Profile Risk Signal",
        "Reported annual/period income ({val:,.0f}) correlates with elevated early delinquency.",
    ),
    "amt_credit": (
        "HIGH_PRINCIPAL_EXPOSURE",
        "Elevated Credit Exposure",
        "Requested financing principal ({val:,.0f}) elevates potential loss severity.",
    ),
    "amt_annuity": (
        "HIGH_PERIODIC_INSTALLMENT",
        "Elevated Installment Amount",
        "Installment amount ({val:,.0f}) increases cash-flow repayment pressure.",
    ),
    "amt_goods_price": (
        "COLLATERAL_VALUATION_SIGNAL",
        "Asset Valuation Risk Signal",
        "Underlying goods price ({val:,.0f}) aligns with higher historical default segments.",
    ),
    "age_years": (
        "AGE_COHORT_RISK_FACTOR",
        "Borrower Age Cohort Signal",
        "Applicant age ({val:.1f} yrs) carries elevated historical FPD risk.",
    ),
    "employment_years": (
        "SHORT_EMPLOYMENT_TENURE",
        "Limited Employment Tenure",
        "Verified employment tenure of {val:.1f} years increases income stability risk.",
    ),
    "employment_to_age_ratio": (
        "LOW_CAREER_STABILITY_RATIO",
        "Short Career Stability Ratio",
        "Employment-to-age ratio ({val:.2f}) indicates brief continuous employment history.",
    ),
    "is_unemployed_anomaly": (
        "EMPLOYMENT_RECORD_ANOMALY",
        "Employment Record Flag / Missing Tenure",
        "Applicant carries an anomalous or non-standard employment status record ({val:.0f}).",
    ),
    "id_publish_years": (
        "RECENTLY_ISSUED_IDENTITY_DOC",
        "Recent Identity Document Issuance",
        "Identity document age of {val:.1f} years warrants KYC authenticity verification.",
    ),
    "phone_change_days": (
        "RECENT_PHONE_NUMBER_CHANGE",
        "Recently Changed Phone Number",
        "Phone number was last changed {val:.0f} days ago, raising synthetic identity concern.",
    ),
    "ext_source_mean": (
        "WEAK_EXTERNAL_CREDIT_SCORE",
        "Low External Bureau Score Average",
        "Composite external bureau score ({val:.3f}) indicates heightened credit risk.",
    ),
    "ext_source_min": (
        "LOWEST_BUREAU_SCORE_CRITICAL",
        "Severe External Bureau Risk Signal",
        "Minimum external credit score ({val:.3f}) falls into the high-risk band.",
    ),
    "ext_source_missing_count": (
        "THIN_CREDIT_BUREAU_FILE",
        "Missing External Bureau History",
        "{val:.0f} of 3 external bureau scores are absent (thin-file / synthetic profile risk).",
    ),
    "bureau_enquiries_recent": (
        "HIGH_RECENT_BUREAU_ENQUIRIES",
        "Recent Multi-Lender Credit Seeking",
        "{val:.0f} recent bureau enquiries suggest rapid credit stacking behavior.",
    ),
    "bureau_enquiry_velocity_ratio": (
        "ACCELERATING_CREDIT_ENQUIRIES",
        "Credit Enquiry Velocity Spike",
        "{val:.0%} of annual enquiries occurred recently, indicating urgent credit demand.",
    ),
    "region_rating_client": (
        "HIGH_RISK_GEO_CLUSTER",
        "Elevated Regional Risk Tier",
        "Regional risk rating ({val:.0f}) reflects higher historical default density.",
    ),
    "flag_document_3": (
        "DOCUMENT_VERIFICATION_FLAG",
        "Primary Document Profile Signal",
        "Document submission profile (flag={val:.0f}) contributes to model risk.",
    ),
    "flag_work_phone": (
        "WORK_PHONE_CONTACT_SIGNAL",
        "Work Phone Verification Signal",
        "Work phone contactability indicator (flag={val:.0f}) elevates risk assessment.",
    ),
    "flag_phone": (
        "HOME_PHONE_CONTACT_SIGNAL",
        "Phone Reachability Signal",
        "Phone reachability flag ({val:.0f}) contributes to early delinquency risk.",
    ),
    "flag_email": (
        "EMAIL_PROFILE_RISK_SIGNAL",
        "Email Attribute Risk Signal",
        "Email contact attribute (flag={val:.0f}) contributes slightly to risk score.",
    ),
    "device_apps_24h": (
        "ABNORMAL_DEVICE_VELOCITY_24H",
        "Abnormal 24h Device Velocity",
        "{val:.0f} loan applications originated from this device within the last 24 hours.",
    ),
    "device_apps_7d": (
        "SHARED_DEVICE_CLUSTER_7D",
        "Repeated Shared-Device Activity (7d)",
        "{val:.0f} applications share the same device fingerprint in the past 7 days.",
    ),
    "phone_apps_7d": (
        "SHARED_PHONE_VELOCITY_7D",
        "Shared Phone Number Burst (7d)",
        "{val:.0f} applications reused this phone number within 7 days (fraud-ring indicator).",
    ),
    "address_apps_30d": (
        "SHARED_ADDRESS_DENSITY_30D",
        "High Address Application Density (30d)",
        "{val:.0f} applications share this address within 30 days.",
    ),
    "hours_since_prev_device_app": (
        "RAPID_REPEAT_DEVICE_SUBMISSION",
        "Rapid Repeat Application Timing",
        "Only {val:.1f} hours elapsed since the prior submission on this device.",
    ),
    "device_income_ratio_to_avg": (
        "DEVICE_INCOME_DISCREPANCY",
        "Income Manipulation Across Shared Device",
        "Stated income is {val:.2f}x the 7-day average income reported on this device.",
    ),
    "synthetic_identity_risk_flag": (
        "SYNTHETIC_IDENTITY_RING_FLAG",
        "Synthetic Identity Velocity Trigger",
        "Velocity rule triggered ({val:.0f}) due to >=3 applications sharing device or phone in 7 days.",
    ),
}


def extract_top_reason_codes(
    shap_values: list[float] | Any,
    feature_values: list[float] | Any,
    feature_names: list[str],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Translate local positive SHAP contributions into structured human-readable Reason Codes."""
    pairs = []
    for name, s_val, f_val in zip(feature_names, shap_values, feature_values, strict=True):
        shap_num = float(s_val)
        feat_num = float(f_val)
        if shap_num > 0.0:
            pairs.append((shap_num, name, feat_num))

    pairs.sort(key=lambda item: item[0], reverse=True)
    selected = pairs[:top_k]

    if not selected:
        return [
            {
                "code": "LOW_COMPOSITE_RISK_PROFILE",
                "title": "No Dominant Fraud Indicators",
                "feature": "baseline",
                "feature_value": 0.0,
                "shap_value": 0.0,
                "explanation": "All evaluated financial and velocity signals sit at or below baseline risk.",
            }
        ]

    results: list[dict[str, Any]] = []
    for shap_num, name, feat_num in selected:
        code, title, template = REASON_CODE_MAP.get(
            name,
            (
                f"RISK_FACTOR_{name.upper()}",
                name.replace("_", " ").title(),
                "Feature value {val:.3f} increased predicted fraud probability.",
            ),
        )
        results.append(
            {
                "code": code,
                "title": title,
                "feature": name,
                "feature_value": round(feat_num, 4),
                "shap_value": round(shap_num, 4),
                "explanation": template.format(val=feat_num),
            }
        )
    return results
