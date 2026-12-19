-- SQL Feature Engineering Pipeline (PostgreSQL 16)
-- Uses CTEs and strictly backward-looking Window Functions (no future leakage).
-- Every numeric feature column produced here matches MODEL_FEATURES in src/features.py 1-for-1.

DROP TABLE IF EXISTS ml_features;

CREATE TABLE ml_features AS
WITH cleaned_base AS (
    SELECT
        sk_id_curr,
        target,
        application_ts,
        device_hash,
        phone_hash,
        address_hash,
        NULLIF(GREATEST(amt_income_total, 0.0), 0.0) AS income_clean,
        NULLIF(GREATEST(amt_credit, 0.0), 0.0)       AS credit_clean,
        NULLIF(GREATEST(amt_annuity, 0.0), 0.0)      AS annuity_clean,
        NULLIF(GREATEST(amt_goods_price, 0.0), 0.0)  AS goods_clean,
        days_birth,
        -- Home Credit encodes pensioner/unemployed anomalies as +365243
        CASE WHEN days_employed = 365243 THEN 1 ELSE 0 END AS is_unemployed_anomaly,
        CASE WHEN days_employed = 365243 THEN NULL ELSE days_employed END AS days_employed_clean,
        days_id_publish,
        days_last_phone_change,
        NULLIF(GREATEST(cnt_fam_members, 0.0), 0.0)  AS fam_members_clean,
        COALESCE(region_rating_client, 2)::DOUBLE PRECISION AS region_rating_client,
        ext_source_1,
        ext_source_2,
        ext_source_3,
        COALESCE(amt_req_credit_bureau_hour, 0.0) AS bureau_hour,
        COALESCE(amt_req_credit_bureau_day, 0.0)  AS bureau_day,
        COALESCE(amt_req_credit_bureau_week, 0.0) AS bureau_week,
        COALESCE(amt_req_credit_bureau_mon, 0.0)  AS bureau_mon,
        COALESCE(amt_req_credit_bureau_qrt, 0.0)  AS bureau_qrt,
        COALESCE(amt_req_credit_bureau_year, 0.0) AS bureau_year,
        COALESCE(flag_document_3, 0)::DOUBLE PRECISION AS flag_document_3,
        COALESCE(flag_work_phone, 0)::DOUBLE PRECISION AS flag_work_phone,
        COALESCE(flag_phone, 0)::DOUBLE PRECISION      AS flag_phone,
        COALESCE(flag_email, 0)::DOUBLE PRECISION      AS flag_email
    FROM raw_applications
),
financial_ratios AS (
    SELECT
        sk_id_curr,
        target,
        application_ts,
        device_hash,
        phone_hash,
        address_hash,
        COALESCE(income_clean, 0.0) AS amt_income_total,
        COALESCE(credit_clean, 0.0) AS amt_credit,
        COALESCE(annuity_clean, 0.0) AS amt_annuity,
        COALESCE(goods_clean, 0.0) AS amt_goods_price,
        -- Core FPD Affordability & Leverage Ratios (division guarded via NULLIF)
        (credit_clean / NULLIF(income_clean, 0.0))        AS loan_to_income_ratio,
        (annuity_clean / NULLIF(income_clean, 0.0))       AS annuity_to_income_ratio,
        (credit_clean / NULLIF(goods_clean, 0.0))         AS credit_to_goods_ratio,
        (credit_clean / NULLIF(annuity_clean, 0.0))       AS estimated_term_months,
        (income_clean / NULLIF(fam_members_clean, 0.0))   AS income_per_family_member,
        -- Stability & Identity Tenure Features
        (-days_birth::DOUBLE PRECISION / 365.25)          AS age_years,
        CASE
            WHEN days_employed_clean IS NULL THEN NULL
            ELSE GREATEST(-days_employed_clean::DOUBLE PRECISION / 365.25, 0.0)
        END                                               AS employment_years,
        CASE
            WHEN days_employed_clean IS NULL THEN NULL
            ELSE GREATEST(-days_employed_clean::DOUBLE PRECISION, 0.0)
                 / NULLIF(GREATEST(-days_birth::DOUBLE PRECISION, 1.0), 0.0)
        END                                               AS employment_to_age_ratio,
        is_unemployed_anomaly::DOUBLE PRECISION           AS is_unemployed_anomaly,
        GREATEST(-COALESCE(days_id_publish, 0)::DOUBLE PRECISION / 365.25, 0.0) AS id_publish_years,
        GREATEST(-COALESCE(days_last_phone_change, 0.0), 0.0) AS phone_change_days,
        -- External Bureau Score Aggregations
        (
            SELECT AVG(v)
            FROM (VALUES (ext_source_1), (ext_source_2), (ext_source_3)) AS s(v)
            WHERE v IS NOT NULL
        )                                                 AS ext_source_mean,
        (
            SELECT MIN(v)
            FROM (VALUES (ext_source_1), (ext_source_2), (ext_source_3)) AS s(v)
            WHERE v IS NOT NULL
        )                                                 AS ext_source_min,
        (
            (CASE WHEN ext_source_1 IS NULL THEN 1 ELSE 0 END) +
            (CASE WHEN ext_source_2 IS NULL THEN 1 ELSE 0 END) +
            (CASE WHEN ext_source_3 IS NULL THEN 1 ELSE 0 END)
        )::DOUBLE PRECISION                               AS ext_source_missing_count,
        -- Credit Bureau Enquiry Velocity
        (bureau_hour + bureau_day + bureau_week + bureau_mon) AS bureau_enquiries_recent,
        ((bureau_hour + bureau_day + bureau_week + bureau_mon)
         / NULLIF(bureau_hour + bureau_day + bureau_week + bureau_mon + bureau_qrt + bureau_year, 0.0))
                                                          AS bureau_enquiry_velocity_ratio,
        region_rating_client,
        flag_document_3,
        flag_work_phone,
        flag_phone,
        flag_email
    FROM cleaned_base
),
velocity_signals AS (
    SELECT
        fr.*,
        -- Strictly backward-looking window counts (RANGE uses application_ts ordering only)
        COUNT(*) OVER (
            PARTITION BY fr.device_hash
            ORDER BY fr.application_ts
            RANGE BETWEEN INTERVAL '24 hours' PRECEDING AND CURRENT ROW
        )::DOUBLE PRECISION AS device_apps_24h,
        COUNT(*) OVER (
            PARTITION BY fr.device_hash
            ORDER BY fr.application_ts
            RANGE BETWEEN INTERVAL '7 days' PRECEDING AND CURRENT ROW
        )::DOUBLE PRECISION AS device_apps_7d,
        COUNT(*) OVER (
            PARTITION BY fr.phone_hash
            ORDER BY fr.application_ts
            RANGE BETWEEN INTERVAL '7 days' PRECEDING AND CURRENT ROW
        )::DOUBLE PRECISION AS phone_apps_7d,
        COUNT(*) OVER (
            PARTITION BY fr.address_hash
            ORDER BY fr.application_ts
            RANGE BETWEEN INTERVAL '30 days' PRECEDING AND CURRENT ROW
        )::DOUBLE PRECISION AS address_apps_30d,
        COALESCE(
            EXTRACT(EPOCH FROM (
                fr.application_ts - LAG(fr.application_ts) OVER (
                    PARTITION BY fr.device_hash
                    ORDER BY fr.application_ts, fr.sk_id_curr
                )
            )) / 3600.0,
            999.0
        )::DOUBLE PRECISION AS hours_since_prev_device_app,
        COALESCE(
            fr.amt_income_total / NULLIF(
                AVG(fr.amt_income_total) OVER (
                    PARTITION BY fr.device_hash
                    ORDER BY fr.application_ts
                    RANGE BETWEEN INTERVAL '7 days' PRECEDING AND CURRENT ROW
                ),
                0.0
            ),
            1.0
        )::DOUBLE PRECISION AS device_income_ratio_to_avg
    FROM financial_ratios fr
)
SELECT
    sk_id_curr,
    target,
    application_ts,
    amt_income_total,
    amt_credit,
    amt_annuity,
    amt_goods_price,
    loan_to_income_ratio,
    annuity_to_income_ratio,
    credit_to_goods_ratio,
    estimated_term_months,
    income_per_family_member,
    age_years,
    employment_years,
    employment_to_age_ratio,
    is_unemployed_anomaly,
    id_publish_years,
    phone_change_days,
    ext_source_mean,
    ext_source_min,
    ext_source_missing_count,
    bureau_enquiries_recent,
    COALESCE(bureau_enquiry_velocity_ratio, 0.0) AS bureau_enquiry_velocity_ratio,
    region_rating_client,
    flag_document_3,
    flag_work_phone,
    flag_phone,
    flag_email,
    device_apps_24h,
    device_apps_7d,
    phone_apps_7d,
    address_apps_30d,
    hours_since_prev_device_app,
    device_income_ratio_to_avg,
    CASE
        WHEN device_apps_7d >= 3 OR phone_apps_7d >= 3 THEN 1.0
        ELSE 0.0
    END AS synthetic_identity_risk_flag
FROM velocity_signals
ORDER BY application_ts, sk_id_curr;

ALTER TABLE ml_features ADD PRIMARY KEY (sk_id_curr);
CREATE INDEX idx_ml_features_ts ON ml_features (application_ts);
ANALYZE ml_features;
