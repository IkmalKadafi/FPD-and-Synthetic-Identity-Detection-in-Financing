use crate::models::{PresetScenario, ScoreRequest};

pub fn classify_decision(probability: f64, review_threshold: f64, reject_threshold: f64) -> &'static str {
    if probability >= reject_threshold {
        "REJECT"
    } else if probability >= review_threshold {
        "MANUAL_REVIEW"
    } else {
        "APPROVE"
    }
}

pub fn compute_expected_loss_idr(probability: f64, amt_credit: f64, lgd: f64) -> f64 {
    let safe_p = probability.clamp(0.0, 1.0);
    let safe_lgd = if lgd > 0.0 && lgd <= 1.0 { lgd } else { 0.85 };
    (safe_p * amt_credit * safe_lgd).round()
}

pub fn curated_presets() -> Vec<PresetScenario> {
    vec![
        PresetScenario {
            id: "prime_borrower".to_string(),
            label: "Prime Borrower".to_string(),
            subtitle: "Stable tenure, strong bureau scores, unique device".to_string(),
            expected_band: "APPROVE".to_string(),
            payload: ScoreRequest {
                amt_income_total: 18_000_000.0,
                amt_credit: 25_000_000.0,
                amt_annuity: 1_300_000.0,
                amt_goods_price: Some(25_000_000.0),
                age_years: 38.0,
                employment_years: Some(10.5),
                is_unemployed_anomaly: false,
                id_publish_years: 8.5,
                phone_change_days: 1450.0,
                cnt_fam_members: 2.0,
                ext_source_1: Some(0.78),
                ext_source_2: Some(0.74),
                ext_source_3: Some(0.72),
                bureau_enquiries_recent: 0.0,
                bureau_enquiries_longterm: 1.0,
                region_rating_client: 1.0,
                flag_document_3: 1,
                flag_work_phone: 1,
                flag_phone: 1,
                flag_email: 1,
                device_apps_24h: 1.0,
                device_apps_7d: 1.0,
                phone_apps_7d: 1.0,
                address_apps_30d: 1.0,
                hours_since_prev_device_app: 999.0,
                device_income_ratio_to_avg: 1.0,
            },
        },
        PresetScenario {
            id: "over_leveraged_fpd".to_string(),
            label: "Stretched DTI Applicant".to_string(),
            subtitle: "Elevated loan-to-income & borderline external bureau".to_string(),
            expected_band: "MANUAL_REVIEW".to_string(),
            payload: ScoreRequest {
                amt_income_total: 7_500_000.0,
                amt_credit: 38_000_000.0,
                amt_annuity: 2_350_000.0,
                amt_goods_price: Some(32_000_000.0),
                age_years: 27.0,
                employment_years: Some(1.6),
                is_unemployed_anomaly: false,
                id_publish_years: 2.2,
                phone_change_days: 95.0,
                cnt_fam_members: 3.0,
                ext_source_1: Some(0.34),
                ext_source_2: Some(0.38),
                ext_source_3: Some(0.32),
                bureau_enquiries_recent: 3.0,
                bureau_enquiries_longterm: 3.0,
                region_rating_client: 2.0,
                flag_document_3: 1,
                flag_work_phone: 0,
                flag_phone: 1,
                flag_email: 0,
                device_apps_24h: 1.0,
                device_apps_7d: 2.0,
                phone_apps_7d: 1.0,
                address_apps_30d: 2.0,
                hours_since_prev_device_app: 42.0,
                device_income_ratio_to_avg: 1.15,
            },
        },
        PresetScenario {
            id: "synthetic_identity_ring".to_string(),
            label: "Synthetic Identity Ring".to_string(),
            subtitle: "5 apps/24h on shared device, reused phone & thin bureau".to_string(),
            expected_band: "REJECT".to_string(),
            payload: ScoreRequest {
                amt_income_total: 4_500_000.0,
                amt_credit: 42_000_000.0,
                amt_annuity: 2_600_000.0,
                amt_goods_price: Some(28_000_000.0),
                age_years: 23.0,
                employment_years: Some(0.3),
                is_unemployed_anomaly: false,
                id_publish_years: 0.4,
                phone_change_days: 8.0,
                cnt_fam_members: 4.0,
                ext_source_1: Some(0.14),
                ext_source_2: Some(0.18),
                ext_source_3: Some(0.15),
                bureau_enquiries_recent: 6.0,
                bureau_enquiries_longterm: 2.0,
                region_rating_client: 3.0,
                flag_document_3: 1,
                flag_work_phone: 0,
                flag_phone: 0,
                flag_email: 0,
                device_apps_24h: 5.0,
                device_apps_7d: 7.0,
                phone_apps_7d: 5.0,
                address_apps_30d: 6.0,
                hours_since_prev_device_app: 0.6,
                device_income_ratio_to_avg: 2.4,
            },
        },
    ]
}
