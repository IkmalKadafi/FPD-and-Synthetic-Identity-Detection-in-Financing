use serde::{Deserialize, Serialize};

fn default_age() -> f64 {
    34.0
}
fn default_id_publish() -> f64 {
    5.0
}
fn default_phone_change() -> f64 {
    450.0
}
fn default_fam() -> f64 {
    2.0
}
fn default_ext() -> Option<f64> {
    Some(0.50)
}
fn default_region() -> f64 {
    2.0
}
fn default_one_i32() -> i32 {
    1
}
fn default_one_f64() -> f64 {
    1.0
}
fn default_hours_prev() -> f64 {
    999.0
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ScoreRequest {
    pub amt_income_total: f64,
    pub amt_credit: f64,
    pub amt_annuity: f64,
    #[serde(default)]
    pub amt_goods_price: Option<f64>,
    #[serde(default = "default_age")]
    pub age_years: f64,
    #[serde(default)]
    pub employment_years: Option<f64>,
    #[serde(default)]
    pub is_unemployed_anomaly: bool,
    #[serde(default = "default_id_publish")]
    pub id_publish_years: f64,
    #[serde(default = "default_phone_change")]
    pub phone_change_days: f64,
    #[serde(default = "default_fam")]
    pub cnt_fam_members: f64,
    #[serde(default = "default_ext")]
    pub ext_source_1: Option<f64>,
    #[serde(default = "default_ext")]
    pub ext_source_2: Option<f64>,
    #[serde(default = "default_ext")]
    pub ext_source_3: Option<f64>,
    #[serde(default)]
    pub bureau_enquiries_recent: f64,
    #[serde(default = "default_one_f64")]
    pub bureau_enquiries_longterm: f64,
    #[serde(default = "default_region")]
    pub region_rating_client: f64,
    #[serde(default = "default_one_i32")]
    pub flag_document_3: i32,
    #[serde(default)]
    pub flag_work_phone: i32,
    #[serde(default = "default_one_i32")]
    pub flag_phone: i32,
    #[serde(default)]
    pub flag_email: i32,
    #[serde(default = "default_one_f64")]
    pub device_apps_24h: f64,
    #[serde(default = "default_one_f64")]
    pub device_apps_7d: f64,
    #[serde(default = "default_one_f64")]
    pub phone_apps_7d: f64,
    #[serde(default = "default_one_f64")]
    pub address_apps_30d: f64,
    #[serde(default = "default_hours_prev")]
    pub hours_since_prev_device_app: f64,
    #[serde(default = "default_one_f64")]
    pub device_income_ratio_to_avg: f64,
}

impl ScoreRequest {
    pub fn validate(&self) -> Result<(), Vec<String>> {
        let mut errors = Vec::new();

        if !self.amt_income_total.is_finite() || self.amt_income_total <= 0.0 {
            errors.push("amt_income_total must be a finite positive number".to_string());
        }
        if !self.amt_credit.is_finite() || self.amt_credit <= 0.0 {
            errors.push("amt_credit must be a finite positive number".to_string());
        }
        if !self.amt_annuity.is_finite() || self.amt_annuity <= 0.0 {
            errors.push("amt_annuity must be a finite positive number".to_string());
        }
        if let Some(goods) = self.amt_goods_price {
            if !goods.is_finite() || goods <= 0.0 {
                errors.push("amt_goods_price must be a finite positive number when provided".to_string());
            }
        }
        if !self.age_years.is_finite() || self.age_years < 18.0 || self.age_years > 100.0 {
            errors.push("age_years must be between 18 and 100".to_string());
        }
        if !self.device_apps_24h.is_finite() || self.device_apps_24h < 1.0 {
            errors.push("device_apps_24h must be >= 1".to_string());
        }
        if !self.device_apps_7d.is_finite() || self.device_apps_7d < 1.0 {
            errors.push("device_apps_7d must be >= 1".to_string());
        }
        if !self.phone_apps_7d.is_finite() || self.phone_apps_7d < 1.0 {
            errors.push("phone_apps_7d must be >= 1".to_string());
        }
        for (label, opt_val) in [
            ("ext_source_1", self.ext_source_1),
            ("ext_source_2", self.ext_source_2),
            ("ext_source_3", self.ext_source_3),
        ] {
            if let Some(v) = opt_val {
                if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                    errors.push(format!("{label} must be between 0.0 and 1.0"));
                }
            }
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReasonCode {
    pub code: String,
    pub title: String,
    pub feature: String,
    pub feature_value: f64,
    pub shap_value: f64,
    pub explanation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DerivedRatios {
    pub loan_to_income_ratio: f64,
    pub annuity_to_income_ratio: f64,
    pub credit_to_goods_ratio: f64,
    pub estimated_term_months: f64,
    pub ext_source_mean: f64,
    pub synthetic_identity_risk_flag: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Thresholds {
    pub review_threshold: f64,
    pub reject_threshold: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoreResponse {
    pub model_name: String,
    pub risk_probability: f64,
    pub risk_score_bps: u32,
    pub decision: String,
    pub expected_loss_idr: f64,
    pub thresholds: Thresholds,
    pub derived_ratios: DerivedRatios,
    pub top_reason_codes: Vec<ReasonCode>,
    pub latency_ms: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct InternalScoreResponse {
    pub model_name: String,
    pub risk_probability: f64,
    pub top_reason_codes: Vec<ReasonCode>,
    pub derived_features: DerivedRatios,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMetadata {
    pub model_name: String,
    #[serde(default)]
    pub family: String,
    pub review_threshold: f64,
    pub reject_threshold: f64,
    #[serde(default)]
    pub loss_given_default: f64,
    #[serde(default)]
    pub fn_cost_idr: f64,
    #[serde(default)]
    pub fp_cost_idr: f64,
    #[serde(default)]
    pub train_rows: usize,
    #[serde(default)]
    pub holdout_rows: usize,
    #[serde(default)]
    pub default_rate: f64,
    #[serde(default)]
    pub champion_metrics: serde_json::Value,
    #[serde(default)]
    pub model_comparison: Vec<serde_json::Value>,
}

impl Default for ModelMetadata {
    fn default() -> Self {
        Self {
            model_name: "pending_training".to_string(),
            family: "unknown".to_string(),
            review_threshold: 0.25,
            reject_threshold: 0.40,
            loss_given_default: 0.85,
            fn_cost_idr: 12_750_000.0,
            fp_cost_idr: 1_800_000.0,
            train_rows: 0,
            holdout_rows: 0,
            default_rate: 0.0807,
            champion_metrics: serde_json::Value::Null,
            model_comparison: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PresetScenario {
    pub id: String,
    pub label: String,
    pub subtitle: String,
    pub expected_band: String,
    pub payload: ScoreRequest,
}
