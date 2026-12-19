mod models;
mod scoring;

use std::env;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use reqwest::Client;
use serde_json::json;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;
use tracing::{error, info, warn};

use crate::models::{
    InternalScoreResponse, ModelMetadata, ScoreRequest, ScoreResponse, Thresholds,
};
use crate::scoring::{classify_decision, compute_expected_loss_idr, curated_presets};

#[derive(Clone)]
struct AppState {
    http_client: Client,
    inference_url: String,
    artifacts_dir: PathBuf,
    default_lgd: f64,
    index_html: Arc<String>,
}

impl AppState {
    fn load_metadata(&self) -> ModelMetadata {
        let path = self.artifacts_dir.join("metadata.json");
        match std::fs::read_to_string(&path) {
            Ok(raw) => serde_json::from_str::<ModelMetadata>(&raw).unwrap_or_else(|err| {
                warn!("Failed to parse metadata.json: {err}; using defaults");
                ModelMetadata::default()
            }),
            Err(_) => ModelMetadata::default(),
        }
    }
}

async fn index_handler(State(state): State<AppState>) -> Html<String> {
    Html((*state.index_html).clone())
}

async fn health_handler(State(state): State<AppState>) -> impl IntoResponse {
    let meta = state.load_metadata();
    (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "service": "fpd-risk-gateway",
            "model_name": meta.model_name,
            "inference_url": state.inference_url,
        })),
    )
}

async fn model_info_handler(State(state): State<AppState>) -> impl IntoResponse {
    let meta = state.load_metadata();
    let presets = curated_presets();
    (
        StatusCode::OK,
        Json(json!({
            "metadata": meta,
            "presets": presets,
        })),
    )
}

async fn score_handler(State(state): State<AppState>, Json(payload): Json<ScoreRequest>) -> Response {
    let started = Instant::now();

    if let Err(errors) = payload.validate() {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({
                "error": "validation_failed",
                "details": errors,
            })),
        )
            .into_response();
    }

    let endpoint = format!("{}/internal/score", state.inference_url.trim_end_matches('/'));
    let upstream = state.http_client.post(&endpoint).json(&payload).send().await;

    let resp = match upstream {
        Ok(r) => r,
        Err(err) => {
            error!("Downstream inference service unreachable at {endpoint}: {err}");
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "error": "inference_unavailable",
                    "message": "ML inference service is temporarily unavailable.",
                })),
            )
                .into_response();
        }
    };

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        error!("Downstream inference returned HTTP {status}: {body}");
        return (
            StatusCode::BAD_GATEWAY,
            Json(json!({
                "error": "inference_error",
                "upstream_status": status.as_u16(),
                "message": "Failed to score application via inference engine.",
            })),
        )
            .into_response();
    }

    let internal: InternalScoreResponse = match resp.json().await {
        Ok(parsed) => parsed,
        Err(err) => {
            error!("Malformed response from inference service: {err}");
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({
                    "error": "inference_bad_payload",
                    "message": "Received unexpected payload from inference engine.",
                })),
            )
                .into_response();
        }
    };

    let meta = state.load_metadata();
    let lgd = if meta.loss_given_default > 0.0 {
        meta.loss_given_default
    } else {
        state.default_lgd
    };
    let prob = internal.risk_probability.clamp(0.0, 1.0);
    let decision = classify_decision(prob, meta.review_threshold, meta.reject_threshold);
    let expected_loss = compute_expected_loss_idr(prob, payload.amt_credit, lgd);
    let latency_ms = (started.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

    let out = ScoreResponse {
        model_name: internal.model_name,
        risk_probability: (prob * 1_000_000.0).round() / 1_000_000.0,
        risk_score_bps: (prob * 10_000.0).round() as u32,
        decision: decision.to_string(),
        expected_loss_idr: expected_loss,
        thresholds: Thresholds {
            review_threshold: meta.review_threshold,
            reject_threshold: meta.reject_threshold,
        },
        derived_ratios: internal.derived_features,
        top_reason_codes: internal.top_reason_codes,
        latency_ms,
    };

    (StatusCode::OK, Json(out)).into_response()
}

fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(index_handler))
        .route("/health", get(health_handler))
        .route("/api/model-info", get(model_info_handler))
        .route("/api/score", post(score_handler))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,tower_http=info".into()),
        )
        .init();

    let port: u16 = env::var("PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8080);
    let inference_url = env::var("INFERENCE_URL")
        .unwrap_or_else(|_| "http://ml-inference:8001".to_string());
    let artifacts_dir = PathBuf::from(
        env::var("ARTIFACTS_DIR").unwrap_or_else(|_| "/app/artifacts".to_string()),
    );

    let html_path = PathBuf::from("templates/index.html");
    let index_html = std::fs::read_to_string(&html_path)
        .unwrap_or_else(|_| include_str!("../templates/index.html").to_string());

    let http_client = Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .expect("Failed to build HTTP client");

    let state = AppState {
        http_client,
        inference_url: inference_url.clone(),
        artifacts_dir,
        default_lgd: 0.85,
        index_html: Arc::new(index_html),
    };

    let app = build_router(state);
    let addr = SocketAddr::from(([0, 0, 0, 0], port));
    info!("Rust FPD Risk Gateway listening on http://{addr} (inference={inference_url})");

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("Failed to bind TCP port");
    axum::serve(listener, app).await.expect("Server exited with error");
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    fn test_state(inference_url: &str) -> AppState {
        AppState {
            http_client: Client::builder()
                .timeout(Duration::from_secs(2))
                .build()
                .unwrap(),
            inference_url: inference_url.to_string(),
            artifacts_dir: PathBuf::from("/nonexistent-artifacts"),
            default_lgd: 0.85,
            index_html: Arc::new("<html><body>Test Dashboard</body></html>".to_string()),
        }
    }

    #[test]
    fn decision_banding_respects_boundaries() {
        assert_eq!(classify_decision(0.10, 0.25, 0.40), "APPROVE");
        assert_eq!(classify_decision(0.25, 0.25, 0.40), "MANUAL_REVIEW");
        assert_eq!(classify_decision(0.399, 0.25, 0.40), "MANUAL_REVIEW");
        assert_eq!(classify_decision(0.40, 0.25, 0.40), "REJECT");
        assert_eq!(classify_decision(0.95, 0.25, 0.40), "REJECT");
    }

    #[test]
    fn expected_loss_clamps_probability() {
        assert_eq!(compute_expected_loss_idr(0.5, 10_000_000.0, 0.85), 4_250_000.0);
        assert_eq!(compute_expected_loss_idr(1.5, 10_000_000.0, 0.85), 8_500_000.0);
        assert_eq!(compute_expected_loss_idr(-0.2, 10_000_000.0, 0.85), 0.0);
    }

    #[test]
    fn validation_rejects_non_positive_income_and_invalid_ext() {
        let mut req = curated_presets()[0].payload.clone();
        req.amt_income_total = -100.0;
        req.ext_source_1 = Some(1.5);
        let errs = req.validate().expect_err("Expected validation errors");
        assert!(errs.iter().any(|e| e.contains("amt_income_total")));
        assert!(errs.iter().any(|e| e.contains("ext_source_1")));
    }

    #[tokio::test]
    async fn health_and_index_return_200() {
        let app = build_router(test_state("http://127.0.0.1:9"));

        let res_root = app
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res_root.status(), StatusCode::OK);

        let res_health = app
            .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res_health.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn score_returns_422_for_invalid_payload() {
        let app = build_router(test_state("http://127.0.0.1:9"));
        let bad_json = json!({
            "amt_income_total": 0,
            "amt_credit": 10000000,
            "amt_annuity": 500000
        });
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/score")
                    .header("content-type", "application/json")
                    .body(Body::from(bad_json.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let body = res.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(body.to_vec()).unwrap();
        assert!(text.contains("validation_failed"));
    }

    #[tokio::test]
    async fn score_returns_503_when_inference_unreachable() {
        let app = build_router(test_state("http://127.0.0.1:1"));
        let payload = serde_json::to_string(&curated_presets()[0].payload).unwrap();
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/score")
                    .header("content-type", "application/json")
                    .body(Body::from(payload))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE);
    }
}
