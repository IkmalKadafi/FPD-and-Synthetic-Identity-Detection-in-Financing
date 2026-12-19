# First-Payment Default & Synthetic Identity Detection in Consumer Financing

An end-to-end, auditable, low-latency fraud detection and credit risk scoring system built for consumer financing (*multifinance*). Combines **PostgreSQL 16** window-function feature engineering, imbalanced **XGBoost / LightGBM** modeling tracked in **MLflow**, cost-sensitive Expected Monetary Loss optimization, exact **SHAP** Reason Codes, automated **PSI** drift monitoring, **ONNX Runtime** inference (`max_abs_diff = 1.79e-7`), and a **Rust (Axum)** scoring gateway serving a dark-mode Credit Analyst workbench.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Data["Data & Feature Store"]
        O["Home Credit Default Risk\n(30,000 stratified rows)"] --> I["src/ingest_to_pg.py\n(COPY bulk load + ring telemetry)"]
        I --> PG[("PostgreSQL 16\nraw_applications")]
        PG --> SQL["sql/feature_extraction.sql\n(CTEs + Backward Window Functions)"]
        SQL --> FE[("ml_features\n32 features, 0 NaN/Inf")]
    end

    subgraph ML["Training, XAI & MLOps"]
        FE --> TR["src/train.py\n5-Fold StratifiedKFold\nTemporal 80/20 Split"]
        TR --> MLF["MLflow Server :5000\nMetrics, Params & Plots"]
        TR --> JOB["champion_model.joblib\n(TreeSHAP + Imputer)"]
        TR --> ONNX["src/export_onnx.py\nchampion_model.onnx"]
        FE --> PSI["monitoring/psi_drift_check.py\nPSI > 0.20 Alerting"]
    end

    subgraph Serving["Real-Time Serving Stack"]
        UI["Credit Analyst HTML UI\nGET /"] --> RS["Rust Axum Gateway :8080\nValidation · Decision Band · EML"]
        API["Client / LOS\nPOST /api/score"] --> RS
        RS --> PY["FastAPI Inference :8001\nONNX Runtime + TreeSHAP"]
        ONNX --> PY
        JOB --> PY
    end
```

---

## Key Verified Results

- **Dataset:** Real **Home Credit Default Risk** (`openml:hcdr_main:v1`), stratified to **30,000** rows (**8.07%** default rate).
- **Synthetic Identity Simulation:** Deterministic, overlapping shared-device / shared-phone clusters added on top of real borrower profiles for PostgreSQL Window Functions (avoiding 100% deterministic leakage):
  - Shared-device cluster (`device_apps_7d >= 3`): **230 rows** (**56.52%** default rate)
  - Normal baseline (`device_apps_7d < 3`): **29,770 rows** (**7.70%** default rate)
- **PostgreSQL Query Efficiency:** Composite B-tree index `(device_hash, application_ts, sk_id_curr)` achieves an **Index Only Scan** (`cost=0.41..8.45`) with **0** `NaN`/`Inf` values and **5,397** `days_employed = 365243` anomalies properly flagged.
- **Validation Strategy:** Strict temporal 80/20 split (`24,000` train / `6,000` untouched out-of-time holdout). Preprocessing fits inside 5-fold `StratifiedKFold`; cost-sensitive thresholds fit strictly on OOF predictions (`FN Cost = IDR 12,750,000`, `FP Margin Loss = IDR 1,800,000`, `LGD = 85%`).

### Holdout Model Comparison (Tracked in MLflow)

| Model | CV PR-AUC | Holdout PR-AUC | Holdout ROC-AUC | Holdout F2-Score | KS Stat | Reject Cutoff | Review Cutoff | Expected Loss Savings vs 0.50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `logistic_regression_baseline` | 0.2536 | 0.2622 | 0.7538 | 0.4057 | 0.4006 | 0.59 | 0.3658 | 4.38% (IDR 215.55M) |
| **`xgboost_fraud` (Champion ★)** | **0.2624** | **0.2808** | **0.7636** | **0.4438** | **0.4207** | **0.56** | **0.3472** | **4.64% (IDR 210.45M)** |
| `lightgbm_fraud` | 0.2617 | 0.2775 | 0.7579 | 0.4152 | 0.4118 | 0.60 | 0.3720 | 3.26% (IDR 148.50M) |

- **Champion Confusion Matrix (Holdout, `n=6,000`, cutoff=`0.56`):** `TP=279`, `FP=896`, `FN=213`, `TN=4,612` (`Recall=56.71%`, `Precision=23.75%`, `Expected Loss=IDR 4.33B` vs `IDR 4.54B` at naive cutoff `0.50`).
- **ONNX Runtime Parity Verification (500 holdout samples):** `max_abs_diff = 1.788e-7`, `mean_abs_diff = 3.617e-8` (`parity_passed = true`).

---

## Visual Evidence & Explainability

### 1. Credit Analyst Risk Dashboard (Rust Axum + ONNX + TreeSHAP)
![Credit Analyst Risk Dashboard](docs/assets/dashboard_ui.png)

### 2. MLflow Experiment Tracking UI
![MLflow Tracking UI](docs/assets/mlflow_ui.png)

### 3. Precision-Recall & ROC Comparison (Holdout Set)
![PR and ROC Comparison](docs/assets/pr_roc_comparison.png)

### 4. Cost-Sensitive Threshold Optimization
![Cost Threshold Curve](docs/assets/cost_threshold_curve.png)

### 5. Global SHAP Feature Impact (`xgboost_fraud`)
![Global SHAP Summary](docs/assets/shap_summary.png)

### 6. Local SHAP Waterfall — High-Risk True Fraud Case
![Local SHAP Waterfall](docs/assets/shap_waterfall_fraud.png)

Top-3 structured Reason Codes generated for the holdout fraud case above:
1. `ABNORMAL_DEVICE_VELOCITY_24H` (`+1.3614`) — *4 loan applications originated from this device within the last 24 hours.*
2. `RAPID_REPEAT_DEVICE_SUBMISSION` (`+0.9351`) — *Only 1.0 hours elapsed since the prior submission on this device.*
3. `SHARED_DEVICE_CLUSTER_7D` (`+0.3360`) — *4 applications share the same device fingerprint in the past 7 days.*

### 7. Automated Population Stability Index (PSI) Drift Monitoring
![PSI Drift Report](docs/assets/psi_drift_report.png)

- **Holdout Baseline:** `risk_probability` PSI = `0.00671` (`STABLE`, **0 alerts**).
- **Simulated Macro + Attack Drift:** **5 critical alerts** (`PSI > 0.20`): `risk_probability` (`1.38263`), `ext_source_mean` (`1.25232`), `ext_source_min` (`1.01521`), `annuity_to_income_ratio` (`0.32175`), and `loan_to_income_ratio` (`0.27363`).

---

## Real-Time API (`POST /api/score`)

Served by **Rust (Axum 0.7)** at `http://localhost:8080` with strongly typed validation (`HTTP 422` on invalid input), fail-safe downstream handling (`HTTP 503`), and interactive Credit Analyst HTML dashboard at `GET /`.

Example request (Synthetic Identity Ring preset):

```bash
curl -X POST http://localhost:8080/api/score \
  -H "Content-Type: application/json" \
  -d '{
    "amt_income_total": 4500000,
    "amt_credit": 42000000,
    "amt_annuity": 2600000,
    "amt_goods_price": 28000000,
    "age_years": 23,
    "employment_years": 0.3,
    "id_publish_years": 0.4,
    "phone_change_days": 8,
    "cnt_fam_members": 4,
    "ext_source_1": 0.14,
    "ext_source_2": 0.18,
    "ext_source_3": 0.15,
    "bureau_enquiries_recent": 6,
    "bureau_enquiries_longterm": 2,
    "region_rating_client": 3,
    "device_apps_24h": 5,
    "device_apps_7d": 7,
    "phone_apps_7d": 5,
    "address_apps_30d": 6,
    "hours_since_prev_device_app": 0.6,
    "device_income_ratio_to_avg": 2.4
  }'
```

Observed live response (~12 ms end-to-end):
- `decision`: `"REJECT"`
- `risk_probability`: `0.826919` (`risk_score_bps = 8269`)
- `expected_loss_idr`: `29521008`
- `top_reason_codes`: `ABNORMAL_DEVICE_VELOCITY_24H (+0.9692)`, `RAPID_REPEAT_DEVICE_SUBMISSION (+0.6218)`, `WEAK_EXTERNAL_CREDIT_SCORE (+0.5468)`

---

## One-Command Quickstart (Docker Compose)

> No local Python 3.11 or Rust toolchain required—everything runs reproducibly inside containers.

```bash
# 1. Create a local .env file (gitignored) with your database settings:
#    POSTGRES_USER=fraud_user
#    POSTGRES_PASSWORD=<your_strong_local_password>
#    POSTGRES_DB=fpd_risk_db
#    POSTGRES_HOST=postgres
#    POSTGRES_PORT=5432
#    MLFLOW_TRACKING_URI=http://mlflow:5000
#    INFERENCE_URL=http://ml-inference:8001
#    APP_PORT=8080
#    FN_COST_IDR=12750000
#    FP_COST_IDR=1800000

# 2. Start PostgreSQL 16 & MLflow
docker compose up -d postgres mlflow

# 3. Ingest Home Credit dataset & materialize SQL window features
docker compose run --rm ml-worker python -m src.ingest_to_pg

# 4. Train models, log to MLflow, generate SHAP plots & export ONNX
docker compose run --rm ml-worker python -m src.train
docker compose run --rm ml-worker python -m src.export_onnx

# 5. Run PSI drift monitoring (baseline + simulated drift)
docker compose run --rm ml-worker python -m monitoring.psi_drift_check
docker compose run --rm ml-worker python -m monitoring.psi_drift_check --simulate-drift

# 6. Launch real-time scoring gateway & Credit Analyst dashboard
docker compose up -d --build ml-inference rust-gateway
```

| Service | URL |
| :--- | :--- |
| Credit Analyst Dashboard & Scoring API | `http://localhost:8080` |
| MLflow Tracking Server | `http://localhost:5000` |
| PostgreSQL 16 Feature Store | `localhost:5432` (`fpd_risk_db`) |

### Running Tests

```bash
# Python unit & inference integration suite
docker compose run --rm ml-worker pytest -v

# Rust Axum unit & router tests
docker build --target test -t fpd-rust-test ./server_rust
docker run --rm fpd-rust-test
```

---

## Repository Structure

```text
├── data/                         # Downloaded subset parquet (gitignored)
├── docs/assets/                  # Generated evaluation, SHAP & PSI charts
├── sql/
│   ├── schema.sql                # PostgreSQL 16 table DDL & composite indexes
│   └── feature_extraction.sql    # CTEs & backward-looking Window Functions
├── notebooks/
│   ├── 01_eda_fraud_typologies.ipynb
│   └── 02_threshold_and_shap.ipynb
├── src/
│   ├── config.py                 # Env-driven Pydantic settings
│   ├── download_data.py          # OpenML / HF / local CSV loader
│   ├── features.py               # Exact training-serving feature parity
│   ├── ingest_to_pg.py           # Bulk COPY ingest + velocity ring telemetry
│   ├── cost_threshold.py         # Expected Monetary Loss optimizer
│   ├── reason_codes.py           # Complete SHAP -> Reason Code catalog
│   ├── train.py                  # StratifiedKFold + MLflow + SHAP plots
│   ├── export_onnx.py            # ONNX conversion & <1e-4 parity check
│   └── inference_service.py      # FastAPI ONNX Runtime + TreeSHAP scorer
├── monitoring/
│   └── psi_drift_check.py        # Automated PSI drift detection & alerting
├── server_rust/
│   ├── Cargo.toml
│   ├── Dockerfile                # Multi-stage Rust release build
│   ├── src/main.rs               # Axum HTTP routes & unit/router tests
│   ├── src/models.rs             # Typed payloads & HTTP 422 validation
│   ├── src/scoring.rs            # Decision banding, EML & presets
│   └── templates/index.html      # Interactive Credit Analyst workbench
├── tests/                        # Pytest suite (features, cost, SHAP, PSI, API)
├── docker-compose.yml
├── Dockerfile.ml
├── requirements.txt
└── PRD_fraud_detection.md
```

---

## CV-Ready Bullet Points

- Built an end-to-end **First-Payment Default & Synthetic Identity detection system** on 30,000 stratified Home Credit Default Risk records (`8.07%` default rate) with **PostgreSQL 16** CTEs and backward-looking Window Functions (`Index Only Scan`, `cost=0.41..8.45`, zero `NaN`/`Inf`).
- Outperformed a balanced Logistic Regression baseline using cost-sensitive **XGBoost** (`scale_pos_weight=11.44`, 5-fold `StratifiedKFold`, strict temporal 80/20 split), raising **Holdout PR-AUC from 0.2622 to 0.2808**, **ROC-AUC from 0.7538 to 0.7636**, **F2-Score from 0.4057 to 0.4438** (`KS=0.4207`), and reducing Expected Monetary Loss by **4.64% (IDR 210.45M)** on the 6,000-row holdout cohort.
- Deployed **ONNX Runtime** scoring (verified parity `max_abs_diff = 1.79e-7` across 500 samples) paired with real-time **TreeSHAP Top-3 Reason Codes** behind a **Rust (Axum)** API gateway (~10–21 ms latency) and dark-mode Credit Analyst HTML workbench, tracked in **MLflow** with automated **PSI > 0.20** drift alerting.
