# Product Requirements Document (PRD)

## First-Payment Default & Synthetic Identity Detection in Consumer Financing

**Target Role:** Data Science (Fraud, Risk, & Financial Services) — 4Net Prima Solusi\
**Document Version:** 1.0\
**Status:** Ready for Implementation\
**Development Environment:** VS Code (Local) + Docker Desktop

---

## 1. Overview & Problem Statement

In consumer financing (*multifinance*), credit defaults are not always driven by genuine economic distress. A significant portion of early losses stems from two core fraud typologies during loan origination:

1. **First-Payment Default (FPD) / Application Fraud:** Applicants who submit falsified or manipulated income, employment, or financial profiles with no intention of repaying even the first installment.
2. **Synthetic Identity & Velocity Attacks:** Fraud rings reusing shared devices, phone numbers, or identity attributes across multiple loan applications within a short time window.

This project delivers a production-ready, auditable fraud detection and risk-scoring system designed to intercept high-risk applications prior to disbursement while minimizing false-positive rejections of creditworthy borrowers.

---

## 2. Goals & Objectives

### Goals

* Demonstrate end-to-end Data Science capabilities tailored to the financial services & risk domain (SQL feature engineering, imbalanced modeling, explainability, and MLOps).
* Showcase modern, low-latency software engineering by serving predictions and a Credit Analyst UI via **Rust** and **HTML**.

### Objectives (Measurable Success Criteria)

1. **Model Performance on Imbalanced Data:** Outperform a baseline *Logistic Regression* model using **PR-AUC** (Precision-Recall Area Under Curve) and **F2-Score** (prioritizing Recall to catch fraud).
2. **Business Cost Optimization:** Establish an optimal decision threshold through *cost-sensitive learning* that minimizes Expected Monetary Loss (False Negative default cost vs. False Positive lost interest margin).
3. **Model Explainability & Auditability:** Translate local **SHAP** contributions into top-3 human-readable *Reason Codes* for every flagged application.
4. **MLOps & Drift Readiness:** Track all training experiments and model versions in **MLflow**, and implement automated **Population Stability Index (PSI)** checks to flag data drift (`PSI > 0.2`).
5. **Production-Grade Serving:** Expose a fast `POST /api/score` endpoint and an interactive **HTML** risk dashboard served by **Rust**.

---

## 3. Confirmed Tech Stack

| Layer | Technology | Role in System |
| :--- | :--- | :--- |
| **Database & Feature Store** | **PostgreSQL 16** | Stores raw public lending/fraud datasets; executes SQL **CTE & Window Functions** to generate velocity and identity-sharing features. |
| **Data Science & ML** | **Python 3.11+**, Pandas, NumPy, Scikit-learn, **XGBoost**, **LightGBM** | Data preprocessing, financial ratio engineering (DTI, LTV, behavioral ratios), imbalanced data handling (`scale_pos_weight`), and cross-validated model training. |
| **Explainability (XAI)** | **SHAP** (`TreeExplainer`) | Generates Global Summary Plots and Local Waterfall / Reason Codes for credit analysts and risk committees. |
| **MLOps & Monitoring** | **MLflow** + Custom **PSI** Script | Logs hyperparameters, metrics (PR-AUC, F2, ROC-AUC), SHAP plots, model registry, and monitors data/score drift. |
| **Serving Gateway & UI** | **Rust** (Axum / Actix-web) + **HTML/CSS/JS** | Serves the real-time scoring API (via ONNX runtime `ort` or proxy to Python inference) and delivers a lightweight HTML UI for loan simulation & reason-code review. |
| **Dataset** | **Public Dataset** (*Home Credit Default Risk* or *IEEE-CIS Fraud Detection*) | Real-world imbalanced tabular data from Kaggle for realistic modeling and evaluation. |
| **Infrastructure** | **Docker & Docker Compose** | Orchestrates PostgreSQL, MLflow Tracking Server, and the Rust web service for one-command reproducibility. |

---

## 4. Functional Requirements

* **FR-01 — PostgreSQL Ingestion & Feature Pipeline:**\
  A Python script (`src/ingest_to_pg.py`) loads the public CSV dataset into PostgreSQL. A dedicated SQL file (`sql/feature_extraction.sql`) extracts model-ready features using CTEs and Window Functions.
* **FR-02 — Imbalanced Training Pipeline:**\
  Training scripts use `StratifiedKFold` cross-validation without data leakage. Compare *Logistic Regression* (baseline), **XGBoost**, and **LightGBM** using `scale_pos_weight`.
* **FR-03 — MLflow Experiment Tracking:**\
  Automatically log parameters, PR-AUC, F2-Score, ROC-AUC, optimal threshold, confusion matrix, and SHAP plot artifacts to the MLflow server for every training run.
* **FR-04 — SHAP Reason-Code Translation:**\
  Map the top 3 positive SHAP feature contributors per high-risk prediction into structured reason codes (e.g., `HIGH_LOAN_TO_INCOME_RATIO`, `ABNORMAL_DEVICE_VELOCITY_24H`).
* **FR-05 — Rust Scoring API & HTML UI:**
  * `GET /` — Serves an interactive HTML dashboard where a Credit Analyst can input loan application attributes and inspect the fraud score, risk decision (`APPROVE` / `MANUAL_REVIEW` / `REJECT`), and reason codes.
  * `POST /api/score` — Accepts JSON application payloads and returns the probability score, decision band, and SHAP reason codes.
* **FR-06 — Automated Drift Monitoring:**\
  A monitoring script (`monitoring/psi_drift_check.py`) computes PSI between reference (training) and incoming (test/simulated) distributions, printing warning alerts when `PSI > 0.2`.

---

## 5. Non-Functional Requirements

* **Reproducibility:** The full stack (PostgreSQL, MLflow, and Rust app) must be runnable locally via `docker compose up`.
* **Code Quality:** Modular Python code, clean SQL formatting, strongly typed Rust API handlers, and zero hardcoded credentials (use `.env`).
* **Documentation:** A comprehensive `README.md` featuring system architecture, MLflow metric comparisons, SHAP visual outputs, UI screenshots, and CV-ready summaries.

---

## 6. Recommended Repository Structure

```text
fpd-synthetic-identity-detection/
├── data/                         # Subset CSV/Parquet (ignored in git if large)
├── sql/
│   └── feature_extraction.sql    # CTE & Window Functions for velocity/ratios
├── notebooks/
│   ├── 01_eda_fraud_typologies.ipynb
│   └── 02_threshold_and_shap.ipynb
├── src/
│   ├── ingest_to_pg.py           # Load dataset into PostgreSQL
│   ├── train.py                  # XGBoost/LightGBM + MLflow tracking
│   └── export_onnx.py            # Export best model for Rust inference
├── monitoring/
│   └── psi_drift_check.py        # Population Stability Index check
├── server_rust/
│   ├── Cargo.toml
│   ├── src/main.rs               # Axum/Actix API + static HTML server
│   └── templates/index.html      # Credit Analyst Risk Dashboard
├── docker-compose.yml            # PostgreSQL + MLflow services
├── requirements.txt
├── PRD_fraud_detection.md
└── README.md
```

---

## 7. Implementation Roadmap

### Phase 1: Environment Setup & Data Ingestion

1. Set up project repository in **VS Code** with Python `venv`, Rust (`cargo`), and **Docker Desktop**.
2. Create `docker-compose.yml` to spin up **PostgreSQL 16** and **MLflow**.
3. Download the chosen public dataset (*Home Credit* or *IEEE-CIS*) and load a manageable subset into PostgreSQL via `src/ingest_to_pg.py`.

### Phase 2: SQL Feature Engineering & EDA

1. Write `sql/feature_extraction.sql` using CTEs and Window Functions to engineer financial ratios and velocity indicators.
2. Explore class imbalance, missingness, and fraud patterns in `01_eda_fraud_typologies.ipynb`.

### Phase 3: Modeling, MLflow Tracking, & SHAP

1. Build `src/train.py` with `StratifiedKFold` comparing Baseline, XGBoost, and LightGBM.
2. Log all experiments, metrics, and artifacts to **MLflow**.
3. Perform cost-sensitive threshold tuning and generate Global & Local **SHAP** plots.
4. Export the winning model (e.g., to **ONNX** or joblib artifact).

### Phase 4: Rust Web Gateway & HTML Dashboard

1. Initialize `server_rust` using **Axum** or **Actix-web**.
2. Build `templates/index.html` for interactive application scoring.
3. Implement `POST /api/score` returning risk probability, decision status, and top-3 reason codes.

### Phase 5: Drift Monitoring & Portfolio Polish

1. Implement `monitoring/psi_drift_check.py` and run a simulated drift test.
2. Capture screenshots of the MLflow UI, SHAP plots, and HTML dashboard.
3. Finalize `README.md` (in English) and update your CV bullet points with the actual evaluation metrics.

---

## 8. Required Local Tools Checklist

* \[ \] **VS Code** (Extensions: Python, Jupyter, `rust-analyzer`, SQLTools/PostgreSQL, Docker)
* \[ \] **Docker Desktop** (for PostgreSQL & MLflow containers)
* \[ \] **Python 3.11+** (`venv` / `conda`)
* \[ \] **Rust Toolchain** (`rustup` & `cargo`)
* \[ \] **Git** (for GitHub version control)