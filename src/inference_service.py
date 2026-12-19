from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import ARTIFACTS_DIR
from src.features import MODEL_FEATURES, compute_online_features
from src.reason_codes import extract_top_reason_codes

logger = logging.getLogger(__name__)


class InternalScoreRequest(BaseModel):
    amt_income_total: float = Field(..., gt=0)
    amt_credit: float = Field(..., gt=0)
    amt_annuity: float = Field(..., gt=0)
    amt_goods_price: float | None = None
    age_years: float = 35.0
    employment_years: float | None = 3.0
    is_unemployed_anomaly: bool = False
    id_publish_years: float = 5.0
    phone_change_days: float = 365.0
    cnt_fam_members: float = 2.0
    ext_source_1: float | None = 0.50
    ext_source_2: float | None = 0.50
    ext_source_3: float | None = 0.50
    bureau_enquiries_recent: float = 0.0
    bureau_enquiries_longterm: float = 1.0
    region_rating_client: float = 2.0
    flag_document_3: int = 1
    flag_work_phone: int = 0
    flag_phone: int = 1
    flag_email: int = 0
    device_apps_24h: float = 1.0
    device_apps_7d: float = 1.0
    phone_apps_7d: float = 1.0
    address_apps_30d: float = 1.0
    hours_since_prev_device_app: float = 999.0
    device_income_ratio_to_avg: float = 1.0


class ModelRuntime:
    def __init__(self) -> None:
        self.loaded: bool = False
        self.model_name: str = "unloaded"
        self.family: str = "unknown"
        self.feature_names: list[str] = MODEL_FEATURES
        self.medians: dict[str, float] = {}
        self.metadata: dict[str, Any] = {}
        self.ort_session: ort.InferenceSession | None = None
        self.ort_input_name: str = "float_input"
        self.imputer: Any = None
        self.explainer: shap.TreeExplainer | None = None

    def load(self) -> None:
        meta_path = ARTIFACTS_DIR / "metadata.json"
        joblib_path = ARTIFACTS_DIR / "champion_model.joblib"
        onnx_path = ARTIFACTS_DIR / "champion_model.onnx"

        if not (meta_path.exists() and joblib_path.exists() and onnx_path.exists()):
            logger.warning("Model artifacts missing in %s; service running in unloaded state.", ARTIFACTS_DIR)
            self.loaded = False
            return

        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        bundle = joblib.load(joblib_path)

        self.model_name = bundle["model_name"]
        self.family = bundle["family"]
        self.feature_names = bundle["feature_names"]
        self.medians = bundle["medians"]
        self.imputer = bundle["imputer"]
        self.explainer = shap.TreeExplainer(bundle["model"])

        self.ort_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.ort_input_name = self.ort_session.get_inputs()[0].name
        self.loaded = True
        logger.info("Loaded ONNX + SHAP runtime for model=%s", self.model_name)

    def score_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.loaded or self.ort_session is None or self.explainer is None:
            raise RuntimeError("Model artifacts are not loaded.")

        feat_map = compute_online_features(payload)
        row_values = [
            np.nan if feat_map[name] is None else float(feat_map[name])
            for name in self.feature_names
        ]
        X_df = pd.DataFrame([row_values], columns=self.feature_names)
        X_imp = self.imputer.transform(X_df).astype(np.float32)

        ort_out = self.ort_session.run(None, {self.ort_input_name: X_imp})
        probs = np.asarray(ort_out[1], dtype=np.float64)
        prob_default = float(probs[0, 1]) if probs.ndim == 2 and probs.shape[1] >= 2 else float(probs.reshape(-1)[0])
        prob_default = max(0.0, min(1.0, prob_default))

        # Exact local SHAP values from TreeExplainer
        raw_shap = self.explainer(pd.DataFrame(X_imp, columns=self.feature_names))
        vals = np.asarray(raw_shap.values)
        if vals.ndim == 3:
            local_shap = vals[0, :, 1]
        else:
            local_shap = vals[0]

        reason_codes = extract_top_reason_codes(
            shap_values=local_shap,
            feature_values=X_imp[0],
            feature_names=self.feature_names,
            top_k=3,
        )

        derived_features = {
            "loan_to_income_ratio": round(float(feat_map["loan_to_income_ratio"] or 0.0), 4),
            "annuity_to_income_ratio": round(float(feat_map["annuity_to_income_ratio"] or 0.0), 4),
            "credit_to_goods_ratio": round(float(feat_map["credit_to_goods_ratio"] or 0.0), 4),
            "estimated_term_months": round(float(feat_map["estimated_term_months"] or 0.0), 2),
            "ext_source_mean": round(float(X_imp[0][self.feature_names.index("ext_source_mean")]), 4),
            "synthetic_identity_risk_flag": int(feat_map["synthetic_identity_risk_flag"] or 0),
        }

        return {
            "model_name": self.model_name,
            "risk_probability": round(prob_default, 6),
            "top_reason_codes": reason_codes,
            "derived_features": derived_features,
        }


runtime = ModelRuntime()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    runtime.load()
    yield


app = FastAPI(
    title="FPD & Synthetic Identity ONNX + SHAP Inference Service",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if runtime.loaded else "artifacts_missing",
        "model_name": runtime.model_name,
        "onnx_loaded": runtime.ort_session is not None,
        "shap_loaded": runtime.explainer is not None,
    }


@app.post("/internal/score")
def internal_score(req: InternalScoreRequest) -> dict[str, Any]:
    if not runtime.loaded:
        runtime.load()
    if not runtime.loaded:
        raise HTTPException(status_code=503, detail="Model artifacts not loaded yet.")
    try:
        return runtime.score_payload(req.model_dump())
    except Exception as exc:  # noqa: BLE001
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc
