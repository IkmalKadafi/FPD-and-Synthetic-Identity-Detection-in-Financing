from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from onnxmltools.convert import convert_lightgbm, convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType

from src.config import ARTIFACTS_DIR
from src.features import MODEL_FEATURES

logger = logging.getLogger(__name__)


def _extract_positive_proba(ort_outputs: list[np.ndarray]) -> np.ndarray:
    probs = np.asarray(ort_outputs[1], dtype=np.float64)
    if probs.ndim == 2 and probs.shape[1] >= 2:
        return probs[:, 1]
    return probs.reshape(-1)


def export_champion_to_onnx() -> dict[str, Any]:
    bundle = joblib.load(ARTIFACTS_DIR / "champion_model.joblib")
    model_name: str = bundle["model_name"]
    family: str = bundle["family"]
    imputer = bundle["imputer"]
    model = bundle["model"]
    feature_names: list[str] = bundle["feature_names"]

    n_features = len(feature_names)
    initial_type = [("float_input", FloatTensorType([None, n_features]))]

    if family == "lightgbm":
        onnx_model = convert_lightgbm(
            model,
            initial_types=initial_type,
            target_opset=15,
            zipmap=False,
        )
    elif family == "xgboost":
        # XGBoost ONNX converter expects numeric feature names f0..fN
        booster = model.get_booster()
        original_names = booster.feature_names
        booster.feature_names = [f"f{i}" for i in range(n_features)]
        try:
            onnx_model = convert_xgboost(
                model,
                initial_types=initial_type,
                target_opset=15,
            )
        finally:
            booster.feature_names = original_names
    else:
        raise ValueError(f"Unsupported ONNX export family: {family}")

    onnx_path = ARTIFACTS_DIR / "champion_model.onnx"
    with onnx_path.open("wb") as fh:
        fh.write(onnx_model.SerializeToString())

    # Parity verification against native model on 500 holdout rows
    ho_df = pd.read_parquet(ARTIFACTS_DIR / "holdout_predictions.parquet")
    sample_df = ho_df[MODEL_FEATURES].iloc[:500]
    X_imp = imputer.transform(sample_df).astype(np.float32)

    native_probs = model.predict_proba(X_imp)[:, 1].astype(np.float64)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_out = session.run(None, {input_name: X_imp})
    onnx_probs = _extract_positive_proba(ort_out)

    abs_diff = np.abs(native_probs - onnx_probs)
    max_diff = float(np.max(abs_diff))
    mean_diff = float(np.mean(abs_diff))

    if max_diff >= 1e-4:
        raise RuntimeError(f"ONNX parity check FAILED: max_abs_diff={max_diff:.6e} >= 1e-4")

    report = {
        "model_name": model_name,
        "family": family,
        "onnx_path": str(onnx_path.name),
        "samples_checked": int(len(sample_df)),
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "parity_passed": True,
    }
    (ARTIFACTS_DIR / "onnx_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("ONNX export verified: %s", report)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    res = export_champion_to_onnx()
    print(f"ONNX_OK: {res}")
