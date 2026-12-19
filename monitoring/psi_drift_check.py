from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd

from src.config import ARTIFACTS_DIR, DOCS_ASSETS_DIR
from src.features import MODEL_FEATURES

matplotlib.use("Agg")
plt.rcParams.update(
    {
        "figure.facecolor": "#0B0F17",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#E2E8F0",
        "text.color": "#F1F5F9",
        "xtick.color": "#94A3B8",
        "ytick.color": "#94A3B8",
        "grid.color": "#1E293B",
        "grid.linestyle": "--",
        "grid.alpha": 0.6,
        "savefig.facecolor": "#0B0F17",
    }
)

logger = logging.getLogger(__name__)
EPS = 1e-6


def classify_psi(psi_value: float) -> str:
    if psi_value >= 0.20:
        return "CRITICAL_DRIFT_ALERT"
    if psi_value >= 0.10:
        return "MODERATE_DRIFT_WATCH"
    return "STABLE"


def calculate_psi(
    reference: np.ndarray | pd.Series,
    incoming: np.ndarray | pd.Series,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Population Stability Index (PSI) with epsilon smoothing."""
    ref = np.asarray(reference, dtype=np.float64)
    inc = np.asarray(incoming, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    inc = inc[np.isfinite(inc)]

    if ref.size == 0 or inc.size == 0:
        return {"psi": 0.0, "status": "STABLE", "bins": 0}

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))

    if edges.size <= 1:
        # Constant reference feature: compare share equal to constant vs shifted
        ref_const = ref[0]
        ref_eq = float(np.mean(np.isclose(ref, ref_const)))
        inc_eq = float(np.mean(np.isclose(inc, ref_const)))
        p = np.array([ref_eq, 1.0 - ref_eq]) + EPS
        q = np.array([inc_eq, 1.0 - inc_eq]) + EPS
        p = p / p.sum()
        q = q / q.sum()
        psi_val = float(np.sum((q - p) * np.log(q / p)))
        return {"psi": round(psi_val, 5), "status": classify_psi(psi_val), "bins": 2}

    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    inc_counts, _ = np.histogram(inc, bins=edges)

    p = ref_counts.astype(np.float64) / max(ref_counts.sum(), 1)
    q = inc_counts.astype(np.float64) / max(inc_counts.sum(), 1)

    p = np.clip(p, EPS, 1.0)
    q = np.clip(q, EPS, 1.0)
    p = p / p.sum()
    q = q / q.sum()

    psi_val = float(np.sum((q - p) * np.log(q / p)))
    if not np.isfinite(psi_val):
        psi_val = 0.0
    return {"psi": round(psi_val, 5), "status": classify_psi(psi_val), "bins": int(len(edges) - 1)}


def _simulate_drift_population(df: pd.DataFrame) -> pd.DataFrame:
    """Apply realistic economic deterioration + synthetic-identity velocity attack drift."""
    rng = np.random.default_rng(2026)
    drifted = df.copy()
    n = len(drifted)

    drifted["loan_to_income_ratio"] = drifted["loan_to_income_ratio"] * 1.42
    drifted["annuity_to_income_ratio"] = drifted["annuity_to_income_ratio"] * 1.35
    drifted["ext_source_mean"] = np.clip(drifted["ext_source_mean"] - 0.14, 0.01, 0.99)
    drifted["ext_source_min"] = np.clip(drifted["ext_source_min"] - 0.16, 0.01, 0.99)

    attack_mask = rng.random(n) < 0.35
    drifted.loc[attack_mask, "device_apps_24h"] = drifted.loc[attack_mask, "device_apps_24h"] + rng.integers(2, 6, size=int(attack_mask.sum()))
    drifted.loc[attack_mask, "device_apps_7d"] = drifted.loc[attack_mask, "device_apps_7d"] + rng.integers(3, 8, size=int(attack_mask.sum()))
    drifted.loc[attack_mask, "phone_apps_7d"] = drifted.loc[attack_mask, "phone_apps_7d"] + rng.integers(2, 5, size=int(attack_mask.sum()))
    drifted.loc[attack_mask, "hours_since_prev_device_app"] = rng.uniform(0.2, 4.0, size=int(attack_mask.sum()))
    drifted.loc[attack_mask, "synthetic_identity_risk_flag"] = 1.0

    # Re-score with ONNX model if available
    onnx_path = ARTIFACTS_DIR / "champion_model.onnx"
    joblib_path = ARTIFACTS_DIR / "champion_model.joblib"
    if onnx_path.exists() and joblib_path.exists():
        bundle = joblib.load(joblib_path)
        X_imp = bundle["imputer"].transform(drifted[MODEL_FEATURES]).astype(np.float32)
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {sess.get_inputs()[0].name: X_imp})
        probs = np.asarray(ort_out[1], dtype=np.float64)
        drifted["risk_probability"] = probs[:, 1] if probs.ndim == 2 and probs.shape[1] >= 2 else probs.reshape(-1)
    return drifted


def _plot_psi_report(results: list[dict[str, Any]], title: str, out_path: Path) -> None:
    top = results[:14]
    names = [r["feature"] for r in top][::-1]
    vals = [r["psi"] for r in top][::-1]
    colors = [
        "#EF4444" if v >= 0.20 else ("#F59E0B" if v >= 0.10 else "#10B981")
        for v in vals
    ]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.barh(names, vals, color=colors, height=0.68, edgecolor="none")
    ax.axvline(0.10, color="#F59E0B", linestyle="--", linewidth=1.6, label="Moderate Drift (PSI = 0.10)")
    ax.axvline(0.20, color="#EF4444", linestyle="--", linewidth=1.8, label="Critical Drift Alert (PSI = 0.20)")
    ax.set_xlabel("Population Stability Index (PSI)")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x")
    ax.legend(loc="lower right", fontsize=9, facecolor="#0F172A", edgecolor="#334155")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_drift_check(incoming_path: Path | None = None, simulate_drift: bool = False) -> dict[str, Any]:
    DOCS_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    ref_df = pd.read_parquet(ARTIFACTS_DIR / "reference_distribution.parquet")
    inc_path = incoming_path or (ARTIFACTS_DIR / "holdout_predictions.parquet")
    inc_df = pd.read_parquet(inc_path)

    mode = "simulated_drift" if simulate_drift else "holdout_baseline"
    if simulate_drift:
        inc_df = _simulate_drift_population(inc_df)

    features_to_check = ["risk_probability", *MODEL_FEATURES]
    results: list[dict[str, Any]] = []
    for feat in features_to_check:
        if feat in ref_df.columns and feat in inc_df.columns:
            psi_res = calculate_psi(ref_df[feat], inc_df[feat])
            results.append({"feature": feat, **psi_res})

    results.sort(key=lambda r: r["psi"], reverse=True)
    alerts = [r for r in results if r["psi"] > 0.20]

    print(f"\n=== PSI DRIFT CHECK REPORT (mode={mode}) ===")
    print(f"{'FEATURE':<36} {'PSI':>10}  {'STATUS'}")
    print("-" * 72)
    for r in results[:15]:
        print(f"{r['feature']:<36} {r['psi']:>10.5f}  {r['status']}")
    print("-" * 72)
    if alerts:
        print(f"WARNING: {len(alerts)} feature(s) exceeded PSI > 0.20 threshold!")
        for a in alerts:
            print(f"  [ALERT] {a['feature']} PSI={a['psi']:.5f} -> Retraining/review recommended.")
    else:
        print("OK: No features exceeded PSI > 0.20 threshold.")

    chart_path = DOCS_ASSETS_DIR / ("psi_drift_report.png" if simulate_drift else "psi_baseline_report.png")
    _plot_psi_report(
        results,
        f"Population Stability Index (PSI) — {'Simulated Fraud & Macro Drift' if simulate_drift else 'Holdout vs Reference'}",
        chart_path,
    )

    report = {
        "mode": mode,
        "reference_rows": int(len(ref_df)),
        "incoming_rows": int(len(inc_df)),
        "alert_count": len(alerts),
        "alerts": alerts,
        "results": results,
    }
    report_name = "psi_report.json" if simulate_drift else "psi_baseline_report.json"
    (ARTIFACTS_DIR / report_name).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated Population Stability Index (PSI) drift check")
    parser.add_argument("--incoming", type=Path, default=None, help="Path to incoming parquet dataset")
    parser.add_argument("--simulate-drift", action="store_true", help="Simulate macro + synthetic-identity drift")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_drift_check(incoming_path=args.incoming, simulate_drift=args.simulate_drift)


if __name__ == "__main__":
    main()
