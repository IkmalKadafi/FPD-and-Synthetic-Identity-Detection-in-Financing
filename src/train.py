from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import psycopg
import seaborn as sns
import shap
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import ARTIFACTS_DIR, DOCS_ASSETS_DIR, get_settings
from src.cost_threshold import find_optimal_threshold, threshold_loss_curve
from src.features import MODEL_FEATURES
from src.reason_codes import extract_top_reason_codes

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
RANDOM_STATE = 42


def _ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(np.abs(tpr - fpr)))


def _load_features_from_pg() -> pd.DataFrame:
    settings = get_settings()
    cols = ", ".join(["sk_id_curr", "target", "application_ts", *MODEL_FEATURES])
    query = f"SELECT {cols} FROM ml_features ORDER BY application_ts ASC, sk_id_curr ASC;"
    with psycopg.connect(settings.postgres_dsn) as conn:
        df = pd.read_sql_query(query, conn)
    for col in MODEL_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    df["target"] = df["target"].astype(np.int64)
    return df


def _build_models(scale_pos_weight: float) -> dict[str, tuple[str, Any]]:
    return {
        "logistic_regression_baseline": (
            "sklearn",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=1000,
                            C=0.5,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        ),
        "xgboost_fraud": (
            "xgboost",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        XGBClassifier(
                            scale_pos_weight=scale_pos_weight,
                            n_estimators=260,
                            max_depth=4,
                            learning_rate=0.05,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            min_child_weight=5,
                            reg_lambda=2.0,
                            eval_metric="aucpr",
                            tree_method="hist",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        ),
        "lightgbm_fraud": (
            "lightgbm",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        LGBMClassifier(
                            scale_pos_weight=scale_pos_weight,
                            n_estimators=260,
                            max_depth=5,
                            num_leaves=24,
                            learning_rate=0.05,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            min_child_samples=40,
                            reg_lambda=2.0,
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                            verbose=-1,
                        ),
                    ),
                ]
            ),
        ),
    }


def _plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, title: str, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Legit (0)", "Fraud/FPD (1)"],
        yticklabels=["Legit (0)", "Fraud/FPD (1)"],
        ax=ax,
        annot_kws={"size": 12, "weight": "bold"},
    )
    ax.set_xlabel("Predicted Decision")
    ax.set_ylabel("Actual Outcome")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_pr_roc_comparison(
    y_holdout: np.ndarray,
    holdout_probs: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    colors = {
        "logistic_regression_baseline": "#94A3B8",
        "xgboost_fraud": "#38BDF8",
        "lightgbm_fraud": "#10B981",
    }
    labels = {
        "logistic_regression_baseline": "Logistic Regression (Baseline)",
        "xgboost_fraud": "XGBoost (scale_pos_weight)",
        "lightgbm_fraud": "LightGBM (scale_pos_weight)",
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    # PR curve
    baseline_rate = float(np.mean(y_holdout))
    for name, probs in holdout_probs.items():
        precision, recall, _ = precision_recall_curve(y_holdout, probs)
        ap = average_precision_score(y_holdout, probs)
        axes[0].plot(
            recall,
            precision,
            color=colors.get(name, "#F59E0B"),
            linewidth=2.3,
            label=f"{labels.get(name, name)} (PR-AUC={ap:.4f})",
        )
    axes[0].axhline(baseline_rate, color="#EF4444", linestyle=":", linewidth=1.4, label=f"No-Skill ({baseline_rate:.3f})")
    axes[0].set_title("Precision-Recall Curve (Holdout Set)", fontsize=12, fontweight="bold", pad=10)
    axes[0].set_xlabel("Recall (Fraud Caught)")
    axes[0].set_ylabel("Precision")
    axes[0].grid(True)
    axes[0].legend(loc="upper right", fontsize=8.5, facecolor="#0F172A", edgecolor="#334155")

    # ROC curve
    for name, probs in holdout_probs.items():
        fpr, tpr, _ = roc_curve(y_holdout, probs)
        auc = roc_auc_score(y_holdout, probs)
        axes[1].plot(
            fpr,
            tpr,
            color=colors.get(name, "#F59E0B"),
            linewidth=2.3,
            label=f"{labels.get(name, name)} (ROC-AUC={auc:.4f})",
        )
    axes[1].plot([0, 1], [0, 1], color="#475569", linestyle=":", linewidth=1.3, label="Random (0.5000)")
    axes[1].set_title("ROC Curve (Holdout Set)", fontsize=12, fontweight="bold", pad=10)
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].grid(True)
    axes[1].legend(loc="lower right", fontsize=8.5, facecolor="#0F172A", edgecolor="#334155")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_cost_threshold_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fn_cost: float,
    fp_cost: float,
    optimal_t: float,
    review_t: float,
    model_name: str,
    out_path: Path,
) -> None:
    thresholds, losses, f2s = threshold_loss_curve(y_true, y_prob, fn_cost, fp_cost)
    losses_b = losses / 1e9  # IDR Billions for readable axis

    fig, ax1 = plt.subplots(figsize=(9.5, 5.2))
    ax1.plot(thresholds, losses_b, color="#38BDF8", linewidth=2.5, label="Expected Monetary Loss (IDR Bn)")
    ax1.axvline(optimal_t, color="#10B981", linestyle="--", linewidth=2.0, label=f"Optimal Reject Cutoff ({optimal_t:.2f})")
    ax1.axvline(review_t, color="#F59E0B", linestyle="--", linewidth=1.8, label=f"Manual Review Cutoff ({review_t:.2f})")
    ax1.axvline(0.50, color="#EF4444", linestyle=":", linewidth=1.6, label="Naive Default Cutoff (0.50)")
    ax1.set_xlabel("Probability Threshold")
    ax1.set_ylabel("Expected Monetary Loss (IDR Billions)", color="#38BDF8")
    ax1.tick_params(axis="y", labelcolor="#38BDF8")
    ax1.grid(True)

    ax2 = ax1.twinx()
    ax2.plot(thresholds, f2s, color="#A78BFA", linewidth=2.0, alpha=0.9, label="F2-Score (Recall-weighted)")
    ax2.set_ylabel("F2-Score", color="#A78BFA")
    ax2.tick_params(axis="y", labelcolor="#A78BFA")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper right",
        fontsize=8.5,
        facecolor="#0F172A",
        edgecolor="#334155",
    )
    ax1.set_title(
        f"Cost-Sensitive Threshold Optimization — {model_name}\n"
        f"(FN Cost = IDR {fn_cost/1e6:.2f}M | FP Margin Loss = IDR {fp_cost/1e6:.2f}M)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _extract_positive_class_shap(raw_shap: Any) -> tuple[np.ndarray, float]:
    """Normalize SHAP TreeExplainer outputs across XGBoost/LightGBM/SHAP versions."""
    if hasattr(raw_shap, "values"):
        vals = np.asarray(raw_shap.values)
        base = raw_shap.base_values
    else:
        vals = np.asarray(raw_shap)
        base = 0.0

    if isinstance(raw_shap, list) and len(raw_shap) == 2:
        vals = np.asarray(raw_shap[1])
    elif vals.ndim == 3:
        vals = vals[:, :, 1]

    base_arr = np.asarray(base)
    if base_arr.ndim == 2:
        base_val = float(base_arr[0, 1])
    elif base_arr.ndim == 1 and base_arr.size > 0:
        base_val = float(base_arr[0])
    else:
        base_val = float(base_arr) if np.ndim(base_arr) == 0 else 0.0
    return vals, base_val


def _generate_shap_plots(
    pipeline: Pipeline,
    X_holdout: pd.DataFrame,
    y_holdout: np.ndarray,
    holdout_prob: np.ndarray,
    model_name: str,
    summary_path: Path,
    waterfall_path: Path,
) -> list[dict[str, Any]]:
    imputer: SimpleImputer = pipeline.named_steps["imputer"]
    estimator = pipeline.named_steps["model"]
    X_imp = imputer.transform(X_holdout)
    X_imp_df = pd.DataFrame(X_imp, columns=MODEL_FEATURES)

    sample_n = min(1000, len(X_imp_df))
    X_sample = X_imp_df.iloc[:sample_n]

    explainer = shap.TreeExplainer(estimator)
    exp_raw = explainer(X_sample)
    shap_vals, base_val = _extract_positive_class_shap(exp_raw)

    shap_rc = {
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#CBD5E1",
        "text.color": "#0F172A",
        "axes.labelcolor": "#0F172A",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "savefig.facecolor": "#FFFFFF",
    }

    with plt.rc_context(shap_rc):
        # Global SHAP summary plot
        fig = plt.figure(figsize=(10.5, 6.8), facecolor="#FFFFFF")
        shap.summary_plot(shap_vals, X_sample, feature_names=MODEL_FEATURES, max_display=16, show=False)
        plt.title(f"Global SHAP Feature Impact — {model_name}", fontsize=12, fontweight="bold", pad=12, color="#0F172A")
        plt.tight_layout()
        fig.savefig(summary_path, dpi=150, bbox_inches="tight", facecolor="#FFFFFF")
        plt.close(fig)

        # Local SHAP waterfall for highest-risk true fraud case in holdout sample
        sample_y = y_holdout[:sample_n]
        sample_p = holdout_prob[:sample_n]
        fraud_idx = np.where(sample_y == 1)[0]
        case_idx = int(fraud_idx[np.argmax(sample_p[fraud_idx])]) if len(fraud_idx) > 0 else int(np.argmax(sample_p))

        case_shap = shap_vals[case_idx]
        case_feat = X_sample.iloc[case_idx].to_numpy(dtype=np.float64)
        case_prob = float(sample_p[case_idx])
        top_codes = extract_top_reason_codes(case_shap, case_feat, MODEL_FEATURES, top_k=3)

        explanation = shap.Explanation(
            values=case_shap,
            base_values=base_val,
            data=case_feat,
            feature_names=MODEL_FEATURES,
        )
        fig_w = plt.figure(figsize=(10.0, 5.8), facecolor="#FFFFFF")
        shap.plots.waterfall(explanation, max_display=12, show=False)
        plt.title(
            f"Local SHAP Explanation — High-Risk Fraud Case (p={case_prob:.3f})",
            fontsize=11.5,
            fontweight="bold",
            pad=14,
            color="#0F172A",
        )
        plt.tight_layout()
        fig_w.savefig(waterfall_path, dpi=150, bbox_inches="tight", facecolor="#FFFFFF")
        plt.close(fig_w)

    return top_codes


def run_training() -> dict[str, Any]:
    settings = get_settings()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading ml_features from PostgreSQL...")
    df = _load_features_from_pg()
    logger.info("Loaded %d rows (%d positive, %.2f%% rate)", len(df), int(df["target"].sum()), df["target"].mean() * 100)

    # Strict temporal split (80% train/CV, 20% out-of-time holdout)
    split_idx = int(len(df) * 0.80)
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    holdout_df = df.iloc[split_idx:].reset_index(drop=True)

    X_train = train_df[MODEL_FEATURES]
    y_train = train_df["target"].to_numpy(dtype=np.int64)
    X_holdout = holdout_df[MODEL_FEATURES]
    y_holdout = holdout_df["target"].to_numpy(dtype=np.int64)

    n_pos = max(int(y_train.sum()), 1)
    n_neg = int(len(y_train) - n_pos)
    scale_pos_weight = float(n_neg / n_pos)
    logger.info(
        "Temporal split: train=%d (pos=%d, %.2f%%) holdout=%d (pos=%d, %.2f%%) scale_pos_weight=%.2f",
        len(train_df),
        n_pos,
        y_train.mean() * 100,
        len(holdout_df),
        int(y_holdout.sum()),
        y_holdout.mean() * 100,
        scale_pos_weight,
    )

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    models = _build_models(scale_pos_weight)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    comparison: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    holdout_probs_map: dict[str, np.ndarray] = {}
    oof_probs_map: dict[str, np.ndarray] = {}
    threshold_results: dict[str, Any] = {}

    for model_name, (family, pipeline) in models.items():
        logger.info("Training %s (5-fold StratifiedKFold)...", model_name)
        oof_probs = np.zeros(len(train_df), dtype=np.float64)
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train), start=1):
            fold_pipe = _build_models(scale_pos_weight)[model_name][1]
            fold_pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            oof_probs[va_idx] = fold_pipe.predict_proba(X_train.iloc[va_idx])[:, 1]
            logger.debug("  %s fold %d PR-AUC=%.4f", model_name, fold, average_precision_score(y_train[va_idx], oof_probs[va_idx]))

        # Fit final pipeline on full training period
        pipeline.fit(X_train, y_train)
        holdout_prob = pipeline.predict_proba(X_holdout)[:, 1]

        # Threshold tuned strictly on OOF predictions (no holdout leakage!)
        oof_thresh = find_optimal_threshold(
            y_true=y_train,
            y_prob=oof_probs,
            fn_cost=settings.fn_cost_idr,
            fp_cost=settings.fp_cost_idr,
        )
        holdout_pred_opt = (holdout_prob >= oof_thresh.reject_threshold).astype(np.int64)
        holdout_eval_at_opt = find_optimal_threshold(
            y_true=y_holdout,
            y_prob=holdout_prob,
            fn_cost=settings.fn_cost_idr,
            fp_cost=settings.fp_cost_idr,
            grid_min=oof_thresh.reject_threshold,
            grid_max=oof_thresh.reject_threshold,
            grid_step=0.01,
        )

        cv_pr_auc = float(average_precision_score(y_train, oof_probs))
        cv_roc_auc = float(roc_auc_score(y_train, oof_probs))
        ho_pr_auc = float(average_precision_score(y_holdout, holdout_prob))
        ho_roc_auc = float(roc_auc_score(y_holdout, holdout_prob))
        ho_ks = _ks_statistic(y_holdout, holdout_prob)

        cm_path = ARTIFACTS_DIR / f"cm_{model_name}.png"
        _plot_confusion_matrix(
            y_holdout,
            holdout_pred_opt,
            f"Confusion Matrix — {model_name}\n(Reject Cutoff={oof_thresh.reject_threshold:.2f})",
            cm_path,
        )

        with mlflow.start_run(run_name=model_name):
            mlflow.log_params(
                {
                    "model_name": model_name,
                    "family": family,
                    "n_features": len(MODEL_FEATURES),
                    "train_rows": len(train_df),
                    "holdout_rows": len(holdout_df),
                    "scale_pos_weight": round(scale_pos_weight, 4),
                    "fn_cost_idr": settings.fn_cost_idr,
                    "fp_cost_idr": settings.fp_cost_idr,
                }
            )
            mlflow.log_metrics(
                {
                    "cv_pr_auc": cv_pr_auc,
                    "cv_roc_auc": cv_roc_auc,
                    "holdout_pr_auc": ho_pr_auc,
                    "holdout_roc_auc": ho_roc_auc,
                    "holdout_ks": ho_ks,
                    "optimal_threshold": oof_thresh.reject_threshold,
                    "review_threshold": oof_thresh.review_threshold,
                    "holdout_f2_score": holdout_eval_at_opt.f2_score,
                    "holdout_precision": holdout_eval_at_opt.precision,
                    "holdout_recall": holdout_eval_at_opt.recall,
                    "holdout_expected_loss_idr": holdout_eval_at_opt.min_expected_loss_idr,
                    "holdout_loss_at_05_idr": holdout_eval_at_opt.loss_at_05_idr,
                    "holdout_savings_vs_05_idr": holdout_eval_at_opt.savings_vs_05_idr,
                    "holdout_savings_pct": holdout_eval_at_opt.savings_pct,
                }
            )
            mlflow.log_artifact(str(cm_path), artifact_path="plots")

        row = {
            "model_name": model_name,
            "family": family,
            "cv_pr_auc": round(cv_pr_auc, 5),
            "cv_roc_auc": round(cv_roc_auc, 5),
            "holdout_pr_auc": round(ho_pr_auc, 5),
            "holdout_roc_auc": round(ho_roc_auc, 5),
            "holdout_ks": round(ho_ks, 5),
            "optimal_threshold": oof_thresh.reject_threshold,
            "review_threshold": oof_thresh.review_threshold,
            "holdout_f2_score": round(holdout_eval_at_opt.f2_score, 5),
            "holdout_precision": round(holdout_eval_at_opt.precision, 5),
            "holdout_recall": round(holdout_eval_at_opt.recall, 5),
            "holdout_expected_loss_idr": round(holdout_eval_at_opt.min_expected_loss_idr, 2),
            "holdout_loss_at_05_idr": round(holdout_eval_at_opt.loss_at_05_idr, 2),
            "holdout_savings_vs_05_idr": round(holdout_eval_at_opt.savings_vs_05_idr, 2),
            "holdout_savings_pct": round(holdout_eval_at_opt.savings_pct, 2),
            "confusion_matrix": {
                "tp": holdout_eval_at_opt.true_positives,
                "fp": holdout_eval_at_opt.false_positives,
                "fn": holdout_eval_at_opt.false_negatives,
                "tn": holdout_eval_at_opt.true_negatives,
            },
        }
        comparison.append(row)
        fitted_pipelines[model_name] = pipeline
        holdout_probs_map[model_name] = holdout_prob
        oof_probs_map[model_name] = oof_probs
        threshold_results[model_name] = oof_thresh

        logger.info(
            "DONE %s -> CV PR-AUC=%.4f | HO PR-AUC=%.4f | HO ROC-AUC=%.4f | F2=%.4f | Savings=%.1f%%",
            model_name,
            cv_pr_auc,
            ho_pr_auc,
            ho_roc_auc,
            holdout_eval_at_opt.f2_score,
            holdout_eval_at_opt.savings_pct,
        )

    # Select champion tree model by highest CV PR-AUC (verified against holdout)
    tree_candidates = [r for r in comparison if r["family"] in ("xgboost", "lightgbm")]
    champion_row = max(tree_candidates, key=lambda r: r["cv_pr_auc"])
    champion_name = champion_row["model_name"]
    champion_family = champion_row["family"]
    champion_pipe = fitted_pipelines[champion_name]
    champion_thresh = threshold_results[champion_name]

    pr_roc_path = DOCS_ASSETS_DIR / "pr_roc_comparison.png"
    cost_path = DOCS_ASSETS_DIR / "cost_threshold_curve.png"
    shap_summary_path = DOCS_ASSETS_DIR / "shap_summary.png"
    shap_waterfall_path = DOCS_ASSETS_DIR / "shap_waterfall_fraud.png"

    _plot_pr_roc_comparison(y_holdout, holdout_probs_map, pr_roc_path)
    _plot_cost_threshold_curve(
        y_true=y_holdout,
        y_prob=holdout_probs_map[champion_name],
        fn_cost=settings.fn_cost_idr,
        fp_cost=settings.fp_cost_idr,
        optimal_t=champion_thresh.reject_threshold,
        review_t=champion_thresh.review_threshold,
        model_name=champion_name,
        out_path=cost_path,
    )
    sample_reason_codes = _generate_shap_plots(
        pipeline=champion_pipe,
        X_holdout=X_holdout,
        y_holdout=y_holdout,
        holdout_prob=holdout_probs_map[champion_name],
        model_name=champion_name,
        summary_path=shap_summary_path,
        waterfall_path=shap_waterfall_path,
    )

    # Log champion plots + model to MLflow
    with mlflow.start_run(run_name=f"champion_{champion_name}"):
        mlflow.log_params({"champion_model": champion_name, "family": champion_family})
        mlflow.log_metrics(
            {
                "champion_holdout_pr_auc": champion_row["holdout_pr_auc"],
                "champion_holdout_roc_auc": champion_row["holdout_roc_auc"],
                "champion_holdout_f2": champion_row["holdout_f2_score"],
                "champion_savings_pct": champion_row["holdout_savings_pct"],
            }
        )
        for p in (pr_roc_path, cost_path, shap_summary_path, shap_waterfall_path):
            mlflow.log_artifact(str(p), artifact_path="champion_plots")

    # Persist champion artifacts
    imputer: SimpleImputer = champion_pipe.named_steps["imputer"]
    estimator = champion_pipe.named_steps["model"]
    medians = {
        feat: float(val) if np.isfinite(val) else 0.0
        for feat, val in zip(MODEL_FEATURES, imputer.statistics_, strict=True)
    }

    joblib.dump(
        {
            "model_name": champion_name,
            "family": champion_family,
            "feature_names": MODEL_FEATURES,
            "imputer": imputer,
            "model": estimator,
            "medians": medians,
        },
        ARTIFACTS_DIR / "champion_model.joblib",
    )

    # Reference & holdout parquets for PSI drift monitoring and notebooks
    ref_df = X_train.copy()
    ref_df["target"] = y_train
    ref_df["risk_probability"] = oof_probs_map[champion_name]
    ref_df.to_parquet(ARTIFACTS_DIR / "reference_distribution.parquet", index=False)

    ho_df = X_holdout.copy()
    ho_df["sk_id_curr"] = holdout_df["sk_id_curr"].to_numpy()
    ho_df["target"] = y_holdout
    ho_df["risk_probability"] = holdout_probs_map[champion_name]
    for m_name, m_prob in holdout_probs_map.items():
        ho_df[f"prob_{m_name}"] = m_prob
    ho_df.to_parquet(ARTIFACTS_DIR / "holdout_predictions.parquet", index=False)

    metadata: dict[str, Any] = {
        "model_name": champion_name,
        "family": champion_family,
        "feature_names": MODEL_FEATURES,
        "feature_medians": medians,
        "reject_threshold": champion_thresh.reject_threshold,
        "review_threshold": champion_thresh.review_threshold,
        "fn_cost_idr": settings.fn_cost_idr,
        "fp_cost_idr": settings.fp_cost_idr,
        "loss_given_default": settings.loss_given_default,
        "train_rows": int(len(train_df)),
        "holdout_rows": int(len(holdout_df)),
        "default_rate": round(float(df["target"].mean()), 5),
        "champion_metrics": champion_row,
        "model_comparison": comparison,
        "sample_high_risk_reason_codes": sample_reason_codes,
    }
    (ARTIFACTS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved champion model, metadata.json, parquets, and plots. Champion=%s", champion_name)
    return metadata


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    result = run_training()
    print(f"TRAIN_OK: champion={result['model_name']} metrics={result['champion_metrics']}")
