from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import fbeta_score, precision_score, recall_score


@dataclass(frozen=True)
class ThresholdResult:
    reject_threshold: float
    review_threshold: float
    min_expected_loss_idr: float
    loss_at_05_idr: float
    savings_vs_05_idr: float
    savings_pct: float
    precision: float
    recall: float
    f2_score: float
    false_negatives: int
    false_positives: int
    true_positives: int
    true_negatives: int


def compute_expected_loss(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    fn_cost: float,
    fp_cost: float,
) -> tuple[float, int, int, int, int]:
    y_pred = (y_prob >= threshold).astype(np.int64)
    y_t = y_true.astype(np.int64)
    tp = int(np.sum((y_pred == 1) & (y_t == 1)))
    fp = int(np.sum((y_pred == 1) & (y_t == 0)))
    fn = int(np.sum((y_pred == 0) & (y_t == 1)))
    tn = int(np.sum((y_pred == 0) & (y_t == 0)))
    loss = float(fn * fn_cost + fp * fp_cost)
    return loss, tp, fp, fn, tn


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fn_cost: float,
    fp_cost: float,
    grid_min: float = 0.05,
    grid_max: float = 0.95,
    grid_step: float = 0.01,
) -> ThresholdResult:
    """Sweep probability thresholds to minimize Expected Monetary Loss.

    Assigns a lower manual-review threshold below the optimal reject cutoff so
    borderline applications are routed to Credit Analysts instead of auto-rejected.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)

    thresholds = np.round(np.arange(grid_min, grid_max + grid_step / 2, grid_step), 4)
    best_t = 0.50
    best_loss = float("inf")
    best_counts = (0, 0, 0, 0)

    for t in thresholds:
        loss, tp, fp, fn, tn = compute_expected_loss(y_true_arr, y_prob_arr, float(t), fn_cost, fp_cost)
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)
            best_counts = (tp, fp, fn, tn)

    loss_05, *_ = compute_expected_loss(y_true_arr, y_prob_arr, 0.50, fn_cost, fp_cost)
    savings = loss_05 - best_loss
    savings_pct = (savings / loss_05 * 100.0) if loss_05 > 0 else 0.0

    y_pred_best = (y_prob_arr >= best_t).astype(np.int64)
    prec = float(precision_score(y_true_arr, y_pred_best, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred_best, zero_division=0))
    f2 = float(fbeta_score(y_true_arr, y_pred_best, beta=2.0, zero_division=0))

    # Manual review band sits strictly inside (0, reject_threshold)
    review_t = round(max(0.05, min(best_t - 0.01, best_t * 0.62)), 4)

    tp, fp, fn, tn = best_counts
    return ThresholdResult(
        reject_threshold=round(best_t, 4),
        review_threshold=review_t,
        min_expected_loss_idr=best_loss,
        loss_at_05_idr=loss_05,
        savings_vs_05_idr=savings,
        savings_pct=savings_pct,
        precision=prec,
        recall=rec,
        f2_score=f2,
        false_negatives=fn,
        false_positives=fp,
        true_positives=tp,
        true_negatives=tn,
    )


def threshold_loss_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fn_cost: float,
    fp_cost: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 4)
    losses = []
    f2_scores = []
    for t in thresholds:
        loss, *_ = compute_expected_loss(y_true_arr, y_prob_arr, float(t), fn_cost, fp_cost)
        losses.append(loss)
        y_pred = (y_prob_arr >= t).astype(np.int64)
        f2_scores.append(fbeta_score(y_true_arr, y_pred, beta=2.0, zero_division=0))
    return thresholds, np.asarray(losses, dtype=np.float64), np.asarray(f2_scores, dtype=np.float64)
