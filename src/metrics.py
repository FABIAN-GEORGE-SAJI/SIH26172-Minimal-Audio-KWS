"""Standardized Phase 3 Metrics Suite: Geometry, Neighborhood Preservation, and Separation."""

from typing import Dict, Union
import numpy as np
from sklearn.manifold import trustworthiness
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors


def compute_geometry_metrics(
    Z_compressed: np.ndarray,
    X_anchor: np.ndarray,
    knn_anchor: np.ndarray,
    y_eval: np.ndarray,
    k: int = 15,
) -> Dict[str, float]:
    """Compute Neighborhood Preservation and Classifier-Free Wake Separation on locked eval subset."""
    N = len(Z_compressed)

    # 1. k-NN overlap
    knn = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=1)
    knn.fit(Z_compressed)
    knn_comp = knn.kneighbors(return_distance=False)

    overlaps = []
    for i in range(N):
        set_true = set(knn_anchor[i])
        set_comp = set(knn_comp[i])
        overlaps.append(len(set_true & set_comp) / k)
    knn_overlap = float(np.mean(overlaps))

    # 2. Trustworthiness and Continuity
    t_score = float(trustworthiness(X_anchor, Z_compressed, n_neighbors=k))
    c_score = float(trustworthiness(Z_compressed, X_anchor, n_neighbors=k))

    # 3. Silhouette Score (wake vs. non-wake)
    # Check if representation has zero variance
    if np.all(np.var(Z_compressed, axis=0) < 1e-8):
        sil = 0.0
    else:
        try:
            sil = float(silhouette_score(Z_compressed, y_eval, metric="euclidean"))
        except Exception:
            sil = 0.0

    # 4. Fisher Discriminant Ratio (FDR)
    wake_mask = (y_eval == 1)
    if np.sum(wake_mask) > 1 and np.sum(~wake_mask) > 1:
        mu_1 = np.mean(Z_compressed[wake_mask], axis=0)
        var_1 = np.var(Z_compressed[wake_mask], axis=0)
        mu_0 = np.mean(Z_compressed[~wake_mask], axis=0)
        var_0 = np.var(Z_compressed[~wake_mask], axis=0)
        denom = var_1 + var_0 + 1e-8
        fdr = float(np.mean((mu_1 - mu_0) ** 2 / denom))
    else:
        fdr = 0.0

    return {
        "knn15_overlap": knn_overlap,
        "trustworthiness_k15": t_score,
        "continuity_k15": c_score,
        "silhouette_wake": sil,
        "fisher_ratio": fdr,
    }


def calibrate_and_evaluate_scores(
    y_val: np.ndarray,
    scores_val: np.ndarray,
    sub_val: np.ndarray,
    y_test: np.ndarray,
    scores_test: np.ndarray,
    sub_test: np.ndarray,
) -> Dict[str, float]:
    """Calibrate FAR operating thresholds strictly on val (1.0% and 0.5%) and evaluate on test."""
    test_roc_auc = float(roc_auc_score(y_test, scores_test))
    test_pr_auc = float(average_precision_score(y_test, scores_test))

    # Calibrate on val
    fpr_val_curve, tpr_val_curve, thresh_val_curve = roc_curve(y_val, scores_val)

    # 1.0% FAR threshold
    idx_1pct = np.where(fpr_val_curve <= 0.010)[0]
    thresh_1pct = thresh_val_curve[idx_1pct[-1]] if len(idx_1pct) > 0 else 1.0

    # 0.5% FAR threshold
    idx_05pct = np.where(fpr_val_curve <= 0.005)[0]
    thresh_05pct = thresh_val_curve[idx_05pct[-1]] if len(idx_05pct) > 0 else 1.0

    # Apply to test
    pred_test_1pct = (scores_test >= thresh_1pct).astype(int)
    pred_test_05pct = (scores_test >= thresh_05pct).astype(int)

    n_wake_test = np.sum(y_test == 1)
    n_non_wake_test = np.sum(y_test == 0)

    val_calib_tpr_1pct = float(np.sum((pred_test_1pct == 1) & (y_test == 1)) / n_wake_test)
    obs_test_far_1pct = float(np.sum((pred_test_1pct == 1) & (y_test == 0)) / n_non_wake_test)

    val_calib_tpr_05pct = float(np.sum((pred_test_05pct == 1) & (y_test == 1)) / n_wake_test)
    obs_test_far_05pct = float(np.sum((pred_test_05pct == 1) & (y_test == 0)) / n_non_wake_test)

    # Hard-negative FPR on test at val-calibrated 1% FAR
    hard_mask = (sub_test == "hard_negative") & (y_test == 0)
    n_hard = np.sum(hard_mask)
    hard_neg_fpr_1pct = float(np.sum((pred_test_1pct == 1) & hard_mask) / n_hard) if n_hard > 0 else 0.0

    return {
        "test_roc_auc": test_roc_auc,
        "test_pr_auc": test_pr_auc,
        "val_calib_tpr_1pct_far": val_calib_tpr_1pct,
        "obs_test_far_1pct": obs_test_far_1pct,
        "val_calib_tpr_05pct_far": val_calib_tpr_05pct,
        "obs_test_far_05pct": obs_test_far_05pct,
        "hard_neg_fpr_1pct": hard_neg_fpr_1pct,
    }
