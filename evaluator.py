"""Module 10: Model Evaluation and Performance Analysis."""

import time
from typing import Any, Callable, Dict, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


class ModelEvaluator:
    """Computes classification metrics, confusion matrix, FPR, and inference latency."""

    @staticmethod
    def evaluate(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        latency_ms: float = 0.0,
    ) -> Dict[str, Any]:
        avg_mode = "binary" if len(np.unique(y_true)) <= 2 else "weighted"
        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, average=avg_mode, zero_division=0))
        rec = float(recall_score(y_true, y_pred, average=avg_mode, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, average=avg_mode, zero_division=0))
        cm = confusion_matrix(y_true, y_pred)

        # False Positive Rate (for binary: FP / (FP + TN))
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        else:
            fp_total = cm.sum(axis=0) - np.diag(cm)
            tn_total = cm.sum() - (cm.sum(axis=1) + cm.sum(axis=0) - np.diag(cm))
            denom = fp_total + tn_total
            fpr = float(np.mean(np.where(denom > 0, fp_total / denom, 0.0)))

        return {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "fpr": round(fpr, 4),
            "latency_ms_per_sample": round(latency_ms, 4),
            "confusion_matrix": cm.tolist(),
        }

    @staticmethod
    def measure_inference(
        predict_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
        X: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        start = time.perf_counter()
        preds, confs = predict_fn(X)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        per_sample_ms = elapsed_ms / max(1, len(X))
        return preds, confs, per_sample_ms
