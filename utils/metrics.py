"""Evaluation metrics and model performance benchmarking utilities."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: Optional[np.ndarray],
    class_names: List[str],
) -> Dict[str, Any]:
    """Compute standard supervised classification metrics from real predictions."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec_macro = float(
        precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
    )
    rec_macro = float(
        recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
    )
    f1_macro = float(
        f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
    )
    prec_weighted = float(
        precision_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
    )
    rec_weighted = float(
        recall_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
    )
    f1_weighted = float(
        f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
    )

    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    report = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    roc_auc: Optional[float] = None
    if y_prob is not None and len(np.unique(y_true_arr)) > 1:
        try:
            y_prob_arr = np.asarray(y_prob, dtype=float)
            if len(class_names) == 2:
                pos_scores = (
                    y_prob_arr[:, 1]
                    if y_prob_arr.ndim == 2 and y_prob_arr.shape[1] >= 2
                    else y_prob_arr.ravel()
                )
                roc_auc = float(roc_auc_score(y_true_arr, pos_scores))
            else:
                roc_auc = float(
                    roc_auc_score(
                        y_true_arr,
                        y_prob_arr,
                        multi_class="ovr",
                        average="macro",
                        labels=labels,
                    )
                )
        except Exception:
            roc_auc = None

    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "precision_weighted": round(prec_weighted, 4),
        "recall_weighted": round(rec_weighted, 4),
        "f1_weighted": round(f1_weighted, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "num_samples": int(len(y_true_arr)),
        "class_names": list(class_names),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def benchmark_keras_latency(
    model: Any,
    input_shape: tuple,
    warmup_runs: int = 5,
    timed_runs: int = 30,
) -> Dict[str, float]:
    """Measure single-frame inference latency (ms) and effective FPS."""
    dummy = np.zeros((1, *input_shape), dtype=np.float32)
    for _ in range(warmup_runs):
        _ = model(dummy, training=False)

    latencies_ms: List[float] = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        _ = model(dummy, training=False)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    mean_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    return {
        "mean_latency_ms": round(mean_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
        "estimated_fps": round(fps, 2),
    }


def load_model_metadata(metadata_path: Path) -> Dict[str, Any]:
    """Load saved model metadata JSON safely."""
    if not metadata_path.is_file():
        return {}
    try:
        with metadata_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def save_model_metadata(metadata_path: Path, data: Dict[str, Any]) -> None:
    """Persist model metadata JSON safely."""
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
