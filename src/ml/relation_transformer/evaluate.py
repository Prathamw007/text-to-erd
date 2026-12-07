"""Multi-class relation & cardinality evaluation metrics for Model 2."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .data_preparation import REL_LABEL_LIST


def compute_relation_metrics(
    predictions: np.ndarray,
    label_ids: np.ndarray,
    label_list: list[str] | None = None,
) -> dict[str, object]:
    """Compute Macro-F1, accuracy, per-class P/R/F1, and confusion matrix."""
    active_labels = label_list if label_list is not None else REL_LABEL_LIST
    pred_arr = np.asarray(predictions)
    if pred_arr.ndim == 2:
        pred_ids = np.argmax(pred_arr, axis=-1)
    else:
        pred_ids = pred_arr
    labels_arr = np.asarray(label_ids)

    labels_idx = list(range(len(active_labels)))
    prec, rec, f1, support = precision_recall_fscore_support(
        labels_arr, pred_ids, labels=labels_idx, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        labels_arr, pred_ids, labels=labels_idx, average="macro", zero_division=0
    )
    acc = accuracy_score(labels_arr, pred_ids)
    cm = confusion_matrix(labels_arr, pred_ids, labels=labels_idx)

    per_class = {
        lbl: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i]),
        }
        for i, lbl in enumerate(active_labels)
    }

    return {
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }
