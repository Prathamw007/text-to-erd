"""9-fold Leave-One-Project-Out (LOPO) evaluation for the entity baseline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .feature_extraction import FEATURE_COLUMNS
from .preprocessing import PROJECT_SPECS
from .train import MODELS_DIR, PROCESSED_DIR, RF_HYPERPARAMS, build_candidate_dataset


def _compute_metrics(y_true: pd.Series, y_pred: pd.Series | object) -> dict[str, object]:
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    return {
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def run_lopo_evaluation(
    df: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
) -> dict[str, object]:
    """Run 9-fold Leave-One-Project-Out evaluation (separate from all-project training)."""
    per_project_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    projects = sorted(PROJECT_SPECS.keys())

    for test_project in projects:
        train_df = df[df["project"] != test_project]
        test_df = df[df["project"] == test_project].copy()

        X_train = train_df[FEATURE_COLUMNS]
        y_train = train_df["target"].astype(int)
        X_test = test_df[FEATURE_COLUMNS]
        y_test = test_df["target"].astype(int)

        rf = RandomForestClassifier(**RF_HYPERPARAMS)
        rf.fit(X_train, y_train)
        rf_pred = rf.predict(X_test)
        rf_proba = rf.predict_proba(X_test)[:, 1]
        rf_metrics = _compute_metrics(y_test, rf_pred)

        test_df["predicted_label"] = rf_pred.astype(int)
        test_df["pred_proba"] = rf_proba.round(6)
        prediction_frames.append(test_df)

        dummy = DummyClassifier(strategy="most_frequent", random_state=42)
        dummy.fit(X_train, y_train)
        dummy_pred = dummy.predict(X_test)
        dummy_metrics = _compute_metrics(y_test, dummy_pred)

        n_pos = int(y_test.sum())
        n_total = int(len(y_test))
        per_project_rows.append(
            {
                "project": test_project,
                "n_train": int(len(train_df)),
                "n_test": n_total,
                "n_pos": n_pos,
                "n_neg": n_total - n_pos,
                "pos_rate": round(n_pos / n_total, 4) if n_total else 0.0,
                "rf_precision": rf_metrics["precision"],
                "rf_recall": rf_metrics["recall"],
                "rf_f1": rf_metrics["f1"],
                "rf_tn": rf_metrics["tn"],
                "rf_fp": rf_metrics["fp"],
                "rf_fn": rf_metrics["fn"],
                "rf_tp": rf_metrics["tp"],
                "majority_precision": dummy_metrics["precision"],
                "majority_recall": dummy_metrics["recall"],
                "majority_f1": dummy_metrics["f1"],
            }
        )

    res_df = pd.DataFrame(per_project_rows)
    macro_summary = {
        "rf_macro_precision": round(float(res_df["rf_precision"].mean()), 4),
        "rf_macro_recall": round(float(res_df["rf_recall"].mean()), 4),
        "rf_macro_f1": round(float(res_df["rf_f1"].mean()), 4),
        "majority_macro_precision": round(float(res_df["majority_precision"].mean()), 4),
        "majority_macro_recall": round(float(res_df["majority_recall"].mean()), 4),
        "majority_macro_f1": round(float(res_df["majority_f1"].mean()), 4),
    }

    report = {
        "evaluation_protocol": "9-fold Leave-One-Project-Out (train on 8, test on 1)",
        "feature_columns": FEATURE_COLUMNS,
        "feature_scaling": "none",
        "rf_hyperparameters": RF_HYPERPARAMS,
        "macro_average": macro_summary,
        "per_project": per_project_rows,
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(models_dir / "lopo_per_project.csv", index=False)
    all_preds_df = pd.concat(prediction_frames, ignore_index=True)
    pred_cols = [
        "project",
        "source_file",
        "normalized_phrase",
        "original_word",
        "target",
        "predicted_label",
        "pred_proba",
        "label_match_type",
        "matched_gold_term",
        *FEATURE_COLUMNS,
        "first_story_index",
        "first_start_char",
        "first_end_char",
        "occurrences_json",
    ]
    all_preds_df[pred_cols].to_csv(models_dir / "lopo_predictions.csv", index=False)
    (models_dir / "lopo_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    csv_path = PROCESSED_DIR / "all_candidates.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        df, _ = build_candidate_dataset()

    report = run_lopo_evaluation(df)
    print("Macro-average LOPO results:", report["macro_average"])
    for row in report["per_project"]:
        print(
            f"  {row['project']:14s} | n={row['n_test']:3d} (pos={row['n_pos']:2d}) | "
            f"RF P={row['rf_precision']:.3f} R={row['rf_recall']:.3f} F1={row['rf_f1']:.3f} | "
            f"CM=[TN={row['rf_tn']}, FP={row['rf_fp']}, FN={row['rf_fn']}, TP={row['rf_tp']}]"
        )


if __name__ == "__main__":
    main()
