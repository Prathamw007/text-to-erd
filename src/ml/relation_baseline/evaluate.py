"""7-fold Leave-One-Project-Out (LOPO) evaluation for Model 2."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .data_loader import MENDELEY_PROJECT_SPECS, load_mendeley_pairs, save_processed_relation_dataset
from .features import FULL_FEATURES, LOCAL_FEATURES
from .train import MODELS_DIR, PROCESSED_DIR, RF_HYPERPARAMS

TARGET_REGIMES: dict[str, dict[str, str]] = {
    "broad_le_2": {
        "column": "target_reconciled_broad",
        "description": "Primary target: reconciled annotator Target <= 2.0 (Essential + Optional)",
    },
    "strict_lt_1_2": {
        "column": "target_reconciled_strict",
        "description": "Stricter experiment: reconciled annotator Target < 1.2 (Essential only)",
    },
}


def _binary_metrics(y_true: pd.Series, y_pred: object) -> dict[str, object]:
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


def evaluate_regime_lopo(df: pd.DataFrame, regime_name: str, target_col: str) -> dict[str, object]:
    """Run strict 7-fold LOPO evaluation for a single binary target column."""
    projects = sorted(MENDELEY_PROJECT_SPECS.keys())
    per_project_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []

    for test_project in projects:
        train_df = df[df["project"] != test_project]
        test_df = df[df["project"] == test_project].copy()

        y_train = train_df[target_col].astype(int)
        y_test = test_df[target_col].astype(int)

        # 1. Majority-class baseline
        dummy = DummyClassifier(strategy="most_frequent", random_state=42)
        dummy.fit(train_df[LOCAL_FEATURES], y_train)
        dummy_pred = dummy.predict(test_df[LOCAL_FEATURES])
        dummy_m = _binary_metrics(y_test, dummy_pred)

        # 2. RF-Local (21 features)
        rf_local = RandomForestClassifier(**RF_HYPERPARAMS)
        rf_local.fit(train_df[LOCAL_FEATURES], y_train)
        local_pred = rf_local.predict(test_df[LOCAL_FEATURES])
        local_proba = rf_local.predict_proba(test_df[LOCAL_FEATURES])[:, 1]
        local_m = _binary_metrics(y_test, local_pred)

        # 3. RF-Full (33 features)
        rf_full = RandomForestClassifier(**RF_HYPERPARAMS)
        rf_full.fit(train_df[FULL_FEATURES], y_train)
        full_pred = rf_full.predict(test_df[FULL_FEATURES])
        full_proba = rf_full.predict_proba(test_df[FULL_FEATURES])[:, 1]
        full_m = _binary_metrics(y_test, full_pred)

        test_df["target_regime"] = regime_name
        test_df["gold_label"] = y_test.astype(int)
        test_df["dummy_pred"] = dummy_pred.astype(int)
        test_df["rf_local_pred"] = local_pred.astype(int)
        test_df["rf_local_proba"] = local_proba.round(6)
        test_df["rf_full_pred"] = full_pred.astype(int)
        test_df["rf_full_proba"] = full_proba.round(6)
        prediction_frames.append(test_df)

        n_total = int(len(test_df))
        n_pos = int(y_test.sum())
        per_project_rows.append(
            {
                "target_regime": regime_name,
                "project": test_project,
                "n_train": int(len(train_df)),
                "n_test": n_total,
                "n_pos": n_pos,
                "n_neg": n_total - n_pos,
                "pos_rate": round(n_pos / n_total, 4) if n_total else 0.0,
                "dummy_precision": dummy_m["precision"],
                "dummy_recall": dummy_m["recall"],
                "dummy_f1": dummy_m["f1"],
                "rf_local_precision": local_m["precision"],
                "rf_local_recall": local_m["recall"],
                "rf_local_f1": local_m["f1"],
                "rf_local_tn": local_m["tn"],
                "rf_local_fp": local_m["fp"],
                "rf_local_fn": local_m["fn"],
                "rf_local_tp": local_m["tp"],
                "rf_full_precision": full_m["precision"],
                "rf_full_recall": full_m["recall"],
                "rf_full_f1": full_m["f1"],
                "rf_full_tn": full_m["tn"],
                "rf_full_fp": full_m["fp"],
                "rf_full_fn": full_m["fn"],
                "rf_full_tp": full_m["tp"],
            }
        )

    res_df = pd.DataFrame(per_project_rows)
    macro_avg = {
        "dummy_macro_precision": round(float(res_df["dummy_precision"].mean()), 4),
        "dummy_macro_recall": round(float(res_df["dummy_recall"].mean()), 4),
        "dummy_macro_f1": round(float(res_df["dummy_f1"].mean()), 4),
        "rf_local_macro_precision": round(float(res_df["rf_local_precision"].mean()), 4),
        "rf_local_macro_recall": round(float(res_df["rf_local_recall"].mean()), 4),
        "rf_local_macro_f1": round(float(res_df["rf_local_f1"].mean()), 4),
        "rf_full_macro_precision": round(float(res_df["rf_full_precision"].mean()), 4),
        "rf_full_macro_recall": round(float(res_df["rf_full_recall"].mean()), 4),
        "rf_full_macro_f1": round(float(res_df["rf_full_f1"].mean()), 4),
    }

    return {
        "macro_average": macro_avg,
        "per_project": per_project_rows,
        "predictions_df": pd.concat(prediction_frames, ignore_index=True),
    }


def run_all_lopo_evaluations(
    df: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
) -> dict[str, object]:
    """Run 7-fold LOPO evaluation for both broad (<=2.0) and strict (<1.2) targets."""
    all_per_project: list[dict[str, object]] = []
    all_predictions: list[pd.DataFrame] = []
    regimes_report: dict[str, object] = {}

    for regime_name, cfg in TARGET_REGIMES.items():
        res = evaluate_regime_lopo(df, regime_name=regime_name, target_col=cfg["column"])
        regimes_report[regime_name] = {
            "target_column": cfg["column"],
            "description": cfg["description"],
            "macro_average": res["macro_average"],
            "per_project": res["per_project"],
        }
        all_per_project.extend(res["per_project"])
        all_predictions.append(res["predictions_df"])

    report = {
        "evaluation_protocol": "7-fold Leave-One-Project-Out (train on 6, test on 1)",
        "feature_scaling": "none",
        "local_feature_count": len(LOCAL_FEATURES),
        "full_feature_count": len(FULL_FEATURES),
        "rf_hyperparameters": RF_HYPERPARAMS,
        "regimes": regimes_report,
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_per_project).to_csv(models_dir / "lopo_per_project.csv", index=False)

    preds_df = pd.concat(all_predictions, ignore_index=True)
    pred_cols = [
        "target_regime",
        "project",
        "pair_index",
        "name_a",
        "name_b",
        "csv_target",
        "annotator_target_mean",
        "target_reconciled_broad",
        "target_reconciled_strict",
        "gold_label",
        "dummy_pred",
        "rf_local_pred",
        "rf_local_proba",
        "rf_full_pred",
        "rf_full_proba",
        *FULL_FEATURES,
    ]
    preds_df[pred_cols].to_csv(models_dir / "lopo_predictions.csv", index=False)
    (models_dir / "lopo_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    csv_path = PROCESSED_DIR / "all_pairs.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        df, audit = load_mendeley_pairs()
        save_processed_relation_dataset(df, audit, output_dir=PROCESSED_DIR)

    report = run_all_lopo_evaluations(df)
    for regime_name, r in report["regimes"].items():
        print(f"\n=== Regime: {regime_name} ({r['target_column']}) ===")
        print("Macro-average:", r["macro_average"])
        for row in r["per_project"]:
            print(
                f"  {row['project']:14s} | n={row['n_test']:3d} (pos={row['n_pos']:2d}) | "
                f"Local F1={row['rf_local_f1']:.3f} (P={row['rf_local_precision']:.3f}, R={row['rf_local_recall']:.3f}) | "
                f"Full F1={row['rf_full_f1']:.3f} (P={row['rf_full_precision']:.3f}, R={row['rf_full_recall']:.3f})"
            )


if __name__ == "__main__":
    main()
