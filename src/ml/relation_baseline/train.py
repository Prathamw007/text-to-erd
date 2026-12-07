"""Build processed Mendeley pair dataset and train final all-7-project RF models."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .data_loader import load_mendeley_pairs, save_processed_relation_dataset
from .features import FEATURE_SETS, FULL_FEATURES, LOCAL_FEATURES

PROCESSED_DIR = Path("data/processed/relation_pairs")
MODELS_DIR = Path("models/relation_baseline")
PRIMARY_TARGET_COL = "target_reconciled_broad"

RF_HYPERPARAMS: dict[str, object] = {
    "n_estimators": 200,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": -1,
}


def train_final_relation_models(
    df: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
    target_col: str = PRIMARY_TARGET_COL,
) -> dict[str, object]:
    """Train final all-7-project RF-Local (21) and RF-Full (33) models."""
    y = df[target_col].astype(int)
    models_dir.mkdir(parents=True, exist_ok=True)

    importances_by_set: dict[str, dict[str, float]] = {}
    for set_name, cols in FEATURE_SETS.items():
        X = df[cols]
        clf = RandomForestClassifier(**RF_HYPERPARAMS)
        clf.fit(X, y)
        joblib.dump(clf, models_dir / f"rf_relation_{set_name}.joblib")
        importances_by_set[set_name] = {
            col: round(float(imp), 6)
            for col, imp in sorted(
                zip(cols, clf.feature_importances_),
                key=lambda pair: pair[1],
                reverse=True,
            )
        }

    metadata: dict[str, object] = {
        "model_type": "RandomForestClassifier",
        "task": "Project-level binary relationship existence (no cardinality).",
        "note": (
            "Trained on all 7 Mendeley projects using primary target "
            f"'{target_col}' (Target <= 2.0). Strictly separate from 7-fold LOPO evaluation."
        ),
        "primary_target_column": target_col,
        "hyperparameters": RF_HYPERPARAMS,
        "feature_scaling": "none",
        "local_feature_count": len(LOCAL_FEATURES),
        "local_features": LOCAL_FEATURES,
        "full_feature_count": len(FULL_FEATURES),
        "full_features": FULL_FEATURES,
        "num_rows": int(len(df)),
        "num_positive": int(y.sum()),
        "num_negative": int((y == 0).sum()),
        "feature_importances": importances_by_set,
    }
    (models_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def main() -> None:
    df, audit = save_or_build()
    metadata = train_final_relation_models(df)
    print(
        f"Saved {len(df)} pairs across {df['project'].nunique()} projects "
        f"(broad pos={audit['total_broad_target_pos']}, strict pos={audit['total_strict_target_pos']}, "
        f"csv_target pos={audit['total_csv_target_pos']}, diffs={audit['total_csv_vs_broad_diffs']})."
    )
    print("Top local feature importances:", list(metadata["feature_importances"]["local"].items())[:6])
    print("Top full feature importances:", list(metadata["feature_importances"]["full"].items())[:6])


def save_or_build() -> tuple[pd.DataFrame, dict[str, object]]:
    df, audit = load_mendeley_pairs()
    save_processed_relation_dataset(df, audit, output_dir=PROCESSED_DIR)
    return df, audit


if __name__ == "__main__":
    main()
