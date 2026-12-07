"""Build candidate dataset and train the final all-project Random Forest baseline."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .candidate_extraction import extract_candidates_from_stories
from .feature_extraction import FEATURE_COLUMNS, extract_features_for_project
from .label_generation import assign_weak_labels, load_gold_standard_classes
from .preprocessing import (
    DEFAULT_DALPIAZ_ROOT,
    PROJECT_SPECS,
    get_stopwords,
    load_spacy_model,
    read_user_stories,
)

PROCESSED_DIR = Path("data/processed/entity_candidates")
MODELS_DIR = Path("models/entity_baseline")

RF_HYPERPARAMS: dict[str, object] = {
    "n_estimators": 200,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": -1,
}


def build_candidate_dataset(
    dalpiaz_root: Path = DEFAULT_DALPIAZ_ROOT,
    output_dir: Path = PROCESSED_DIR,
    spacy_model_name: str = "en_core_web_sm",
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Extract candidates, raw features, and weak labels for all 9 Dalpiaz projects."""
    nlp = load_spacy_model(spacy_model_name)
    stop_words = get_stopwords()
    gold_xlsx = dalpiaz_root / "Domain Models" / "Gold standard - Classes.xlsx"
    gold_by_project = load_gold_standard_classes(gold_xlsx)

    project_frames: list[pd.DataFrame] = []
    for project, spec in PROJECT_SPECS.items():
        story_path = dalpiaz_root / "User Stories" / spec["txt"]
        stories = read_user_stories(story_path)
        candidates = extract_candidates_from_stories(
            project=project,
            source_file=str(story_path),
            stories=stories,
            nlp=nlp,
            stop_words=stop_words,
        )
        feat_df = extract_features_for_project(
            candidates=candidates, stories=stories, stop_words=stop_words
        )
        project_frames.append(feat_df)

    combined = pd.concat(project_frames, ignore_index=True)
    labeled_df, audit = assign_weak_labels(combined, gold_by_project)

    output_dir.mkdir(parents=True, exist_ok=True)
    for project, group in labeled_df.groupby("project"):
        safe_name = str(project).lower().replace("&", "_")
        group.to_csv(output_dir / f"{safe_name}.csv", index=False)

    labeled_df.to_csv(output_dir / "all_candidates.csv", index=False)
    (output_dir / "label_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    return labeled_df, audit


def train_final_model(
    df: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
) -> tuple[RandomForestClassifier, dict[str, object]]:
    """Train the final Random Forest baseline on all 9 projects (raw features, no scaling)."""
    X = df[FEATURE_COLUMNS]
    y = df["target"].astype(int)

    clf = RandomForestClassifier(**RF_HYPERPARAMS)
    clf.fit(X, y)

    importances = {
        col: round(float(imp), 6)
        for col, imp in sorted(
            zip(FEATURE_COLUMNS, clf.feature_importances_),
            key=lambda pair: pair[1],
            reverse=True,
        )
    }

    metadata: dict[str, object] = {
        "model_type": "RandomForestClassifier",
        "note": (
            "Project-level conceptual class membership baseline using Dalpiaz-style "
            "raw features. Trained on all 9 projects; separate from LOPO evaluation."
        ),
        "hyperparameters": RF_HYPERPARAMS,
        "feature_columns": FEATURE_COLUMNS,
        "feature_scaling": "none",
        "num_rows": int(len(df)),
        "num_positive": int(y.sum()),
        "num_negative": int((y == 0).sum()),
        "feature_importances": importances,
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, models_dir / "rf_entity_baseline.joblib")
    (models_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return clf, metadata


def main() -> None:
    df, audit = build_candidate_dataset()
    _, metadata = train_final_model(df)
    print(f"Built dataset: {len(df)} candidates across {df['project'].nunique()} projects.")
    print(f"Label match counts: {audit['match_type_counts']}")
    print(f"Saved model and metadata to {MODELS_DIR}.")
    print("Top feature importances:", metadata["feature_importances"])


if __name__ == "__main__":
    main()
