"""Unit tests for weak label generation and stemming collision detection."""

import pandas as pd

from src.ml.entity_baseline.label_generation import (
    assign_weak_labels,
    detect_stem_collisions,
)


def test_weak_label_matching_and_collision_reporting():
    df = pd.DataFrame(
        [
            {
                "project": "School",
                "normalized_phrase": "student",
                "stemmed_phrase": "student",
            },
            {
                "project": "School",
                "normalized_phrase": "grades",
                "stemmed_phrase": "grade",
            },
            {
                "project": "School",
                "normalized_phrase": "grading",
                "stemmed_phrase": "grade",
            },
            {
                "project": "School",
                "normalized_phrase": "overview",
                "stemmed_phrase": "overview",
            },
        ]
    )
    gold = {"School": ["student", "grade"]}
    labeled, audit = assign_weak_labels(df, gold)

    assert labeled["target"].tolist() == [1, 1, 1, 0]
    assert labeled["label_match_type"].tolist() == [
        "exact_normalized",
        "stemmed_match",
        "stemmed_match",
        "unmatched",
    ]
    assert "School" in audit["candidate_stem_collisions"]
    assert audit["candidate_stem_collisions"]["School"]["grade"] == ["grades", "grading"]


def test_detect_stem_collisions_empty_when_unique():
    assert detect_stem_collisions(["student", "teacher", "course"]) == {}
