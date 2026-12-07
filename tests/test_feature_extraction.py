"""Unit tests for raw Dalpiaz-style feature extraction."""

import json

import spacy

from src.ml.entity_baseline.candidate_extraction import extract_candidates_from_stories
from src.ml.entity_baseline.feature_extraction import (
    FEATURE_COLUMNS,
    extract_features_for_project,
)

NLP = spacy.load("en_core_web_sm")


def test_feature_columns_and_connextra_counts_for_compounds():
    stories = [
        (0, "As a camp worker, I want to manage camper attendance, so that camp worker schedules stay clear."),
        (1, "As a camp worker, I want to manage camper attendance, so that safety improves."),
    ]
    candidates = extract_candidates_from_stories(
        project="TestProj",
        source_file="test.txt",
        stories=stories,
        nlp=NLP,
    )
    df = extract_features_for_project(candidates=candidates, stories=stories)

    for col in FEATURE_COLUMNS:
        assert col in df.columns

    cw = df[df["normalized_phrase"] == "camp worker"].iloc[0]
    assert cw["count"] == 3
    assert cw["user_role_freq"] == 2
    assert cw["benefit_freq"] == 1
    assert cw["action_freq"] == 0
    assert cw["part_of_frequent_ngram"] == 1

    occs = json.loads(cw["occurrences_json"])
    assert len(occs) == 3
    assert occs[0]["story_index"] == 0
    assert occs[0]["segment"] == "user_role"
