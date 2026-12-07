"""Unit tests for Model 2 feature set definitions."""

from src.ml.relation_baseline.features import (
    EMBEDDING_FEATURES,
    EXTERNAL_GRAPH_FEATURES,
    FULL_FEATURES,
    LOCAL_FEATURES,
)


def test_feature_set_sizes_and_separation():
    assert len(LOCAL_FEATURES) == 21
    assert len(EMBEDDING_FEATURES) == 2
    assert len(EXTERNAL_GRAPH_FEATURES) == 10
    assert len(FULL_FEATURES) == 33
    assert len(set(FULL_FEATURES)) == 33
    assert set(LOCAL_FEATURES).issubset(set(FULL_FEATURES))

    forbidden = {
        "target",
        "csv_target",
        "annotator_target_mean",
        "target_reconciled_broad",
        "target_reconciled_strict",
        "name_a",
        "name_b",
        "most_similar_1",
        "most_similar_2",
        "most_similar_3",
    }
    assert forbidden.isdisjoint(set(FULL_FEATURES))
