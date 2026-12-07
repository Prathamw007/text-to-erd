"""Unit tests for Mendeley relation dataset loading and reconciled labels."""

from src.ml.relation_baseline.data_loader import load_mendeley_pairs
from src.ml.relation_baseline.features import FULL_FEATURES


def test_load_mendeley_pairs_counts_and_label_semantics():
    df, audit = load_mendeley_pairs()

    assert len(df) == 730
    assert df["project"].nunique() == 7
    assert df[FULL_FEATURES].isna().sum().sum() == 0

    assert audit["total_csv_target_pos"] == 125
    assert audit["total_broad_target_pos"] == 135
    assert audit["total_csv_vs_broad_diffs"] == 40
    assert audit["total_strict_target_pos"] <= audit["total_broad_target_pos"]

    # Check exact threshold logic on every row
    assert (df["target_reconciled_broad"] == (df["annotator_target_mean"] <= 2.0).astype(int)).all()
    assert (df["target_reconciled_strict"] == (df["annotator_target_mean"] < 1.2).astype(int)).all()
