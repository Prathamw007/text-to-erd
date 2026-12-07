"""Unit tests for 7-fold LOPO evaluation logic and project separation."""

import pandas as pd

from src.ml.relation_baseline.data_loader import MENDELEY_PROJECT_SPECS
from src.ml.relation_baseline.evaluate import evaluate_regime_lopo
from src.ml.relation_baseline.features import FULL_FEATURES


def test_lopo_project_separation_and_confusion_matrix_invariants():
    # Minimal synthetic dataset spanning all 7 Mendeley project names
    rows = []
    for p_idx, proj in enumerate(sorted(MENDELEY_PROJECT_SPECS)):
        for i in range(6):
            val = 1.0 if i < 2 else 0.0
            rec = {
                "project": proj,
                "pair_index": i,
                "name_a": f"e{i}",
                "name_b": f"f{i}",
                "csv_target": int(val),
                "annotator_target_mean": 1.0 if val else 3.0,
                "target_reconciled_broad": int(val),
                "target_reconciled_strict": int(val),
            }
            for col in FULL_FEATURES:
                rec[col] = val + (0.1 * (p_idx % 2))
            rows.append(rec)
    df = pd.DataFrame(rows)

    res = evaluate_regime_lopo(df, regime_name="broad_le_2", target_col="target_reconciled_broad")
    assert len(res["per_project"]) == 7
    preds_df = res["predictions_df"]
    assert len(preds_df) == len(df)

    for row in res["per_project"]:
        assert row["n_train"] == 36
        assert row["n_test"] == 6
        assert (row["rf_local_tn"] + row["rf_local_fp"] + row["rf_local_fn"] + row["rf_local_tp"]) == 6
        assert (row["rf_full_tn"] + row["rf_full_fp"] + row["rf_full_fn"] + row["rf_full_tp"]) == 6
