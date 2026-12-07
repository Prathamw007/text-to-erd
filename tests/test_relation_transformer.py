"""Unit tests for Model 2 relation & cardinality Transformer pipeline."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.ml.relation_transformer.data_preparation import (
    REL_LABEL_LIST,
    format_marked_sentence,
    prepare_relation_dataset,
)
from src.ml.relation_transformer.evaluate import compute_relation_metrics
from src.ml.relation_transformer.train import check_relation_draft_guard


def test_format_marked_sentence_inserts_markers_accurately():
    sent = "Students enroll in many courses."
    marked = format_marked_sentence(
        sentence_text=sent,
        sentence_start_char=100,
        e1_span={"text": "Students", "start_char": 100, "end_char": 108},
        e2_span={"text": "courses", "start_char": 124, "end_char": 131},
    )
    assert marked == "[E1]Students[/E1] enroll in many [E2]courses[/E2]."


def test_relation_splits_match_ner_document_splits_with_zero_leakage():
    ner_meta = json.loads(Path("data/processed/ner/dataset_metadata.json").read_text())
    rel_meta = json.loads(
        Path("data/processed/relation_transformer/dataset_metadata.json").read_text()
    )
    assert rel_meta["total_pairs"] == 302
    assert rel_meta["experimental_draft_smoke_test"] is True

    split_docs = {}
    for sname in ("train", "validation", "test"):
        rows = [
            json.loads(l)
            for l in Path(f"data/processed/relation_transformer/{sname}.jsonl")
            .read_text()
            .splitlines()
            if l.strip()
        ]
        split_docs[sname] = {r["doc_id"] for r in rows}
        assert split_docs[sname].issubset(set(ner_meta["splits"][sname]["doc_ids"]))

    assert split_docs["train"].isdisjoint(split_docs["validation"])
    assert split_docs["train"].isdisjoint(split_docs["test"])
    assert split_docs["validation"].isdisjoint(split_docs["test"])


def test_compute_relation_metrics_macro_f1_and_confusion_matrix():
    y_true = np.array([0, 1, 2, 3, 4])
    y_pred = np.array([0, 1, 2, 3, 4])
    m = compute_relation_metrics(y_pred, y_true)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert len(m["confusion_matrix"]) == len(REL_LABEL_LIST)


def test_relation_draft_guard(tmp_path: Path):
    with pytest.raises(ValueError, match="unverified draft"):
        prepare_relation_dataset(output_dir=tmp_path, allow_draft_smoke_test=False)

    rows = [
        json.loads(l)
        for l in Path("data/processed/relation_transformer/train.jsonl")
        .read_text()
        .splitlines()
        if l.strip()
    ]
    with pytest.raises(ValueError, match="draft_unverified"):
        check_relation_draft_guard(rows, allow_draft_smoke_test=False)
    assert check_relation_draft_guard(rows, allow_draft_smoke_test=True) is True
