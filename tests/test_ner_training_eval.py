"""Unit tests for Model 1 span-level BIO evaluation and training guards."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.ml.ner.evaluate import compute_ner_metrics, decode_bio_spans
from src.ml.ner.label_alignment import IGNORE_INDEX, LABEL2ID
from src.ml.ner.train import check_draft_guard, load_processed_split


def test_decode_bio_spans_handles_multiword_and_broken_i_tags():
    tags = ["O", "B-ENTITY", "I-ENTITY", "O", "B-ATTR", "I-ATTR", "I-ENTITY"]
    spans = decode_bio_spans(tags)
    assert spans == {(1, 3, "ENTITY"), (4, 6, "ATTR"), (6, 7, "ENTITY")}


def test_compute_ner_metrics_ignores_special_tokens():
    # Sequence: [CLS](-100), O, B-ENTITY, I-ENTITY, B-ATTR, [SEP](-100)
    labels = np.array(
        [[IGNORE_INDEX, LABEL2ID["O"], LABEL2ID["B-ENTITY"], LABEL2ID["I-ENTITY"], LABEL2ID["B-ATTR"], IGNORE_INDEX]]
    )
    # Predict exact match except on [CLS]/[SEP] which must be ignored
    preds = np.array(
        [[LABEL2ID["B-ATTR"], LABEL2ID["O"], LABEL2ID["B-ENTITY"], LABEL2ID["I-ENTITY"], LABEL2ID["B-ATTR"], LABEL2ID["B-ENTITY"]]]
    )
    metrics = compute_ner_metrics(preds, labels)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["token_accuracy"] == 1.0
    assert metrics["ENTITY"]["tp"] == 1
    assert metrics["ATTR"]["tp"] == 1


def test_draft_guard_blocks_unverified_without_flag():
    records = load_processed_split(Path("data/processed/ner/train.jsonl"))
    assert len(records) == 35
    with pytest.raises(ValueError, match="draft_unverified"):
        check_draft_guard(records, allow_draft_smoke_test=False)
    assert check_draft_guard(records, allow_draft_smoke_test=True) is True


def test_colab_notebook_is_valid_json():
    nb = json.loads(Path("notebooks/ner_smoke_test.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6
