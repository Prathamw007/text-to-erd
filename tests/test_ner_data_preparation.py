"""Automated tests for Model 1 BIO token-label alignment and split preparation."""

from pathlib import Path

import pytest
from transformers import AutoTokenizer

from src.ml.ner.data_preparation import (
    DEFAULT_TOKENIZER_PATH,
    prepare_ner_dataset,
    split_documents,
)
from src.ml.ner.label_alignment import (
    IGNORE_INDEX,
    LABEL2ID,
    align_spans_to_subwords,
    extract_char_spans,
)

TOKENIZER = AutoTokenizer.from_pretrained(str(DEFAULT_TOKENIZER_PATH))


def _make_sample_doc(doc_id: str = "d1", domain: str = "university", raw_text: str | None = None) -> dict:
    text = (
        raw_text
        or "Each student has a full name and phone number. Students enroll in courses."
    )
    return {
        "doc_id": doc_id,
        "domain": domain,
        "schema_version": "1.0.0",
        "provenance": {
            "source_type": "synthetic_draft",
            "annotation_status": "draft_unverified",
            "annotator": None,
            "reviewed_by": None,
        },
        "input": {
            "raw_text": text,
            "sentences": [{"sentence_index": 0, "text": text, "start_char": 0, "end_char": len(text)}],
        },
        "entities": [
            {
                "id": "ent_1",
                "raw_name": "student",
                "canonical_hint": "student",
                "evidence": [
                    {"text": "student", "start_char": text.index("student"), "end_char": text.index("student") + 7, "sentence_index": 0},
                    {"text": "Students", "start_char": text.index("Students"), "end_char": text.index("Students") + 8, "sentence_index": 0},
                ],
            },
            {
                "id": "ent_2",
                "raw_name": "course",
                "canonical_hint": "course",
                "evidence": [
                    {"text": "courses", "start_char": text.index("courses"), "end_char": text.index("courses") + 7, "sentence_index": 0},
                ],
            },
        ],
        "attributes": [
            {
                "id": "attr_1",
                "raw_name": "full name",
                "entity_id": "ent_1",
                "candidate_entity_ids": [],
                "is_identifier_hint": False,
                "evidence": {"text": "full name", "start_char": text.index("full name"), "end_char": text.index("full name") + 9, "sentence_index": 0},
            },
            {
                "id": "attr_2",
                "raw_name": "phone number",
                "entity_id": None,
                "candidate_entity_ids": ["ent_1"],
                "is_identifier_hint": False,
                "evidence": {"text": "phone number", "start_char": text.index("phone number"), "end_char": text.index("phone number") + 12, "sentence_index": 0},
            },
        ],
        "ambiguities": [],
    }


def test_special_tokens_multiword_repeated_and_ambiguous_alignment():
    doc = _make_sample_doc()
    spans = extract_char_spans(doc)
    aligned = align_spans_to_subwords(doc["input"]["raw_text"], spans, TOKENIZER)

    assert len(aligned["input_ids"]) == len(aligned["labels"]) == len(aligned["bio_tags"])
    # Special tokens [CLS] and [SEP]
    assert aligned["labels"][0] == IGNORE_INDEX
    assert aligned["labels"][-1] == IGNORE_INDEX
    assert aligned["bio_tags"][0] == "[SPECIAL]"
    assert aligned["bio_tags"][-1] == "[SPECIAL]"

    # Multiword attribute "full name" -> B-ATTR, I-ATTR
    tokens = aligned["tokens"]
    tags = aligned["bio_tags"]
    full_idx = tokens.index("full")
    assert tags[full_idx] == "B-ATTR"
    assert tags[full_idx + 1] == "I-ATTR"

    # Ambiguous attribute "phone number" still tagged as B-ATTR, I-ATTR
    phone_idx = tokens.index("phone")
    assert tags[phone_idx] == "B-ATTR"
    assert tags[phone_idx + 1] == "I-ATTR"

    # Repeated entity mentions ("student" and "Students") both tagged B-ENTITY
    b_entity_tokens = [tok for tok, tag in zip(tokens, tags) if tag == "B-ENTITY"]
    assert len(b_entity_tokens) == 3  # student, students, courses
    assert aligned["labels"][full_idx] == LABEL2ID["B-ATTR"]


def test_subword_splitting_alignment():
    text = "Policyholders insure microvehicles."
    doc = {
        "doc_id": "sub_1",
        "domain": "insurance",
        "provenance": {"source_type": "synthetic_draft", "annotation_status": "draft_unverified"},
        "input": {"raw_text": text, "sentences": [{"sentence_index": 0, "text": text, "start_char": 0, "end_char": len(text)}]},
        "entities": [
            {
                "id": "ent_1",
                "raw_name": "microvehicle",
                "canonical_hint": "microvehicle",
                "evidence": [{"text": "microvehicles", "start_char": text.index("microvehicles"), "end_char": text.index("microvehicles") + 13, "sentence_index": 0}],
            }
        ],
        "attributes": [],
        "ambiguities": [],
    }
    aligned = align_spans_to_subwords(text, extract_char_spans(doc), TOKENIZER)
    ent_tags = [t for t in aligned["bio_tags"] if t.endswith("ENTITY")]
    assert ent_tags[0] == "B-ENTITY"
    assert len(ent_tags) >= 2
    assert all(t == "I-ENTITY" for t in ent_tags[1:])


def test_near_duplicate_clustering_prevents_cross_split_leakage():
    docs = [
        _make_sample_doc("d1", "university"),
        _make_sample_doc("d2", "university"),  # identical text -> near-duplicate cluster
        {
            "doc_id": "d3",
            "domain": "banking",
            "input": {"raw_text": "Banks open accounts for customers. Each account has a balance."},
            "entities": [],
            "attributes": [],
        },
        {
            "doc_id": "d4",
            "domain": "library",
            "input": {"raw_text": "Libraries lend books to members. Each book has an ISBN."},
            "entities": [],
            "attributes": [],
        },
    ]
    splits = split_documents(docs, train_ratio=0.5, val_ratio=0.25, seed=42)
    split_for_id = {d["doc_id"]: sname for sname, lst in splits.items() for d in lst}
    assert split_for_id["d1"] == split_for_id["d2"]


def test_draft_guard_and_smoke_test_mode(tmp_path: Path):
    with pytest.raises(ValueError, match="unverified draft"):
        prepare_ner_dataset(
            input_files=[Path("data/annotation/pilot.jsonl")],
            output_dir=tmp_path,
            allow_draft_smoke_test=False,
        )

    meta = prepare_ner_dataset(
        input_files=[Path("data/annotation/pilot.jsonl")],
        output_dir=tmp_path,
        allow_draft_smoke_test=True,
    )
    assert meta["experimental_draft_smoke_test"] is True
    assert (tmp_path / "train.jsonl").exists()
    assert (tmp_path / "validation.jsonl").exists()
    assert (tmp_path / "test.jsonl").exists()
