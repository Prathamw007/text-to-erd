"""Unit tests for human annotation worksheet parsing, validation, and verified export."""

import csv
import json
from pathlib import Path

import pytest

from src.ml.annotation.export_verified_external import (
    DEFAULT_REVIEW_DIR,
    DEFAULT_WORKSHEET,
    export_verified_datasets,
)


def test_unreviewed_worksheet_never_auto_exports_model_proposed(tmp_path: Path):
    res = export_verified_datasets(
        worksheet_path=DEFAULT_WORKSHEET,
        review_dir=DEFAULT_REVIEW_DIR,
        out_dir=tmp_path,
        validate_only=True,
    )
    assert res["total_paragraphs_parsed"] == 12
    assert res["skipped_unreviewed_paragraphs"] == 12
    assert res["verified_model1_docs"] == 0
    assert res["verified_model2_docs"] == 0
    assert res["verified_mendeley_negatives"] == 0


def test_verified_export_accepts_approved_and_excludes_rejected(tmp_path: Path):
    ws = tmp_path / "worksheet.md"
    ws.write_text(
        """### Document `doc_ok`
- **Source ID:** `test_repo` (`test.txt`)
- **Domain:** `library`

**Original Paragraph:**
> A library holds many books.

**Entities**

| Entity Name | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|
| LIBRARY | library | MODEL_PROPOSED | |
| BOOK | books | HUMAN_ADDED | |

**Attributes**

| Attribute Name | Belongs To Entity | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|---|

**Relationships and Cardinalities**

| Entity 1 | Relationship | Entity 2 | Cardinality | Evidence / Exact Text | Status / Source |
|---|---|---|---|---|---|
| LIBRARY | holds many | BOOK | 1:N | A library holds many books. | HUMAN_ADDED |

**Primary Keys**

| Entity | Primary Key Attribute | Existing / Synthetic | Status / Source | Reviewer Notes |
|---|---|---|---|---|

**Paragraph-Level Review Status:**
- Fully reviewed: YES
- Annotation complete: YES
""",
        encoding="utf-8",
    )

    rev_dir = tmp_path / "rev"
    rev_dir.mkdir()
    with (rev_dir / "mendeley_negatives_candidates_review.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "pair_id", "project", "review_priority", "entity_1", "entity_2",
                "original_source_label", "proposed_annotation", "annotator_votes",
                "original_text", "confidence", "confidence_basis",
                "allowed_decisions", "decision", "reviewer_comments",
            ],
        )
        w.writeheader()
        for pid, dec in [("p_acc", "ACCEPT_NO_RELATION"), ("p_rej", "REJECT"), ("p_unc", "UNCERTAIN")]:
            w.writerow({
                "pair_id": pid, "project": "proj", "review_priority": "STRONG_EVIDENCE",
                "entity_1": "user", "entity_2": "book", "original_source_label": "NO_RELATION",
                "proposed_annotation": "NO_RELATION", "annotator_votes": "{}",
                "original_text": "As a user, I want a book.", "confidence": "0.85",
                "confidence_basis": "test", "allowed_decisions": "ACCEPT_NO_RELATION | REJECT | UNCERTAIN",
                "decision": dec, "reviewer_comments": "",
            })

    out_dir = tmp_path / "out"
    res = export_verified_datasets(worksheet_path=ws, review_dir=rev_dir, out_dir=out_dir)
    assert res["verified_model1_docs"] == 1
    assert res["verified_model2_docs"] == 1
    assert res["verified_mendeley_negatives"] == 1

    m1_row = json.loads((out_dir / "external_model1_verified.jsonl").read_text().strip())
    assert m1_row["provenance"]["annotation_status"] == "human_verified"
    assert m1_row["entities"][0]["annotation_origin"] == "MODEL_PROPOSED_ACCEPTED"
    assert m1_row["entities"][1]["annotation_origin"] == "HUMAN_ADDED"

    men_rows = [json.loads(l) for l in (out_dir / "mendeley_binary_verified.jsonl").read_text().splitlines() if l.strip()]
    assert [r["pair_id"] for r in men_rows] == ["p_acc"]


def test_verified_export_rejects_bad_span(tmp_path: Path):
    ws = tmp_path / "bad.md"
    ws.write_text(
        """### Document `doc_bad`
- **Source ID:** `test_repo` (`test.txt`)
- **Domain:** `library`

**Original Paragraph:**
> A library holds many books.

**Entities**

| Entity Name | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|
| LIBRARY | nonexistent_span | HUMAN_ADDED | |

**Paragraph-Level Review Status:**
- Fully reviewed: YES
- Annotation complete: YES
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not found verbatim"):
        export_verified_datasets(worksheet_path=ws, review_dir=tmp_path, out_dir=tmp_path, validate_only=True)
