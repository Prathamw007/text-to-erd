#!/usr/bin/env python3
"""Build the immutable P3A.2 human review record and isolated NER dataset version.

Strictly preserves:
  - data/annotation/ner_expansion_p3a_1_candidates.jsonl (unmodified)
  - data/annotation/ner_expansion_p3a_1_review_worksheet.csv (unmodified)
  - data/processed/semantic_ner_v3_curated/* (unmodified)
  - All checkpoints, ONNX exports, and Bench-Gen v1 artifacts (unmodified)

Creates:
  - data/annotation/ner_expansion_p3a_2_human_review_record.json
  - data/processed/ner_expansion_p3a_2/approved_p3a_2_only.jsonl
  - data/processed/ner_expansion_p3a_2/train.jsonl
  - data/processed/ner_expansion_p3a_2/validation.jsonl
  - data/processed/ner_expansion_p3a_2/test.jsonl
  - data/processed/ner_expansion_p3a_2/document_provenance.jsonl
  - data/processed/ner_expansion_p3a_2/dataset_manifest.json
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer

from src.ml.ner.label_alignment import CharSpan, align_spans_to_subwords

P3A1_CANDIDATES_PATH = ROOT / "data" / "annotation" / "ner_expansion_p3a_1_candidates.jsonl"
CURATED_V3_DIR = ROOT / "data" / "processed" / "semantic_ner_v3_curated"
REVIEW_RECORD_PATH = ROOT / "data" / "annotation" / "ner_expansion_p3a_2_human_review_record.json"
OUT_DIR = ROOT / "data" / "processed" / "ner_expansion_p3a_2"
REVIEW_DATE = "2026-12-14"

# Explicit human adjudications for the 6 uncertain cases (2026-12-14)
UNCERTAIN_DECISIONS: dict[str, dict[str, Any]] = {
    "p3a1_ner_unc_001": {
        "decision_summary": "neighborhood = ATTR",
        "rationale": (
            "Human adjudication approved Option A: 'neighborhood' appears as a single scalar "
            "location property without its own attributes or inverse multiplicity, so it is tagged ATTR."
        ),
        "explicit_o_tokens": [],
    },
    "p3a1_ner_unc_002": {
        "decision_summary": "packages = O",
        "rationale": (
            "Human adjudication approved Option A: 'packages' in 'packs coffee into packages' is an "
            "incidental packaging noun with no attributes, identity, or further relationships, so it remains O."
        ),
        "explicit_o_tokens": ["packages", "coffee"],
    },
    "p3a1_ner_unc_003": {
        "decision_summary": "emergency contact = ENTITY",
        "rationale": (
            "Human adjudication approved Option A: 'emergency contact' owns its own attributes "
            "('contact name', 'contact phone') and explicit cardinality ('at most one'), so it is tagged ENTITY."
        ),
        "explicit_o_tokens": [],
    },
    "p3a1_ner_unc_004": {
        "decision_summary": "address = ENTITY; billing and shipping = O",
        "rationale": (
            "Human adjudication approved Option A: 'address' is the unified ENTITY table while role "
            "modifiers 'billing' and 'shipping' remain O so downstream P1.2/P3A.1 role-modifier retention "
            "separates the two foreign-key roles without duplicating address tables."
        ),
        "explicit_o_tokens": ["billing", "shipping"],
    },
    "p3a1_ner_unc_005": {
        "decision_summary": "audit = ENTITY",
        "rationale": (
            "Human adjudication approved Option A: 'audit' has its own attribute ('audit date') and "
            "explicit cardinality ('at most one audit'), so it is tagged ENTITY."
        ),
        "explicit_o_tokens": [],
    },
    "p3a1_ner_unc_006": {
        "decision_summary": "agency = ENTITY; sponsoring = O",
        "rationale": (
            "Human adjudication approved Option A: 'agency' is tagged ENTITY and pre-nominal modifier "
            "'sponsoring' remains O so mentions across sentences unify cleanly onto one 'agency' entity."
        ),
        "explicit_o_tokens": ["sponsoring"],
    },
}

# Approved role modifiers verified as O in high-confidence role_modifiers docs
ROLE_MODIFIER_O_TOKENS: dict[str, list[str]] = {
    "p3a1_ner_019": ["lead"],
    "p3a1_ner_020": ["primary", "backup"],
    "p3a1_ner_021": ["chief"],
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _find_explicit_o_spans(raw_text: str, words: list[str], covered_ranges: list[tuple[int, int]]) -> list[dict[str, Any]]:
    """Locate exact character offsets for every explicitly approved O token."""
    out: list[dict[str, Any]] = []
    for word in words:
        pattern = re.compile(r"(?<!\w)" + re.escape(word) + r"(?!\w)")
        matches = list(pattern.finditer(raw_text))
        if not matches:
            raise ValueError(f"Expected explicit O token {word!r} not found in: {raw_text!r}")
        for m in matches:
            s, e = m.start(), m.end()
            for cs, ce in covered_ranges:
                if not (e <= cs or s >= ce):
                    raise ValueError(
                        f"Explicit O token {word!r} ({s},{e}) overlaps labeled span ({cs},{ce}) in {raw_text!r}"
                    )
            out.append({"text": raw_text[s:e], "start_char": s, "end_char": e, "approved_label": "O"})
    return out


def _count_bio_spans(bio_tags: list[str]) -> tuple[int, int]:
    ent_n = sum(1 for t in bio_tags if t == "B-ENTITY")
    attr_n = sum(1 for t in bio_tags if t == "B-ATTR")
    return ent_n, attr_n


def main() -> None:
    if not P3A1_CANDIDATES_PATH.exists():
        raise FileNotFoundError(f"Missing P3A.1 candidates file: {P3A1_CANDIDATES_PATH}")

    raw_candidates = [
        json.loads(line)
        for line in P3A1_CANDIDATES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(raw_candidates) == 34, f"Expected 34 P3A.1 candidates, found {len(raw_candidates)}"

    tok = AutoTokenizer.from_pretrained("models/onnx/ner_wave3", local_files_only=True)

    review_entries: list[dict[str, Any]] = []
    approved_ner_records: list[dict[str, Any]] = []

    for cand in raw_candidates:
        doc_id = cand["doc_id"]
        raw_text = cand["raw_text"]
        orig_status = cand["provenance"]["annotation_status"]
        cand_spans = cand["candidate_spans"]

        # Verify exact offsets and no overlaps
        sorted_spans = sorted(cand_spans, key=lambda sp: (int(sp["start_char"]), int(sp["end_char"])))
        for idx, sp in enumerate(sorted_spans):
            s, e = int(sp["start_char"]), int(sp["end_char"])
            assert 0 <= s < e <= len(raw_text), f"{doc_id}: invalid offsets ({s}, {e})"
            assert raw_text[s:e] == sp["text"], f"{doc_id}: span mismatch {raw_text[s:e]!r} != {sp['text']!r}"
            if idx > 0:
                prev = sorted_spans[idx - 1]
                assert int(prev["end_char"]) <= s, f"{doc_id}: overlapping spans {prev} vs {sp}"

        ent_spans = [
            {"text": sp["text"], "start_char": int(sp["start_char"]), "end_char": int(sp["end_char"])}
            for sp in sorted_spans
            if sp["label_type"] == "ENTITY"
        ]
        attr_spans = [
            {"text": sp["text"], "start_char": int(sp["start_char"]), "end_char": int(sp["end_char"])}
            for sp in sorted_spans
            if sp["label_type"] == "ATTR"
        ]
        covered_ranges = [(int(sp["start_char"]), int(sp["end_char"])) for sp in sorted_spans]

        is_uncertain = doc_id in UNCERTAIN_DECISIONS
        if is_uncertain:
            adj = UNCERTAIN_DECISIONS[doc_id]
            human_decision = "approved_with_adjudication"
            decision_summary = adj["decision_summary"]
            rationale = adj["rationale"]
            explicit_o = _find_explicit_o_spans(raw_text, adj["explicit_o_tokens"], covered_ranges)
        else:
            human_decision = "approved"
            decision_summary = "Approved proposed ENTITY and ATTR spans as specified in P3A.1."
            rationale = cand["provenance"]["rationale"]
            explicit_o = _find_explicit_o_spans(
                raw_text, ROLE_MODIFIER_O_TOKENS.get(doc_id, []), covered_ranges
            )

        # Re-align BIO tags strictly from approved spans using the project's canonical aligner
        char_spans = [
            CharSpan(start_char=sp["start_char"], end_char=sp["end_char"], label_type=sp["label_type"])
            for sp in sorted_spans
        ]
        aligned = align_spans_to_subwords(raw_text, char_spans, tok, max_length=512)
        assert len(aligned["input_ids"]) < 512, f"{doc_id}: truncated at 512 tokens"

        # Verify explicit O spans map strictly to O tokens
        for o_sp in explicit_o:
            os_c, oe_c = o_sp["start_char"], o_sp["end_char"]
            matched_toks = 0
            for (ts, te), tag in zip(aligned["offset_mapping"], aligned["bio_tags"]):
                if ts == 0 and te == 0:
                    continue
                if ts < oe_c and te > os_c:
                    matched_toks += 1
                    assert tag == "O", f"{doc_id}: explicit O token {o_sp} got tag {tag}"
            assert matched_toks > 0, f"{doc_id}: explicit O token {o_sp} matched 0 tokens"

        review_entries.append(
            {
                "doc_id": doc_id,
                "category": cand["category"],
                "domain": cand["domain"],
                "original_candidate_status": orig_status,
                "human_decision": human_decision,
                "decision_summary": decision_summary,
                "rationale": rationale,
                "review_date": REVIEW_DATE,
                "reviewed_by": "human_reviewer",
                "raw_text": raw_text,
                "approved_entity_spans": ent_spans,
                "approved_attr_spans": attr_spans,
                "explicit_o_decisions": explicit_o,
                "provenance": {
                    "source_type": "p3a_2_human_reviewed_ner_expansion",
                    "origin_candidate_file": "data/annotation/ner_expansion_p3a_1_candidates.jsonl",
                    "annotation_status": "human_reviewed",
                    "annotator": "p3a_1_preparation_script",
                    "reviewed_by": "human_reviewer",
                    "review_date": REVIEW_DATE,
                    "based_on_benchmark": False,
                },
            }
        )

        # Curated NER training format (exact field compatibility with semantic_ner_v3_curated)
        approved_ner_records.append(
            {
                "doc_id": doc_id,
                "domain": cand["domain"],
                "scenario_id": f"p3a_2_{cand['category']}_{cand['domain']}",
                "provenance": {
                    "source_type": "p3a_2_human_reviewed_ner_expansion",
                    "annotation_status": "human_reviewed",
                    "category": cand["category"],
                    "annotator": "p3a_1_preparation_script",
                    "reviewed_by": "human_reviewer",
                    "review_date": REVIEW_DATE,
                    "review_record": "data/annotation/ner_expansion_p3a_2_human_review_record.json",
                    "based_on_benchmark": False,
                },
                "experimental_draft_smoke_test": False,
                "raw_text": raw_text,
                "input_ids": aligned["input_ids"],
                "attention_mask": aligned["attention_mask"],
                "offset_mapping": aligned["offset_mapping"],
                "labels": aligned["labels"],
                "bio_tags": aligned["bio_tags"],
            }
        )

    # 1. Write immutable human review record
    review_record = {
        "record_version": "p3a_2_human_review_v1",
        "review_date": REVIEW_DATE,
        "reviewed_by": "human_reviewer",
        "source_candidate_file": "data/annotation/ner_expansion_p3a_1_candidates.jsonl",
        "source_candidate_sha256": _sha256_file(P3A1_CANDIDATES_PATH),
        "total_documents_reviewed": len(review_entries),
        "high_confidence_approved": sum(1 for e in review_entries if e["human_decision"] == "approved"),
        "uncertain_adjudicated": sum(
            1 for e in review_entries if e["human_decision"] == "approved_with_adjudication"
        ),
        "documents": review_entries,
    }
    REVIEW_RECORD_PATH.write_text(json.dumps(review_record, indent=2) + "\n", encoding="utf-8")

    # 2. Load existing curated v3 splits (read-only!) and build isolated P3A.2 dataset
    curated_train = [
        json.loads(l)
        for l in (CURATED_V3_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    curated_val = [
        json.loads(l)
        for l in (CURATED_V3_DIR / "validation.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    curated_test = [
        json.loads(l)
        for l in (CURATED_V3_DIR / "test.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    combined_train = [*curated_train, *approved_ner_records]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    approved_only_path = OUT_DIR / "approved_p3a_2_only.jsonl"
    train_path = OUT_DIR / "train.jsonl"
    val_path = OUT_DIR / "validation.jsonl"
    test_path = OUT_DIR / "test.jsonl"
    prov_path = OUT_DIR / "document_provenance.jsonl"
    manifest_path = OUT_DIR / "dataset_manifest.json"

    approved_only_path.write_text(
        "\n".join(json.dumps(r) for r in approved_ner_records) + "\n", encoding="utf-8"
    )
    train_path.write_text(
        "\n".join(json.dumps(r) for r in combined_train) + "\n", encoding="utf-8"
    )
    # Preserve validation and test splits untouched at document level
    val_path.write_text(
        (CURATED_V3_DIR / "validation.jsonl").read_text(encoding="utf-8"), encoding="utf-8"
    )
    test_path.write_text(
        (CURATED_V3_DIR / "test.jsonl").read_text(encoding="utf-8"), encoding="utf-8"
    )

    # 3. Document-level provenance file across all 135 documents
    prov_rows: list[dict[str, Any]] = []
    for split_name, rows in [
        ("train", combined_train),
        ("validation", curated_val),
        ("test", curated_test),
    ]:
        for r in rows:
            p = r.get("provenance") or {}
            ent_n, attr_n = _count_bio_spans(r["bio_tags"])
            is_p3a2 = str(r["doc_id"]).startswith("p3a1_ner_")
            prov_rows.append(
                {
                    "doc_id": r["doc_id"],
                    "split": split_name,
                    "domain": r.get("domain", "unknown"),
                    "source_dataset": "ner_expansion_p3a_2_approved" if is_p3a2 else "semantic_ner_v3_curated",
                    "source_type": p.get("source_type"),
                    "annotation_status": p.get("annotation_status"),
                    "category": p.get("category") or p.get("contrast_category"),
                    "reviewed_by": p.get("reviewed_by"),
                    "review_date": p.get("review_date"),
                    "num_tokens": len(r["input_ids"]),
                    "num_entity_spans": ent_n,
                    "num_attr_spans": attr_n,
                    "raw_text_sha256": _sha256_text(r["raw_text"]),
                }
            )
    prov_path.write_text("\n".join(json.dumps(r) for r in prov_rows) + "\n", encoding="utf-8")

    # 4. Machine-readable manifest
    def _split_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        tag_counts: Counter = Counter()
        ent_spans = attr_spans = total_tokens = non_special_tokens = max_tokens = 0
        domains: Counter = Counter()
        statuses: Counter = Counter()
        for r in rows:
            n_tok = len(r["input_ids"])
            total_tokens += n_tok
            max_tokens = max(max_tokens, n_tok)
            for t in r["bio_tags"]:
                if t == "[SPECIAL]":
                    continue
                non_special_tokens += 1
                tag_counts[t] += 1
            en, an = _count_bio_spans(r["bio_tags"])
            ent_spans += en
            attr_spans += an
            domains[r.get("domain", "unknown")] += 1
            statuses[(r.get("provenance") or {}).get("annotation_status", "unknown")] += 1
        return {
            "num_documents": len(rows),
            "total_tokens_with_special": total_tokens,
            "non_special_tokens": non_special_tokens,
            "max_doc_tokens": max_tokens,
            "entity_spans": ent_spans,
            "attr_spans": attr_spans,
            "bio_token_counts": dict(sorted(tag_counts.items())),
            "distinct_domains": len(domains),
            "domain_counts": dict(sorted(domains.items())),
            "annotation_status_counts": dict(sorted(statuses.items())),
        }

    manifest = {
        "dataset_version": "ner_expansion_p3a_2",
        "created_date": REVIEW_DATE,
        "description": (
            "Isolated Model 1 NER dataset combining frozen semantic_ner_v3_curated "
            "(77 train / 15 val / 9 test) with 34 human-reviewed P3A.2 expansion documents "
            "(111 train / 15 val / 9 test)."
        ),
        "source_artifacts": {
            "curated_v3_train": {
                "path": "data/processed/semantic_ner_v3_curated/train.jsonl",
                "sha256": _sha256_file(CURATED_V3_DIR / "train.jsonl"),
            },
            "curated_v3_validation": {
                "path": "data/processed/semantic_ner_v3_curated/validation.jsonl",
                "sha256": _sha256_file(CURATED_V3_DIR / "validation.jsonl"),
            },
            "curated_v3_test": {
                "path": "data/processed/semantic_ner_v3_curated/test.jsonl",
                "sha256": _sha256_file(CURATED_V3_DIR / "test.jsonl"),
            },
            "p3a1_candidates": {
                "path": "data/annotation/ner_expansion_p3a_1_candidates.jsonl",
                "sha256": _sha256_file(P3A1_CANDIDATES_PATH),
            },
            "human_review_record": {
                "path": "data/annotation/ner_expansion_p3a_2_human_review_record.json",
                "sha256": _sha256_file(REVIEW_RECORD_PATH),
            },
        },
        "output_files": {
            "approved_p3a_2_only": {
                "path": str(approved_only_path.relative_to(ROOT)),
                "sha256": _sha256_file(approved_only_path),
            },
            "train": {"path": str(train_path.relative_to(ROOT)), "sha256": _sha256_file(train_path)},
            "validation": {"path": str(val_path.relative_to(ROOT)), "sha256": _sha256_file(val_path)},
            "test": {"path": str(test_path.relative_to(ROOT)), "sha256": _sha256_file(test_path)},
            "document_provenance": {
                "path": str(prov_path.relative_to(ROOT)),
                "sha256": _sha256_file(prov_path),
            },
        },
        "splits": {
            "approved_p3a_2_only": _split_stats(approved_ner_records),
            "train": _split_stats(combined_train),
            "validation": _split_stats(curated_val),
            "test": _split_stats(curated_test),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote immutable review record: {REVIEW_RECORD_PATH}")
    print(f"Wrote isolated P3A.2 dataset:  {OUT_DIR}")
    print(
        f"Splits: approved_only={len(approved_ner_records)}, "
        f"train={len(combined_train)}, val={len(curated_val)}, test={len(curated_test)}"
    )


if __name__ == "__main__":
    main()
