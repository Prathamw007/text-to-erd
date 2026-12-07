"""Validate completed human-review worksheets and export verified Model 1, Model 2, and Mendeley JSONLs."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import spacy

from src.ml.relation_transformer.data_preparation import format_marked_sentence

VALID_CARDINALITIES = {"1:1", "1:N", "N:1", "M:N", "UNKNOWN", "NO_RELATION"}
VALID_M2_DECISIONS = {"ACCEPT", "REJECT", "CHANGE_CARDINALITY", "CHANGE_DIRECTION", "UNCERTAIN"}
VALID_M1_DECISIONS = {"ACCEPT", "REJECT", "CORRECT_SPAN", "CHANGE_LABEL", "UNCERTAIN"}
VALID_MENDELEY_DECISIONS = {"ACCEPT_NO_RELATION", "REJECT", "UNCERTAIN"}

DEFAULT_WORKSHEET = Path("docs/paragraph-annotation-worksheet.md")
DEFAULT_REVIEW_DIR = Path("data/annotation/external_review")
DEFAULT_OUT_DIR = Path("data/annotation/verified")


def _split_md_row(line: str) -> list[str]:
    parts = [c.strip() for c in line.strip().strip("|").split("|")]
    return parts


def parse_paragraph_worksheet(worksheet_path: Path) -> list[dict]:
    """Parse Part A ER2Text paragraph blocks from docs/paragraph-annotation-worksheet.md."""
    text = worksheet_path.read_text(encoding="utf-8")
    sections = re.split(r"(?=^### Document `[^`]+`)", text, flags=re.MULTILINE)
    docs: list[dict] = []

    for sec in sections:
        m_doc = re.match(r"^### Document `([^`]+)`", sec)
        if not m_doc:
            continue
        doc_id = m_doc.group(1)

        # Stop before Part B if attached to last section
        if "\n## Part B:" in sec:
            sec = sec.split("\n## Part B:", 1)[0]

        m_src = re.search(r"^- \*\*Source ID:\*\* `([^`]+)` \(`([^`]+)`\)", sec, flags=re.MULTILINE)
        m_dom = re.search(r"^- \*\*Domain:\*\* `([^`]+)`", sec, flags=re.MULTILINE)
        m_para = re.search(r"\*\*Original Paragraph:\*\*\s*\n>\s*(.+)", sec)
        if not m_para:
            raise ValueError(f"{doc_id}: missing Original Paragraph block")
        raw_text = m_para.group(1).strip()

        fully_reviewed = bool(re.search(r"^- Fully reviewed:\s*YES\b", sec, flags=re.MULTILINE | re.IGNORECASE))
        ann_complete = bool(re.search(r"^- Annotation complete:\s*YES\b", sec, flags=re.MULTILINE | re.IGNORECASE))

        def _parse_table(header_title: str) -> list[list[str]]:
            pat = rf"\*\*{re.escape(header_title)}\*\*\s*\n\s*\n(\|[^\n]+\n\|[-| ]+\n(?:\|[^\n]*\n?)*)"
            mt = re.search(pat, sec)
            if not mt:
                return []
            lines = [l for l in mt.group(1).splitlines() if l.strip().startswith("|")]
            return [_split_md_row(l) for l in lines[2:]]

        entities = [
            {"name": r[0], "evidence_text": r[1], "status": r[2], "notes": r[3] if len(r) > 3 else ""}
            for r in _parse_table("Entities")
            if len(r) >= 3 and r[0] and r[1]
        ]
        attributes = [
            {"name": r[0], "entity": r[1], "evidence_text": r[2], "status": r[3], "notes": r[4] if len(r) > 4 else ""}
            for r in _parse_table("Attributes")
            if len(r) >= 4 and r[0] and r[1] and r[2]
        ]
        relationships = [
            {"entity_1": r[0], "predicate": r[1], "entity_2": r[2], "cardinality": r[3], "evidence_text": r[4], "status": r[5] if len(r) > 5 else ""}
            for r in _parse_table("Relationships and Cardinalities")
            if len(r) >= 5 and r[0] and r[2] and r[3]
        ]
        primary_keys = [
            {"entity": r[0], "pk_attribute": r[1], "kind": r[2], "status": r[3] if len(r) > 3 else ""}
            for r in _parse_table("Primary Keys")
            if len(r) >= 3 and r[0] and r[1]
        ]

        docs.append({
            "doc_id": doc_id,
            "source_repo": m_src.group(1) if m_src else "unknown",
            "source_file": m_src.group(2) if m_src else "unknown",
            "domain": m_dom.group(1) if m_dom else doc_id,
            "raw_text": raw_text,
            "fully_reviewed": fully_reviewed,
            "annotation_complete": ann_complete,
            "entities": entities,
            "attributes": attributes,
            "relationships": relationships,
            "primary_keys": primary_keys,
        })
    return docs


def _find_exact_span(text: str, sub: str, min_pos: int = 0) -> tuple[int, int]:
    idx = text.find(sub, min_pos)
    if idx < 0:
        raise ValueError(f"Span {sub!r} not found verbatim in text starting at {min_pos}")
    return idx, idx + len(sub)


def export_verified_datasets(
    worksheet_path: Path = DEFAULT_WORKSHEET,
    review_dir: Path = DEFAULT_REVIEW_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    validate_only: bool = False,
) -> dict[str, object]:
    """Validate approved human annotations and export verified Model 1, Model 2, and Mendeley JSONLs."""
    nlp = spacy.load("en_core_web_sm")
    parsed_docs = parse_paragraph_worksheet(worksheet_path)

    seen_doc_ids: set[str] = set()
    m1_verified: list[dict] = []
    m2_verified: list[dict] = []
    skipped_unreviewed = 0

    for doc in parsed_docs:
        doc_id = doc["doc_id"]
        if doc_id in seen_doc_ids:
            raise ValueError(f"Duplicate doc_id in worksheet: {doc_id}")
        seen_doc_ids.add(doc_id)

        if not (doc["fully_reviewed"] and doc["annotation_complete"]):
            skipped_unreviewed += 1
            continue

        raw_text = doc["raw_text"]
        spacy_doc = nlp(raw_text)
        sentences = []
        for s in spacy_doc.sents:
            st = s.text.strip()
            if not st:
                continue
            lead = len(s.text) - len(s.text.lstrip())
            sc = s.start_char + lead
            sentences.append({"sentence_index": len(sentences), "text": st, "start_char": sc, "end_char": sc + len(st)})

        def _sent_idx(pos: int) -> int:
            for s in sentences:
                if s["start_char"] <= pos < s["end_char"]:
                    return s["sentence_index"]
            return max(0, len(sentences) - 1)

        ent_ids: dict[str, str] = {}
        ent_records: list[dict] = []
        for idx, e in enumerate(doc["entities"], 1):
            s, e_pos = _find_exact_span(raw_text, e["evidence_text"])
            eid = f"ent_{idx}"
            ent_ids[e["name"]] = eid
            ent_records.append({
                "id": eid,
                "raw_name": e["name"],
                "canonical_hint": e["name"].lower().replace(" ", "_"),
                "evidence": [{"text": e["evidence_text"], "start_char": s, "end_char": e_pos, "sentence_index": _sent_idx(s)}],
                "annotation_origin": "HUMAN_ADDED" if "HUMAN_ADDED" in e["status"] else "MODEL_PROPOSED_ACCEPTED",
            })

        pk_set = {(pk["entity"], pk["pk_attribute"]) for pk in doc["primary_keys"]}
        attr_records: list[dict] = []
        for idx, a in enumerate(doc["attributes"], 1):
            if a["entity"] not in ent_ids:
                raise ValueError(f"{doc_id}: attribute {a['name']!r} references unknown entity {a['entity']!r}")
            s, e_pos = _find_exact_span(raw_text, a["evidence_text"])
            attr_records.append({
                "id": f"attr_{idx}",
                "raw_name": a["name"],
                "entity_id": ent_ids[a["entity"]],
                "is_identifier_hint": (a["entity"], a["name"]) in pk_set,
                "evidence": {"text": a["evidence_text"], "start_char": s, "end_char": e_pos, "sentence_index": _sent_idx(s)},
                "annotation_origin": "HUMAN_ADDED" if "HUMAN_ADDED" in a["status"] else "MODEL_PROPOSED_ACCEPTED",
            })

        m1_verified.append({
            "doc_id": doc_id,
            "domain": doc["domain"],
            "schema_version": "1.0.0",
            "provenance": {
                "source_type": "external_human_verified",
                "source_repo": doc["source_repo"],
                "source_file": doc["source_file"],
                "annotation_status": "human_verified",
            },
            "input": {"raw_text": raw_text, "sentences": sentences},
            "entities": ent_records,
            "attributes": attr_records,
        })

        rel_pairs: list[dict] = []
        seen_pair_keys: set[tuple[int, str, str]] = set()
        for r_idx, rel in enumerate(doc["relationships"], 1):
            e1_name, e2_name = rel["entity_1"], rel["entity_2"]
            if e1_name not in ent_ids or e2_name not in ent_ids:
                raise ValueError(f"{doc_id}: relationship references unknown entity ({e1_name!r}, {e2_name!r})")
            card = rel["cardinality"]
            if card not in VALID_CARDINALITIES:
                raise ValueError(f"{doc_id}: invalid cardinality {card!r}")

            sent_ev = rel["evidence_text"]
            sent_obj = next((s for s in sentences if sent_ev in s["text"] or s["text"] in sent_ev), None)
            if sent_obj is None:
                raise ValueError(f"{doc_id}: relationship evidence sentence not found in paragraph: {sent_ev!r}")

            e1_ev_txt = next(e["evidence_text"] for e in doc["entities"] if e["name"] == e1_name)
            e2_ev_txt = next(e["evidence_text"] for e in doc["entities"] if e["name"] == e2_name)
            s1_rel, e1_rel = _find_exact_span(sent_obj["text"], e1_ev_txt, 0)
            s2_rel, e2_rel = _find_exact_span(sent_obj["text"], e2_ev_txt, e1_rel)

            pkey = (sent_obj["sentence_index"], ent_ids[e1_name], ent_ids[e2_name])
            if pkey in seen_pair_keys:
                raise ValueError(f"{doc_id}: duplicate relationship pair {pkey}")
            seen_pair_keys.add(pkey)

            e1_span = {"text": e1_ev_txt, "start_char": sent_obj["start_char"] + s1_rel, "end_char": sent_obj["start_char"] + e1_rel}
            e2_span = {"text": e2_ev_txt, "start_char": sent_obj["start_char"] + s2_rel, "end_char": sent_obj["start_char"] + e2_rel}
            _ = format_marked_sentence(sent_obj["text"], sent_obj["start_char"], e1_span, e2_span)

            rel_pairs.append({
                "pair_id": f"{doc_id}_s{sent_obj['sentence_index']}_{ent_ids[e1_name]}_{ent_ids[e2_name]}",
                "sentence_index": sent_obj["sentence_index"],
                "sentence_text": sent_obj["text"],
                "sentence_start_char": sent_obj["start_char"],
                "source_entity_id": ent_ids[e1_name],
                "source_entity_name": e1_name,
                "e1_span": e1_span,
                "target_entity_id": ent_ids[e2_name],
                "target_entity_name": e2_name,
                "e2_span": e2_span,
                "predicate_text": rel["predicate"],
                "label": card,
            })

        if rel_pairs:
            m2_verified.append({
                "doc_id": doc_id,
                "domain": doc["domain"],
                "schema_version": "1.0.0",
                "provenance": {
                    "source_type": "external_human_verified",
                    "source_repo": doc["source_repo"],
                    "annotation_status": "human_verified",
                },
                "pairs": rel_pairs,
            })

    # Validate candidate CSV decisions + export verified Mendeley negatives
    m2_csv = review_dir / "er2text_model2_candidates_review.csv"
    if m2_csv.exists():
        with m2_csv.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                dec = row["decision"].strip()
                if dec and dec not in VALID_M2_DECISIONS:
                    raise ValueError(f"Invalid Model 2 decision {dec!r} for {row['pair_id']}")

    m1_csv = review_dir / "er2text_model1_candidates_review.csv"
    if m1_csv.exists():
        with m1_csv.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                dec = row["decision"].strip()
                if dec and dec not in VALID_M1_DECISIONS:
                    raise ValueError(f"Invalid Model 1 decision {dec!r} for item {row['item_num']}")

    mendeley_verified: list[dict] = []
    seen_men_ids: set[str] = set()
    men_csv = review_dir / "mendeley_negatives_candidates_review.csv"
    if men_csv.exists():
        with men_csv.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                dec = row["decision"].strip()
                if not dec:
                    continue
                if dec not in VALID_MENDELEY_DECISIONS:
                    raise ValueError(f"Invalid Mendeley decision {dec!r} for {row['pair_id']}")
                if dec != "ACCEPT_NO_RELATION":
                    continue
                pid = row["pair_id"]
                if pid in seen_men_ids:
                    raise ValueError(f"Duplicate Mendeley pair_id: {pid}")
                seen_men_ids.add(pid)
                mendeley_verified.append({
                    "pair_id": pid,
                    "project": row["project"],
                    "entity_1": row["entity_1"],
                    "entity_2": row["entity_2"],
                    "binary_label": 0,
                    "label": "NO_RELATION",
                    "user_story": row["original_text"],
                    "annotator_votes": json.loads(row["annotator_votes"]),
                    "provenance": {
                        "source_type": "mendeley_human_verified",
                        "annotation_status": "human_verified",
                    },
                })

    if not validate_only:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "external_model1_verified.jsonl").write_text(
            "\n".join(json.dumps(r) for r in m1_verified) + ("\n" if m1_verified else ""), encoding="utf-8"
        )
        (out_dir / "external_model2_verified.jsonl").write_text(
            "\n".join(json.dumps(r) for r in m2_verified) + ("\n" if m2_verified else ""), encoding="utf-8"
        )
        (out_dir / "mendeley_binary_verified.jsonl").write_text(
            "\n".join(json.dumps(r) for r in mendeley_verified) + ("\n" if mendeley_verified else ""), encoding="utf-8"
        )

    return {
        "total_paragraphs_parsed": len(parsed_docs),
        "skipped_unreviewed_paragraphs": skipped_unreviewed,
        "verified_model1_docs": len(m1_verified),
        "verified_model2_docs": len(m2_verified),
        "verified_mendeley_negatives": len(mendeley_verified),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and export human-verified external datasets.")
    parser.add_argument("--worksheet", type=Path, default=DEFAULT_WORKSHEET)
    parser.add_argument("--review-dir", type=Path, default=DEFAULT_REVIEW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    res = export_verified_datasets(
        worksheet_path=args.worksheet,
        review_dir=args.review_dir,
        out_dir=args.out_dir,
        validate_only=args.validate_only,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
