"""Reusable validator for Text-to-ERD Model 1 JSONL annotation files."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import spacy
from spacy.language import Language


def validate_record(doc: dict, nlp: Language) -> dict[str, int]:
    """Validate a single annotation record and return span counts."""
    doc_id = doc["doc_id"]
    prov = doc["provenance"]
    assert prov["source_type"] in {"synthetic_draft", "human_authored"}
    assert prov["annotation_status"] in {"draft_unverified", "human_verified"}

    raw = doc["input"]["raw_text"]
    sents = doc["input"]["sentences"]
    assert len(sents) >= 1, f"{doc_id}: missing sentences"

    for idx, s in enumerate(sents):
        assert s["sentence_index"] == idx, f"{doc_id}: bad sentence_index {s['sentence_index']}"
        assert raw[s["start_char"] : s["end_char"]] == s["text"], (
            f"{doc_id}: sentence {idx} offset mismatch"
        )

    ent_ids = {e["id"] for e in doc["entities"]}
    attr_ids = {a["id"] for a in doc["attributes"]}
    assert len(ent_ids) == len(doc["entities"]), f"{doc_id}: duplicate entity IDs"
    assert len(attr_ids) == len(doc["attributes"]), f"{doc_id}: duplicate attribute IDs"

    all_spans: list[tuple[int, int, str]] = []
    entity_mentions = 0
    for e in doc["entities"]:
        assert e["canonical_hint"], f"{doc_id}: {e['id']} missing canonical_hint"
        assert len(e["evidence"]) >= 1, f"{doc_id}: {e['id']} has no evidence"
        for ev in e["evidence"]:
            entity_mentions += 1
            assert raw[ev["start_char"] : ev["end_char"]] == ev["text"], (
                f"{doc_id}: {e['id']} offset mismatch for {ev['text']!r}"
            )
            s = sents[ev["sentence_index"]]
            assert ev["start_char"] >= s["start_char"] and ev["end_char"] <= s["end_char"], (
                f"{doc_id}: {e['id']} span outside sentence {ev['sentence_index']}"
            )
            all_spans.append((ev["start_char"], ev["end_char"], f"ENTITY:{e['id']}"))

    for a in doc["attributes"]:
        ev = a["evidence"]
        assert raw[ev["start_char"] : ev["end_char"]] == ev["text"], (
            f"{doc_id}: {a['id']} offset mismatch for {ev['text']!r}"
        )
        s = sents[ev["sentence_index"]]
        assert ev["start_char"] >= s["start_char"] and ev["end_char"] <= s["end_char"], (
            f"{doc_id}: {a['id']} span outside sentence {ev['sentence_index']}"
        )
        if a["entity_id"] is not None:
            assert a["entity_id"] in ent_ids, f"{doc_id}: {a['id']} invalid entity_id"
            assert a["candidate_entity_ids"] == [], (
                f"{doc_id}: {a['id']} has entity_id but non-empty candidate_entity_ids"
            )
        else:
            assert len(a["candidate_entity_ids"]) >= 2, (
                f"{doc_id}: {a['id']} unattached but <2 candidate_entity_ids"
            )
            for cid in a["candidate_entity_ids"]:
                assert cid in ent_ids, f"{doc_id}: {a['id']} invalid candidate {cid}"
        all_spans.append((ev["start_char"], ev["end_char"], f"ATTR:{a['id']}"))

    all_spans.sort()
    for i in range(len(all_spans) - 1):
        s1, e1, l1 = all_spans[i]
        s2, e2, l2 = all_spans[i + 1]
        assert e1 <= s2, f"{doc_id}: overlapping spans {l1}({s1},{e1}) and {l2}({s2},{e2})"

    amb_targets = {amb["target_ir_id"] for amb in doc["ambiguities"]}
    unattached = {a["id"] for a in doc["attributes"] if a["entity_id"] is None}
    assert amb_targets == unattached, (
        f"{doc_id}: ambiguities {amb_targets} != unattached attributes {unattached}"
    )
    for amb in doc["ambiguities"]:
        ev = amb["evidence"]
        assert raw[ev["start_char"] : ev["end_char"]] == ev["text"], (
            f"{doc_id}: {amb['id']} evidence mismatch"
        )
        assert amb["target_ir_id"] in (ent_ids | attr_ids)

    spacy_doc = nlp(raw)
    bio = ["O"] * len(spacy_doc)
    for start, end, lbl in all_spans:
        tag_type = "ENTITY" if lbl.startswith("ENTITY") else "ATTR"
        matched = [
            i
            for i, tok in enumerate(spacy_doc)
            if tok.idx < end and (tok.idx + len(tok.text)) > start
        ]
        assert matched, f"{doc_id}: no spaCy tokens matched {lbl}"
        for k, tok_idx in enumerate(matched):
            assert bio[tok_idx] == "O", (
                f"{doc_id}: BIO token collision at {spacy_doc[tok_idx].text!r}"
            )
            bio[tok_idx] = f"{'B' if k == 0 else 'I'}-{tag_type}"

    return {
        "entities": len(doc["entities"]),
        "entity_mentions": entity_mentions,
        "attributes": len(doc["attributes"]),
        "ambiguities": len(doc["ambiguities"]),
    }


def check_near_duplicates(docs: list[dict], threshold: float = 0.80) -> list[tuple[str, str, float]]:
    """Return pairs of doc_ids whose normalized word Jaccard similarity >= threshold."""
    token_sets: list[tuple[str, set[str]]] = []
    for d in docs:
        words = {w.strip(".,;:!?").lower() for w in d["input"]["raw_text"].split()}
        token_sets.append((d["doc_id"], words))

    near_dups: list[tuple[str, str, float]] = []
    for i in range(len(token_sets)):
        id1, s1 = token_sets[i]
        for j in range(i + 1, len(token_sets)):
            id2, s2 = token_sets[j]
            sim = len(s1 & s2) / len(s1 | s2)
            if sim >= threshold:
                near_dups.append((id1, id2, round(sim, 3)))
    return near_dups


def validate_files(paths: list[Path]) -> dict[str, object]:
    """Validate one or more JSONL annotation files and return summary stats."""
    nlp = spacy.load("en_core_web_sm")
    docs: list[dict] = []
    seen_ids: set[str] = set()
    domain_counts: Counter[str] = Counter()
    totals = Counter()

    for path in paths:
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            doc = json.loads(line)
            assert doc["doc_id"] not in seen_ids, f"Duplicate doc_id {doc['doc_id']} in {path}:{line_no}"
            seen_ids.add(doc["doc_id"])
            counts = validate_record(doc, nlp)
            docs.append(doc)
            domain_counts[doc["domain"]] += 1
            for k, v in counts.items():
                totals[k] += v

    near_dups = check_near_duplicates(docs)
    assert not near_dups, f"Near-duplicate paragraphs detected: {near_dups}"

    return {
        "total_paragraphs": len(docs),
        "domain_distribution": dict(sorted(domain_counts.items())),
        "total_entities": totals["entities"],
        "total_entity_mentions": totals["entity_mentions"],
        "total_attributes": totals["attributes"],
        "total_ambiguities": totals["ambiguities"],
        "near_duplicates": near_dups,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Model 1 JSONL annotations.")
    parser.add_argument("files", nargs="+", type=Path, help="JSONL annotation files")
    args = parser.parse_args()
    summary = validate_files(args.files)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
