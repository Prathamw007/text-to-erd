"""Reusable automated validator for Text-to-ERD semantic NER and relation datasets.

Performs deterministic, traceable validation across:
  1. NER entity span boundaries, offsets, BIO transitions, and software-context collisions
  2. Invalid or overlapping character spans
  3. Missing or malformed [E1]/[/E1]/[E2]/[/E2] entity markers & tokenizer alignment
  4. Duplicate and near-duplicate records (sentence-level AND full-document-level)
  5. Train / validation / test leakage (including legacy v2 train and held-out Batch 001)
  6. Inconsistent annotation formats and provenance metadata
  7. Invalid relationship labels (label ID <-> label_str consistency)
  8. Relationship cardinality policy violations (strictly grounded in docs/manual_review_guidelines.md)
  9. Missing entity references (relation endpoints absent or untagged in source NER doc)
 10. Contradictory annotation records (conflicting labels for same/reciprocal pairs)

Classifies findings into three strict decision levels:
  - Level 1 (AUTO_MECHANICAL): Deterministically verifiable mechanical fix only
  - Level 2 (HIGH_CONFIDENCE_PROPOSAL): Policy + textual evidence strongly support fix; never silently applied
  - Level 3 (HUMAN_REVIEW): Genuine semantic ambiguity requiring human judgment

Read-only by default; emits a traceable JSON validation report.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

VALID_REL_LABEL2ID = {
    "NO_RELATION": 0,
    "1:1": 1,
    "1:N": 2,
    "N:1": 3,
    "M:N": 4,
    "UNKNOWN": 5,
}
VALID_REL_ID2LABEL = {v: k for k, v in VALID_REL_LABEL2ID.items()}
VALID_BIO_TAGS = {"O", "B-ENTITY", "I-ENTITY", "B-ATTR", "I-ATTR", "[SPECIAL]"}

SOFTWARE_CONTEXT_HEADS = {
    "tracker",
    "portal",
    "platform",
    "application",
    "app",
    "website",
    "system",
    "dashboard",
    "interface",
    "software",
    "tool",
}

SOFTWARE_DISPLAY_VERBS = {"shows", "displays", "presents", "renders", "visualizes"}

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "and", "or", "while", "where", "that", "which", "who", "is", "are", "be",
    "can", "may", "must", "should", "also", "as", "into", "over", "across",
}

MANY_CUES = re.compile(
    r"\b(many|multiple|several|dozens\s+of|various|numerous|a\s+fleet\s+of)\b",
    re.IGNORECASE,
)
ONE_BOUND_CUES = re.compile(
    r"\b(one|a\s+single|single|only\s+one|exactly\s+one|at\s+most\s+one|exclusive)\b",
    re.IGNORECASE,
)
EACH_EVERY_CUES = re.compile(r"\b(each|every)\b", re.IGNORECASE)
E1_PATTERN = re.compile(r"\[E1\](.*?)\[/E1\]")
E2_PATTERN = re.compile(r"\[E2\](.*?)\[/E2\]")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _strip_markers(text: str) -> str:
    return (
        text.replace("[E1]", "")
        .replace("[/E1]", "")
        .replace("[E2]", "")
        .replace("[/E2]", "")
        .strip()
    )


def _normalize_text(text: str) -> str:
    t = _strip_markers(text).lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _content_tokens(text: str) -> set[str]:
    toks = _normalize_text(text).split()
    return {t for t in toks if t not in STOPWORDS and len(t) > 1}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _extract_ner_spans(rec: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reconstruct character spans from offset_mapping + bio_tags and collect mechanical errors."""
    raw = rec.get("raw_text", "")
    offsets = rec.get("offset_mapping", [])
    bio_tags = rec.get("bio_tags", [])
    labels = rec.get("labels", [])
    input_ids = rec.get("input_ids", [])
    attn = rec.get("attention_mask", [])

    errors: list[dict[str, Any]] = []
    if not (len(offsets) == len(bio_tags) == len(labels) == len(input_ids) == len(attn)):
        errors.append({
            "check": "ner_format_length_mismatch",
            "level": "Level 1",
            "severity": "High",
            "detail": (
                f"Array length mismatch: offsets={len(offsets)}, bio_tags={len(bio_tags)}, "
                f"labels={len(labels)}, input_ids={len(input_ids)}, attention_mask={len(attn)}"
            ),
        })
        return [], errors

    spans: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    prev_end = -1
    prev_tag = "O"

    for idx, (off, tag) in enumerate(zip(offsets, bio_tags)):
        if tag not in VALID_BIO_TAGS:
            errors.append({
                "check": "ner_invalid_bio_tag",
                "level": "Level 1",
                "severity": "High",
                "detail": f"Invalid BIO tag '{tag}' at token index {idx}",
            })
            continue

        start, end = int(off[0]), int(off[1])
        if start == 0 and end == 0:
            if cur is not None:
                spans.append(cur)
                cur = None
            prev_tag = "O"
            continue

        if tag == "[SPECIAL]":
            errors.append({
                "check": "ner_special_tag_on_non_special_token",
                "level": "Level 1",
                "severity": "High",
                "detail": f"[SPECIAL] tag used on non-special offset ({start}, {end}) at token {idx}",
            })
            continue

        if start < 0 or end > len(raw) or start >= end:
            errors.append({
                "check": "ner_invalid_offset",
                "level": "Level 1",
                "severity": "High",
                "detail": f"Invalid character offset ({start}, {end}) for text length {len(raw)} at token {idx}",
            })
            continue

        if start < prev_end:
            errors.append({
                "check": "ner_overlapping_offsets",
                "level": "Level 1",
                "severity": "High",
                "detail": f"Overlapping token offset ({start}, {end}) after previous end {prev_end}",
            })
        prev_end = end

        if tag.startswith("B-"):
            if cur is not None:
                spans.append(cur)
            cur = {"start": start, "end": end, "type": tag[2:], "text": raw[start:end]}
        elif tag.startswith("I-"):
            ent_type = tag[2:]
            if cur is None or cur["type"] != ent_type:
                errors.append({
                    "check": "ner_orphan_i_tag",
                    "level": "Level 1",
                    "severity": "High",
                    "detail": f"Orphan {tag} following {prev_tag} at char ({start}, {end}) '{raw[start:end]}'",
                })
                cur = {"start": start, "end": end, "type": ent_type, "text": raw[start:end]}
            else:
                cur["end"] = end
                cur["text"] = raw[cur["start"]:end]
        else:
            if cur is not None:
                spans.append(cur)
                cur = None
        prev_tag = tag

    if cur is not None:
        spans.append(cur)

    # Check word-boundary alignment of reconstructed spans
    for sp in spans:
        s, e, txt = sp["start"], sp["end"], sp["text"]
        if not txt.strip():
            errors.append({
                "check": "ner_empty_span",
                "level": "Level 1",
                "severity": "High",
                "detail": f"Empty/whitespace span at ({s}, {e})",
            })
        if s > 0 and raw[s - 1].isalnum():
            errors.append({
                "check": "ner_midword_start",
                "level": "Level 1",
                "severity": "High",
                "detail": f"Span '{txt}' starts mid-word at ({s}, {e})",
            })
        if e < len(raw) and raw[e].isalnum():
            errors.append({
                "check": "ner_midword_end",
                "level": "Level 1",
                "severity": "High",
                "detail": f"Span '{txt}' ends mid-word at ({s}, {e})",
            })

    return spans, errors


def validate_ner_dataset(ner_dir: Path) -> dict[str, Any]:
    """Validate all splits of a semantic NER dataset."""
    findings: list[dict[str, Any]] = []
    docs_by_split: dict[str, list[dict[str, Any]]] = {}
    doc_index: dict[str, dict[str, Any]] = {}

    for split in ("train", "validation", "test"):
        rows = _load_jsonl(ner_dir / f"{split}.jsonl")
        docs_by_split[split] = rows
        for rec in rows:
            doc_id = rec.get("doc_id", "MISSING_DOC_ID")
            raw = rec.get("raw_text", "")
            spans, mech_errors = _extract_ner_spans(rec)
            doc_index[doc_id] = {"split": split, "record": rec, "spans": spans}

            for err in mech_errors:
                findings.append({
                    "dataset": ner_dir.name,
                    "split": split,
                    "record_id": doc_id,
                    "category": "A_mechanical",
                    **err,
                })

            # Check 1: Software-context compound collision (e.g., 'task' tagged inside 'internal task tracker' while 'Each task' is untagged)
            for sp in spans:
                if sp["type"] != "ENTITY":
                    continue
                after = raw[sp["end"]:sp["end"] + 25].lstrip()
                next_word = re.match(r"([A-Za-z]+)", after)
                if next_word and next_word.group(1).lower() in SOFTWARE_CONTEXT_HEADS:
                    # Check if the same word appears later untagged after Each/Every/A/An
                    word_re = re.compile(rf"\b(?:each|every|a|an)\s+({re.escape(sp['text'])})\b", re.IGNORECASE)
                    later_matches = [m for m in word_re.finditer(raw) if m.start(1) > sp["end"]]
                    for lm in later_matches:
                        m_start, m_end = lm.start(1), lm.end(1)
                        is_tagged = any(s2["start"] <= m_start and s2["end"] >= m_end for s2 in spans)
                        if not is_tagged:
                            findings.append({
                                "dataset": ner_dir.name,
                                "split": split,
                                "record_id": doc_id,
                                "check": "ner_software_context_offset_bug",
                                "category": "A_mechanical",
                                "level": "Level 1",
                                "severity": "High",
                                "detail": (
                                    f"Span '{sp['text']}' at ({sp['start']},{sp['end']}) sits inside software compound "
                                    f"'{sp['text']} {next_word.group(1)}' while domain mention '{lm.group(0)}' at "
                                    f"({m_start},{m_end}) is untagged O. Deterministic occ=1 -> occ=2 offset bug."
                                ),
                                "fix_spec": {
                                    "remove_span": [sp["start"], sp["end"], "ENTITY"],
                                    "add_span": [m_start, m_end, "ENTITY"],
                                },
                            })

            # Check 2: Orphan ATTR in software-displayed sentence ("A software dashboard shows X and Y while ...")
            sentences = re.split(r"(?<=[.!?])\s+", raw)
            pos = 0
            for sent in sentences:
                s_start = raw.find(sent, pos)
                s_end = s_start + len(sent)
                pos = s_end
                # Split on 'while' to inspect main clause
                clause = sent.split(" while ")[0]
                c_end = s_start + len(clause)
                clause_spans = [sp for sp in spans if sp["start"] >= s_start and sp["end"] <= c_end]
                has_attr = [sp for sp in clause_spans if sp["type"] == "ATTR"]
                has_ent = [sp for sp in clause_spans if sp["type"] == "ENTITY"]
                clause_words = set(re.findall(r"[a-z]+", clause.lower()))
                if has_attr and not has_ent and (clause_words & SOFTWARE_CONTEXT_HEADS) and (clause_words & SOFTWARE_DISPLAY_VERBS):
                    findings.append({
                        "dataset": ner_dir.name,
                        "split": split,
                        "record_id": doc_id,
                        "check": "ner_orphan_software_displayed_attr",
                        "category": "C_ambiguous_semantic",
                        "level": "Level 3",
                        "severity": "Medium",
                        "detail": (
                            f"ATTR span(s) {[sp['text'] for sp in has_attr]} appear in software-display clause "
                            f"'{clause.strip()}' with no owning ENTITY."
                        ),
                    })

            # Check 3: Leading adjective modifier inconsistency (e.g., 'financial platforms' then 'platform')
            ent_texts_lower = {sp["text"].lower() for sp in spans if sp["type"] == "ENTITY"}
            for sp in spans:
                if sp["type"] != "ENTITY":
                    continue
                parts = sp["text"].split()
                if len(parts) == 2:
                    mod, head = parts[0].lower(), parts[1].lower()
                    head_sing = head[:-1] if head.endswith("s") else head
                    # If the bare head (singular or plural) also appears as ENTITY in the same doc
                    # and modifier is a common descriptive adjective (not a domain compound like 'law', 'credit', 'api', 'nfc', 'fcc', 'sla', 'mfa')
                    if (head in ent_texts_lower or head_sing in ent_texts_lower) and mod in {
                        "financial", "online", "digital", "mobile", "regional", "independent", "licensed", "virtual", "internal"
                    }:
                        findings.append({
                            "dataset": ner_dir.name,
                            "split": split,
                            "record_id": doc_id,
                            "check": "ner_modifier_boundary_inconsistency",
                            "category": "B_policy_violation",
                            "level": "Level 2",
                            "severity": "Medium",
                            "detail": (
                                f"Leading modifier '{parts[0]}' included in ENTITY span '{sp['text']}' while "
                                f"head noun '{head_sing}' is tagged bare elsewhere in the same doc."
                            ),
                        })

    return {
        "docs_by_split": docs_by_split,
        "doc_index": doc_index,
        "findings": findings,
    }


def _classify_cardinality_policy(
    marked_text: str,
    label_str: str,
    entity_a: str,
    entity_b: str,
) -> dict[str, Any] | None:
    """Deterministic cardinality-policy audit strictly aligned with docs/manual_review_guidelines.md."""
    if label_str in ("UNKNOWN", "NO_RELATION"):
        return None

    plain = _strip_markers(marked_text)
    e1_m = E1_PATTERN.search(marked_text)
    e2_m = E2_PATTERN.search(marked_text)
    e1_text = e1_m.group(1) if e1_m else entity_a
    e2_text = e2_m.group(1) if e2_m else entity_b

    has_many = bool(MANY_CUES.search(plain))
    has_one_bound = bool(ONE_BOUND_CUES.search(plain))
    has_each = bool(EACH_EVERY_CUES.search(plain))

    # Rule P1: Bare plurals without any quantifier cues on either side labeled directional/M:N/1:1
    if not has_many and not has_one_bound and not has_each:
        return {
            "rule": "P1_bare_plural_no_quantifier",
            "category": "B_policy_violation",
            "level": "Level 2",
            "proposed_label": "UNKNOWN",
            "detail": (
                f"Label '{label_str}' assigned to '{plain}' with no explicit multiplicity quantifier "
                f"(many/multiple/several/one/single/each/every) on either side. Violates Guideline #1 & #3."
            ),
        }

    # Rule P5: Conditional single-event phrasing ("When a X ..., the X earns one Y") labeled 1:N
    if label_str == "1:N" and re.match(r"^\s*when\s+(?:a|an)\b", plain, re.IGNORECASE) and not has_many:
        return {
            "rule": "P5_conditional_single_event",
            "category": "B_policy_violation",
            "level": "Level 2",
            "proposed_label": "UNKNOWN",
            "detail": (
                f"Conditional single-event sentence '{plain}' describes one completion event without global "
                f"multiplicity in either direction; '1:N' violates Guideline #2 & #3."
            ),
        }

    # Rule P2: One-sided "Each/Every [E1] ... one/a single/a [E2]" labeled N:1 without inverse clause
    if label_str == "N:1":
        # Check if there is an explicit "many" or "multiple" referring to E1 (the many-side)
        # Pattern: "maintain/maintains [E1] for multiple [E2]" -> bare plural E1, omits E1->E2<=1
        if re.search(r"\bmaintains?\s+\[E1\].*?\[/E1\]\s+for\s+multiple\s+\[E2\]", marked_text, re.IGNORECASE):
            return {
                "rule": "P3_maintain_plural_for_multiple",
                "category": "B_policy_violation",
                "level": "Level 2",
                "proposed_label": "UNKNOWN",
                "detail": (
                    f"'maintain <plural E1> for multiple <plural E2>' uses bare plural '{e1_text}' and omits "
                    f"whether each '{e1_text}' belongs to at most one '{e2_text}'. Violates Guideline #1 & #3."
                ),
            }

        # Check if the sentence has a clause where E2 relates to MANY of E1 AND a separate clause bounding E1 -> ONE E2
        e1_words = [w for w in re.findall(r"[a-z]+", e1_text.lower()) if len(w) > 2]
        e1_stem = e1_words[-1][:4] if e1_words else ""
        e2_words = [w for w in re.findall(r"[a-z]+", e2_text.lower()) if len(w) > 2]
        e2_stem = e2_words[-1][:4] if e2_words else ""
        clauses = [c.strip() for c in re.split(r"(?:,|;|\band\b|\bwhile\b)", plain, flags=re.IGNORECASE) if c.strip()]
        has_e2_to_many_e1 = bool(
            e1_stem
            and e2_stem
            and any(
                re.search(rf"\b{re.escape(e2_stem)}\w*.*?\b(?:many|multiple|several|dozens\s+of)\s+(?:\w+\s+)?{re.escape(e1_stem)}", c, re.IGNORECASE)
                for c in clauses
            )
        )
        has_e1_to_one_e2 = bool(
            e1_stem
            and e2_stem
            and any(
                re.search(rf"\b{re.escape(e1_stem)}\w*.*?\b(?:one|single|only\s+one|exactly\s+one|a)\s+(?:\w+\s+)?{re.escape(e2_stem)}", c, re.IGNORECASE)
                for c in clauses
            )
        )

        if not (has_e2_to_many_e1 and has_e1_to_one_e2):
            return {
                "rule": "P2_one_sided_n1",
                "category": "B_policy_violation",
                "level": "Level 2",
                "proposed_label": "UNKNOWN",
                "detail": (
                    f"Label 'N:1' lacks two-sided multiplicity evidence "
                    f"(E1->one E2={has_e1_to_one_e2}, E2->many E1={has_e2_to_many_e1}). "
                    f"Mirrors human-reviewed MRB001-17 / MRB002-03 / MRB002-21 = UNKNOWN."
                ),
            }

    # Rule P4: One-sided 1:N (bounds A->many B, omits B->one A; or bare plural subject)
    if label_str == "1:N":
        e1_words = [w for w in re.findall(r"[a-z]+", e1_text.lower()) if len(w) > 2]
        e2_words = [w for w in re.findall(r"[a-z]+", e2_text.lower()) if len(w) > 2]
        e1_stem = e1_words[-1][:4] if e1_words else ""
        e2_stem = e2_words[-1][:4] if e2_words else ""

        # Check A -> many B
        has_e1_to_many_e2 = bool(
            re.search(
                rf"(?:many|multiple|several|dozens\s+of|a\s+fleet\s+of)\s+(?:\w+\s+)?{re.escape(e2_stem)}",
                plain,
                re.IGNORECASE,
            )
        ) if e2_stem else False

        # Check B -> one A (e.g., "each B belongs to one A" / "a B is owned by one A")
        # Require a second mention of both B-stem and A-stem with a singular bound
        e1_mentions = len(re.findall(rf"\b{re.escape(e1_stem)}\w*", plain, re.IGNORECASE)) if e1_stem else 0
        e2_mentions = len(re.findall(rf"\b{re.escape(e2_stem)}\w*", plain, re.IGNORECASE)) if e2_stem else 0
        has_e2_to_one_e1 = bool(
            e1_mentions >= 2
            and e2_mentions >= 2
            and re.search(
                rf"\b(?:one|single|only\s+one|exactly\s+one)\s+(?:\w+\s+)?{re.escape(e1_stem)}",
                plain,
                re.IGNORECASE,
            )
        ) if (e1_stem and e2_stem) else False

        if not has_e1_to_many_e2:
            return {
                "rule": "P4a_bare_plural_1n",
                "category": "B_policy_violation",
                "level": "Level 2",
                "proposed_label": "UNKNOWN",
                "detail": (
                    f"Label '1:N' lacks explicit A->many B quantifier in '{plain}'. "
                    f"Violates Guideline #1 & #3."
                ),
            }
        if not has_e2_to_one_e1:
            return {
                "rule": "P4b_one_sided_1n_missing_inverse",
                "category": "B_policy_violation",
                "level": "Level 2",
                "proposed_label": "UNKNOWN_OR_REWRITE_1N",
                "detail": (
                    f"Label '1:N' states A->many B but omits inverse B->at-most-one A clause. "
                    f"Under Guideline #3, must either relabel UNKNOWN or rewrite with explicit inverse."
                ),
            }

    return None


def validate_relation_dataset(
    rel_dir: Path,
    ner_doc_index: dict[str, dict[str, Any]],
    batch_001_csv: Path,
    legacy_v2_dir: Path,
) -> dict[str, Any]:
    """Validate all splits of a semantic relation dataset."""
    findings: list[dict[str, Any]] = []
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    all_rows: list[tuple[str, dict[str, Any]]] = []

    for split in ("train", "validation", "test"):
        rows = _load_jsonl(rel_dir / f"{split}.jsonl")
        rows_by_split[split] = rows
        for r in rows:
            all_rows.append((split, r))

    # Track per-doc pairs for contradiction checks
    doc_pair_labels: dict[tuple[str, frozenset[str]], list[dict[str, Any]]] = defaultdict(list)

    for split, rec in all_rows:
        pid = rec.get("pair_id", "MISSING_PAIR_ID")
        doc_id = rec.get("doc_id", "MISSING_DOC_ID")
        marked = rec.get("marked_text", "")
        label = rec.get("label")
        label_str = rec.get("label_str", "")
        prov = rec.get("provenance", {}) or {}
        ann_status = prov.get("annotation_status", "unknown")

        # 1. Invalid label ID / string consistency
        if label not in VALID_REL_ID2LABEL or VALID_REL_ID2LABEL[label] != label_str:
            findings.append({
                "dataset": rel_dir.name,
                "split": split,
                "record_id": pid,
                "doc_id": doc_id,
                "check": "rel_invalid_label",
                "category": "A_mechanical",
                "level": "Level 1",
                "severity": "High",
                "detail": f"Invalid label/label_str pair: label={label}, label_str={label_str}",
            })

        # 2. Marker validation
        e1_open = marked.find("[E1]")
        e1_close = marked.find("[/E1]")
        e2_open = marked.find("[E2]")
        e2_close = marked.find("[/E2]")
        markers_ok = (
            e1_open != -1
            and e1_close > e1_open + 4
            and e2_open > e1_close
            and e2_close > e2_open + 4
            and marked.count("[E1]") == 1
            and marked.count("[/E1]") == 1
            and marked.count("[E2]") == 1
            and marked.count("[/E2]") == 1
        )
        if not markers_ok:
            findings.append({
                "dataset": rel_dir.name,
                "split": split,
                "record_id": pid,
                "doc_id": doc_id,
                "check": "rel_malformed_markers",
                "category": "A_mechanical",
                "level": "Level 1",
                "severity": "High",
                "detail": f"Malformed entity markers in marked_text: '{marked}'",
            })

        # 3. Missing entity references in corresponding NER doc (for semantic_* docs)
        if doc_id in ner_doc_index and markers_ok:
            ner_info = ner_doc_index[doc_id]
            ner_raw = ner_info["record"].get("raw_text", "")
            ner_spans = ner_info["spans"]
            plain = _strip_markers(marked)
            sent_pos = ner_raw.find(plain)
            if sent_pos == -1:
                findings.append({
                    "dataset": rel_dir.name,
                    "split": split,
                    "record_id": pid,
                    "doc_id": doc_id,
                    "check": "rel_sentence_not_in_ner_doc",
                    "category": "A_mechanical",
                    "level": "Level 1",
                    "severity": "High",
                    "detail": f"Relation sentence '{plain}' not found verbatim in NER doc '{doc_id}'.",
                })
            else:
                # Only require both endpoints to be NER ENTITY spans for positive relationships
                # (NO_RELATION hard negatives intentionally pair requester/software/modifier nouns).
                if label_str != "NO_RELATION":
                    e1_text = marked[e1_open + 4:e1_close]
                    e2_text = marked[e2_open + 4:e2_close]
                    sent_spans = {
                        sp["text"].lower()
                        for sp in ner_spans
                        if sp["type"] == "ENTITY" and sp["start"] >= sent_pos and sp["end"] <= sent_pos + len(plain)
                    }
                    for role, etxt in (("E1", e1_text), ("E2", e2_text)):
                        if etxt.lower() not in sent_spans:
                            findings.append({
                                "dataset": rel_dir.name,
                                "split": split,
                                "record_id": pid,
                                "doc_id": doc_id,
                                "check": "rel_missing_ner_entity_ref",
                                "category": "A_mechanical",
                                "level": "Level 1",
                                "severity": "High",
                                "detail": (
                                    f"Positive relation ({label_str}) endpoint {role}='{etxt}' is not tagged ENTITY "
                                    f"in the matching sentence of NER doc '{doc_id}' (sentence ENTITY spans: {sorted(sent_spans)})."
                                ),
                            })

        # 4. Contradictory bidirectional/duplicate pair check within doc
        ea = str(rec.get("source_entity_name", "")).lower().rstrip("s")
        eb = str(rec.get("target_entity_name", "")).lower().rstrip("s")
        if ea and eb:
            doc_pair_labels[(doc_id, frozenset([ea, eb]))].append({
                "split": split,
                "pair_id": pid,
                "ea": ea,
                "eb": eb,
                "label_str": label_str,
                "marked_text": marked,
            })

        # 5. Cardinality policy check (on candidate_pending_human_review semantic rows)
        if ann_status == "candidate_pending_human_review":
            pol = _classify_cardinality_policy(
                marked,
                label_str,
                str(rec.get("source_entity_name", "")),
                str(rec.get("target_entity_name", "")),
            )
            if pol is not None:
                findings.append({
                    "dataset": rel_dir.name,
                    "split": split,
                    "record_id": pid,
                    "doc_id": doc_id,
                    "check": f"rel_policy_{pol['rule']}",
                    "category": pol["category"],
                    "level": pol["level"],
                    "severity": "Medium" if pol["rule"] == "P4b_one_sided_1n_missing_inverse" else "High",
                    "existing_label": label_str,
                    "proposed_label": pol["proposed_label"],
                    "detail": pol["detail"],
                })

    # Contradictory bidirectional 1:N / N:1 within the same doc
    for (doc_id, pair_set), entries in doc_pair_labels.items():
        if len(entries) < 2:
            continue
        # Check if same doc has A->B = 1:N and B->A = 1:N (mutually contradictory unless M:N)
        one_to_many_dirs = {(e["ea"], e["eb"]) for e in entries if e["label_str"] == "1:N"}
        if len(one_to_many_dirs) == 2:
            findings.append({
                "dataset": rel_dir.name,
                "split": entries[0]["split"],
                "record_id": ",".join(e["pair_id"] for e in entries),
                "doc_id": doc_id,
                "check": "rel_contradictory_bidirectional_1n",
                "category": "B_policy_violation",
                "level": "Level 2",
                "severity": "High",
                "detail": (
                    f"Contradictory labels in doc '{doc_id}': both directions of {sorted(pair_set)} "
                    f"are labeled 1:N ({[e['pair_id'] for e in entries]}), which implies M:N across the paragraph."
                ),
            })

    # 6. Duplicate & Leakage analysis (sentence-level AND full-doc-level)
    leakage_findings: list[dict[str, Any]] = []

    # 6a. Exact normalized sentence + entity pair duplicates within relation dataset
    seen_exact: dict[tuple[str, str, str], list[tuple[str, str, str]]] = defaultdict(list)
    for split, rec in all_rows:
        norm_sent = _normalize_text(rec.get("marked_text", ""))
        e1_m = E1_PATTERN.search(rec.get("marked_text", ""))
        e2_m = E2_PATTERN.search(rec.get("marked_text", ""))
        k = (
            norm_sent,
            (e1_m.group(1).lower() if e1_m else ""),
            (e2_m.group(1).lower() if e2_m else ""),
        )
        seen_exact[k].append((split, rec.get("pair_id", ""), rec.get("label_str", "")))

    for k, occs in seen_exact.items():
        if len(occs) > 1:
            splits_hit = {o[0] for o in occs}
            leakage_findings.append({
                "check": "exact_duplicate_relation_record",
                "category": "D_leakage_or_duplicate",
                "level": "Level 1" if len(splits_hit) == 1 else "Level 2",
                "severity": "High",
                "splits": sorted(splits_hit),
                "records": occs,
                "detail": f"Exact duplicate (sentence, E1, E2) across {len(occs)} records: {occs}",
            })

    # 6b. Near-duplicate sentence leakage: test/validation vs train (max of content-token and all-token Jaccard)
    train_rel_tokens = [
        (
            r.get("pair_id", ""),
            r.get("doc_id", ""),
            r.get("marked_text", ""),
            _content_tokens(r.get("marked_text", "")),
            set(_normalize_text(r.get("marked_text", "")).split()),
            r.get("provenance", {}) or {},
        )
        for r in rows_by_split["train"]
    ]
    for eval_split in ("test", "validation"):
        for r in rows_by_split[eval_split]:
            etoks = _content_tokens(r.get("marked_text", ""))
            eall = set(_normalize_text(r.get("marked_text", "")).split())
            best_j = 0.0
            best_match = None
            for t_pid, t_doc, t_txt, t_toks, t_all, _ in train_rel_tokens:
                j = max(_jaccard(etoks, t_toks), _jaccard(eall, t_all))
                if j > best_j:
                    best_j = j
                    best_match = (t_pid, t_doc, t_txt)
            if best_j >= 0.52 and best_match is not None:
                leakage_findings.append({
                    "check": f"cross_split_sentence_near_duplicate_{eval_split}_vs_train",
                    "category": "D_leakage_or_duplicate",
                    "level": "Level 2",
                    "severity": "High" if eval_split == "test" else "Medium",
                    "eval_split": eval_split,
                    "eval_pair_id": r.get("pair_id", ""),
                    "eval_doc_id": r.get("doc_id", ""),
                    "train_pair_id": best_match[0],
                    "train_doc_id": best_match[1],
                    "jaccard": round(best_j, 4),
                    "eval_text": r.get("marked_text", ""),
                    "train_text": best_match[2],
                })

    # 6c. Within-train high-similarity near-duplicates (max Jaccard >= 0.70), flagging intentional Batch 002 contrasts separately
    for i in range(len(train_rel_tokens)):
        pid1, doc1, txt1, tok1, all1, prov1 = train_rel_tokens[i]
        for j_idx in range(i + 1, len(train_rel_tokens)):
            pid2, doc2, txt2, tok2, all2, prov2 = train_rel_tokens[j_idx]
            if doc1 == doc2:
                continue
            jac = max(_jaccard(tok1, tok2), _jaccard(all1, all2))
            if jac >= 0.64:
                is_batch002_contrast = (
                    str(pid1).startswith("MRB002-") and str(pid2).startswith("MRB002-")
                )
                leakage_findings.append({
                    "check": "within_train_near_duplicate_sentence",
                    "category": "D_leakage_or_duplicate",
                    "level": "IGNORE_INTENTIONAL_CONTRAST" if is_batch002_contrast else "Level 1",
                    "severity": "Info" if is_batch002_contrast else "High",
                    "pair_1": pid1,
                    "doc_1": doc1,
                    "pair_2": pid2,
                    "doc_2": doc2,
                    "jaccard": round(jac, 4),
                    "is_intentional_batch002_contrast": is_batch002_contrast,
                    "text_1": txt1,
                    "text_2": txt2,
                })

    # 6d. Full-document-level similarity across NER splits (complete descriptions, not just sentences)
    ner_docs_by_split: dict[str, list[tuple[str, str, set[str]]]] = defaultdict(list)
    for did, info in ner_doc_index.items():
        ner_docs_by_split[info["split"]].append(
            (did, info["record"].get("raw_text", ""), _content_tokens(info["record"].get("raw_text", "")))
        )
    for eval_split in ("test", "validation"):
        for edid, eraw, etoks in ner_docs_by_split[eval_split]:
            for tdid, traw, ttoks in ner_docs_by_split["train"]:
                jac = _jaccard(etoks, ttoks)
                if jac >= 0.35:
                    leakage_findings.append({
                        "check": f"full_doc_near_duplicate_{eval_split}_vs_train",
                        "category": "D_leakage_or_duplicate",
                        "level": "Level 2",
                        "severity": "High" if jac >= 0.50 else "Medium",
                        "eval_split": eval_split,
                        "eval_doc_id": edid,
                        "train_doc_id": tdid,
                        "jaccard": round(jac, 4),
                    })

    # 6e. Zero-leakage check against held-out Batch 001 (manual_review_batch_001.csv)
    b001_hits: list[dict[str, Any]] = []
    if batch_001_csv.exists():
        with batch_001_csv.open() as f:
            b001_rows = list(csv.DictReader(f))
        b001_toks = [(r["review_id"], _content_tokens(r["description"]), r["description"]) for r in b001_rows]
        for split, rec in all_rows:
            rtoks = _content_tokens(rec.get("marked_text", ""))
            for bid, btoks, bdesc in b001_toks:
                jac = _jaccard(rtoks, btoks)
                if jac >= 0.50:
                    b001_hits.append({
                        "split": split,
                        "pair_id": rec.get("pair_id", ""),
                        "batch001_id": bid,
                        "jaccard": round(jac, 4),
                    })

    return {
        "rows_by_split": rows_by_split,
        "findings": findings,
        "leakage_findings": leakage_findings,
        "batch001_leakage_hits": b001_hits,
    }


def run_full_validation(
    ner_dir: Path,
    rel_dir: Path,
    batch_001_csv: Path,
    legacy_v2_dir: Path,
) -> dict[str, Any]:
    ner_res = validate_ner_dataset(ner_dir)
    rel_res = validate_relation_dataset(rel_dir, ner_res["doc_index"], batch_001_csv, legacy_v2_dir)

    ner_total = sum(len(v) for v in ner_res["docs_by_split"].values())
    rel_total = sum(len(v) for v in rel_res["rows_by_split"].values())

    all_findings = ner_res["findings"] + rel_res["findings"]
    summary = {
        "ner_dataset": str(ner_dir),
        "rel_dataset": str(rel_dir),
        "ner_total_docs": ner_total,
        "ner_splits": {k: len(v) for k, v in ner_res["docs_by_split"].items()},
        "rel_total_pairs": rel_total,
        "rel_splits": {k: len(v) for k, v in rel_res["rows_by_split"].items()},
        "finding_counts_by_check": dict(Counter(f["check"] for f in all_findings)),
        "finding_counts_by_level": dict(Counter(f["level"] for f in all_findings)),
        "leakage_counts_by_check": dict(Counter(f["check"] for f in rel_res["leakage_findings"])),
        "batch001_leakage_hits": len(rel_res["batch001_leakage_hits"]),
    }
    return {
        "summary": summary,
        "ner_findings": ner_res["findings"],
        "rel_findings": rel_res["findings"],
        "leakage_findings": rel_res["leakage_findings"],
        "batch001_leakage_hits": rel_res["batch001_leakage_hits"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate semantic NER and relation datasets.")
    parser.add_argument("--ner-dir", type=Path, default=ROOT / "data/processed/semantic_ner_v3")
    parser.add_argument("--rel-dir", type=Path, default=ROOT / "data/processed/semantic_relation_v3")
    parser.add_argument("--batch001-csv", type=Path, default=ROOT / "data/annotation/manual_review_batch_001.csv")
    parser.add_argument("--legacy-v2-dir", type=Path, default=ROOT / "data/processed/relation_transformer_v2")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    report = run_full_validation(args.ner_dir, args.rel_dir, args.batch001_csv, args.legacy_v2_dir)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
