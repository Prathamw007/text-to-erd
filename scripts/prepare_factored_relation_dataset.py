#!/usr/bin/env python3
"""Build an isolated factored Model 2 relation dataset (P2.1).

Transforms `data/processed/semantic_relation_wave3_contrastive/` (READ-ONLY)
into three independently supervised targets:

1. `exist`:  {"NO": 0, "YES": 1}
2. `dir_12`: {"ONE": 0, "MANY": 1, "UNKNOWN": 2}   (max E2 per 1 E1)
3. `dir_21`: {"ONE": 0, "MANY": 1, "UNKNOWN": 2}   (max E1 per 1 E2)

For `NO_RELATION` rows (`exist == "NO"`), directional loss targets are masked
(`dir_12_masked_id = -100`, `dir_21_masked_id = -100`, `dir_loss_mask = False`).

Never modifies existing datasets, annotations, models, or benchmark files.
Outputs exclusively into `data/processed/relation_factored_v1/`.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.engine.schema_generator import singularize_token

SOURCE_DIR = ROOT / "data" / "processed" / "semantic_relation_wave3_contrastive"
OUTPUT_DIR = ROOT / "data" / "processed" / "relation_factored_v1"
BATCH001_PATH = ROOT / "data" / "annotation" / "manual_review_batch_001.csv"
BENCH_GEN_PATH = ROOT / "data" / "benchmarks" / "bench_gen_v1.json"

EXIST_LABEL2ID: dict[str, int] = {"NO": 0, "YES": 1}
EXIST_ID2LABEL: dict[int, str] = {0: "NO", 1: "YES"}
DIR_LABEL2ID: dict[str, int] = {"ONE": 0, "MANY": 1, "UNKNOWN": 2}
DIR_ID2LABEL: dict[int, str] = {0: "ONE", 1: "MANY", 2: "UNKNOWN"}
MASKED_IGNORE_INDEX = -100

SIX_CLASS_EXPECTED_DIRS: dict[str, tuple[str, str]] = {
    "1:1": ("ONE", "ONE"),
    "1:N": ("MANY", "ONE"),
    "N:1": ("ONE", "MANY"),
    "M:N": ("MANY", "MANY"),
}

# Manually verified factored directional targets for all 24 human-reviewed
# (Batch 002) and human-approved (Wave 3 contrastive) UNKNOWN rows.
# Every entry is also cross-checked against `extract_directional_evidence()`.
HUMAN_VERIFIED_UNKNOWN_FACTORED_MAP: dict[str, tuple[str, str]] = {
    # Batch 002 (human_verified) — 10 UNKNOWN rows
    "MRB002-01": ("UNKNOWN", "MANY"),     # Mentors advise apprentices, and each apprentice can work with multiple mentors.
    "MRB002-03": ("ONE", "UNKNOWN"),      # Each satellite transmits telemetry to a single ground station.
    "MRB002-05": ("UNKNOWN", "UNKNOWN"),  # A technician calibrates a turbine during scheduled maintenance.
    "MRB002-12": ("UNKNOWN", "UNKNOWN"),  # A customs broker inspects an import manifest.
    "MRB002-15": ("UNKNOWN", "MANY"),     # Opticians fit prescription frames, and each prescription frame can be adjusted by multiple opticians.
    "MRB002-19": ("MANY", "UNKNOWN"),     # A vineyard cultivates multiple grape parcels during autumn.
    "MRB002-21": ("ONE", "UNKNOWN"),      # Each laboratory sample is processed by one centrifuge.
    "MRB002-24": ("UNKNOWN", "UNKNOWN"),  # A botanist catalogs rare ferns inside a conservatory.
    "MRB002-28": ("UNKNOWN", "MANY"),     # Each surgical suite schedules operations, and an operation can use several surgical suites over time.
    "MRB002-29": ("UNKNOWN", "UNKNOWN"),  # A coastal lighthouse guides passing ships during coastal fog.
    # Wave 3 human-approved contrastive (train) — 12 UNKNOWN rows
    "W3C-01-UNK": ("UNKNOWN", "MANY"),    # Biologists monitor reef zones, and each reef zone can be monitored by several biologists.
    "W3C-02-UNK": ("UNKNOWN", "MANY"),    # Rangers patrol trail corridors; every trail corridor is patrolled by multiple rangers.
    "W3C-03-UNK": ("MANY", "UNKNOWN"),    # Each fault segment is measured by numerous seismic stations, while seismic stations measure fault segments.
    "W3C-04-UNK": ("UNKNOWN", "MANY"),    # Dossiers are annotated by reporters, and every reporter can annotate multiple dossiers.
    "W3C-05-UNK": ("UNKNOWN", "MANY"),    # An inspector certifies a viaduct, and each viaduct can be certified by more than one inspector.
    "W3C-06-UNK": ("UNKNOWN", "MANY"),    # Agronomists evaluate cultivars that can be evaluated by several agronomists.
    "W3C-07-UNK": ("MANY", "UNKNOWN"),    # Each substation balances multiple feeder lines during peak winter load.
    "W3C-08-UNK": ("MANY", "UNKNOWN"),    # Conservators restore artifact batches, whereas each [E1]artifact batch[/E1] can be restored by multiple [E2]conservators[/E2].
    "W3C-09-UNK": ("UNKNOWN", "MANY"),    # Geneticists analyze cohorts, and a cohort may be analyzed by various geneticists.
    "W3C-10-UNK": ("MANY", "UNKNOWN"),    # Every firmware build can be signed by multiple auditors; auditors sign firmware builds.
    "W3C-11-UNK": ("UNKNOWN", "MANY"),    # Fire crews defend containment sectors, and each containment sector can be defended by multiple fire crews.
    "W3C-12-UNK": ("MANY", "UNKNOWN"),    # Each survey vessel calibrates multiple buoy stations, and a buoy station can be calibrated by a survey vessel.
    # Wave 3 human-approved contrastive (probe) — 2 UNKNOWN rows
    "W3C-13-UNK": ("UNKNOWN", "MANY"),    # Cellists rehearse with ensembles, and every ensemble rehearses with several cellists.
    "W3C-14-UNK": ("MANY", "UNKNOWN"),    # Customs agents consult tariff schedules, and every [E1]tariff schedule[/E1] can be consulted by numerous [E2]customs agents[/E2].
}

_MARKER_RE = re.compile(r"\[/?E[12]\]")
_E1_RE = re.compile(r"\[E1\](.*?)\[/E1\]")
_E2_RE = re.compile(r"\[E2\](.*?)\[/E2\]")
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:,\s*(?:and|while|whereas|but|where)\b|;\s*|\bwhile\b|\bwhereas\b)",
    re.I,
)
_REL_CLAUSE_BOUND_RE = re.compile(
    r"\b(?:that|which)\s+(?:can|may|must|will)\s+(?:each\s+)?be\b",
    re.I,
)
_ANAPHOR_BLOCK_RE = re.compile(
    r"\b(?:that\s+[a-z]+|this\s+[a-z]+|it|its|they|them|their|each\s+of\s+them|each\s+one)\b",
    re.I,
)

_MANY_QUANT_RE = re.compile(
    r"(?:^|\b)(?:many|multiple|several|numerous|various|lots of|more than one|one or more|dozens of|up to \d+|between \d+ and \d+)\s+(?:[a-z]+\s+){0,2}$",
    re.I,
)
_ONE_QUANT_RE = re.compile(
    r"(?:^|\b)(?:one and only one|exactly one|only one|at most one|only that|a single|one single|single|one|1)(?:\s+(?:active|primary|dedicated|single|central|deepwater|lead|valid))?\s+(?:[a-z]+\s+){0,1}$",
    re.I,
)
_DIST_SUBJ_RE = re.compile(
    r"(?:^|\b)(?:each|every|any|an individual|a single|one single|one|that|a|an)(?:\s+(?:active|primary|single))?\s+(?:[a-z]+\s+){0,1}$",
    re.I,
)


def strip_markers(marked_text: str) -> str:
    return _MARKER_RE.sub("", marked_text)


def _phrase_pattern(phrase: str) -> str:
    toks = re.findall(r"[a-z0-9]+", phrase.lower())
    if not toks:
        return ""
    parts: list[str] = []
    for t in toks:
        s = singularize_token(t)
        if s.endswith("y") and len(s) > 2 and s[-2] not in "aeiou":
            parts.append(f"(?:{re.escape(s)}|{re.escape(s[:-1])}ies|{re.escape(s)}s)")
        elif s != t:
            parts.append(f"(?:{re.escape(s)}(?:es|s)?|{re.escape(t)})")
        else:
            parts.append(f"{re.escape(s)}(?:es|s)?")
    return r"\b" + r"[\s-]+".join(parts) + r"\b"


def _find_mentions_in_clause(clause: str, phrase: str) -> list[tuple[int, int]]:
    pat = _phrase_pattern(phrase)
    if not pat:
        return []
    hits = [(m.start(), m.end()) for m in re.finditer(pat, clause, re.I)]
    if not hits:
        toks = re.findall(r"[a-z0-9]+", phrase.lower())
        if len(toks) >= 2:
            head_pat = _phrase_pattern(toks[-1])
            if head_pat:
                hits = [(m.start(), m.end()) for m in re.finditer(head_pat, clause, re.I)]
    return hits


def _disambiguate_overlapping_mentions(
    hits_a: list[tuple[int, int]],
    hits_b: list[tuple[int, int]],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Remove shorter mentions that fall completely inside a longer mention of the other entity
    (e.g. 'guild' matched inside 'guild master')."""

    def _contained_in_longer(span: tuple[int, int], others: list[tuple[int, int]]) -> bool:
        s, e = span
        return any(os <= s and e <= oe and (oe - os) > (e - s) for os, oe in others)

    clean_a = [h for h in hits_a if not _contained_in_longer(h, hits_b)]
    clean_b = [h for h in hits_b if not _contained_in_longer(h, hits_a)]
    return clean_a, clean_b


def _quantifier_type(prefix: str) -> str:
    p = prefix[-50:]
    if _MANY_QUANT_RE.search(p):
        return "MANY"
    if _ONE_QUANT_RE.search(p):
        return "ONE"
    if _DIST_SUBJ_RE.search(p):
        return "DIST_SG"
    return "BARE"


def join_directional_bound(a: str, b: str) -> str:
    """Bounded join lattice on {UNKNOWN, ONE, MANY, CONFLICT}."""
    if a == "UNKNOWN":
        return b
    if b == "UNKNOWN":
        return a
    return a if a == b else "CONFLICT"


def map_factored_to_six_class(exist: str, dir_12: str, dir_21: str) -> str:
    """Deterministic mapping from factored targets to the 6-class ERD label."""
    if exist == "NO":
        return "NO_RELATION"
    if dir_12 == "ONE" and dir_21 == "ONE":
        return "1:1"
    if dir_12 == "MANY" and dir_21 == "ONE":
        return "1:N"
    if dir_12 == "ONE" and dir_21 == "MANY":
        return "N:1"
    if dir_12 == "MANY" and dir_21 == "MANY":
        return "M:N"
    return "UNKNOWN"


def extract_directional_evidence(marked_text: str) -> tuple[str, str]:
    """Extract text-grounded `(dir_12, dir_21)` bounds from `marked_text`.

    Does NOT infer multiplicity from bare plural nouns alone.
    """
    m1 = _E1_RE.search(marked_text)
    m2 = _E2_RE.search(marked_text)
    if m1 is None or m2 is None:
        return "UNKNOWN", "UNKNOWN"

    e1_text = m1.group(1).strip()
    e2_text = m2.group(1).strip()
    plain = strip_markers(marked_text)
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(plain) if c.strip()]

    d12, d21 = "UNKNOWN", "UNKNOWN"

    for cl in clauses:
        # Handle relative-clause passive reciprocal ("evaluates multiple cultivars that can each be evaluated by several agronomists")
        rel_m = _REL_CLAUSE_BOUND_RE.search(cl)
        sub_clauses = [cl]
        if rel_m is not None:
            left = cl[: rel_m.start()].strip()
            right = cl[rel_m.start() :].strip()
            # Re-attach the relative clause's antecedent entity onto `right`
            l1, l2 = _disambiguate_overlapping_mentions(
                _find_mentions_in_clause(left, e1_text),
                _find_mentions_in_clause(left, e2_text),
            )
            if l1 and l2:
                ant_text = e2_text if l2[-1][1] > l1[-1][1] else e1_text
                sub_clauses = [left, f"Each {ant_text} {right}"]

        for scl in sub_clauses:
            h1, h2 = _disambiguate_overlapping_mentions(
                _find_mentions_in_clause(scl, e1_text),
                _find_mentions_in_clause(scl, e2_text),
            )
            if not h1 or not h2:
                continue
            s1, e1_end = h1[0]
            s2, e2_end = h2[0]
            if s1 < s2:
                q1 = _quantifier_type(scl[:s1])
                q2 = _quantifier_type(scl[e1_end:s2])
                if q1 in ("DIST_SG", "ONE"):
                    if q2 == "MANY":
                        d12 = join_directional_bound(d12, "MANY")
                    elif q2 == "ONE":
                        d12 = join_directional_bound(d12, "ONE")
                elif q1 == "MANY" and q2 == "ONE":
                    d12 = join_directional_bound(d12, "ONE")
                    d21 = join_directional_bound(d21, "MANY")
                elif q1 == "BARE" and q2 == "MANY":
                    d12 = join_directional_bound(d12, "MANY")
            else:
                q2 = _quantifier_type(scl[:s2])
                q1 = _quantifier_type(scl[e2_end:s1])
                if q2 in ("DIST_SG", "ONE"):
                    if q1 == "MANY":
                        d21 = join_directional_bound(d21, "MANY")
                    elif q1 == "ONE":
                        d21 = join_directional_bound(d21, "ONE")
                elif q2 == "MANY" and q1 == "ONE":
                    d21 = join_directional_bound(d21, "ONE")
                    d12 = join_directional_bound(d12, "MANY")
                elif q2 == "BARE" and q1 == "MANY":
                    d21 = join_directional_bound(d21, "MANY")

    return d12, d21


def build_factored_record(
    row: dict[str, Any],
    *,
    exist: str,
    dir_12: str,
    dir_21: str,
    conversion_rule: str,
    is_augmented: bool = False,
    augmentation_type: str | None = None,
    pair_id_override: str | None = None,
    marked_text_override: str | None = None,
    source_entity_id_override: str | None = None,
    target_entity_id_override: str | None = None,
    source_entity_name_override: str | None = None,
    target_entity_name_override: str | None = None,
) -> dict[str, Any]:
    """Construct a clean factored record with explicit directional loss masking."""
    dir_loss_mask = exist == "YES"
    d12_id = DIR_LABEL2ID[dir_12]
    d21_id = DIR_LABEL2ID[dir_21]
    return {
        "pair_id": pair_id_override or row["pair_id"],
        "original_pair_id": row["pair_id"],
        "doc_id": row["doc_id"],
        "domain": row.get("domain", ""),
        "sentence_index": row.get("sentence_index", 0),
        "source_entity_id": source_entity_id_override or row["source_entity_id"],
        "target_entity_id": target_entity_id_override or row["target_entity_id"],
        "source_entity_name": source_entity_name_override or row["source_entity_name"],
        "target_entity_name": target_entity_name_override or row["target_entity_name"],
        "marked_text": marked_text_override or row["marked_text"],
        "original_label_str": row["label_str"],
        "exist": exist,
        "exist_id": EXIST_LABEL2ID[exist],
        "dir_12": dir_12,
        "dir_12_id": d12_id,
        "dir_12_masked_id": d12_id if dir_loss_mask else MASKED_IGNORE_INDEX,
        "dir_21": dir_21,
        "dir_21_id": d21_id,
        "dir_21_masked_id": d21_id if dir_loss_mask else MASKED_IGNORE_INDEX,
        "dir_loss_mask": dir_loss_mask,
        "mapped_six_class": map_factored_to_six_class(exist, dir_12, dir_21),
        "conversion_rule": conversion_rule,
        "is_augmented": is_augmented,
        "augmentation_type": augmentation_type,
        "sample_weight": float(row.get("sample_weight", 1.0)),
        "provenance": row.get("provenance", {}),
    }


def transform_row(row: dict[str, Any], split_name: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Transform one Wave 3 row into factored targets + complete audit entry."""
    pair_id = row["pair_id"]
    orig_label = row["label_str"]
    prov = row.get("provenance", {})
    source_type = prov.get("source_type", "unknown")
    ann_status = prov.get("annotation_status", "unknown")
    mt = row["marked_text"]

    def _audit(
        retained: bool,
        rule: str,
        exist: str | None,
        d12: str | None,
        d21: str | None,
        excl_reason: str | None = None,
        extracted: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        return {
            "split": split_name,
            "pair_id": pair_id,
            "doc_id": row["doc_id"],
            "source_type": source_type,
            "annotation_status": ann_status,
            "original_label": orig_label,
            "extracted_evidence": list(extracted) if extracted else None,
            "transformed_targets": {"exist": exist, "dir_12": d12, "dir_21": d21} if retained else None,
            "conversion_rule": rule,
            "retained": retained,
            "exclusion_reason": excl_reason,
            "marked_text": mt,
        }

    # 1. NO_RELATION -> (NO, UNKNOWN, UNKNOWN) with masked directional losses
    if orig_label == "NO_RELATION":
        rec = build_factored_record(
            row,
            exist="NO",
            dir_12="UNKNOWN",
            dir_21="UNKNOWN",
            conversion_rule="no_relation_direct",
        )
        return rec, _audit(True, "no_relation_direct", "NO", "UNKNOWN", "UNKNOWN")

    ev_d12, ev_d21 = extract_directional_evidence(mt)

    # 2. Human-verified / human-approved UNKNOWN rows (manually adjudicated & cross-checked)
    if pair_id in HUMAN_VERIFIED_UNKNOWN_FACTORED_MAP:
        expected_d12, expected_d21 = HUMAN_VERIFIED_UNKNOWN_FACTORED_MAP[pair_id]
        if (ev_d12, ev_d21) != (expected_d12, expected_d21):
            raise AssertionError(
                f"Extractor disagreed with manually verified human UNKNOWN row {pair_id}: "
                f"extracted={(ev_d12, ev_d21)} vs verified={(expected_d12, expected_d21)} | {mt}"
            )
        rec = build_factored_record(
            row,
            exist="YES",
            dir_12=expected_d12,
            dir_21=expected_d21,
            conversion_rule="human_verified_unknown_adjudicated",
        )
        return rec, _audit(
            True,
            "human_verified_unknown_adjudicated",
            "YES",
            expected_d12,
            expected_d21,
            extracted=(ev_d12, ev_d21),
        )

    # 3. Reciprocal 1:1 / 1:N / N:1 / M:N labels — retain ONLY if text supports both bounds
    if orig_label in SIX_CLASS_EXPECTED_DIRS:
        exp_d12, exp_d21 = SIX_CLASS_EXPECTED_DIRS[orig_label]
        if (ev_d12, ev_d21) == (exp_d12, exp_d21):
            rule = (
                "human_verified_reciprocal_exact"
                if source_type in ("human_verified", "human_approved_contrastive_wave3")
                else "reciprocal_evidence_verified"
            )
            rec = build_factored_record(
                row,
                exist="YES",
                dir_12=exp_d12,
                dir_21=exp_d21,
                conversion_rule=rule,
            )
            return rec, _audit(True, rule, "YES", exp_d12, exp_d21, extracted=(ev_d12, ev_d21))

        # Evidence does NOT support original 6-class claim -> exclude without silent relabeling
        if (ev_d12, ev_d21) == ("UNKNOWN", "UNKNOWN"):
            reason = f"bare_plural_or_unquantified_overclaim_as_{orig_label}"
        elif "UNKNOWN" in (ev_d12, ev_d21):
            reason = f"one_sided_evidence_overclaim_as_{orig_label}"
        else:
            reason = f"directional_evidence_mismatch_for_{orig_label}"
        return None, _audit(
            False,
            "excluded_evidence_mismatch",
            None,
            None,
            None,
            excl_reason=reason,
            extracted=(ev_d12, ev_d21),
        )

    # 4. Non-human UNKNOWN rows — consistent iff at least one direction is UNKNOWN (no conflict)
    if orig_label == "UNKNOWN":
        if "CONFLICT" in (ev_d12, ev_d21):
            return None, _audit(
                False,
                "excluded_unknown_conflict",
                None,
                None,
                None,
                excl_reason="conflicting_directional_quantifiers_in_unknown",
                extracted=(ev_d12, ev_d21),
            )
        if ev_d12 != "UNKNOWN" and ev_d21 != "UNKNOWN":
            return None, _audit(
                False,
                "excluded_unknown_fully_bounded_contradiction",
                None,
                None,
                None,
                excl_reason="both_directions_explicitly_bounded_contradicts_UNKNOWN",
                extracted=(ev_d12, ev_d21),
            )
        rule = (
            "unknown_bare_or_unquantified"
            if (ev_d12, ev_d21) == ("UNKNOWN", "UNKNOWN")
            else "unknown_one_sided_quantified"
        )
        rec = build_factored_record(
            row,
            exist="YES",
            dir_12=ev_d12,
            dir_21=ev_d21,
            conversion_rule=rule,
        )
        return rec, _audit(True, rule, "YES", ev_d12, ev_d21, extracted=(ev_d12, ev_d21))

    return None, _audit(
        False,
        "excluded_unrecognized_label",
        None,
        None,
        None,
        excl_reason=f"unrecognized_label_{orig_label}",
    )


def swap_entity_markers(marked_text: str) -> str:
    """Swap [E1]...[/E1] and [E2]...[/E2] markers cleanly without collisions."""
    tmp = marked_text.replace("[E1]", "__TMP_E1_OPEN__").replace("[/E1]", "__TMP_E1_CLOSE__")
    tmp = tmp.replace("[E2]", "[E1]").replace("[/E2]", "[/E1]")
    return tmp.replace("__TMP_E1_OPEN__", "[E2]").replace("__TMP_E1_CLOSE__", "[/E2]")


def make_swapped_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Create the exact E1 <-> E2 marker-swapped twin of a factored training row."""
    swapped_mt = swap_entity_markers(rec["marked_text"])
    dir_loss_mask = rec["exist"] == "YES"
    new_d12 = rec["dir_21"]
    new_d21 = rec["dir_12"]
    new_d12_id = DIR_LABEL2ID[new_d12]
    new_d21_id = DIR_LABEL2ID[new_d21]
    return {
        **rec,
        "pair_id": f"{rec['pair_id']}__swap",
        "source_entity_id": rec["target_entity_id"],
        "target_entity_id": rec["source_entity_id"],
        "source_entity_name": rec["target_entity_name"],
        "target_entity_name": rec["source_entity_name"],
        "marked_text": swapped_mt,
        "dir_12": new_d12,
        "dir_12_id": new_d12_id,
        "dir_12_masked_id": new_d12_id if dir_loss_mask else MASKED_IGNORE_INDEX,
        "dir_21": new_d21,
        "dir_21_id": new_d21_id,
        "dir_21_masked_id": new_d21_id if dir_loss_mask else MASKED_IGNORE_INDEX,
        "mapped_six_class": map_factored_to_six_class(rec["exist"], new_d12, new_d21),
        "is_augmented": True,
        "augmentation_type": (
            f"{rec['augmentation_type']}+entity_marker_swap"
            if rec.get("augmentation_type")
            else "entity_marker_swap"
        ),
    }


def split_reciprocal_clauses(rec: dict[str, Any]) -> list[dict[str, Any]]:
    """Conservatively split a reciprocal two-clause training sentence into standalone
    one-sided clauses ONLY when each clause independently expresses a valid,
    non-anaphoric directional constraint consistent with the parent record."""
    if rec["exist"] != "YES" or rec["dir_12"] == "UNKNOWN" or rec["dir_21"] == "UNKNOWN":
        return []

    mt = rec["marked_text"]
    m1 = _E1_RE.search(mt)
    m2 = _E2_RE.search(mt)
    if m1 is None or m2 is None:
        return []
    e1_text = m1.group(1).strip()
    e2_text = m2.group(1).strip()

    plain = strip_markers(mt)
    raw_clauses = [c.strip().rstrip(".") for c in _CLAUSE_SPLIT_RE.split(plain) if c.strip()]
    if len(raw_clauses) < 2:
        return []

    out: list[dict[str, Any]] = []
    for cl_idx, cl in enumerate(raw_clauses):
        # Never split clauses that rely on cross-clause anaphora ("that policy", "it", etc.)
        if _ANAPHOR_BLOCK_RE.search(cl):
            continue
        h1, h2 = _disambiguate_overlapping_mentions(
            _find_mentions_in_clause(cl, e1_text),
            _find_mentions_in_clause(cl, e2_text),
        )
        if not h1 or not h2:
            continue
        s1, e1_end = h1[0]
        s2, e2_end = h2[0]
        # Verify strictly non-overlapping spans
        if not (e1_end <= s2 or e2_end <= s1):
            continue

        # Build clean sentence with [E1] and [E2] markers preserving parent entity identities
        spans_sorted = sorted([(s1, e1_end, "E1"), (s2, e2_end, "E2")], key=lambda x: x[0])
        (a_s, a_e, a_tag), (b_s, b_e, b_tag) = spans_sorted
        cl_cap = cl[0].upper() + cl[1:] if cl else cl
        marked_cl = (
            f"{cl_cap[:a_s]}[{a_tag}]{cl_cap[a_s:a_e]}[/{a_tag}]"
            f"{cl_cap[a_e:b_s]}[{b_tag}]{cl_cap[b_s:b_e]}[/{b_tag}]{cl_cap[b_e:]}."
        )

        cl_d12, cl_d21 = extract_directional_evidence(marked_cl)
        # Accept ONLY when this isolated clause establishes exactly ONE directional bound
        # and that bound agrees with the parent sentence!
        if cl_d12 != "UNKNOWN" and cl_d21 == "UNKNOWN" and cl_d12 == rec["dir_12"]:
            pass
        elif cl_d21 != "UNKNOWN" and cl_d12 == "UNKNOWN" and cl_d21 == rec["dir_21"]:
            pass
        else:
            continue

        out.append(
            {
                **rec,
                "pair_id": f"{rec['pair_id']}__clause{cl_idx}",
                "marked_text": marked_cl,
                "dir_12": cl_d12,
                "dir_12_id": DIR_LABEL2ID[cl_d12],
                "dir_12_masked_id": DIR_LABEL2ID[cl_d12],
                "dir_21": cl_d21,
                "dir_21_id": DIR_LABEL2ID[cl_d21],
                "dir_21_masked_id": DIR_LABEL2ID[cl_d21],
                "dir_loss_mask": True,
                "mapped_six_class": map_factored_to_six_class("YES", cl_d12, cl_d21),
                "is_augmented": True,
                "augmentation_type": "clause_split",
            }
        )

    return out


def _norm_plain(marked_text: str) -> str:
    return re.sub(r"\s+", " ", strip_markers(marked_text).lower().strip())


def _word_3grams(text: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if len(toks) < 3:
        return set(zip(toks))
    return set(zip(toks, toks[1:], toks[2:]))


def run_leakage_audit(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    probe_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify strict anti-leakage guarantees across all splits and held-out benchmarks."""
    tr_docs = {r["doc_id"] for r in train_rows}
    va_docs = {r["doc_id"] for r in val_rows}
    te_docs = {r["doc_id"] for r in test_rows}
    pr_docs = {r["doc_id"] for r in probe_rows}

    tr_plain = {_norm_plain(r["marked_text"]) for r in train_rows}
    va_plain = {_norm_plain(r["marked_text"]) for r in val_rows}
    te_plain = {_norm_plain(r["marked_text"]) for r in test_rows}
    pr_plain = {_norm_plain(r["marked_text"]) for r in probe_rows}

    # External benchmarks: Batch 001 and Bench-Gen v1
    b001_sents: set[str] = set()
    if BATCH001_PATH.exists():
        with BATCH001_PATH.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                txt = (row.get("sentence_text") or row.get("text") or "").strip()
                if txt:
                    b001_sents.add(re.sub(r"\s+", " ", txt.lower()))

    bench_sents: set[str] = set()
    bench_grams: list[tuple[str, set[tuple[str, ...]]]] = []
    if BENCH_GEN_PATH.exists():
        bg = json.loads(BENCH_GEN_PATH.read_text(encoding="utf-8"))
        for ex in bg.get("examples", []):
            full = ex["text"]
            for s in re.split(r"(?<=[.!?])\s+", full):
                ns = re.sub(r"\s+", " ", s.lower().strip())
                if ns:
                    bench_sents.add(ns)
                    bench_grams.append((ex["id"], _word_3grams(ns)))

    tr_grams = [_word_3grams(s) for s in tr_plain]
    max_bench_jaccard = 0.0
    max_bench_id = None
    for ex_id, bg_g in bench_grams:
        if not bg_g:
            continue
        for tg in tr_grams:
            if not tg:
                continue
            jac = len(bg_g & tg) / len(bg_g | tg)
            if jac > max_bench_jaccard:
                max_bench_jaccard = jac
                max_bench_id = ex_id

    # Duplicate marked_text label conflict check inside train
    mt_targets: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    for r in train_rows:
        mt_targets[r["marked_text"].strip().lower()].add((r["exist"], r["dir_12"], r["dir_21"]))
    conflicts = {k: sorted(v) for k, v in mt_targets.items() if len(v) > 1}

    eval_aug_count = sum(1 for r in (val_rows + test_rows + probe_rows) if r.get("is_augmented"))

    return {
        "doc_id_overlap": {
            "train_val": len(tr_docs & va_docs),
            "train_test": len(tr_docs & te_docs),
            "train_probe": len(tr_docs & pr_docs),
            "val_test": len(va_docs & te_docs),
        },
        "exact_sentence_overlap": {
            "train_val": len(tr_plain & va_plain),
            "train_test": len(tr_plain & te_plain),
            "train_probe": len(tr_plain & pr_plain),
            "train_batch001": len(tr_plain & b001_sents),
            "train_bench_gen_v1": len(tr_plain & bench_sents),
        },
        "bench_gen_v1_max_3gram_jaccard": round(max_bench_jaccard, 4),
        "bench_gen_v1_max_3gram_example": max_bench_id,
        "eval_split_augmented_rows": eval_aug_count,
        "train_duplicate_marked_text_label_conflicts": len(conflicts),
        "all_checks_passed": (
            len(tr_docs & va_docs) == 0
            and len(tr_docs & te_docs) == 0
            and len(tr_docs & pr_docs) == 0
            and len(va_docs & te_docs) == 0
            and len(tr_plain & va_plain) == 0
            and len(tr_plain & te_plain) == 0
            and len(tr_plain & pr_plain) == 0
            and len(tr_plain & b001_sents) == 0
            and len(tr_plain & bench_sents) == 0
            and eval_aug_count == 0
            and len(conflicts) == 0
        ),
    }


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "count": len(rows),
        "exist": dict(sorted(Counter(r["exist"] for r in rows).items())),
        "dir_12_all": dict(sorted(Counter(r["dir_12"] for r in rows).items())),
        "dir_12_active_exist_yes": dict(
            sorted(Counter(r["dir_12"] for r in rows if r["exist"] == "YES").items())
        ),
        "dir_21_all": dict(sorted(Counter(r["dir_21"] for r in rows).items())),
        "dir_21_active_exist_yes": dict(
            sorted(Counter(r["dir_21"] for r in rows if r["exist"] == "YES").items())
        ),
        "mapped_six_class": dict(sorted(Counter(r["mapped_six_class"] for r in rows).items())),
        "provenance": dict(
            sorted(Counter(r.get("provenance", {}).get("source_type", "unknown") for r in rows).items())
        ),
        "augmentation_type": dict(
            sorted(Counter(r.get("augmentation_type") or "original" for r in rows).items())
        ),
    }


def build_dataset(
    source_dir: Path = SOURCE_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    split_names = ("train", "validation", "test", "contrastive_val_probe")
    base_splits: dict[str, list[dict[str, Any]]] = {}
    all_audits: list[dict[str, Any]] = []
    questionable_drafts: list[dict[str, Any]] = []
    split_counts: dict[str, dict[str, int]] = {}
    exclusion_reasons: Counter = Counter()

    for sname in split_names:
        src_path = source_dir / f"{sname}.jsonl"
        raw_rows = [
            json.loads(line)
            for line in src_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        retained: list[dict[str, Any]] = []
        excluded = 0
        for row in raw_rows:
            rec, audit = transform_row(row, sname)
            all_audits.append(audit)
            if rec is not None:
                retained.append(rec)
            else:
                excluded += 1
                exclusion_reasons[f"{sname}::{audit['exclusion_reason']}"] += 1
                if audit["source_type"] == "synthetic_draft":
                    questionable_drafts.append(audit)

        base_splits[sname] = retained
        split_counts[sname] = {
            "original": len(raw_rows),
            "retained": len(retained),
            "excluded": excluded,
        }

    # --- Train-only augmentation (strictly separated from validation / test / probe) ---
    train_base = base_splits["train"]
    train_clause_splits: list[dict[str, Any]] = []
    for rec in train_base:
        train_clause_splits.extend(split_reciprocal_clauses(rec))

    # Apply E1 <-> E2 swap to base train rows and clause-split train rows
    train_swaps_base = [make_swapped_record(rec) for rec in train_base]
    train_swaps_clause = [make_swapped_record(rec) for rec in train_clause_splits]

    # Deduplicate combined train by exact marked_text while asserting zero label conflicts
    combined_candidates = train_base + train_clause_splits + train_swaps_base + train_swaps_clause
    seen_mt: dict[str, tuple[str, str, str]] = {}
    train_full: list[dict[str, Any]] = []
    dedup_dropped = 0
    for rec in combined_candidates:
        key = rec["marked_text"].strip().lower()
        target = (rec["exist"], rec["dir_12"], rec["dir_21"])
        if key in seen_mt:
            if seen_mt[key] != target:
                raise ValueError(
                    f"Conflicting targets for duplicate marked_text {rec['marked_text']!r}: "
                    f"{seen_mt[key]} vs {target}"
                )
            dedup_dropped += 1
            continue
        seen_mt[key] = target
        train_full.append(rec)

    # Leakage verification across full train vs validation/test/probe/Batch001/Bench-Gen v1
    leakage = run_leakage_audit(
        train_full,
        base_splits["validation"],
        base_splits["test"],
        base_splits["contrastive_val_probe"],
    )
    if not leakage["all_checks_passed"]:
        raise RuntimeError(f"Leakage audit failed: {json.dumps(leakage, indent=2)}")

    # Write JSONL splits
    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )

    _write_jsonl(output_dir / "train_base.jsonl", train_base)
    _write_jsonl(output_dir / "train.jsonl", train_full)
    _write_jsonl(output_dir / "validation.jsonl", base_splits["validation"])
    _write_jsonl(output_dir / "test.jsonl", base_splits["test"])
    _write_jsonl(output_dir / "contrastive_val_probe.jsonl", base_splits["contrastive_val_probe"])
    _write_jsonl(output_dir / "conversion_audit.jsonl", all_audits)

    (output_dir / "questionable_synthetic_draft_audit.json").write_text(
        json.dumps(
            {
                "total_questionable_synthetic_draft_rows": len(questionable_drafts),
                "by_split_and_reason": dict(
                    sorted(
                        Counter(
                            f"{q['split']}::{q['exclusion_reason']}" for q in questionable_drafts
                        ).items()
                    )
                ),
                "rows": questionable_drafts,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    manifest = {
        "dataset_name": "relation_factored_v1",
        "source_dir": str(source_dir.relative_to(ROOT)),
        "label_maps": {
            "exist": EXIST_LABEL2ID,
            "dir_12": DIR_LABEL2ID,
            "dir_21": DIR_LABEL2ID,
            "masked_ignore_index": MASKED_IGNORE_INDEX,
        },
        "split_counts": split_counts,
        "augmentation_counts": {
            "train_base_retained": len(train_base),
            "clause_split_generated": len(train_clause_splits),
            "entity_marker_swap_on_base": len(train_swaps_base),
            "entity_marker_swap_on_clause_splits": len(train_swaps_clause),
            "dedup_dropped_identical_same_label": dedup_dropped,
            "train_final_total": len(train_full),
        },
        "exclusion_reasons": dict(sorted(exclusion_reasons.items())),
        "distributions": {
            "train_base": _summarize_rows(train_base),
            "train_augmented_full": _summarize_rows(train_full),
            "validation": _summarize_rows(base_splits["validation"]),
            "test": _summarize_rows(base_splits["test"]),
            "contrastive_val_probe": _summarize_rows(base_splits["contrastive_val_probe"]),
        },
        "leakage_audit": leakage,
    }
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    _write_audit_markdown(output_dir / "audit_report.md", manifest, all_audits, train_full)
    return manifest


def _write_audit_markdown(
    out_path: Path,
    manifest: dict[str, Any],
    all_audits: list[dict[str, Any]],
    train_full: list[dict[str, Any]],
) -> None:
    sc = manifest["split_counts"]
    aug = manifest["augmentation_counts"]
    leak = manifest["leakage_audit"]
    dists = manifest["distributions"]

    lines: list[str] = [
        "# P2.1 — Factored Relation Dataset Audit Report (`relation_factored_v1`)",
        "",
        f"**Source Dataset (read-only):** `{manifest['source_dir']}`  ",
        "**Targets:** `exist` (`NO`, `YES`), `dir_12` (`ONE`, `MANY`, `UNKNOWN`), `dir_21` (`ONE`, `MANY`, `UNKNOWN`), with directional loss masked (`-100`) whenever `exist == NO`.",
        "",
        "## 1. Original vs. Retained vs. Excluded Row Counts",
        "",
        "| Split | Original | Retained | Excluded | Retention Rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for sname, vals in sc.items():
        rate = vals["retained"] / max(1, vals["original"]) * 100.0
        lines.append(
            f"| `{sname}` | {vals['original']} | {vals['retained']} | {vals['excluded']} | {rate:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. Target Class Distributions",
            "",
            "| Split | Count | `exist` (NO / YES) | `dir_12` on YES (ONE / MANY / UNK) | `dir_21` on YES (ONE / MANY / UNK) |",
            "|---|---:|---|---|---|",
        ]
    )
    for key in ("train_base", "train_augmented_full", "validation", "test", "contrastive_val_probe"):
        d = dists[key]
        ex = d["exist"]
        d12 = d["dir_12_active_exist_yes"]
        d21 = d["dir_21_active_exist_yes"]
        lines.append(
            f"| `{key}` | {d['count']} | {ex.get('NO', 0)} / {ex.get('YES', 0)} | "
            f"{d12.get('ONE', 0)} / {d12.get('MANY', 0)} / {d12.get('UNKNOWN', 0)} | "
            f"{d21.get('ONE', 0)} / {d21.get('MANY', 0)} / {d21.get('UNKNOWN', 0)} |"
        )

    lines.extend(
        [
            "",
            "## 3. Provenance Distribution (Retained Base Splits)",
            "",
        ]
    )
    for key in ("train_base", "validation", "test", "contrastive_val_probe"):
        lines.append(f"- `{key}`: `{dists[key]['provenance']}`")

    lines.extend(
        [
            "",
            "## 4. Exclusion Categories & Reasons (Zero Silent Relabeling)",
            "",
            "| Split :: Exclusion Reason | Count |",
            "|---|---:|",
        ]
    )
    for k, v in manifest["exclusion_reasons"].items():
        lines.append(f"| `{k}` | {v} |")

    lines.extend(
        [
            "",
            "## 5. Train-Only Augmentation Summary",
            "",
            f"- Base retained train rows: **{aug['train_base_retained']}**",
            f"- Conservative reciprocal clause-split rows: **+{aug['clause_split_generated']}**",
            f"- `E1 ↔ E2` marker swaps on base rows: **+{aug['entity_marker_swap_on_base']}**",
            f"- `E1 ↔ E2` marker swaps on clause-split rows: **+{aug['entity_marker_swap_on_clause_splits']}**",
            f"- Exact duplicate `marked_text` (identical target) deduplicated: **-{aug['dedup_dropped_identical_same_label']}**",
            f"- **Final augmented `train.jsonl` total: {aug['train_final_total']}** (`validation`, `test`, `contrastive_val_probe` strictly unaugmented).",
            "",
            "## 6. Leakage & Consistency Audit",
            "",
            f"- `all_checks_passed`: **{leak['all_checks_passed']}**",
            f"- Document overlap (`train∩val`, `train∩test`, `train∩probe`, `val∩test`): `{leak['doc_id_overlap']}`",
            f"- Exact sentence overlap (`val`, `test`, `probe`, `Batch 001`, `Bench-Gen v1`): `{leak['exact_sentence_overlap']}`",
            f"- Max 3-gram Jaccard vs. `Bench-Gen v1`: `{leak['bench_gen_v1_max_3gram_jaccard']}` (`{leak['bench_gen_v1_max_3gram_example']}`)",
            f"- Eval split augmented rows: `{leak['eval_split_augmented_rows']}`",
            f"- Train duplicate `marked_text` label conflicts: `{leak['train_duplicate_marked_text_label_conflicts']}`",
            "",
            "## 7. Representative Transformed Examples",
            "",
            "| Pair ID | Original | Factored `(exist, dir_12, dir_21)` | Rule / Aug | Marked Text |",
            "|---|---|---|---|---|",
        ]
    )

    shown_rules: set[str] = set()
    for r in train_full:
        tag = r.get("augmentation_type") or r["conversion_rule"]
        if tag in shown_rules:
            continue
        shown_rules.add(tag)
        mt_short = r["marked_text"].replace("|", "\\|")
        lines.append(
            f"| `{r['pair_id']}` | `{r['original_label_str']}` | "
            f"`({r['exist']}, {r['dir_12']}, {r['dir_21']})` | `{tag}` | {mt_short} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build P2.1 isolated factored relation dataset.")
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)
    manifest = build_dataset(args.source_dir, args.output_dir)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
