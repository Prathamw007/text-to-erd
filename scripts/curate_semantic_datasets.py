"""Risk-based curation script for semantic NER and relation datasets.

Applies ONLY Level 1 deterministically verifiable mechanical fixes and
documented leakage quarantine to fresh copies of semantic_ner_v3 and
semantic_relation_v3:
  - data/processed/semantic_ner_v3_curated/
  - data/processed/semantic_relation_v3_curated/

Never modifies original datasets, never silently relabels Level 2 or Level 3
semantic items, and emits a complete machine-readable manifest:
  - data/annotation/semantic_curation_manifest.json

Also exports the consolidated reduced human-review worksheet:
  - data/annotation/reduced_human_review_worksheet.csv
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.validate_semantic_annotations import run_full_validation

NER_SRC = ROOT / "data/processed/semantic_ner_v3"
REL_SRC = ROOT / "data/processed/semantic_relation_v3"
NER_OUT = ROOT / "data/processed/semantic_ner_v3_curated"
REL_OUT = ROOT / "data/processed/semantic_relation_v3_curated"
MANIFEST_OUT = ROOT / "data/annotation/semantic_curation_manifest.json"
REDUCED_WS_OUT = ROOT / "data/annotation/reduced_human_review_worksheet.csv"
BATCH_001_CSV = ROOT / "data/annotation/manual_review_batch_001.csv"
LEGACY_V2_DIR = ROOT / "data/processed/relation_transformer_v2"

NER_TAG2ID = {
    "O": 0,
    "B-ENTITY": 1,
    "I-ENTITY": 2,
    "B-ATTR": 3,
    "I-ATTR": 4,
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _apply_ner_offset_fix(rec: dict[str, Any], remove_span: list[Any], add_span: list[Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deterministically re-tag token offsets for a provable span-offset collision."""
    fixed = json.loads(json.dumps(rec))
    offsets = fixed["offset_mapping"]
    bio_tags = list(fixed["bio_tags"])
    labels = list(fixed["labels"])
    raw = fixed["raw_text"]

    rem_s, rem_e, _ = remove_span
    add_s, add_e, add_type = add_span

    removed_tokens = []
    added_tokens = []

    for idx, (s, e) in enumerate(offsets):
        if s == 0 and e == 0:
            continue
        if s >= rem_s and e <= rem_e:
            removed_tokens.append({"idx": idx, "span": [s, e], "text": raw[s:e], "old_tag": bio_tags[idx], "new_tag": "O"})
            bio_tags[idx] = "O"
            if labels[idx] != -100:
                labels[idx] = NER_TAG2ID["O"]
        elif s >= add_s and e <= add_e:
            new_tag = f"B-{add_type}" if not added_tokens else f"I-{add_type}"
            added_tokens.append({"idx": idx, "span": [s, e], "text": raw[s:e], "old_tag": bio_tags[idx], "new_tag": new_tag})
            bio_tags[idx] = new_tag
            if labels[idx] != -100:
                labels[idx] = NER_TAG2ID[new_tag]

    fixed["bio_tags"] = bio_tags
    fixed["labels"] = labels
    fixed["curation_note"] = "level1_auto_fixed_span_offset_bug"

    evidence = {
        "doc_id": rec["doc_id"],
        "rule": "ner_software_context_offset_bug",
        "level": "Level 1",
        "removed_tokens": removed_tokens,
        "added_tokens": added_tokens,
        "reason": (
            f"Deterministic occ=1 -> occ=2 offset fix: '{raw[rem_s:rem_e]}' at ({rem_s},{rem_e}) "
            f"was inside software compound 'internal task tracker' while '{raw[add_s:add_e]}' at "
            f"({add_s},{add_e}) in 'Each task' was untagged O."
        ),
    }
    return fixed, evidence


def build_curated_copies() -> dict[str, Any]:
    """Build curated dataset copies and return the complete curation manifest."""
    pre_val = run_full_validation(NER_SRC, REL_SRC, BATCH_001_CSV, LEGACY_V2_DIR)

    # Identify Level 1 NER offset fixes from validator
    ner_fixes_by_doc: dict[str, dict[str, Any]] = {}
    for f in pre_val["ner_findings"]:
        if f["check"] == "ner_software_context_offset_bug" and "fix_spec" in f:
            ner_fixes_by_doc[f["record_id"]] = f["fix_spec"]

    # Documented Level 1 quarantine / duplicate exclusions
    quarantine_test_docs = {"sem_test_02"}
    drop_train_rel_pairs = {"sem3_tr_12_rel_1"}

    mechanical_fixes: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    quarantined_ner_rows: list[dict[str, Any]] = []
    quarantined_rel_rows: list[dict[str, Any]] = []

    # 1. Curate NER copies
    ner_split_counts: dict[str, dict[str, int]] = {}
    for split in ("train", "validation", "test"):
        src_rows = _load_jsonl(NER_SRC / f"{split}.jsonl")
        out_rows = []
        for rec in src_rows:
            doc_id = rec["doc_id"]
            if split == "test" and doc_id in quarantine_test_docs:
                quarantined_ner_rows.append(rec)
                exclusions.append({
                    "dataset": "semantic_ner_v3_curated",
                    "split": split,
                    "record_id": doc_id,
                    "action": "quarantined_to_leakage_file",
                    "level": "Level 1",
                    "reason": (
                        "Direct domain ('legal'), entity ('law firm'/'attorney'), and clause "
                        "('law firm employs many attorneys', Jaccard=0.5833) overlap with legacy train rel_exp_037."
                    ),
                })
                continue
            if doc_id in ner_fixes_by_doc:
                spec = ner_fixes_by_doc[doc_id]
                fixed, ev = _apply_ner_offset_fix(rec, spec["remove_span"], spec["add_span"])
                out_rows.append(fixed)
                mechanical_fixes.append(ev)
            else:
                out_rows.append(rec)
        _write_jsonl(NER_OUT / f"{split}.jsonl", out_rows)
        ner_split_counts[split] = {"original": len(src_rows), "curated": len(out_rows)}
    if quarantined_ner_rows:
        _write_jsonl(NER_OUT / "quarantined_test_leakage.jsonl", quarantined_ner_rows)

    # 2. Curate Relation copies
    rel_split_counts: dict[str, dict[str, int]] = {}
    for split in ("train", "validation", "test"):
        src_rows = _load_jsonl(REL_SRC / f"{split}.jsonl")
        out_rows = []
        for rec in src_rows:
            pid = rec["pair_id"]
            doc_id = rec["doc_id"]
            if split == "test" and doc_id in quarantine_test_docs:
                quarantined_rel_rows.append(rec)
                exclusions.append({
                    "dataset": "semantic_relation_v3_curated",
                    "split": split,
                    "record_id": pid,
                    "doc_id": doc_id,
                    "action": "quarantined_to_leakage_file",
                    "level": "Level 1",
                    "reason": (
                        "Belongs to leaked test document sem_test_02 (domain/entity/clause overlap "
                        "with legacy train rel_exp_037, Jaccard=0.5833)."
                    ),
                })
                continue
            if split == "train" and pid in drop_train_rel_pairs:
                exclusions.append({
                    "dataset": "semantic_relation_v3_curated",
                    "split": split,
                    "record_id": pid,
                    "doc_id": doc_id,
                    "action": "removed_near_duplicate_from_train_copy",
                    "level": "Level 1",
                    "reason": (
                        "Near-duplicate within train of legacy rel_exp_063_s0_ent_1_ent_2 "
                        "('Each commuter holds one transit/NFC card, and each card belongs to one commuter', "
                        "Jaccard=0.643/0.714)."
                    ),
                })
                continue
            out_rows.append(rec)
        _write_jsonl(REL_OUT / f"{split}.jsonl", out_rows)
        rel_split_counts[split] = {"original": len(src_rows), "curated": len(out_rows)}
    if quarantined_rel_rows:
        _write_jsonl(REL_OUT / "quarantined_test_leakage.jsonl", quarantined_rel_rows)

    # 3. Re-validate curated copies to prove Level 1 mechanical & leakage fixes worked
    post_val = run_full_validation(NER_OUT, REL_OUT, BATCH_001_CSV, LEGACY_V2_DIR)

    manifest = {
        "source_datasets": {
            "ner": str(NER_SRC),
            "relation": str(REL_SRC),
        },
        "curated_datasets": {
            "ner": str(NER_OUT),
            "relation": str(REL_OUT),
        },
        "safeguards": {
            "originals_modified": False,
            "level2_semantic_labels_silently_modified": False,
            "level3_ambiguous_items_silently_modified": False,
            "held_out_test_used_for_training": False,
            "batch001_leakage_hits": post_val["summary"]["batch001_leakage_hits"],
        },
        "split_counts": {
            "ner": ner_split_counts,
            "relation": rel_split_counts,
        },
        "level1_mechanical_fixes": mechanical_fixes,
        "level1_exclusions_and_quarantine": exclusions,
        "pre_curation_validation_summary": pre_val["summary"],
        "post_curation_validation_summary": post_val["summary"],
    }
    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def export_reduced_human_worksheet() -> list[dict[str, Any]]:
    """Consolidate 119 original worksheet items into minimal grouped human decisions."""
    with (ROOT / "data/annotation/semantic_relation_review_worksheet.csv").open() as f:
        rel_ws = list(csv.DictReader(f))
    with (ROOT / "data/annotation/semantic_ner_review_worksheet.csv").open() as f:
        ner_ws = list(csv.DictReader(f))
    with (ROOT / "data/annotation/semantic_leakage_review_worksheet.csv").open() as f:
        leak_ws = list(csv.DictReader(f))

    # Group the 84 non-retained relation rows cleanly by exact deterministic policy rule
    rel_non_retained = [r for r in rel_ws if r["proposed_action"] != "retain_existing"]

    # Partition into 4 clean groups:
    # G1: One-sided N:1 ("Each/Every A -> one B" or clause-incomplete N:1) -> 21 rows
    g1_n1 = [
        r for r in rel_non_retained
        if r["existing_annotation"] == "N:1"
        and "maintain" not in r["original_sentence"].lower()
        and any(k in r["explanation"].lower() for k in ("one-sided", "optician can fit", "nurse can label"))
    ]
    g1_ids = {r["review_id"] for r in g1_n1}

    # G2: Bare plurals, "maintain <plural> for multiple <plural>", and conditional single-event -> 13 rows
    g2_bare = [
        r for r in rel_non_retained
        if r["review_id"] not in g1_ids
        and (
            "bare plural" in r["explanation"].lower()
            or "maintain" in r["original_sentence"].lower()
            or "completion event" in r["explanation"].lower()
        )
    ]
    g2_ids = {r["review_id"] for r in g2_bare}

    # G3: One-sided 1:N proposed relabel_to_UNKNOWN (unbounded / plausibly M:N / contradictory) -> 22 rows
    g3_1n_unk = [
        r for r in rel_non_retained
        if r["review_id"] not in g1_ids
        and r["review_id"] not in g2_ids
        and r["proposed_action"] == "relabel_to_UNKNOWN"
    ]
    g3_ids = {r["review_id"] for r in g3_1n_unk}

    # G4: One-sided 1:N with proposed explicit two-sided rewrite -> 28 rows
    g4_1n_rw = [
        r for r in rel_non_retained
        if r["review_id"] not in g1_ids
        and r["review_id"] not in g2_ids
        and r["review_id"] not in g3_ids
        and r["proposed_action"] == "rewrite_explicit_two_sided_1N"
    ]
    g4_ids = {r["review_id"] for r in g4_1n_rw}

    assert len(g1_n1) + len(g2_bare) + len(g3_1n_unk) + len(g4_1n_rw) == len(rel_non_retained), (
        f"Unaccounted relation rows: {len(g1_n1)}+{len(g2_bare)}+{len(g3_1n_unk)}+{len(g4_1n_rw)} vs {len(rel_non_retained)}"
    )

    decisions: list[dict[str, Any]] = [
        # --- LEVEL 2: HIGH-CONFIDENCE BATCHABLE POLICY DECISIONS ---
        {
            "decision_id": "DEC-01",
            "decision_level": "Level 2 (Batch Policy Approval)",
            "audit_category": "B_policy_violation",
            "record_count": len(g1_n1),
            "covered_review_ids": ", ".join(r["review_id"] for r in g1_n1),
            "original_text": (
                "Representative (21 rows): "
                "\"Each [E1]courier[/E1] belongs to one [E2]warehouse[/E2]...\" | "
                "\"Every [E1]deployment[/E1] is triggered by a single [E2]engineer[/E2]...\" | "
                "\"One drive can collect many [E1]bags[/E1], and one [E2]nurse[/E2] can label many bags.\""
            ),
            "existing_annotation": "N:1 (21 rows across train/val/test)",
            "proposed_correction": "Relabel all 21 rows from N:1 -> UNKNOWN (preserving original text).",
            "reason_for_uncertainty": (
                "High-confidence violation of Manual Review Guideline #3 (mirrors human-reviewed "
                "MRB001-17, MRB002-03, MRB002-21 = UNKNOWN). Not auto-applied because semantic labels "
                "require explicit batch sign-off."
            ),
            "decision_required": (
                "APPROVE_BATCH_UNKNOWN (relabel all 21 to UNKNOWN) | REJECT | PARTIAL (list exception SRR IDs in comments)."
            ),
            "human_decision": "",
            "reviewer_comments": "",
        },
        {
            "decision_id": "DEC-02",
            "decision_level": "Level 2 (Batch Policy Approval)",
            "audit_category": "B_policy_violation",
            "record_count": len(g2_bare),
            "covered_review_ids": ", ".join(r["review_id"] for r in g2_bare),
            "original_text": (
                "Representative (13 rows): "
                "\"...schedule [E1]visits[/E1] with [E2]veterinarians[/E2]...\" (5 bare plurals) | "
                "\"A web portal must maintain [E1]rosters[/E1] for multiple [E2]schools[/E2].\" (6 maintain-plural) | "
                "\"[E1]Customers[/E1] open mobile [E2]wallets[/E2]...\" (1 bare-plural 1:N) | "
                "\"When a [E1]trainee[/E1] finishes a workshop, the trainee earns one [E2]diploma[/E2]...\" (1 single-event)."
            ),
            "existing_annotation": "N:1 (11 rows), 1:N (2 rows)",
            "proposed_correction": "Relabel all 13 rows -> UNKNOWN (preserving original text).",
            "reason_for_uncertainty": (
                "High-confidence violation of Manual Review Guidelines #1, #2, and #3 (no explicit two-sided "
                "multiplicity quantifiers). Held for batch sign-off per strict no-silent-relabeling safeguard."
            ),
            "decision_required": (
                "APPROVE_BATCH_UNKNOWN (relabel all 13 to UNKNOWN) | REJECT | PARTIAL (list exception SRR IDs)."
            ),
            "human_decision": "",
            "reviewer_comments": "",
        },
        {
            "decision_id": "DEC-03",
            "decision_level": "Level 2 (Batch Policy Approval)",
            "audit_category": "B_policy_violation",
            "record_count": len(g3_1n_unk),
            "covered_review_ids": ", ".join(r["review_id"] for r in g3_1n_unk),
            "original_text": (
                "Representative (22 rows): "
                "\"A [E1]broker[/E1] partners with multiple licensed [E2]insurers[/E2].\" | "
                "\"A [E1]vendor[/E1] can supply multiple [E2]parts[/E2].\" | "
                "\"A [E1]recital[/E1] has many pieces and many [E2]musicians[/E2].\" & "
                "\"A [E1]musician[/E1] can perform in many [E2]recitals[/E2].\" (same-doc contradiction)."
            ),
            "existing_annotation": "1:N (22 rows across train/val/test)",
            "proposed_correction": "Relabel all 22 rows from 1:N -> UNKNOWN (preserving original text).",
            "reason_for_uncertainty": (
                "One-sided 'A <verb> many B' where inverse B->A is unbounded, plausibly M:N, split across "
                "sentences, or directly contradicted in the same document (sem3_tr_10). Held for batch sign-off."
            ),
            "decision_required": (
                "APPROVE_BATCH_UNKNOWN (relabel all 22 to UNKNOWN) | REJECT | PARTIAL (list exception SRR IDs)."
            ),
            "human_decision": "",
            "reviewer_comments": "",
        },
        {
            "decision_id": "DEC-04",
            "decision_level": "Level 2 (Batch Policy Choice)",
            "audit_category": "B_policy_violation",
            "record_count": len(g4_1n_rw),
            "covered_review_ids": ", ".join(r["review_id"] for r in g4_1n_rw),
            "original_text": (
                "Representative (28 rows): "
                "\"A [E1]shipping firm[/E1] operates multiple [E2]warehouses[/E2].\" | "
                "\"Each [E1]school[/E1] employs multiple [E2]teachers[/E2].\" | "
                "\"Each [E1]workshop[/E1] is divided into multiple [E2]modules[/E2].\""
            ),
            "existing_annotation": "1:N (28 rows: 25 train, 2 validation, 1 test)",
            "proposed_correction": (
                "Option A: Apply explicit two-sided rewrites in semantic_relation_review_worksheet.csv "
                "(e.g., '...and each warehouse is operated by only one shipping firm') to keep 1:N training volume. "
                "Option B: Keep original text unchanged and relabel all 28 to UNKNOWN."
            ),
            "reason_for_uncertainty": (
                "Original sentences are one-sided (violating strict two-sided 1:N), but rewriting them changes "
                "the training text distribution vs relabeling them UNKNOWN reduces 1:N training volume."
            ),
            "decision_required": (
                "CHOOSE_OPTION_A_REWRITE_1N | CHOOSE_OPTION_B_RELABEL_UNKNOWN | HYBRID (e.g. rewrite train, UNKNOWN on val/test)."
            ),
            "human_decision": "",
            "reviewer_comments": "",
        },
        {
            "decision_id": "DEC-05",
            "decision_level": "Level 2 (High-Confidence NER Convention)",
            "audit_category": "B_policy_violation",
            "record_count": 1,
            "covered_review_ids": "SNR-005 (doc sem_fin_01)",
            "original_text": (
                "\"A regulator audits multiple financial platforms. Each platform has a license ID, "
                "compliance tier, and launch date.\""
            ),
            "existing_annotation": "('financial platforms', 'ENTITY') followed by ('platform', 'ENTITY')",
            "proposed_correction": "Change ('financial platforms', 'ENTITY') -> ('platforms', 'ENTITY') with 'financial'=O.",
            "reason_for_uncertainty": (
                "Consistent with every other doc ('independent gyms', 'licensed insurers', 'regional garages'), "
                "but alters an ENTITY span boundary so held for explicit sign-off."
            ),
            "decision_required": "APPROVE_STRIP_MODIFIER | KEEP_EXISTING.",
            "human_decision": "",
            "reviewer_comments": "",
        },
        {
            "decision_id": "DEC-06",
            "decision_level": "Level 2 (Leakage & Test-Set Governance)",
            "audit_category": "D_leakage_or_duplicate",
            "record_count": 6,
            "covered_review_ids": "SLK-001 (sem_test_02), SLK-003..SLK-007 (SNR-012, SNR-014..SNR-018)",
            "original_text": (
                "1 quarantined test doc with direct domain/clause leakage: sem_test_02 ('law firm employs many attorneys', J=0.583 vs train rel_exp_037). "
                "5 template-similar test docs: sem_test_04, sem3_test_09, sem_test_01, sem2_test_07, sem3_test_10 (J=0.526-0.643 vs train templates)."
            ),
            "existing_annotation": "All 6 currently reside in semantic_*_v3/test.jsonl (sem_test_02 quarantined in curated copy).",
            "proposed_correction": (
                "Keep sem_test_02 quarantined (do NOT leak into test). For the 5 template-similar test docs, "
                "Option A: Keep original test set untouched as baseline and report template-similarity caveat; "
                "Option B: Apply proposed paraphrases in a new v4 gold test set."
            ),
            "reason_for_uncertainty": (
                "Modifying held-out test sentences affects longitudinal benchmark comparability; requires explicit "
                "governance choice on whether to freeze test or refresh with paraphrases."
            ),
            "decision_required": (
                "OPTION_A_KEEP_QUARANTINE_AND_FREEZE_5_TEST | OPTION_B_QUARANTINE_AND_PARAPHRASE_5_TEST."
            ),
            "human_decision": "",
            "reviewer_comments": "",
        },
        # --- LEVEL 3: GENUINE SEMANTIC JUDGMENT REQUIRED ---
        {
            "decision_id": "DEC-07",
            "decision_level": "Level 3 (Genuine Semantic Judgment)",
            "audit_category": "C_ambiguous_semantic",
            "record_count": 3,
            "covered_review_ids": "SNR-002 (sem_fit_03), SNR-003 (sem_med_01), SNR-004 (sem_val_03)",
            "original_text": (
                "1) \"A software dashboard shows workout duration and calorie target while trainers approve training plans.\" "
                "2) \"An app interface displays video resolution and bitrate while creators upload episodes.\" "
                "3) \"An engineering platform shows daily output while each supervisor submits work orders.\""
            ),
            "existing_annotation": "workout duration, calorie target, video resolution, bitrate, daily output tagged ATTR with no owning ENTITY.",
            "proposed_correction": (
                "Option A: Relabel these 5 orphan software-displayed metrics from ATTR -> O (keep original text). "
                "Option B: Rewrite sentences to introduce owning entities (workout, episode, plant) and keep ATTR."
            ),
            "reason_for_uncertainty": (
                "Unclear whether UI-displayed metrics without an explicit owning entity should be ignored (O) "
                "or whether the training prose should be rewritten to supply the owning domain entity."
            ),
            "decision_required": "OPTION_A_TAG_ORPHAN_ATTRS_AS_O | OPTION_B_REWRITE_WITH_OWNING_ENTITY.",
            "human_decision": "",
            "reviewer_comments": "",
        },
        {
            "decision_id": "DEC-08",
            "decision_level": "Level 3 (Genuine Semantic Judgment)",
            "audit_category": "C_ambiguous_semantic",
            "record_count": 1,
            "covered_review_ids": "SNR-006 (doc sem2_tr_09)",
            "original_text": (
                "\"...where supporters browse campaigns, submit pledge forms, and make donations. "
                "The application should also allow coordinators to manage campaign listings.\""
            ),
            "existing_annotation": "Both ('campaigns', 'ENTITY') and ('campaign listings', 'ENTITY') tagged ENTITY.",
            "proposed_correction": "Option A: Keep ('campaign listings', 'ENTITY'). Option B: Tag ('campaign', 'ENTITY') and 'listings'=O.",
            "reason_for_uncertainty": (
                "In NER, 'campaign listings' could be treated as a compound alias (later collapsed by semantic_refiner) "
                "or stripped to head/base entity 'campaign' at annotation time."
            ),
            "decision_required": "OPTION_A_KEEP_COMPOUND_ENTITY | OPTION_B_TAG_CAMPAIGN_ONLY.",
            "human_decision": "",
            "reviewer_comments": "",
        },
        {
            "decision_id": "DEC-09",
            "decision_level": "Level 3 (Genuine Semantic Judgment)",
            "audit_category": "C_ambiguous_semantic",
            "record_count": 3,
            "covered_review_ids": "SNR-007 (sem_log_01), SNR-010 (sem_ret_01), SNR-011 (sem_res_01)",
            "original_text": (
                "1) \"...allow couriers to update delivery status.\" "
                "2) \"...support vendors managing product pricing...\" "
                "3) \"...let hosts update availability.\""
            ),
            "existing_annotation": "'delivery status', 'product pricing', and 'availability' currently tagged O.",
            "proposed_correction": "Option A: Keep all 3 as O (action-prose object). Option B: Tag all 3 as ATTR.",
            "reason_for_uncertainty": (
                "Borderline attribute-vs-prose distinction: each phrase names a domain property (status, pricing, availability) "
                "inside an action clause rather than an explicit 'has a ...' attribute list."
            ),
            "decision_required": "OPTION_A_KEEP_AS_O | OPTION_B_TAG_AS_ATTR | PARTIAL (specify IDs).",
            "human_decision": "",
            "reviewer_comments": "",
        },
        {
            "decision_id": "DEC-10",
            "decision_level": "Level 3 (Genuine Semantic Judgment)",
            "audit_category": "C_ambiguous_semantic",
            "record_count": 2,
            "covered_review_ids": "SNR-008 (sem_fit_01), SNR-009 (sem_ins_01)",
            "original_text": (
                "1) \"The application should also let trainers publish class schedules.\" "
                "2) \"The system should enable adjusters to review case notes.\""
            ),
            "existing_annotation": "'class schedules' and 'case notes' currently tagged O.",
            "proposed_correction": "Option A: Keep as O. Option B: Tag as ENTITY (consistent with 'seating charts' in sem_tkt_01 and 'notes' in sem3_tr_09).",
            "reason_for_uncertainty": (
                "Genuine entity-vs-omitted-noun judgment: both 'class schedules' and 'case notes' are plausible "
                "domain entities (similar to 'seating charts'/'notes' tagged ENTITY in other docs)."
            ),
            "decision_required": "OPTION_A_KEEP_AS_O | OPTION_B_TAG_AS_ENTITY | PARTIAL (specify IDs).",
            "human_decision": "",
            "reviewer_comments": "",
        },
    ]

    fieldnames = [
        "decision_id",
        "decision_level",
        "audit_category",
        "record_count",
        "covered_review_ids",
        "original_text",
        "existing_annotation",
        "proposed_correction",
        "reason_for_uncertainty",
        "decision_required",
        "human_decision",
        "reviewer_comments",
    ]
    REDUCED_WS_OUT.parent.mkdir(parents=True, exist_ok=True)
    with REDUCED_WS_OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(decisions)

    return decisions


def main() -> None:
    manifest = build_curated_copies()
    decisions = export_reduced_human_worksheet()
    print(f"Curated copies written to: {NER_OUT} and {REL_OUT}")
    print(f"Manifest written to: {MANIFEST_OUT}")
    print(f"Reduced human-review worksheet written to: {REDUCED_WS_OUT} ({len(decisions)} decisions)")
    print("Pre-curation Level 1 findings:", manifest["pre_curation_validation_summary"]["finding_counts_by_level"].get("Level 1", 0))
    print("Post-curation Level 1 findings:", manifest["post_curation_validation_summary"]["finding_counts_by_level"].get("Level 1", 0))
    print("Post-curation leakage summary:", manifest["post_curation_validation_summary"]["leakage_counts_by_check"])


if __name__ == "__main__":
    main()
