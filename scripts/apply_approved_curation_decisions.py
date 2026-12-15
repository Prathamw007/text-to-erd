"""Apply approved human-review decisions (DEC-01..DEC-06, DEC-08..DEC-10) to curated copies.

Strict safeguards:
  - Reads and writes ONLY data/processed/semantic_{ner,relation}_v3_curated/
  - Never modifies original datasets (data/processed/semantic_{ner,relation}_v3/)
  - Never modifies DEC-07 documents (sem_fit_03, sem_med_01, sem_val_03)
  - Never rewrites original sentence text (DEC-04 Option B, DEC-06 Option A)
  - Keeps a complete per-record audit trail in data/annotation/semantic_curation_manifest.json
  - Records approved decisions in data/annotation/reduced_human_review_worksheet.csv
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer

from scripts.build_semantic_datasets import BASE_TOKENIZER_PATH
from scripts.validate_semantic_annotations import run_full_validation
from src.ml.relation_transformer.data_preparation import ENTITY_MARKER_TOKENS

NER_CURATED = ROOT / "data/processed/semantic_ner_v3_curated"
REL_CURATED = ROOT / "data/processed/semantic_relation_v3_curated"
REL_WS_CSV = ROOT / "data/annotation/semantic_relation_review_worksheet.csv"
REDUCED_WS_CSV = ROOT / "data/annotation/reduced_human_review_worksheet.csv"
MANIFEST_PATH = ROOT / "data/annotation/semantic_curation_manifest.json"
BATCH_001_CSV = ROOT / "data/annotation/manual_review_batch_001.csv"
LEGACY_V2_DIR = ROOT / "data/processed/relation_transformer_v2"

NER_TAG2ID = {
    "O": 0,
    "B-ENTITY": 1,
    "I-ENTITY": 2,
    "B-ATTR": 3,
    "I-ATTR": 4,
}
UNKNOWN_LABEL_ID = 5


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _retag_char_span(
    rec: dict[str, Any],
    char_start: int,
    char_end: int,
    target_type: str,
) -> list[dict[str, Any]]:
    """Retag all tokens inside [char_start, char_end) to O or B-<type>/I-<type>."""
    offsets = rec["offset_mapping"]
    bio_tags = list(rec["bio_tags"])
    labels = list(rec["labels"])
    raw = rec["raw_text"]

    diffs: list[dict[str, Any]] = []
    first_in_span = True
    for idx, (s, e) in enumerate(offsets):
        if s == 0 and e == 0:
            continue
        if s >= char_start and e <= char_end:
            if target_type == "O":
                new_tag = "O"
            else:
                new_tag = f"B-{target_type}" if first_in_span else f"I-{target_type}"
                first_in_span = False
            old_tag = bio_tags[idx]
            diffs.append({
                "token_idx": idx,
                "char_span": [s, e],
                "token_text": raw[s:e],
                "old_tag": old_tag,
                "new_tag": new_tag,
            })
            bio_tags[idx] = new_tag
            if labels[idx] != -100:
                labels[idx] = NER_TAG2ID[new_tag]

    assert diffs, f"No tokens matched char span ({char_start}, {char_end}) in {rec['doc_id']}"
    rec["bio_tags"] = bio_tags
    rec["labels"] = labels
    return diffs


def apply_decisions() -> dict[str, Any]:
    # 1. Build SRR -> record_id mapping from original relation worksheet (read-only)
    with REL_WS_CSV.open() as f:
        rel_ws = {r["review_id"]: r for r in csv.DictReader(f)}

    # 2. Read DEC-01..DEC-04 SRR lists from reduced_human_review_worksheet.csv
    with REDUCED_WS_CSV.open() as f:
        reduced_rows = list(csv.DictReader(f))

    pair_to_decision: dict[str, tuple[str, str]] = {}
    for row in reduced_rows:
        did = row["decision_id"]
        if did in ("DEC-01", "DEC-02", "DEC-03", "DEC-04"):
            srr_ids = [s.strip() for s in row["covered_review_ids"].split(",") if s.strip()]
            for srr in srr_ids:
                ws_rec = rel_ws[srr]
                pair_to_decision[ws_rec["record_id"]] = (did, srr)

    assert len(pair_to_decision) == 84, f"Expected 84 relation decisions, got {len(pair_to_decision)}"

    # 3. Apply DEC-01..DEC-04 to curated relation splits (preserving original text)
    rel_audit_trail: list[dict[str, Any]] = []
    seen_pairs: set[str] = set()

    for split in ("train", "validation", "test"):
        p = REL_CURATED / f"{split}.jsonl"
        rows = _load_jsonl(p)
        for rec in rows:
            pid = rec["pair_id"]
            if pid in pair_to_decision:
                dec_id, srr_id = pair_to_decision[pid]
                old_label = rec["label_str"]
                old_label_id = rec["label"]
                rec["label"] = UNKNOWN_LABEL_ID
                rec["label_str"] = "UNKNOWN"
                rec["curation_decision_id"] = dec_id
                rec["original_label_before_curation"] = old_label
                seen_pairs.add(pid)
                rel_audit_trail.append({
                    "dataset": "semantic_relation_v3_curated",
                    "split": split,
                    "record_id": pid,
                    "review_id": srr_id,
                    "decision_id": dec_id,
                    "original_annotation": f"{old_label} (id={old_label_id})",
                    "new_annotation": "UNKNOWN (id=5)",
                    "text_modified": False,
                })
        _write_jsonl(p, rows)

    # 3b. Align the two approved NER/relation marker boundaries in curated relation train split
    #     (sem_fin_01_rel_1 per DEC-05; sem2_tr_09_rel_5 per DEC-08)
    rel_tok = AutoTokenizer.from_pretrained(str(BASE_TOKENIZER_PATH))
    rel_tok.add_special_tokens({"additional_special_tokens": list(ENTITY_MARKER_TOKENS)})

    marker_align_specs = {
        "sem_fin_01_rel_1": {
            "decision_id": "DEC-05_MARKER_ALIGN",
            "old_marked_text": "A [E1]regulator[/E1] audits multiple [E2]financial platforms[/E2].",
            "new_marked_text": "A [E1]regulator[/E1] audits multiple financial [E2]platforms[/E2].",
            "new_target_entity_name": "platforms",
        },
        "sem2_tr_09_rel_5": {
            "decision_id": "DEC-08_MARKER_ALIGN",
            "old_marked_text": "The application should also allow [E1]coordinators[/E1] to manage [E2]campaign listings[/E2].",
            "new_marked_text": "The application should also allow [E1]coordinators[/E1] to manage [E2]campaign[/E2] listings.",
            "new_target_entity_name": "campaign",
        },
    }
    marker_align_audit: list[dict[str, Any]] = []
    train_rel_path = REL_CURATED / "train.jsonl"
    train_rel_rows = _load_jsonl(train_rel_path)
    for rec in train_rel_rows:
        pid = rec["pair_id"]
        if pid in marker_align_specs:
            spec = marker_align_specs[pid]
            assert rec["marked_text"] == spec["old_marked_text"], (
                f"Unexpected marked_text for {pid}: {rec['marked_text']}"
            )
            old_target = rec.get("target_entity_name", "")
            enc = rel_tok(spec["new_marked_text"], truncation=True, max_length=256)
            rec["marked_text"] = spec["new_marked_text"]
            rec["target_entity_name"] = spec["new_target_entity_name"]
            rec["input_ids"] = enc["input_ids"]
            rec["attention_mask"] = enc["attention_mask"]
            rec["marker_alignment_decision_id"] = spec["decision_id"]
            marker_align_audit.append({
                "dataset": "semantic_relation_v3_curated",
                "split": "train",
                "record_id": pid,
                "decision_id": spec["decision_id"],
                "old_marked_text": spec["old_marked_text"],
                "new_marked_text": spec["new_marked_text"],
                "old_target_entity_name": old_target,
                "new_target_entity_name": spec["new_target_entity_name"],
                "retokenized_len": len(enc["input_ids"]),
            })
    assert len(marker_align_audit) == 2, f"Expected 2 marker alignments, got {len(marker_align_audit)}"
    _write_jsonl(train_rel_path, train_rel_rows)

    # Identify any pairs in pair_to_decision that were skipped (e.g. already quarantined in sem_test_02)
    quarantined_rel_ids = {
        r["pair_id"] for r in _load_jsonl(REL_CURATED / "quarantined_test_leakage.jsonl")
    }
    skipped_records: list[dict[str, Any]] = []
    for pid, (dec_id, srr_id) in sorted(pair_to_decision.items()):
        if pid not in seen_pairs:
            reason = (
                "Already quarantined in quarantined_test_leakage.jsonl (sem_test_02 per DEC-06)"
                if pid in quarantined_rel_ids
                else "Not present in active curated splits"
            )
            skipped_records.append({
                "dataset": "semantic_relation_v3_curated",
                "record_id": pid,
                "review_id": srr_id,
                "decision_id": dec_id,
                "reason": reason,
            })

    # 4. Apply DEC-05, DEC-08, DEC-09, DEC-10 to curated NER splits (never touch DEC-07)
    ner_specs: dict[str, dict[str, Any]] = {
        "sem_fin_01": {
            "decision_id": "DEC-05",
            "review_id": "SNR-005",
            "ops": [
                {"phrase": "financial", "target_type": "O", "context": "financial platforms"},
                {"phrase": "platforms", "target_type": "ENTITY", "context": "financial platforms"},
            ],
            "summary": "Strip modifier 'financial' -> O; retain 'platforms' -> ENTITY",
        },
        "sem2_tr_09": {
            "decision_id": "DEC-08",
            "review_id": "SNR-006",
            "ops": [
                {"phrase": "campaign", "target_type": "ENTITY", "context": "campaign listings"},
                {"phrase": "listings", "target_type": "O", "context": "campaign listings"},
            ],
            "summary": "Tag 'campaign' -> ENTITY and 'listings' -> O in 'campaign listings'",
        },
        "sem_log_01": {
            "decision_id": "DEC-09",
            "review_id": "SNR-007",
            "ops": [
                {"phrase": "delivery status", "target_type": "ATTR", "context": "update delivery status"},
            ],
            "summary": "Tag 'delivery status' -> ATTR",
        },
        "sem_ret_01": {
            "decision_id": "DEC-09",
            "review_id": "SNR-010",
            "ops": [
                {"phrase": "product pricing", "target_type": "ATTR", "context": "managing product pricing"},
            ],
            "summary": "Tag 'product pricing' -> ATTR",
        },
        "sem_res_01": {
            "decision_id": "DEC-09",
            "review_id": "SNR-011",
            "ops": [
                {"phrase": "availability", "target_type": "ATTR", "context": "update availability"},
            ],
            "summary": "Tag 'availability' -> ATTR",
        },
        "sem_fit_01": {
            "decision_id": "DEC-10",
            "review_id": "SNR-008",
            "ops": [
                {"phrase": "class schedules", "target_type": "ENTITY", "context": "publish class schedules"},
            ],
            "summary": "Tag 'class schedules' -> ENTITY",
        },
        "sem_ins_01": {
            "decision_id": "DEC-10",
            "review_id": "SNR-009",
            "ops": [
                {"phrase": "case notes", "target_type": "ENTITY", "context": "review case notes"},
            ],
            "summary": "Tag 'case notes' -> ENTITY",
        },
    }

    ner_audit_trail: list[dict[str, Any]] = []
    seen_ner_docs: set[str] = set()

    for split in ("train", "validation", "test"):
        p = NER_CURATED / f"{split}.jsonl"
        rows = _load_jsonl(p)
        for rec in rows:
            did = rec["doc_id"]
            if did in ner_specs:
                spec = ner_specs[did]
                raw = rec["raw_text"]
                all_diffs = []
                for op in spec["ops"]:
                    ctx_idx = raw.find(op["context"])
                    assert ctx_idx != -1, f"Context '{op['context']}' not found in {did}"
                    phr_offset = op["context"].find(op["phrase"])
                    assert phr_offset != -1, f"Phrase '{op['phrase']}' not in context '{op['context']}'"
                    c_start = ctx_idx + phr_offset
                    c_end = c_start + len(op["phrase"])
                    assert raw[c_start:c_end] == op["phrase"]
                    all_diffs.extend(_retag_char_span(rec, c_start, c_end, op["target_type"]))
                rec["curation_decision_id"] = spec["decision_id"]
                seen_ner_docs.add(did)
                ner_audit_trail.append({
                    "dataset": "semantic_ner_v3_curated",
                    "split": split,
                    "record_id": did,
                    "review_id": spec["review_id"],
                    "decision_id": spec["decision_id"],
                    "summary": spec["summary"],
                    "token_diffs": all_diffs,
                })
        _write_jsonl(p, rows)

    assert len(seen_ner_docs) == len(ner_specs), f"Missed NER specs: {set(ner_specs) - seen_ner_docs}"

    # Explicitly log DEC-07 docs as retained unchanged per approved Option C
    dec07_principle = (
        "NER ATTR classification identifies genuine domain properties independently of syntactic ownership. "
        "Attribute-to-entity ownership is handled downstream by the inference pipeline."
    )
    dec07_retained_records = [
        {
            "dataset": "semantic_ner_v3_curated",
            "split": sp,
            "record_id": did,
            "review_id": rev_id,
            "decision_id": "DEC-07",
            "action": "retained_unchanged_option_c",
            "retained_attr_spans": spans,
        }
        for did, sp, rev_id, spans in (
            ("sem_fit_03", "train", "SNR-002", ["workout duration", "calorie target"]),
            ("sem_med_01", "train", "SNR-003", ["video resolution", "bitrate"]),
            ("sem_val_03", "validation", "SNR-004", ["daily output"]),
        )
    ]

    # 5. Update reduced_human_review_worksheet.csv with recorded decisions
    recorded_decisions = {
        "DEC-01": ("APPROVE_BATCH_UNKNOWN", "Approved: relabel all 21 N:1 records to UNKNOWN (applied to curated copy)."),
        "DEC-02": ("APPROVE_BATCH_UNKNOWN", "Approved: relabel all 13 records to UNKNOWN (12 active + 1 quarantined sem_test_02_rel_2)."),
        "DEC-03": ("APPROVE_BATCH_UNKNOWN", "Approved: relabel all 22 1:N records to UNKNOWN (20 active + 2 quarantined sem_test_02_rel_3/4)."),
        "DEC-04": ("CHOOSE_OPTION_B_RELABEL_UNKNOWN", "Approved Option B: relabel all 28 records to UNKNOWN without rewriting original text."),
        "DEC-05": ("APPROVE_STRIP_MODIFIER", "Approved: strip 'financial' -> O, retain 'platforms' -> ENTITY in sem_fin_01."),
        "DEC-06": ("OPTION_A_KEEP_QUARANTINE_AND_FREEZE_5_TEST", "Approved: keep sem_test_02 quarantined; freeze 5 template-similar test docs with documented caveat."),
        "DEC-07": (
            "OPTION_C_RETAIN_EXISTING_ATTR",
            "Approved Option C: retain all 5 ATTR spans unchanged in sem_fit_03, sem_med_01, sem_val_03. "
            "Principle: NER ATTR classification identifies genuine domain properties independently of syntactic ownership. "
            "Attribute-to-entity ownership is handled downstream by the inference pipeline.",
        ),
        "DEC-08": ("OPTION_B_TAG_CAMPAIGN_ONLY", "Approved: tag 'campaign' -> ENTITY, 'listings' -> O in sem2_tr_09."),
        "DEC-09": ("OPTION_B_TAG_AS_ATTR", "Approved: tag 'delivery status', 'product pricing', 'availability' -> ATTR."),
        "DEC-10": ("OPTION_B_TAG_AS_ENTITY", "Approved: tag 'class schedules' and 'case notes' -> ENTITY."),
    }
    fieldnames = list(reduced_rows[0].keys())
    for row in reduced_rows:
        dec, note = recorded_decisions[row["decision_id"]]
        row["human_decision"] = dec
        row["reviewer_comments"] = note
    with REDUCED_WS_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(reduced_rows)

    # 6. Re-run full automated validation on curated copies
    post_val = run_full_validation(NER_CURATED, REL_CURATED, BATCH_001_CSV, LEGACY_V2_DIR)

    # 7. Update curation manifest with complete audit trail
    manifest = json.loads(MANIFEST_PATH.read_text())
    manifest["approved_decisions_applied"] = {
        "relation_records_changed": len(rel_audit_trail),
        "relation_marker_boundaries_aligned": len(marker_align_audit),
        "ner_records_changed": len(ner_audit_trail),
        "records_skipped_quarantined": len(skipped_records),
        "dec06_governance": {
            "sem_test_02": "quarantined_in_quarantined_test_leakage.jsonl",
            "frozen_template_similar_test_docs": [
                "sem_test_04",
                "sem3_test_09",
                "sem_test_01",
                "sem2_test_07",
                "sem3_test_10",
            ],
            "caveat": (
                "Held-out test sentences for these 5 documents remain frozen verbatim to preserve "
                "longitudinal benchmark integrity; report template-similarity caveat (Jaccard 0.526-0.643 "
                "against training templates) when evaluating."
            ),
        },
        "dec07_governance": {
            "decision": "OPTION_C_RETAIN_EXISTING_ATTR",
            "annotation_principle": dec07_principle,
            "retained_records": dec07_retained_records,
        },
        "relation_audit_trail": rel_audit_trail,
        "relation_marker_alignment_audit_trail": marker_align_audit,
        "ner_audit_trail": ner_audit_trail,
        "skipped_records": skipped_records,
    }
    manifest["post_approved_decisions_validation_summary"] = post_val["summary"]
    manifest["post_approved_decisions_remaining_findings"] = {
        "ner_findings": post_val["ner_findings"],
        "rel_findings": post_val["rel_findings"],
        "leakage_findings": post_val["leakage_findings"],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")

    return {
        "relation_changed": len(rel_audit_trail),
        "ner_changed": len(ner_audit_trail),
        "skipped": skipped_records,
        "post_val_summary": post_val["summary"],
        "post_val_ner_findings": post_val["ner_findings"],
        "post_val_rel_findings": post_val["rel_findings"],
        "post_val_leakage": post_val["leakage_findings"],
    }


if __name__ == "__main__":
    res = apply_decisions()
    print(f"Relation records changed: {res['relation_changed']}")
    print(f"NER records changed: {res['ner_changed']}")
    print(f"Records skipped/deferred: {len(res['skipped'])}")
    for s in res["skipped"]:
        print("  SKIP:", s)
    print("\nPost-decision validation summary:")
    print(json.dumps(res["post_val_summary"], indent=2))
    print("\nRemaining NER findings:")
    for f in res["post_val_ner_findings"]:
        print(" ", f["check"], f["record_id"], f["detail"])
    print("\nRemaining Rel findings:")
    for f in res["post_val_rel_findings"]:
        print(" ", f["check"], f["record_id"], f["detail"])
