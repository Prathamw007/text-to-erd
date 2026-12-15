"""Build the 36-record legacy M:N correction manifest, cleaned v3 dataset, and train Candidate C."""

from __future__ import annotations

import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_relation_v3_experiment import (
    LABEL2ID,
    LABELS,
    prepare_v3_dataset,
    train_candidate,
)

V2_DIR = ROOT / "data/processed/relation_transformer_v2"
V3_CLEAN_DIR = ROOT / "data/processed/relation_transformer_v3_clean"
AUDIT_CSV = ROOT / "data/annotation/m2_mn_legacy_audit.csv"
MANIFEST_CSV = ROOT / "data/annotation/m2_mn_legacy_correction_manifest.csv"

REMAINING_20_REASONS = {
    "rel_exp_084_s0_ent_1_ent_3": "Bare generic plurals ('Donors and sponsors contribute through pledge drives') without per-instance multiplicity.",
    "rel_exp_084_s0_ent_2_ent_3": "Bare generic plurals ('Donors and sponsors contribute through pledge drives') without per-instance multiplicity.",
    "rel_exp_092_s0_ent_1_ent_3": "Bare generic plurals ('Directors and cinematographers collaborate on scenes') without per-instance multiplicity.",
    "rel_exp_092_s0_ent_2_ent_3": "Bare generic plurals ('Directors and cinematographers collaborate on scenes') without per-instance multiplicity.",
    "exp_023_s0_ent_1_ent_2": "Bare generic plurals ('Maintenance crews withdraw spare parts') without per-instance multiplicity.",
    "exp_023_s0_ent_2_ent_4": "Bare generic plurals ('spare parts ... for repair jobs') without per-instance multiplicity.",
    "rel_exp_032_s0_ent_1_ent_3": "Bare generic plurals ('Streamers and viewers donate to charity campaigns') without per-instance multiplicity.",
    "rel_exp_032_s0_ent_2_ent_3": "Bare generic plurals ('Streamers and viewers donate to charity campaigns') without per-instance multiplicity.",
    "exp_007_s0_ent_2_ent_3": "Bare generic plurals ('Dispatchers assign ambulances to emergency calls') without per-instance multiplicity.",
    "exp_032_s2_ent_5_ent_2": "Bare generic plurals ('catering platters for catering events') without per-instance multiplicity.",
    "exp_038_s2_ent_6_ent_2": "Bare generic plurals ('Attendees register for tech conferences') without per-instance multiplicity.",
    "exp_020_s0_ent_1_ent_2": "Bare generic plurals ('Members book hot desks') without per-instance multiplicity.",
    "exp_020_s0_ent_1_ent_3": "Bare generic plurals ('Members book ... meeting rooms') without per-instance multiplicity.",
    "exp_015_s0_ent_2_ent_3": "Bare generic plurals ('exchange rare volumes through interlibrary transfers') without per-instance multiplicity.",
    "rel_exp_044_s0_ent_1_ent_3": "Bare generic plurals ('Reporters and photographers cover stories') without per-instance multiplicity.",
    "rel_exp_044_s0_ent_2_ent_3": "Bare generic plurals ('Reporters and photographers cover stories') without per-instance multiplicity.",
    "rel_exp_028_s0_ent_1_ent_3": "Bare generic plurals ('Buyers and sellers sign closing documents') without per-instance multiplicity.",
    "rel_exp_028_s0_ent_2_ent_3": "Bare generic plurals ('Buyers and sellers sign closing documents') without per-instance multiplicity.",
    "exp_039_s0_ent_3_ent_4": "Bare generic plurals ('live concerts by bands') without per-instance multiplicity.",
    "exp_018_s0_ent_2_ent_3": "Bare generic plurals ('guided tours led by certified guides') without per-instance multiplicity.",
}


def build_manifest_and_clean_dataset() -> tuple[list[dict], list[dict], list[dict]]:
    v2_train = [
        json.loads(l)
        for l in (V2_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    v2_by_id = {r["pair_id"]: r for r in v2_train}

    with AUDIT_CSV.open("r", encoding="utf-8", newline="") as f:
        audit_rows = list(csv.DictReader(f))
    assert len(audit_rows) == 16

    manifest_rows = []
    for r in audit_rows:
        pid = r["audit_id"]
        assert pid in v2_by_id, f"{pid} missing from v2 train.jsonl"
        assert v2_by_id[pid]["label_str"] == "M:N", f"{pid} is {v2_by_id[pid]['label_str']}"
        assert r["reviewer_label"] == "UNKNOWN"
        assert r["adjudication_status"] == "human_reviewed"
        manifest_rows.append(
            {
                "record_id": pid,
                "original_label": "M:N",
                "corrected_label": "UNKNOWN",
                "correction_source": "human_reviewed",
                "reason": r["reviewer_notes"],
            }
        )

    for pid, reason in REMAINING_20_REASONS.items():
        assert pid in v2_by_id, f"{pid} missing from v2 train.jsonl"
        assert v2_by_id[pid]["label_str"] == "M:N", f"{pid} is {v2_by_id[pid]['label_str']}"
        manifest_rows.append(
            {
                "record_id": pid,
                "original_label": "M:N",
                "corrected_label": "UNKNOWN",
                "correction_source": "audit_report",
                "reason": reason,
            }
        )

    assert len(manifest_rows) == 36
    assert len({m["record_id"] for m in manifest_rows}) == 36

    with MANIFEST_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "record_id",
                "original_label",
                "corrected_label",
                "correction_source",
                "reason",
            ],
        )
        w.writeheader()
        w.writerows(manifest_rows)

    # Reuse Batch 002 conversion from prepare_v3_dataset, then swap in corrected v2_train
    _, val_rows, test_rows = prepare_v3_dataset()
    v3_base_train = [
        json.loads(l)
        for l in (ROOT / "data/processed/relation_transformer_v3/train.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if l.strip()
    ]
    b2_records = [
        r for r in v3_base_train
        if r.get("provenance", {}).get("batch") == "manual_review_batch_002"
    ]
    assert len(b2_records) == 30

    manifest_map = {m["record_id"]: m for m in manifest_rows}
    cleaned_v2_train = []
    changed_count = 0
    for r in v2_train:
        rec = dict(r)
        rec["sample_weight"] = 1.0
        pid = rec["pair_id"]
        if pid in manifest_map:
            assert rec["label_str"] == "M:N"
            rec["label_str"] = "UNKNOWN"
            rec["label"] = LABEL2ID["UNKNOWN"]
            rec["provenance"] = {
                **rec.get("provenance", {}),
                "legacy_label_corrected_from": "M:N",
                "correction_source": manifest_map[pid]["correction_source"],
            }
            changed_count += 1
        cleaned_v2_train.append(rec)

    assert changed_count == 36

    V3_CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    combined_clean_train = cleaned_v2_train + b2_records
    with (V3_CLEAN_DIR / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in combined_clean_train:
            f.write(json.dumps(r) + "\n")

    shutil.copyfile(V2_DIR / "validation.jsonl", V3_CLEAN_DIR / "validation.jsonl")
    shutil.copyfile(V2_DIR / "test.jsonl", V3_CLEAN_DIR / "test.jsonl")

    meta = {
        "task": "Model 2 v3 Clean 6-Class Relation & Cardinality Classification (v2 cleaned + Batch 002)",
        "label_list": LABELS,
        "correction_manifest": str(MANIFEST_CSV.relative_to(ROOT)),
        "correction_counts": dict(Counter(m["correction_source"] for m in manifest_rows)),
        "provenance_breakdown_train": {
            "v2_unchanged_drafts": len(cleaned_v2_train) - 36,
            "v2_corrected_to_unknown": 36,
            "human_verified_batch_002": len(b2_records),
        },
        "splits": {
            "train": {
                "num_pairs": len(combined_clean_train),
                "label_counts": dict(Counter(r["label_str"] for r in combined_clean_train)),
            },
            "validation": {
                "num_pairs": len(val_rows),
                "label_counts": dict(Counter(r["label_str"] for r in val_rows)),
            },
            "test": {
                "num_pairs": len(test_rows),
                "label_counts": dict(Counter(r["label_str"] for r in test_rows)),
            },
        },
    }
    (V3_CLEAN_DIR / "dataset_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print("Built v3_clean dataset:", meta["splits"]["train"])
    return combined_clean_train, val_rows, test_rows


def main() -> None:
    train_rows, val_rows, test_rows = build_manifest_and_clean_dataset()
    train_candidate(
        name="v3_cand_c_clean_weight1",
        output_dir=ROOT / "models/relation_distilbert_v3_cand_c",
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        batch002_weight=1.0,
    )


if __name__ == "__main__":
    main()
