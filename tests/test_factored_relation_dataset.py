"""Unit and integrity tests for P2.1 factored relation dataset construction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.prepare_factored_relation_dataset import (
    DIR_LABEL2ID,
    EXIST_LABEL2ID,
    HUMAN_VERIFIED_UNKNOWN_FACTORED_MAP,
    MASKED_IGNORE_INDEX,
    OUTPUT_DIR,
    extract_directional_evidence,
    join_directional_bound,
    make_swapped_record,
    map_factored_to_six_class,
    split_reciprocal_clauses,
    swap_entity_markers,
    transform_row,
)


def _sample_row(
    marked_text: str,
    label_str: str,
    *,
    pair_id: str = "test_pair_1",
    source_type: str = "synthetic_draft",
    ann_status: str = "draft_unverified",
) -> dict:
    return {
        "pair_id": pair_id,
        "doc_id": "doc_test_1",
        "domain": "test_domain",
        "sentence_index": 0,
        "source_entity_id": "ent_1",
        "target_entity_id": "ent_2",
        "source_entity_name": "entity_a",
        "target_entity_name": "entity_b",
        "marked_text": marked_text,
        "label_str": label_str,
        "sample_weight": 1.0,
        "provenance": {
            "source_type": source_type,
            "annotation_status": ann_status,
        },
    }


def test_no_relation_transformation_and_directional_loss_masking():
    row = _sample_row(
        "Rangers patrol [E1]alpine trails[/E1], while meteorologists calibrate [E2]weather balloons[/E2].",
        "NO_RELATION",
        source_type="human_verified",
        ann_status="human_reviewed",
    )
    rec, audit = transform_row(row, "train")
    assert rec is not None
    assert audit["retained"] is True
    assert rec["exist"] == "NO"
    assert rec["exist_id"] == EXIST_LABEL2ID["NO"]
    assert rec["dir_12"] == "UNKNOWN"
    assert rec["dir_21"] == "UNKNOWN"
    assert rec["dir_loss_mask"] is False
    assert rec["dir_12_masked_id"] == MASKED_IGNORE_INDEX
    assert rec["dir_21_masked_id"] == MASKED_IGNORE_INDEX
    assert rec["mapped_six_class"] == "NO_RELATION"


def test_reciprocal_and_one_sided_quantified_and_bare_plural_rules():
    # 1. Verified reciprocal 1:N
    r_1n = _sample_row(
        "A [E1]ground station[/E1] receives telemetry from many [E2]satellites[/E2], "
        "and each satellite transmits to only one ground station.",
        "1:N",
        source_type="human_verified",
    )
    rec_1n, _ = transform_row(r_1n, "train")
    assert rec_1n is not None
    assert (rec_1n["exist"], rec_1n["dir_12"], rec_1n["dir_21"]) == ("YES", "MANY", "ONE")
    assert rec_1n["dir_loss_mask"] is True
    assert rec_1n["dir_12_masked_id"] == DIR_LABEL2ID["MANY"]
    assert rec_1n["dir_21_masked_id"] == DIR_LABEL2ID["ONE"]
    assert rec_1n["mapped_six_class"] == "1:N"

    # 2. One-sided quantified UNKNOWN preserves supported direction without manufacturing inverse
    r_one_sided = _sample_row(
        "Each [E1]watchmaker[/E1] assembles multiple [E2]timepieces[/E2].",
        "UNKNOWN",
        source_type="synthetic_contrastive_semantic",
    )
    rec_os, aud_os = transform_row(r_one_sided, "train")
    assert rec_os is not None
    assert (rec_os["exist"], rec_os["dir_12"], rec_os["dir_21"]) == ("YES", "MANY", "UNKNOWN")
    assert aud_os["conversion_rule"] == "unknown_one_sided_quantified"
    assert rec_os["mapped_six_class"] == "UNKNOWN"

    # 3. Bare plural UNKNOWN must NOT infer MANY
    r_bare = _sample_row(
        "[E1]Authors[/E1] write [E2]books[/E2].",
        "UNKNOWN",
        source_type="synthetic_draft",
    )
    rec_bare, aud_bare = transform_row(r_bare, "train")
    assert rec_bare is not None
    assert (rec_bare["exist"], rec_bare["dir_12"], rec_bare["dir_21"]) == ("YES", "UNKNOWN", "UNKNOWN")
    assert aud_bare["conversion_rule"] == "unknown_bare_or_unquantified"

    # 4. Contradictory synthetic_draft bare-plural labeled 1:N must be EXCLUDED (never silently relabeled)
    r_bad_bare = _sample_row(
        "[E1]Technicians[/E1] process [E2]blood samples[/E2] collected from donors.",
        "1:N",
        source_type="synthetic_draft",
    )
    rec_bad, aud_bad = transform_row(r_bad_bare, "train")
    assert rec_bad is None
    assert aud_bad["retained"] is False
    assert aud_bad["exclusion_reason"] == "bare_plural_or_unquantified_overclaim_as_1:N"

    # 5. Contradictory synthetic_draft one-sided labeled N:1 must be EXCLUDED (never silently relabeled)
    r_bad_one = _sample_row(
        "Each [E1]security alert[/E1] is triggered by one [E2]firewall rule[/E2].",
        "N:1",
        source_type="synthetic_draft",
    )
    rec_bad2, aud_bad2 = transform_row(r_bad_one, "train")
    assert rec_bad2 is None
    assert aud_bad2["retained"] is False
    assert aud_bad2["exclusion_reason"] == "one_sided_evidence_overclaim_as_N:1"


def test_entity_marker_swap_orientation_and_masking():
    assert (
        swap_entity_markers("A [E1]department[/E1] offers multiple [E2]courses[/E2].")
        == "A [E2]department[/E2] offers multiple [E1]courses[/E1]."
    )

    row = _sample_row(
        "A [E1]ground station[/E1] receives telemetry from many [E2]satellites[/E2], "
        "and each satellite transmits to only one ground station.",
        "1:N",
    )
    rec, _ = transform_row(row, "train")
    assert rec is not None
    swapped = make_swapped_record(rec)
    assert swapped["is_augmented"] is True
    assert swapped["augmentation_type"] == "entity_marker_swap"
    assert swapped["exist"] == "YES"
    assert (swapped["dir_12"], swapped["dir_21"]) == ("ONE", "MANY")
    assert swapped["mapped_six_class"] == "N:1"
    assert swapped["source_entity_id"] == rec["target_entity_id"]
    assert swapped["target_entity_id"] == rec["source_entity_id"]
    assert "[E2]ground station[/E2]" in swapped["marked_text"]
    assert "[E1]satellites[/E1]" in swapped["marked_text"]

    # Swapping NO_RELATION preserves masking
    no_row = _sample_row("A [E1]baker[/E1] scores buns; a [E2]florist[/E2] arranges flowers.", "NO_RELATION")
    no_rec, _ = transform_row(no_row, "train")
    assert no_rec is not None
    no_swap = make_swapped_record(no_rec)
    assert no_swap["exist"] == "NO"
    assert no_swap["dir_loss_mask"] is False
    assert no_swap["dir_12_masked_id"] == MASKED_IGNORE_INDEX
    assert no_swap["dir_21_masked_id"] == MASKED_IGNORE_INDEX


def test_clause_splitting_preserves_evidence_and_blocks_anaphora():
    # Clean reciprocal sentence splits into two valid one-sided clauses
    row = _sample_row(
        "A [E1]museum[/E1] curates many [E2]exhibits[/E2], and each exhibit belongs to one museum.",
        "1:N",
    )
    rec, _ = transform_row(row, "train")
    assert rec is not None
    clauses = split_reciprocal_clauses(rec)
    assert len(clauses) == 2
    assert (clauses[0]["dir_12"], clauses[0]["dir_21"]) == ("MANY", "UNKNOWN")
    assert (clauses[1]["dir_12"], clauses[1]["dir_21"]) == ("UNKNOWN", "ONE")
    assert all(c["is_augmented"] and c["augmentation_type"] == "clause_split" for c in clauses)
    assert all(c["doc_id"] == rec["doc_id"] for c in clauses)

    # Anaphoric second clause ("that policy covers only that vehicle") must NOT be emitted
    anaph_row = _sample_row(
        "Each [E1]vehicle[/E1] holds a single [E2]insurance policy[/E2], and that policy covers only that vehicle.",
        "1:1",
    )
    anaph_rec, _ = transform_row(anaph_row, "train")
    assert anaph_rec is not None
    anaph_clauses = split_reciprocal_clauses(anaph_rec)
    assert len(anaph_clauses) == 1
    assert (anaph_clauses[0]["dir_12"], anaph_clauses[0]["dir_21"]) == ("ONE", "UNKNOWN")

    # Non-reciprocal / NO_RELATION rows must never split
    os_row = _sample_row("Each [E1]watchmaker[/E1] assembles multiple [E2]timepieces[/E2].", "UNKNOWN")
    os_rec, _ = transform_row(os_row, "train")
    assert os_rec is not None
    assert split_reciprocal_clauses(os_rec) == []


def test_six_class_mapping_and_lattice_join():
    assert map_factored_to_six_class("NO", "ONE", "MANY") == "NO_RELATION"
    assert map_factored_to_six_class("YES", "ONE", "ONE") == "1:1"
    assert map_factored_to_six_class("YES", "MANY", "ONE") == "1:N"
    assert map_factored_to_six_class("YES", "ONE", "MANY") == "N:1"
    assert map_factored_to_six_class("YES", "MANY", "MANY") == "M:N"
    assert map_factored_to_six_class("YES", "MANY", "UNKNOWN") == "UNKNOWN"
    assert map_factored_to_six_class("YES", "UNKNOWN", "ONE") == "UNKNOWN"
    assert map_factored_to_six_class("YES", "UNKNOWN", "UNKNOWN") == "UNKNOWN"

    assert join_directional_bound("UNKNOWN", "ONE") == "ONE"
    assert join_directional_bound("MANY", "UNKNOWN") == "MANY"
    assert join_directional_bound("ONE", "ONE") == "ONE"
    assert join_directional_bound("ONE", "MANY") == "CONFLICT"


def test_generated_relation_factored_v1_artifacts_and_leakage_invariants():
    manifest_path = OUTPUT_DIR / "dataset_manifest.json"
    assert manifest_path.exists(), "Run scripts/prepare_factored_relation_dataset.py first."
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # All leakage checks must pass
    leak = manifest["leakage_audit"]
    assert leak["all_checks_passed"] is True
    assert all(v == 0 for v in leak["doc_id_overlap"].values())
    assert all(v == 0 for v in leak["exact_sentence_overlap"].values())
    assert leak["eval_split_augmented_rows"] == 0
    assert leak["train_duplicate_marked_text_label_conflicts"] == 0

    # Symmetric dir_12 / dir_21 distributions in augmented train
    tr_dist = manifest["distributions"]["train_augmented_full"]
    assert tr_dist["dir_12_active_exist_yes"] == tr_dist["dir_21_active_exist_yes"]

    # Every audit file exists and all 24 human UNKNOWN rows were verified and retained
    assert (OUTPUT_DIR / "audit_report.md").exists()
    assert (OUTPUT_DIR / "conversion_audit.jsonl").exists()
    assert (OUTPUT_DIR / "questionable_synthetic_draft_audit.json").exists()

    audits = [
        json.loads(l)
        for l in (OUTPUT_DIR / "conversion_audit.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    by_pid = {a["pair_id"]: a for a in audits}
    for h_pid, (exp_12, exp_21) in HUMAN_VERIFIED_UNKNOWN_FACTORED_MAP.items():
        assert h_pid in by_pid
        assert by_pid[h_pid]["retained"] is True
        assert by_pid[h_pid]["transformed_targets"] == {
            "exist": "YES",
            "dir_12": exp_12,
            "dir_21": exp_21,
        }

    # Verify NO_RELATION rows in train.jsonl have -100 directional masks
    tr_rows = [
        json.loads(l)
        for l in (OUTPUT_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    for r in tr_rows:
        if r["exist"] == "NO":
            assert r["dir_loss_mask"] is False
            assert r["dir_12_masked_id"] == MASKED_IGNORE_INDEX
            assert r["dir_21_masked_id"] == MASKED_IGNORE_INDEX
        else:
            assert r["dir_loss_mask"] is True
            assert r["dir_12_masked_id"] in (0, 1, 2)
            assert r["dir_21_masked_id"] in (0, 1, 2)
