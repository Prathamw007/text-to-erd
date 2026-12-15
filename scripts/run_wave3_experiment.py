"""Wave 3 controlled experiment: M2-B1 (control) vs Wave 3 contrastive augmentation (treatment).

Strict safeguards:
  - Parses all 28 approved examples verbatim from docs/wave3_contrastive_dataset_review_v2.md
  - Builds isolated dataset in data/processed/semantic_relation_wave3_contrastive/
  - Preserves data/processed/semantic_relation_v3_curated/ byte-for-byte (SHA-256 verified)
  - Trains ONLY into models/exp_relation_wave3_contrastive_v1/ (and _seed13/)
  - Never modifies M2-B1, production checkpoints, ONNX files, or src/
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import resource
import shutil
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from scripts.build_semantic_datasets import BASE_TOKENIZER_PATH
from scripts.evaluate_curated_baseline import (
    BATCH_001_CSV,
    CUR_REL_DIR,
    E2E_SCENARIOS,
    PROD_NER_DIR,
    PROD_THRESHOLD,
    REL_LABELS,
    REL_LABEL2ID,
    V2_REL_TEST,
    _load_batch001_as_marked,
    _load_jsonl,
)
from scripts.run_wave2_experiments import (
    _collect_logits,
    _evaluate_from_logits,
    _get_device,
    _peak_rss_mb,
    _set_seed,
)
from src.inference.pipeline import TextToERDPipeline
from src.ml.relation_transformer.data_preparation import ENTITY_MARKER_TOKENS
from src.ml.relation_transformer.evaluate import compute_relation_metrics

APPROVED_DOC = ROOT / "docs/wave3_contrastive_dataset_review_v2.md"
WAVE3_DATA_DIR = ROOT / "data/processed/semantic_relation_wave3_contrastive"
CONTROL_DIR_S42 = ROOT / "models/exp_relation_m2_b1/best_model"
CONTROL_DIR_S13 = ROOT / "models/exp_relation_m2_b1_seed13/best_model"
TREATMENT_OUT_S42 = ROOT / "models/exp_relation_wave3_contrastive_v1"
TREATMENT_OUT_S13 = ROOT / "models/exp_relation_wave3_contrastive_v1_seed13"
M1_CANDIDATE_DIR = ROOT / "models/exp_ner_distilbert_curated_v1/seed_7/best_model"

REL_ID2LABEL = {i: lbl for i, lbl in enumerate(REL_LABELS)}
E1_RE = re.compile(r"\[E1\](.*?)\[/E1\]")
E2_RE = re.compile(r"\[E2\](.*?)\[/E2\]")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_approved_v2_doc() -> list[dict[str, Any]]:
    """Parse all 14 families (28 approved examples) verbatim from wave3_contrastive_dataset_review_v2.md."""
    text = APPROVED_DOC.read_text(encoding="utf-8")
    sections = re.split(r"(?=^### `W3-FAM-\d+`)", text, flags=re.MULTILINE)
    records: list[dict[str, Any]] = []

    for sec in sections:
        hdr = re.match(
            r"^### `(W3-FAM-\d+)` \(`([^`]+)`, Split: (Train|Val Probe)\) — Aligned Predicate: `([^`]+)`",
            sec.strip(),
        )
        if not hdr:
            continue
        fam_id, domain, split_role, predicate = hdr.groups()
        matches = re.findall(
            r"^\s*-\s*`(W3C-\d+-(?:UNK|MN))`\s*\(\*\*`(UNKNOWN|M:N)`\*\*\):\s*`([^`]+)`",
            sec,
            flags=re.MULTILINE,
        )
        assert len(matches) == 2, f"Expected 2 approved examples in {fam_id}, got {len(matches)}"
        for ex_id, label_str, marked_text in matches:
            records.append({
                "pair_id": ex_id,
                "family_id": fam_id,
                "domain": domain,
                "split_role": split_role,
                "aligned_predicate": predicate,
                "label_str": label_str,
                "marked_text": marked_text,
            })

    assert len(records) == 28, f"Expected 28 approved records, parsed {len(records)}"
    train_fams = {r["family_id"] for r in records if r["split_role"] == "Train"}
    probe_fams = {r["family_id"] for r in records if r["split_role"] == "Val Probe"}
    assert len(train_fams) == 12 and len(probe_fams) == 2 and not (train_fams & probe_fams)
    assert probe_fams == {"W3-FAM-13", "W3-FAM-14"}
    return records


def build_and_audit_wave3_dataset() -> dict[str, Any]:
    """Construct isolated Wave 3 dataset and run full pre-training audit."""
    orig_hashes_before = {
        fname: _sha256(CUR_REL_DIR / fname)
        for fname in ("train.jsonl", "validation.jsonl", "test.jsonl", "quarantined_test_leakage.jsonl")
    }

    approved = _parse_approved_v2_doc()

    # Exact tokenizer used by build_semantic_datasets_v3.py and M2-B1
    tok = AutoTokenizer.from_pretrained(str(BASE_TOKENIZER_PATH))
    tok.add_special_tokens({"additional_special_tokens": list(ENTITY_MARKER_TOKENS)})
    marker_ids = {m: tok.convert_tokens_to_ids(m) for m in ENTITY_MARKER_TOKENS}

    def _to_jsonl_row(item: dict[str, Any]) -> dict[str, Any]:
        mt = item["marked_text"]
        p1, p2, p3, p4 = mt.find("[E1]"), mt.find("[/E1]"), mt.find("[E2]"), mt.find("[/E2]")
        assert p1 != -1 and p2 > p1 + 4 and p3 > p2 and p4 > p3 + 4, f"Malformed markers in {item['pair_id']}"
        assert mt.count("[E1]") == mt.count("[/E1]") == mt.count("[E2]") == mt.count("[/E2]") == 1
        e1_text = E1_RE.search(mt).group(1)
        e2_text = E2_RE.search(mt).group(1)
        enc = tok(mt, truncation=True, max_length=256)
        assert all(mid in enc["input_ids"] for mid in marker_ids.values()), f"Missing marker ID in {item['pair_id']}"
        lbl = item["label_str"]
        return {
            "pair_id": item["pair_id"],
            "doc_id": f"wave3_{item['family_id'].lower()}",
            "domain": item["domain"],
            "sentence_index": 0,
            "source_entity_id": "ent_1",
            "target_entity_id": "ent_2",
            "source_entity_name": e1_text.lower().replace(" ", "_"),
            "target_entity_name": e2_text.lower().replace(" ", "_"),
            "marked_text": mt,
            "label_str": lbl,
            "label": REL_LABEL2ID[lbl],
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "sample_weight": 1.0,
            "experimental_draft_smoke_test": False,
            "provenance": {
                "source_type": "human_approved_contrastive_wave3",
                "annotation_status": "human_approved_wave3_v2",
                "source_doc": "docs/wave3_contrastive_dataset_review_v2.md",
                "family_id": item["family_id"],
                "aligned_predicate": item["aligned_predicate"],
                "split_role": item["split_role"],
            },
        }

    train_additions = [_to_jsonl_row(x) for x in approved if x["split_role"] == "Train"]
    probe_rows = [_to_jsonl_row(x) for x in approved if x["split_role"] == "Val Probe"]
    assert len(train_additions) == 24 and len(probe_rows) == 4

    orig_train = _load_jsonl(CUR_REL_DIR / "train.jsonl")
    orig_val = _load_jsonl(CUR_REL_DIR / "validation.jsonl")
    orig_test = _load_jsonl(CUR_REL_DIR / "test.jsonl")
    assert len(orig_train) == 655 and len(orig_val) == 98 and len(orig_test) == 39

    # Audit: no duplicate pair_ids, no exact normalized text duplicates, zero probe-in-train, zero Batch 001 overlap
    def _norm(s: str) -> str:
        s = s.replace("[E1]", "").replace("[/E1]", "").replace("[E2]", "").replace("[/E2]", "").lower()
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s)).strip()

    new_train = orig_train + train_additions
    train_pids = [r["pair_id"] for r in new_train]
    probe_pids = [r["pair_id"] for r in probe_rows]
    assert len(train_pids) == len(set(train_pids)), "Duplicate pair_id in Wave 3 train!"
    assert not (set(train_pids) & set(probe_pids)), "Probe leaked into train!"

    orig_train_norms = {_norm(r["marked_text"]) for r in orig_train}
    orig_val_norms = {_norm(r["marked_text"]) for r in orig_val}
    orig_test_norms = {_norm(r["marked_text"]) for r in orig_test}
    with BATCH_001_CSV.open() as f:
        b001_norms = {_norm(r["description"]) for r in csv.DictReader(f)}

    for r in train_additions + probe_rows:
        n = _norm(r["marked_text"])
        assert n not in orig_train_norms, f"Exact dup with orig_train: {r['pair_id']}"
        assert n not in orig_val_norms, f"Exact dup with orig_val: {r['pair_id']}"
        assert n not in orig_test_norms, f"Exact dup with orig_test: {r['pair_id']}"
        assert n not in b001_norms, f"Exact dup with Batch 001: {r['pair_id']}"

    # Write isolated Wave 3 dataset directory
    WAVE3_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with (WAVE3_DATA_DIR / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in new_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (WAVE3_DATA_DIR / "contrastive_val_probe.jsonl").open("w", encoding="utf-8") as f:
        for r in probe_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for fname in ("validation.jsonl", "test.jsonl", "quarantined_test_leakage.jsonl"):
        shutil.copyfile(CUR_REL_DIR / fname, WAVE3_DATA_DIR / fname)

    # Verify byte-for-byte preservation of curated files
    orig_hashes_after = {
        fname: _sha256(CUR_REL_DIR / fname)
        for fname in ("train.jsonl", "validation.jsonl", "test.jsonl", "quarantined_test_leakage.jsonl")
    }
    assert orig_hashes_before == orig_hashes_after, "Original curated files changed!"
    for fname in ("validation.jsonl", "test.jsonl", "quarantined_test_leakage.jsonl"):
        assert _sha256(WAVE3_DATA_DIR / fname) == orig_hashes_after[fname], f"Copied {fname} hash mismatch!"

    manifest = {
        "source_curated_dir": str(CUR_REL_DIR),
        "wave3_dataset_dir": str(WAVE3_DATA_DIR),
        "approved_proposal_doc": "docs/wave3_contrastive_dataset_review_v2.md",
        "curated_originals_sha256_verified_unchanged": orig_hashes_after,
        "counts": {
            "train_before": len(orig_train),
            "train_added": len(train_additions),
            "train_after": len(new_train),
            "validation_unchanged": len(orig_val),
            "test_unchanged": len(orig_test),
            "contrastive_val_probe": len(probe_rows),
        },
        "train_class_distribution_before": dict(Counter(r["label_str"] for r in orig_train)),
        "train_class_distribution_after": dict(Counter(r["label_str"] for r in new_train)),
        "probe_class_distribution": dict(Counter(r["label_str"] for r in probe_rows)),
        "added_records": [
            {
                "pair_id": r["pair_id"],
                "family_id": r["provenance"]["family_id"],
                "split": r["provenance"]["split_role"],
                "label": r["label_str"],
                "approval_status": r["provenance"]["annotation_status"],
                "marked_text": r["marked_text"],
            }
            for r in train_additions + probe_rows
        ],
    }
    (WAVE3_DATA_DIR / "wave3_dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("WAVE 3 DATASET AUDIT PASSED:")
    print(f"  train: {len(orig_train)} -> {len(new_train)} (+24 from W3-FAM-01..12)")
    print(f"  probe: {len(probe_rows)} (W3-FAM-13..14 ONLY, excluded from train)")
    print(f"  curated val/test byte-for-byte SHA-256 verified unchanged.")
    print("  class dist before:", manifest["train_class_distribution_before"])
    print("  class dist after :", manifest["train_class_distribution_after"])
    return manifest


def train_wave3_model(out_dir: Path, seed: int = 42) -> dict[str, Any]:
    """Train Wave 3 treatment model with EXACT M2-B1 configuration (batch002_weight=1.0, ls=0.0, 10 epochs)."""
    t0 = time.perf_counter()
    device = _get_device()
    _set_seed(seed)

    train_rows = _load_jsonl(WAVE3_DATA_DIR / "train.jsonl")
    val_rows = _load_jsonl(WAVE3_DATA_DIR / "validation.jsonl")
    assert len(train_rows) == 679 and len(val_rows) == 98

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    tokenizer.add_special_tokens({"additional_special_tokens": list(ENTITY_MARKER_TOKENS)})

    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=len(REL_LABELS),
        id2label=REL_ID2LABEL,
        label2id=REL_LABEL2ID,
    )
    model.resize_token_embeddings(len(tokenizer))
    model = model.to(device)

    train_labels = np.array([r["label"] for r in train_rows])
    present_classes = np.unique(train_labels)
    raw_weights = compute_class_weight(class_weight="balanced", classes=present_classes, y=train_labels)
    weight_vec = np.ones(len(REL_LABELS), dtype=np.float32)
    for cls_id, w in zip(present_classes, raw_weights):
        weight_vec[int(cls_id)] = min(float(w) ** 0.5, 5.0)
    class_weights_t = torch.tensor(weight_vec, device=device)

    loss_fn = nn.CrossEntropyLoss(weight=class_weights_t)

    class _RelDS(Dataset):
        def __init__(self, rows: list[dict]) -> None:
            self.rows = [
                {"input_ids": r["input_ids"], "attention_mask": r["attention_mask"], "labels": r["label"]}
                for r in rows
            ]
        def __len__(self) -> int: return len(self.rows)
        def __getitem__(self, idx: int) -> dict: return self.rows[idx]

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_loader = DataLoader(_RelDS(train_rows), batch_size=16, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(_RelDS(val_rows), batch_size=16, shuffle=False, collate_fn=collator)

    epochs = 10
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps
    )

    best_dir = out_dir / "best_model"
    best_dir.mkdir(parents=True, exist_ok=True)
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            labels = batch["labels"].to(device)
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            loss = loss_fn(out.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tr_loss += float(loss.item())
        tr_loss /= max(1, len(train_loader))

        model.eval()
        val_loss = 0.0
        preds_all: list[int] = []
        labels_all: list[int] = []
        with torch.no_grad():
            for batch in val_loader:
                labels = batch["labels"].to(device)
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                val_loss += float(loss_fn(out.logits, labels).item())
                preds_all.extend(torch.argmax(out.logits, dim=-1).cpu().tolist())
                labels_all.extend(labels.cpu().tolist())
        val_loss = round(val_loss / max(1, len(val_loader)), 4)
        vm = compute_relation_metrics(np.array(preds_all), np.array(labels_all), label_list=REL_LABELS)
        v_f1 = round(float(vm["macro_f1"]), 4)
        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 4),
            "val_loss": val_loss,
            "val_macro_f1": v_f1,
            "val_accuracy": round(float(vm["accuracy"]), 4),
        })

        if v_f1 > best_val_f1 or (v_f1 == best_val_f1 and val_loss < best_val_loss):
            best_val_f1 = v_f1
            best_val_loss = val_loss
            best_epoch = epoch
            model.save_pretrained(str(best_dir))
            tokenizer.save_pretrained(str(best_dir))

    duration_s = round(time.perf_counter() - t0, 2)
    cfg = {
        "experiment": f"wave3_contrastive_v1_seed{seed}",
        "architecture": "distilbert-base-uncased (+4 entity markers)",
        "dataset": str(WAVE3_DATA_DIR),
        "train_pairs": len(train_rows),
        "val_pairs": len(val_rows),
        "seed": seed,
        "epochs": epochs,
        "batch_size": 16,
        "learning_rate": 5e-5,
        "weight_decay": 0.01,
        "batch002_weight": 1.0,
        "label_smoothing": 0.0,
        "sqrt_class_weights": {REL_LABELS[i]: round(float(weight_vec[i]), 4) for i in range(len(REL_LABELS))},
        "fixed_threshold": PROD_THRESHOLD,
        "selection_metric": "validation_macro_f1 (tie-break val_loss)",
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "best_val_loss": best_val_loss,
        "device": str(device),
        "duration_seconds": duration_s,
        "peak_rss_mb": _peak_rss_mb(),
    }
    (out_dir / "training_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (out_dir / "training_log.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"[Wave3 seed={seed}] best_ep={best_epoch}/{epochs} ({duration_s}s) | val_macro_f1={best_val_f1}, val_loss={best_val_loss}")
    return {"config": cfg, "history": history, "best_dir": str(best_dir)}


def evaluate_checkpoint_full(model_dir: Path, label: str, ner_dir: Path = PROD_NER_DIR) -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()

    val_rows = _load_jsonl(WAVE3_DATA_DIR / "validation.jsonl")
    v2_rows = _load_jsonl(V2_REL_TEST)
    b1_rows = _load_batch001_as_marked(tok)
    ct_rows = _load_jsonl(WAVE3_DATA_DIR / "test.jsonl")
    probe_rows = _load_jsonl(WAVE3_DATA_DIR / "contrastive_val_probe.jsonl")

    suites = {}
    for sname, srows in (
        ("curated_validation", val_rows),
        ("legacy_v2_test_diagnostic", v2_rows),
        ("batch_001_diagnostic", b1_rows),
        ("curated_test", ct_rows),
        ("contrastive_val_probe", probe_rows),
    ):
        lg, ys = _collect_logits(model, tok, srows)
        suites[sname] = _evaluate_from_logits(lg, ys, temperature=1.0, threshold=PROD_THRESHOLD)

    # Detailed probe & Batch 001 per-example predictions
    def _detail(rows_in: list[dict]) -> list[dict]:
        id2l = {int(k): v for k, v in model.config.id2label.items()}
        out_p = []
        with torch.no_grad():
            for r in rows_in:
                enc = tok(r["marked_text"], truncation=True, max_length=256, return_tensors="pt")
                probs = torch.softmax(model(**enc).logits[0], dim=-1).numpy()
                idx = int(np.argmax(probs))
                raw = id2l[idx]
                conf = float(probs[idx])
                final = "UNKNOWN" if (raw not in ("NO_RELATION", "UNKNOWN") and conf < PROD_THRESHOLD) else raw
                out_p.append({
                    "pair_id": r["pair_id"],
                    "true": r["label_str"],
                    "raw_pred": raw,
                    "raw_conf": round(conf, 4),
                    "final_0_55": final,
                    "p_MN": round(float(probs[4]), 4),
                    "p_UNK": round(float(probs[5]), 4),
                })
        return out_p

    probe_details = _detail(probe_rows)
    batch001_details = _detail(b1_rows)

    # Full E2E Strategy E evaluation (with schema, FKs, junctions, Mermaid, SQLite FK check)
    pipeline = TextToERDPipeline(ner_model_dir=ner_dir, rel_model_dir=model_dir)
    e2e = []
    for name, prompt in E2E_SCENARIOS:
        out = pipeline.run(prompt)
        facts = out.get("extracted_facts", {})
        schema = out.get("relational_schema", {})
        ent_by_id = {e["id"]: e.get("canonical_hint") or e.get("raw_name") for e in facts.get("entities", [])}
        rels = [
            f"{ent_by_id.get(r.get('source_entity_id'), r.get('source_entity_id'))} -> "
            f"{ent_by_id.get(r.get('target_entity_id'), r.get('target_entity_id'))} ({r.get('cardinality')})"
            for r in facts.get("relationships", [])
        ]
        junctions = [t["name"] for t in schema.get("tables", []) if t.get("is_junction")]
        fks = [
            f"{fk.get('from_table_id')}.{fk.get('from_column_id')}->{fk.get('to_table_id')}"
            for fk in schema.get("foreign_keys", [])
        ]
        mermaid = out.get("mermaid_erd", "")
        mermaid_ok = mermaid.strip().startswith("erDiagram") and len(mermaid.strip().splitlines()) >= 3
        sql = out.get("sql_ddl", "")
        sql_ok = bool(sql.strip())
        if sql_ok:
            try:
                conn = sqlite3.connect(":memory:")
                conn.execute("PRAGMA foreign_keys = ON;")
                conn.executescript(sql)
                conn.close()
            except Exception:
                sql_ok = False
        e2e.append({
            "scenario": name,
            "relationships": rels,
            "junction_tables": junctions,
            "fk_count": len(fks),
            "unresolved_count": len(schema.get("unresolved_items", [])),
            "mermaid_ok": mermaid_ok,
            "sqlite_fk_exec_ok": sql_ok,
        })

    # Read-only compatibility check for Vercel ONNX architecture
    cfg = model.config
    onnx_compat = {
        "model_type": cfg.model_type,
        "vocab_size": cfg.vocab_size,
        "num_labels": cfg.num_labels,
        "id2label": {str(k): v for k, v in cfg.id2label.items()},
        "matches_prod_v2_architecture": (
            cfg.model_type == "distilbert"
            and cfg.vocab_size == 30526
            and cfg.num_labels == 6
            and [cfg.id2label[i] for i in range(6)] == REL_LABELS
        ),
    }

    return {
        "label": label,
        "model_dir": str(model_dir),
        "suites": suites,
        "probe_details": probe_details,
        "batch001_details": batch001_details,
        "e2e": e2e,
        "onnx_compatibility": onnx_compat,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Wave 3 dataset and run controlled M2-B1 vs Wave 3 experiment.")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    manifest = build_and_audit_wave3_dataset()
    if args.audit_only:
        return

    tr_s42 = train_wave3_model(TREATMENT_OUT_S42, seed=42)
    tr_s13 = train_wave3_model(TREATMENT_OUT_S13, seed=13)

    print("\nEvaluating Control (M2-B1 seed 42 & 13) and Treatment (Wave 3 seed 42 & 13)...")
    ev_ctrl_s42 = evaluate_checkpoint_full(CONTROL_DIR_S42, "M2-B1_control_seed42")
    ev_trt_s42 = evaluate_checkpoint_full(TREATMENT_OUT_S42 / "best_model", "Wave3_treatment_seed42")
    ev_ctrl_s13 = evaluate_checkpoint_full(CONTROL_DIR_S13, "M2-B1_control_seed13")
    ev_trt_s13 = evaluate_checkpoint_full(TREATMENT_OUT_S13 / "best_model", "Wave3_treatment_seed13")
    # Also verify combined Exp M1-A (seed_7) + Wave 3 (seed_42) E2E
    ev_combined = evaluate_checkpoint_full(
        TREATMENT_OUT_S42 / "best_model", "ExpM1A_seed7_plus_Wave3_seed42", ner_dir=M1_CANDIDATE_DIR
    )

    summary = {
        "dataset_manifest": manifest,
        "training": {"seed42": tr_s42, "seed13": tr_s13},
        "evaluations": {
            "control_seed42": ev_ctrl_s42,
            "treatment_seed42": ev_trt_s42,
            "control_seed13": ev_ctrl_s13,
            "treatment_seed13": ev_trt_s13,
            "combined_m1a_wave3_seed42": {"e2e": ev_combined["e2e"]},
        },
    }
    out_path = TREATMENT_OUT_S42 / "wave3_comparison_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved complete Wave 3 comparison summary to {out_path}")

    for tag, ev in (
        ("CTRL s42 (M2-B1)", ev_ctrl_s42),
        ("TRT  s42 (Wave3)", ev_trt_s42),
        ("CTRL s13 (M2-B1)", ev_ctrl_s13),
        ("TRT  s13 (Wave3)", ev_trt_s13),
    ):
        v = ev["suites"]["curated_validation"]["threshold_0_55"]
        v2 = ev["suites"]["legacy_v2_test_diagnostic"]["threshold_0_55"]
        b1 = ev["suites"]["batch_001_diagnostic"]["threshold_0_55"]
        ct = ev["suites"]["curated_test"]["threshold_0_55"]
        pr = ev["suites"]["contrastive_val_probe"]["threshold_0_55"]
        e2 = {x["scenario"]: x for x in ev["e2e"]}
        print(
            f"{tag} | valF1={v['macro_f1_6class']} (UNK={v['unknown_recognition']['f1']}, MN={v['per_class']['M:N']['f1']}) "
            f"| v2F1={v2['macro_f1_6class']} (fMN={v2['directional_errors']['false_MN']}) "
            f"| b1F1={b1['macro_f1_6class']} (UNK={b1['unknown_recognition']['f1']}, fMN={b1['directional_errors']['false_MN']}) "
            f"| curTest(p)={ct['macro_f1_present_classes']} (UNK={ct['unknown_recognition']['f1']}) "
            f"| probe={pr['accuracy']} ({[p['final_0_55'] == p['true'] for p in ev['probe_details']]})"
        )
        print(
            f"   E2E: Airline={e2['Airline']['relationships']} | Library={e2['Library']['relationships']} | "
            f"Univ={e2['University']['junction_tables']} | Inv={e2['Inventory']['relationships']} | "
            f"BookStore={e2['Online_Bookstore']['relationships']}"
        )


if __name__ == "__main__":
    main()
