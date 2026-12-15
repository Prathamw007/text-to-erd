"""Export experimental Wave 3 M1 (NER) & M2 (Relation) to models/onnx_exp_wave3/ and verify parity.

Strict isolation:
  - Exports ONLY to models/onnx_exp_wave3/{ner,relation}/
  - Never modifies models/onnx/, production checkpoints, datasets, or src/
  - Uses identical ONNX contract as scripts/export_onnx_models.py (opset 17, eager attn, logits output)
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import onnxruntime as ort
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

from scripts.evaluate_combined_m1_m2_wave3 import SCENARIOS
from scripts.evaluate_curated_baseline import (
    CUR_NER_DIR,
    CUR_REL_DIR,
    PROD_THRESHOLD,
    REL_LABELS,
    _extract_spans_from_bio,
    _load_batch001_as_marked,
    _load_jsonl,
)
from scripts.export_onnx_models import _export_single_model
from src.inference.pipeline import TextToERDPipeline

EXP_NER_SRC = ROOT / "models/exp_ner_distilbert_curated_v1/seed_7/best_model"
EXP_REL_SRC = ROOT / "models/exp_relation_wave3_contrastive_v1/best_model"

ONNX_OUT_ROOT = ROOT / "models/onnx_exp_wave3"
ONNX_NER_OUT = ONNX_OUT_ROOT / "ner"
ONNX_REL_OUT = ONNX_OUT_ROOT / "relation"

PROD_ONNX_NER = ROOT / "models/onnx/ner_smoke/model.onnx"
PROD_ONNX_REL = ROOT / "models/onnx/relation_v2/model.onnx"

EDGE_CASES = [
    ("bookstore_pub_book", "The system should also allow authors and [E1]publishers[/E1] to manage their [E2]book[/E2] listings."),
    ("bookstore_pub_book_listings", "The system should also allow authors and [E1]publishers[/E1] to manage their [E2]book listings[/E2]."),
    ("bookstore_auth_book", "The system should also allow [E1]authors[/E1] and publishers to manage their [E2]book[/E2] listings."),
    ("norel_mgr_budget_full", "A [E1]manager[/E1] reviews [E2]budgets[/E2], and another manager approves vacations."),
    ("norel_mgr_budget_clause", "A [E1]manager[/E1] reviews [E2]budgets[/E2]"),
    ("norel_budget_vacation", "A manager reviews [E1]budgets[/E1], and another manager approves [E2]vacations[/E2]."),
]


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _softmax(x: np.ndarray) -> np.ndarray:
    s = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(s)
    return e / np.sum(e, axis=-1, keepdims=True)


def validate_ner_parity() -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(str(ONNX_NER_OUT))
    pt_model = AutoModelForTokenClassification.from_pretrained(str(EXP_NER_SRC))
    pt_model.eval()
    id2label = {int(k): v for k, v in pt_model.config.id2label.items()}

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    ort_sess = ort.InferenceSession(str(ONNX_NER_OUT / "model.onnx"), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    cur_test_docs = [r["raw_text"] for r in _load_jsonl(CUR_NER_DIR / "test.jsonl")]
    e2e_prompts = [p for _, _, p in SCENARIOS]
    all_texts = cur_test_docs + e2e_prompts

    max_abs_diffs = []
    mean_abs_diffs = []
    max_conf_diffs = []
    total_tokens = 0
    matching_tokens = 0
    total_inputs = len(all_texts)
    exact_span_matches = 0

    for txt in all_texts:
        enc = tok(txt, truncation=True, max_length=256, return_tensors="pt")
        np_in = {
            "input_ids": enc["input_ids"].numpy().astype(np.int64),
            "attention_mask": enc["attention_mask"].numpy().astype(np.int64),
        }
        with torch.no_grad():
            pt_logits = pt_model(**enc).logits.cpu().numpy()
        ort_logits = ort_sess.run(["logits"], np_in)[0]

        diff = np.abs(pt_logits - ort_logits)
        max_abs_diffs.append(float(np.max(diff)))
        mean_abs_diffs.append(float(np.mean(diff)))

        pt_probs = _softmax(pt_logits[0])
        ort_probs = _softmax(ort_logits[0])
        max_conf_diffs.append(float(np.max(np.abs(np.max(pt_probs, axis=-1) - np.max(ort_probs, axis=-1)))))

        pt_pred = np.argmax(pt_logits[0], axis=-1).tolist()
        ort_pred = np.argmax(ort_logits[0], axis=-1).tolist()
        total_tokens += len(pt_pred)
        matching_tokens += sum(a == b for a, b in zip(pt_pred, ort_pred))

        pt_spans = _extract_spans_from_bio([id2label[i] for i in pt_pred])
        ort_spans = _extract_spans_from_bio([id2label[i] for i in ort_pred])
        if pt_spans == ort_spans:
            exact_span_matches += 1

    return {
        "num_inputs": total_inputs,
        "total_tokens": total_tokens,
        "max_abs_logit_diff": float(f"{max(max_abs_diffs):.3e}"),
        "mean_abs_logit_diff": float(f"{float(np.mean(mean_abs_diffs)):.3e}"),
        "max_abs_confidence_diff": float(f"{max(max_conf_diffs):.3e}"),
        "token_label_agreement_pct": round(100.0 * matching_tokens / total_tokens, 4),
        "exact_span_agreement_pct": round(100.0 * exact_span_matches / total_inputs, 4),
        "mismatched_span_inputs": total_inputs - exact_span_matches,
    }


def validate_rel_parity() -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(str(ONNX_REL_OUT))
    pt_model = AutoModelForSequenceClassification.from_pretrained(str(EXP_REL_SRC))
    pt_model.eval()
    id2label = {int(k): v for k, v in pt_model.config.id2label.items()}

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    ort_sess = ort.InferenceSession(str(ONNX_REL_OUT / "model.onnx"), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    val_rows = _load_jsonl(CUR_REL_DIR / "validation.jsonl")
    b001_rows = _load_batch001_as_marked(tok)
    probe_rows = _load_jsonl(ROOT / "data/processed/semantic_relation_wave3_contrastive/contrastive_val_probe.jsonl")

    inputs: list[tuple[str, str, str]] = []
    for r in val_rows:
        inputs.append(("curated_val", r["pair_id"], r["marked_text"]))
    for r in b001_rows:
        inputs.append(("batch_001", r["pair_id"], r["marked_text"]))
    for r in probe_rows:
        inputs.append(("wave3_probe", r["pair_id"], r["marked_text"]))
    for eid, mt in EDGE_CASES:
        inputs.append(("edge_case", eid, mt))

    max_abs_diffs = []
    mean_abs_diffs = []
    max_conf_diffs = []
    raw_matches = 0
    card_matches = 0
    mismatches = []
    edge_results = []
    classes_seen = set()

    for grp, pid, mt in inputs:
        enc = tok(mt, truncation=True, max_length=256, return_tensors="pt")
        np_in = {
            "input_ids": enc["input_ids"].numpy().astype(np.int64),
            "attention_mask": enc["attention_mask"].numpy().astype(np.int64),
        }
        with torch.no_grad():
            pt_logits = pt_model(**enc).logits.cpu().numpy()
        ort_logits = ort_sess.run(["logits"], np_in)[0]

        diff = np.abs(pt_logits - ort_logits)
        max_abs_diffs.append(float(np.max(diff)))
        mean_abs_diffs.append(float(np.mean(diff)))

        pt_probs = _softmax(pt_logits[0])
        ort_probs = _softmax(ort_logits[0])
        pt_idx = int(np.argmax(pt_probs))
        ort_idx = int(np.argmax(ort_probs))
        pt_raw, pt_conf = id2label[pt_idx], float(pt_probs[pt_idx])
        ort_raw, ort_conf = id2label[ort_idx], float(ort_probs[ort_idx])
        classes_seen.add(pt_raw)
        max_conf_diffs.append(abs(pt_conf - ort_conf))

        pt_card = "UNKNOWN" if (pt_raw not in ("NO_RELATION", "UNKNOWN") and pt_conf < PROD_THRESHOLD) else pt_raw
        ort_card = "UNKNOWN" if (ort_raw not in ("NO_RELATION", "UNKNOWN") and ort_conf < PROD_THRESHOLD) else ort_raw

        if pt_raw == ort_raw:
            raw_matches += 1
        if pt_card == ort_card:
            card_matches += 1
        else:
            mismatches.append({"group": grp, "id": pid, "pt": (pt_raw, pt_conf, pt_card), "ort": (ort_raw, ort_conf, ort_card)})

        if grp == "edge_case":
            edge_results.append({
                "id": pid,
                "pt_pred": pt_raw,
                "pt_conf": round(pt_conf, 5),
                "pt_card": pt_card,
                "ort_pred": ort_raw,
                "ort_conf": round(ort_conf, 5),
                "ort_card": ort_card,
                "max_logit_diff": float(f"{float(np.max(diff)):.3e}"),
                "exact_match": pt_card == ort_card and pt_raw == ort_raw,
            })

    n = len(inputs)
    return {
        "num_inputs": n,
        "predicted_classes_exercised": sorted(classes_seen),
        "all_6_classes_exercised": len(classes_seen) == 6,
        "max_abs_logit_diff": float(f"{max(max_abs_diffs):.3e}"),
        "mean_abs_logit_diff": float(f"{float(np.mean(mean_abs_diffs)):.3e}"),
        "max_abs_confidence_diff": float(f"{max(max_conf_diffs):.3e}"),
        "raw_class_agreement_pct": round(100.0 * raw_matches / n, 4),
        "final_cardinality_agreement_pct": round(100.0 * card_matches / n, 4),
        "mismatches": mismatches,
        "edge_cases": edge_results,
    }


def validate_e2e_parity() -> dict[str, Any]:
    pt_pipe = TextToERDPipeline(
        inference_backend="pytorch",
        ner_model_dir=EXP_NER_SRC,
        rel_model_dir=EXP_REL_SRC,
    )
    ort_pipe = TextToERDPipeline(
        inference_backend="onnx",
        ner_model_dir=ONNX_NER_OUT,
        rel_model_dir=ONNX_REL_OUT,
    )

    selected = {
        "01_University",
        "02_Library",
        "05_Inventory",
        "06_Airline",
        "07_Online_Bookstore",
        "12_Strict_1to1_Bidirectional",
        "13_Contrastive_BarePlural_UNKNOWN",
        "14_Contrastive_TwoSided_MN",
    }
    results = []
    exact_matches = 0
    for sid, _, prompt in SCENARIOS:
        if sid not in selected:
            continue
        o_pt = pt_pipe.run(prompt)
        o_ort = ort_pipe.run(prompt)
        sql_eq = o_pt["sql_ddl"] == o_ort["sql_ddl"]
        mmd_eq = o_pt["mermaid_erd"] == o_ort["mermaid_erd"]
        rel_pt = [(r["source_entity_id"], r["target_entity_id"], r["cardinality"]) for r in o_pt["extracted_facts"]["relationships"]]
        rel_ort = [(r["source_entity_id"], r["target_entity_id"], r["cardinality"]) for r in o_ort["extracted_facts"]["relationships"]]
        rel_eq = rel_pt == rel_ort
        ok = sql_eq and mmd_eq and rel_eq
        if ok:
            exact_matches += 1
        results.append({
            "scenario": sid,
            "sql_identical": sql_eq,
            "mermaid_identical": mmd_eq,
            "relationships_identical": rel_eq,
            "all_identical": ok,
        })
    return {
        "scenarios_tested": len(results),
        "exact_e2e_matches": exact_matches,
        "e2e_agreement_pct": round(100.0 * exact_matches / len(results), 2),
        "details": results,
    }


def main() -> None:
    prod_ner_hash_before = _sha256(PROD_ONNX_NER)
    prod_rel_hash_before = _sha256(PROD_ONNX_REL)

    print("1. Exporting NER checkpoint -> models/onnx_exp_wave3/ner/ ...")
    ner_meta = _export_single_model(
        src_dir=EXP_NER_SRC,
        out_dir=ONNX_NER_OUT,
        model_cls=AutoModelForTokenClassification,
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size", 1: "sequence_length"},
        },
        sample_text="Each department offers multiple courses with a course code.",
        model_role="model1_ner_exp_wave3",
    )

    print("2. Exporting Relation checkpoint -> models/onnx_exp_wave3/relation/ ...")
    rel_meta = _export_single_model(
        src_dir=EXP_REL_SRC,
        out_dir=ONNX_REL_OUT,
        model_cls=AutoModelForSequenceClassification,
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"},
        },
        sample_text="Each [E1] department [/E1] offers multiple [E2] courses [/E2].",
        model_role="model2_relation_exp_wave3",
    )

    # Verify production ONNX artifacts untouched
    assert _sha256(PROD_ONNX_NER) == prod_ner_hash_before
    assert _sha256(PROD_ONNX_REL) == prod_rel_hash_before

    print("3. Validating NER PyTorch vs ONNX parity...")
    ner_parity = validate_ner_parity()
    print("4. Validating Relation PyTorch vs ONNX parity (all 6 classes + edge cases)...")
    rel_parity = validate_rel_parity()
    print("5. Validating End-to-End Pipeline PyTorch vs ONNX parity...")
    e2e_parity = validate_e2e_parity()

    artifact_sizes = {
        "ner_onnx_bytes": (ONNX_NER_OUT / "model.onnx").stat().st_size,
        "ner_onnx_mb": round((ONNX_NER_OUT / "model.onnx").stat().st_size / (1024 * 1024), 2),
        "rel_onnx_bytes": (ONNX_REL_OUT / "model.onnx").stat().st_size,
        "rel_onnx_mb": round((ONNX_REL_OUT / "model.onnx").stat().st_size / (1024 * 1024), 2),
        "total_onnx_mb": round(
            ((ONNX_NER_OUT / "model.onnx").stat().st_size + (ONNX_REL_OUT / "model.onnx").stat().st_size) / (1024 * 1024),
            2,
        ),
        "ner_onnx_sha256": _sha256(ONNX_NER_OUT / "model.onnx"),
        "rel_onnx_sha256": _sha256(ONNX_REL_OUT / "model.onnx"),
    }

    summary = {
        "export_metadata": {"ner": ner_meta, "relation": rel_meta},
        "artifact_sizes": artifact_sizes,
        "production_onnx_unchanged_verified": True,
        "ner_parity": ner_parity,
        "relation_parity": rel_parity,
        "e2e_parity": e2e_parity,
    }
    (ONNX_OUT_ROOT / "parity_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== EXPORT & PARITY SUMMARY ===")
    print("Artifact sizes:", artifact_sizes)
    print("NER parity:", ner_parity)
    print("Relation parity:", {k: v for k, v in rel_parity.items() if k != "edge_cases"})
    print("Edge cases:")
    for ec in rel_parity["edge_cases"]:
        print(" ", ec)
    print("E2E parity:", e2e_parity["exact_e2e_matches"], "/", e2e_parity["scenarios_tested"], f"({e2e_parity['e2e_agreement_pct']}%)")


if __name__ == "__main__":
    main()
