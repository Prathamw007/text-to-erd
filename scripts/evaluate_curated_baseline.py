"""Read-only baseline evaluation for current production checkpoints on curated suites.

Evaluates WITHOUT modifying checkpoints, datasets, or thresholds:
  1. Model 1 (models/ner_distilbert_smoke/best_model) on:
       - data/processed/semantic_ner_v3_curated/validation.jsonl (15 docs)
       - data/processed/semantic_ner_v3_curated/test.jsonl (9 docs, per-doc breakdown)
     Metrics: token-level (overall acc/macro-F1/weighted-F1, ENTITY/ATTR P/R/F1)
              and exact span-level (overall, ENTITY, ATTR P/R/F1).
  2. Model 2 (models/relation_distilbert_v2/best_model) on:
       - data/processed/semantic_relation_v3_curated/validation.jsonl (98 pairs)
       - data/processed/relation_transformer_v2/test.jsonl (80 pairs)
       - data/annotation/manual_review_batch_001.csv (30 human-reviewed pairs)
       - data/processed/semantic_relation_v3_curated/test.jsonl (39 pairs)
     Evaluated at BOTH raw argmax and production threshold 0.55 (no threshold tuning).
     Metrics: 6-class confusion matrix, per-class P/R/F1 + support, macro-F1, weighted-F1,
              UNKNOWN recognition, wrong-direction errors (1:N <-> N:1), false M:N,
              and overconfident directional predictions on UNKNOWN.
  3. Representative End-to-End Pipeline scenarios (production PyTorch + Strategy E + 0.55):
       - University, Library, Hospital, E-Commerce, Inventory, Airline,
         Online Bookstore, Book-Page-Line-Word-Token chain.
     Includes SQLite foreign-key execution verification.

Usage:
  .venv/bin/python scripts/evaluate_curated_baseline.py --out-json /tmp/baseline.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer

from src.inference.pipeline import TextToERDPipeline
from src.ml.relation_transformer.data_preparation import format_marked_sentence

PROD_NER_DIR = ROOT / "models/ner_distilbert_smoke/best_model"
PROD_REL_DIR = ROOT / "models/relation_distilbert_v2/best_model"

CUR_NER_DIR = ROOT / "data/processed/semantic_ner_v3_curated"
CUR_REL_DIR = ROOT / "data/processed/semantic_relation_v3_curated"
V2_REL_TEST = ROOT / "data/processed/relation_transformer_v2/test.jsonl"
BATCH_001_CSV = ROOT / "data/annotation/manual_review_batch_001.csv"

NER_ID2LABEL = {0: "O", 1: "B-ENTITY", 2: "I-ENTITY", 3: "B-ATTR", 4: "I-ATTR"}
REL_LABELS = ["NO_RELATION", "1:1", "1:N", "N:1", "M:N", "UNKNOWN"]
REL_LABEL2ID = {lbl: i for i, lbl in enumerate(REL_LABELS)}
PROD_THRESHOLD = 0.55

E2E_SCENARIOS = [
    (
        "University",
        "A university has multiple departments. Each department offers multiple courses with a unique course code, title, and credits. Students enroll in courses, and each student can enroll in multiple courses. Each course can have multiple students.",
    ),
    (
        "Library",
        "A library maintains multiple books. Each book has an ISBN, title, and publication year. A member can borrow multiple books, and each book can be borrowed by many members.",
    ),
    (
        "Hospital",
        "A hospital has multiple departments and employs many doctors. Each doctor belongs to one department. Patients schedule appointments with doctors, and each appointment belongs to one patient and one doctor.",
    ),
    (
        "E-Commerce",
        "Each customer has a unique email and name. A customer can place multiple orders, and each order belongs to one customer. An order contains multiple products, and each product can appear in many orders.",
    ),
    (
        "Inventory",
        "A warehouse stores multiple items. Each item has a SKU and unit price. A supplier provides multiple items, and each item can be supplied by many suppliers.",
    ),
    (
        "Airline",
        "An airline operates multiple flights. Each flight has a flight number and departure time. A passenger can book multiple flights, and each flight can carry many passengers.",
    ),
    (
        "Online_Bookstore",
        "A company wants to develop an online bookstore where users can browse books, place orders, and make payments. The system should also allow authors and publishers to manage their book listings. The bookstore must track inventory, customer details, and order history.",
    ),
    (
        "Book_Page_Chain",
        "A student has many book. A book has many pages, a page has many lines. A line has many words. A word has only one token.",
    ),
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _extract_spans_from_bio(tags: list[str]) -> set[tuple[str, int, int]]:
    """Extract (entity_type, start_idx, end_idx_exclusive) exact spans from a BIO tag sequence."""
    spans: set[tuple[str, int, int]] = set()
    cur_type: str | None = None
    cur_start = -1
    for i, tag in enumerate(tags):
        if tag.startswith("B-"):
            if cur_type is not None:
                spans.add((cur_type, cur_start, i))
            cur_type = tag[2:]
            cur_start = i
        elif tag.startswith("I-"):
            t = tag[2:]
            if cur_type != t:
                if cur_type is not None:
                    spans.add((cur_type, cur_start, i))
                cur_type = t
                cur_start = i
        else:
            if cur_type is not None:
                spans.add((cur_type, cur_start, i))
                cur_type = None
    if cur_type is not None:
        spans.add((cur_type, cur_start, len(tags)))
    return spans


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": tp + fn,
    }


def evaluate_ner(model_dir: Path, split_path: Path, per_doc: bool = False) -> dict[str, Any]:
    rows = _load_jsonl(split_path)
    model = AutoModelForTokenClassification.from_pretrained(str(model_dir))
    model.eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}

    all_gold_toks: list[str] = []
    all_pred_toks: list[str] = []

    span_counts = {"ALL": [0, 0, 0], "ENTITY": [0, 0, 0], "ATTR": [0, 0, 0]}
    doc_results: list[dict[str, Any]] = []

    with torch.no_grad():
        for rec in rows:
            input_ids = torch.tensor([rec["input_ids"]], dtype=torch.long)
            attn = torch.tensor([rec["attention_mask"]], dtype=torch.long)
            logits = model(input_ids=input_ids, attention_mask=attn).logits[0]
            pred_ids = torch.argmax(logits, dim=-1).tolist()

            gold_seq: list[str] = []
            pred_seq: list[str] = []
            for p_id, l_id in zip(pred_ids, rec["labels"]):
                if l_id == -100:
                    continue
                gold_seq.append(NER_ID2LABEL[int(l_id)])
                pred_seq.append(id2label[int(p_id)])

            all_gold_toks.extend(gold_seq)
            all_pred_toks.extend(pred_seq)

            g_spans = _extract_spans_from_bio(gold_seq)
            p_spans = _extract_spans_from_bio(pred_seq)

            for key in ("ALL", "ENTITY", "ATTR"):
                gs = g_spans if key == "ALL" else {s for s in g_spans if s[0] == key}
                ps = p_spans if key == "ALL" else {s for s in p_spans if s[0] == key}
                span_counts[key][0] += len(gs & ps)
                span_counts[key][1] += len(ps - gs)
                span_counts[key][2] += len(gs - ps)

            if per_doc:
                d_tp = len(g_spans & p_spans)
                d_fp = len(p_spans - g_spans)
                d_fn = len(g_spans - p_spans)
                d_ent_g = {s for s in g_spans if s[0] == "ENTITY"}
                d_ent_p = {s for s in p_spans if s[0] == "ENTITY"}
                d_attr_g = {s for s in g_spans if s[0] == "ATTR"}
                d_attr_p = {s for s in p_spans if s[0] == "ATTR"}
                doc_results.append({
                    "doc_id": rec["doc_id"],
                    "domain": rec.get("domain", ""),
                    "overall_span": _prf(d_tp, d_fp, d_fn),
                    "entity_span": _prf(len(d_ent_g & d_ent_p), len(d_ent_p - d_ent_g), len(d_ent_g - d_ent_p)),
                    "attr_span": _prf(len(d_attr_g & d_attr_p), len(d_attr_p - d_attr_g), len(d_attr_g - d_attr_p)),
                })

    # Token-level metrics (collapsed to O / ENTITY / ATTR + full 5-tag BIO)
    def _collapse(tag: str) -> str:
        return "O" if tag == "O" else tag[2:]

    gold_coarse = [_collapse(t) for t in all_gold_toks]
    pred_coarse = [_collapse(t) for t in all_pred_toks]
    tok_acc = float(np.mean([g == p for g, p in zip(all_gold_toks, all_pred_toks)]))
    bio_labels = ["O", "B-ENTITY", "I-ENTITY", "B-ATTR", "I-ATTR"]
    tok_macro_f1 = float(f1_score(all_gold_toks, all_pred_toks, labels=bio_labels, average="macro", zero_division=0))
    tok_weighted_f1 = float(f1_score(all_gold_toks, all_pred_toks, labels=bio_labels, average="weighted", zero_division=0))

    coarse_p, coarse_r, coarse_f1, coarse_sup = precision_recall_fscore_support(
        gold_coarse, pred_coarse, labels=["O", "ENTITY", "ATTR"], zero_division=0
    )
    token_per_type = {
        lbl: {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f), 4),
            "support": int(s),
        }
        for lbl, p, r, f, s in zip(["O", "ENTITY", "ATTR"], coarse_p, coarse_r, coarse_f1, coarse_sup)
    }

    out: dict[str, Any] = {
        "split_path": str(split_path),
        "num_docs": len(rows),
        "num_non_special_tokens": len(all_gold_toks),
        "token_level": {
            "accuracy": round(tok_acc, 4),
            "bio_macro_f1": round(tok_macro_f1, 4),
            "bio_weighted_f1": round(tok_weighted_f1, 4),
            "per_type": token_per_type,
        },
        "exact_span_level": {
            "overall": _prf(*span_counts["ALL"]),
            "ENTITY": _prf(*span_counts["ENTITY"]),
            "ATTR": _prf(*span_counts["ATTR"]),
        },
    }
    if per_doc:
        out["per_doc"] = doc_results
    return out


def _flip_label(lbl: str) -> str:
    if lbl == "1:N":
        return "N:1"
    if lbl == "N:1":
        return "1:N"
    return lbl


def _find_first_mention(text: str, entity_phrase: str) -> dict[str, Any] | None:
    base = re.escape(entity_phrase.lower())
    pattern = rf"\b{base}(?:s|es)?\b"
    if entity_phrase.lower().endswith("y"):
        pattern = rf"\b(?:{base}|{re.escape(entity_phrase[:-1].lower())}ies)\b"
    elif entity_phrase.lower().endswith("s"):
        pattern = rf"\b{base}\b"
    m = re.search(pattern, text, re.I)
    if not m:
        return None
    return {"text": text[m.start():m.end()], "start_char": m.start(), "end_char": m.end()}


def _load_batch001_as_marked(tokenizer: Any) -> list[dict[str, Any]]:
    rows = []
    with BATCH_001_CSV.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            desc = r["description"]
            ea, eb = r["entity_a"], r["entity_b"]
            lbl = r["human_label"]
            ma = _find_first_mention(desc, ea)
            mb = _find_first_mention(desc, eb)
            assert ma is not None and mb is not None, f"Could not match {r['review_id']}: {ea}, {eb}"
            if ma["start_char"] < mb["start_char"]:
                e1, e2, oriented = ma, mb, lbl
            else:
                e1, e2, oriented = mb, ma, _flip_label(lbl)
            marked = format_marked_sentence(desc, 0, e1, e2)
            enc = tokenizer(marked, truncation=True, max_length=256)
            rows.append({
                "pair_id": r["review_id"],
                "marked_text": marked,
                "label_str": oriented,
                "label": REL_LABEL2ID[oriented],
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
            })
    return rows


def _score_rel_predictions(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=REL_LABELS)
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=REL_LABELS, zero_division=0)
    per_class = {
        lbl: {
            "precision": round(float(pi), 4),
            "recall": round(float(ri), 4),
            "f1": round(float(fi), 4),
            "support": int(si),
        }
        for lbl, pi, ri, fi, si in zip(REL_LABELS, p, r, f1, sup)
    }
    present_labels = [lbl for lbl, si in zip(REL_LABELS, sup) if si > 0]
    macro_f1_all6 = float(f1_score(y_true, y_pred, labels=REL_LABELS, average="macro", zero_division=0))
    macro_f1_present = float(f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=REL_LABELS, average="weighted", zero_division=0))
    acc = float(np.mean([a == b for a, b in zip(y_true, y_pred)]))

    wrong_direction = sum(
        1 for gt, pr in zip(y_true, y_pred)
        if (gt == "1:N" and pr == "N:1") or (gt == "N:1" and pr == "1:N")
    )
    false_mn = sum(1 for gt, pr in zip(y_true, y_pred) if gt != "M:N" and pr == "M:N")
    unknown_as_directional = sum(
        1 for gt, pr in zip(y_true, y_pred)
        if gt == "UNKNOWN" and pr in ("1:1", "1:N", "N:1", "M:N")
    )
    return {
        "n": len(y_true),
        "accuracy": round(acc, 4),
        "macro_f1_6class": round(macro_f1_all6, 4),
        "macro_f1_present_classes": round(macro_f1_present, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "unknown_recognition": per_class["UNKNOWN"],
        "directional_errors": {
            "wrong_direction_1N_vs_N1": wrong_direction,
            "false_MN": false_mn,
            "unknown_predicted_as_directional": unknown_as_directional,
        },
        "confusion_matrix_labels": REL_LABELS,
        "confusion_matrix": cm.tolist(),
    }


def evaluate_relation_suite(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    threshold: float = PROD_THRESHOLD,
) -> dict[str, Any]:
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    y_true: list[str] = []
    y_pred_raw: list[str] = []
    y_pred_thr: list[str] = []
    converted_to_unknown = 0

    with torch.no_grad():
        for rec in rows:
            # Tokenize marked_text using the model's own tokenizer to guarantee marker ID alignment
            enc = tokenizer(rec["marked_text"], truncation=True, max_length=256, return_tensors="pt")
            logits = model(**enc).logits[0]
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            pred_idx = int(np.argmax(probs))
            raw_lbl = id2label[pred_idx]
            conf = float(probs[pred_idx])

            # Production threshold policy: non-NO_RELATION & non-UNKNOWN below 0.55 -> UNKNOWN
            if raw_lbl not in ("NO_RELATION", "UNKNOWN") and conf < threshold:
                thr_lbl = "UNKNOWN"
                converted_to_unknown += 1
            else:
                thr_lbl = raw_lbl

            y_true.append(rec["label_str"])
            y_pred_raw.append(raw_lbl)
            y_pred_thr.append(thr_lbl)

    return {
        "raw_argmax": _score_rel_predictions(y_true, y_pred_raw),
        "threshold_0_55": {
            **_score_rel_predictions(y_true, y_pred_thr),
            "threshold": threshold,
            "predictions_converted_to_unknown": converted_to_unknown,
        },
    }


def evaluate_e2e_scenarios() -> list[dict[str, Any]]:
    pipeline = TextToERDPipeline()
    results = []
    for name, prompt in E2E_SCENARIOS:
        out = pipeline.run(prompt)
        facts = out.get("extracted_facts", {})
        schema = out.get("relational_schema", {})

        ent_by_id = {e["id"]: e.get("canonical_hint") or e.get("raw_name") for e in facts.get("entities", [])}
        entities = [e.get("canonical_hint") or e.get("raw_name") for e in facts.get("entities", [])]
        attrs = [
            f"{a.get('raw_name')}->{ent_by_id.get(a.get('entity_id'), 'UNOWNED')}"
            for a in facts.get("attributes", [])
        ]
        rels = [
            f"{ent_by_id.get(r.get('source_entity_id'), r.get('source_entity_id'))} -> "
            f"{ent_by_id.get(r.get('target_entity_id'), r.get('target_entity_id'))} ({r.get('cardinality')})"
            for r in facts.get("relationships", [])
        ]
        tables = [t["name"] for t in schema.get("tables", [])]
        junction_tables = [t["name"] for t in schema.get("tables", []) if t.get("is_junction")]
        fks = [
            f"{fk.get('from_table_id')}.{fk.get('from_column_id')} -> {fk.get('to_table_id')}.{fk.get('to_column_id')}"
            for fk in schema.get("foreign_keys", [])
        ]
        unresolved = [
            f"{u.get('code') or u.get('type')}: {u.get('message') or u.get('item')}"
            for u in schema.get("unresolved_items", [])
        ]
        sql = out.get("sql_ddl", "")
        sql_ok = bool(sql.strip())
        sql_err = None if sql_ok else "Empty SQL DDL"
        if sql_ok:
            try:
                conn = sqlite3.connect(":memory:")
                conn.execute("PRAGMA foreign_keys = ON;")
                conn.executescript(sql)
                conn.close()
            except Exception as exc:
                sql_ok = False
                sql_err = str(exc)

        results.append({
            "scenario": name,
            "entities": entities,
            "attributes": attrs,
            "relationships": rels,
            "tables": tables,
            "junction_tables": junction_tables,
            "foreign_keys": fks,
            "unresolved_count": len(unresolved),
            "unresolved_sample": unresolved[:5],
            "sqlite_fk_exec_ok": sql_ok,
            "sqlite_error": sql_err,
        })
    return results


def _checkpoint_hashes(model_dir: Path) -> dict[str, Any]:
    files = {}
    for p in sorted(model_dir.iterdir()):
        if p.is_file() and p.suffix in (".safetensors", ".bin", ".json"):
            files[p.name] = {
                "size_bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
    return {"path": str(model_dir), "files": files}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run read-only production baseline evaluation.")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    print("Evaluating Model 1 (production NER)...")
    ner_val = evaluate_ner(PROD_NER_DIR, CUR_NER_DIR / "validation.jsonl", per_doc=False)
    ner_test = evaluate_ner(PROD_NER_DIR, CUR_NER_DIR / "test.jsonl", per_doc=True)

    print("Evaluating Model 2 (production Relation v2)...")
    rel_tok = AutoTokenizer.from_pretrained(str(PROD_REL_DIR))
    rel_model = AutoModelForSequenceClassification.from_pretrained(str(PROD_REL_DIR))
    rel_model.eval()

    rel_suites = {
        "semantic_relation_v3_curated_validation": evaluate_relation_suite(
            rel_model, rel_tok, _load_jsonl(CUR_REL_DIR / "validation.jsonl")
        ),
        "relation_transformer_v2_test": evaluate_relation_suite(
            rel_model, rel_tok, _load_jsonl(V2_REL_TEST)
        ),
        "manual_review_batch_001": evaluate_relation_suite(
            rel_model, rel_tok, _load_batch001_as_marked(rel_tok)
        ),
        "semantic_relation_v3_curated_test": evaluate_relation_suite(
            rel_model, rel_tok, _load_jsonl(CUR_REL_DIR / "test.jsonl")
        ),
    }

    print("Running End-to-End production pipeline scenarios...")
    e2e = evaluate_e2e_scenarios()

    report = {
        "checkpoints": {
            "model1_ner_production": _checkpoint_hashes(PROD_NER_DIR),
            "model2_relation_production": _checkpoint_hashes(PROD_REL_DIR),
        },
        "model1_ner_baseline": {
            "curated_validation": ner_val,
            "curated_test": ner_test,
        },
        "model2_relation_baseline": rel_suites,
        "end_to_end_baseline": e2e,
    }

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Baseline JSON saved to {args.out_json}")

    print("\n=== MODEL 1 (NER) SUMMARY ===")
    for k, v in report["model1_ner_baseline"].items():
        print(f"  {k}: tok_acc={v['token_level']['accuracy']}, span_ALL_F1={v['exact_span_level']['overall']['f1']}, ENTITY_F1={v['exact_span_level']['ENTITY']['f1']}, ATTR_F1={v['exact_span_level']['ATTR']['f1']}")

    print("\n=== MODEL 2 (REL) SUMMARY (threshold=0.55) ===")
    for k, v in report["model2_relation_baseline"].items():
        m = v["threshold_0_55"]
        print(f"  {k} (n={m['n']}): acc={m['accuracy']}, macroF1(6)={m['macro_f1_6class']}, macroF1(present)={m['macro_f1_present_classes']}, wF1={m['weighted_f1']}, UNK_F1={m['unknown_recognition']['f1']}, dir_err={m['directional_errors']}")

    print("\n=== E2E SUMMARY ===")
    for s in e2e:
        print(f"  {s['scenario']}: entities={s['entities']} | rels={s['relationships']} | sql_ok={s['sqlite_fk_exec_ok']}")


if __name__ == "__main__":
    main()
