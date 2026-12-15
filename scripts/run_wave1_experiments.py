"""Reproducible Wave 1 controlled experiments: Exp M1-A (NER) and Exp M2-A (Relation).

Strict isolation:
  - Exp M1-A outputs ONLY to: models/exp_ner_distilbert_curated_v1/seed_{42,13,7}/
  - Exp M2-A outputs ONLY to: models/exp_relation_distilbert_curated_v1/
  - Production checkpoints, ONNX files, datasets, and src/ are NEVER modified.
  - Saves configs, seeds, per-epoch training logs, wall-clock duration, peak RSS,
    and per-example evaluation predictions.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import resource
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
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from scripts.evaluate_curated_baseline import (
    BATCH_001_CSV,
    CUR_NER_DIR,
    CUR_REL_DIR,
    E2E_SCENARIOS,
    NER_ID2LABEL,
    PROD_NER_DIR,
    PROD_REL_DIR,
    PROD_THRESHOLD,
    REL_LABELS,
    REL_LABEL2ID,
    V2_REL_TEST,
    _extract_spans_from_bio,
    _load_batch001_as_marked,
    _load_jsonl,
    _prf,
    evaluate_ner,
    evaluate_relation_suite,
)
from src.inference.pipeline import TextToERDPipeline
from src.ml.ner.label_alignment import ID2LABEL as NER_CONFIG_ID2LABEL
from src.ml.ner.label_alignment import LABEL2ID as NER_CONFIG_LABEL2ID
from src.ml.ner.label_alignment import LABEL_LIST as NER_LABEL_LIST
from src.ml.relation_transformer.data_preparation import ENTITY_MARKER_TOKENS
from src.ml.relation_transformer.evaluate import compute_relation_metrics

M1_OUT_ROOT = ROOT / "models/exp_ner_distilbert_curated_v1"
M2_OUT_ROOT = ROOT / "models/exp_relation_distilbert_curated_v1"

REL_ID2LABEL = {i: lbl for i, lbl in enumerate(REL_LABELS)}


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _peak_rss_mb() -> float:
    # macOS ru_maxrss is in bytes; Linux is in KB
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1024 * 1024), 1) if sys.platform == "darwin" else round(rss / 1024, 1)


def _eval_ner_loader_span_f1(model: Any, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    tp = fp = fn = 0
    ent_tp = ent_fp = ent_fn = 0
    attr_tp = attr_fp = attr_fn = 0
    with torch.no_grad():
        for batch in loader:
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch_dev)
            total_loss += float(out.loss.item())
            pred_ids = torch.argmax(out.logits, dim=-1).cpu().tolist()
            lbl_ids = batch_dev["labels"].cpu().tolist()
            for p_row, l_row in zip(pred_ids, lbl_ids):
                g_seq = [NER_ID2LABEL[int(l)] for l in l_row if l != -100]
                p_seq = [NER_ID2LABEL[int(p)] for p, l in zip(p_row, l_row) if l != -100]
                gs = _extract_spans_from_bio(g_seq)
                ps = _extract_spans_from_bio(p_seq)
                tp += len(gs & ps); fp += len(ps - gs); fn += len(gs - ps)
                egs = {s for s in gs if s[0] == "ENTITY"}; eps = {s for s in ps if s[0] == "ENTITY"}
                ent_tp += len(egs & eps); ent_fp += len(eps - egs); ent_fn += len(egs - eps)
                ags = {s for s in gs if s[0] == "ATTR"}; aps = {s for s in ps if s[0] == "ATTR"}
                attr_tp += len(ags & aps); attr_fp += len(aps - ags); attr_fn += len(ags - ags)
    return {
        "loss": round(total_loss / max(1, len(loader)), 4),
        "overall_span": _prf(tp, fp, fn),
        "entity_span": _prf(ent_tp, ent_fp, ent_fn),
        "attr_span": _prf(attr_tp, attr_fp, attr_fn),
    }


def run_exp_m1_a(seeds: list[int] = [42, 13, 7], epochs: int = 12, batch_size: int = 8, lr: float = 5e-5) -> dict[str, Any]:
    device = _get_device()
    train_rows = _load_jsonl(CUR_NER_DIR / "train.jsonl")
    val_rows = _load_jsonl(CUR_NER_DIR / "validation.jsonl")
    test_rows = _load_jsonl(CUR_NER_DIR / "test.jsonl")
    assert len(train_rows) == 77 and len(val_rows) == 15 and len(test_rows) == 9

    class _BIODataset(Dataset):
        def __init__(self, rows: list[dict]) -> None:
            self.rows = [
                {"input_ids": r["input_ids"], "attention_mask": r["attention_mask"], "labels": r["labels"]}
                for r in rows
            ]
        def __len__(self) -> int: return len(self.rows)
        def __getitem__(self, idx: int) -> dict: return self.rows[idx]

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    seed_summaries: dict[str, Any] = {}
    t_all = time.perf_counter()

    for seed in seeds:
        t0 = time.perf_counter()
        _set_seed(seed)
        seed_dir = M1_OUT_ROOT / f"seed_{seed}"
        best_dir = seed_dir / "best_model"
        best_dir.mkdir(parents=True, exist_ok=True)

        model = AutoModelForTokenClassification.from_pretrained(
            "distilbert-base-uncased",
            num_labels=len(NER_LABEL_LIST),
            id2label=NER_CONFIG_ID2LABEL,
            label2id=NER_CONFIG_LABEL2ID,
        ).to(device)

        train_loader = DataLoader(_BIODataset(train_rows), batch_size=batch_size, shuffle=True, collate_fn=collator)
        val_loader = DataLoader(_BIODataset(val_rows), batch_size=batch_size, shuffle=False, collate_fn=collator)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = max(1, len(train_loader) * epochs)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps
        )

        best_val_span_f1 = -1.0
        best_val_loss = float("inf")
        best_epoch = 0
        history: list[dict[str, Any]] = []

        for epoch in range(1, epochs + 1):
            model.train()
            tr_loss = 0.0
            for batch in train_loader:
                optimizer.zero_grad()
                batch_dev = {k: v.to(device) for k, v in batch.items()}
                out = model(**batch_dev)
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                tr_loss += float(out.loss.item())
            tr_loss /= max(1, len(train_loader))

            val_eval = _eval_ner_loader_span_f1(model, val_loader, device)
            v_f1 = val_eval["overall_span"]["f1"]
            v_loss = val_eval["loss"]
            history.append({
                "epoch": epoch,
                "train_loss": round(tr_loss, 4),
                "val_loss": v_loss,
                "val_span_f1": v_f1,
                "val_entity_f1": val_eval["entity_span"]["f1"],
                "val_attr_f1": val_eval["attr_span"]["f1"],
            })

            if v_f1 > best_val_span_f1 or (v_f1 == best_val_span_f1 and v_loss < best_val_loss):
                best_val_span_f1 = v_f1
                best_val_loss = v_loss
                best_epoch = epoch
                model.save_pretrained(str(best_dir))
                tokenizer.save_pretrained(str(best_dir))

        duration_s = round(time.perf_counter() - t0, 2)

        # Evaluate saved best checkpoint on validation and test
        val_metrics = evaluate_ner(best_dir, CUR_NER_DIR / "validation.jsonl", per_doc=False)
        test_metrics = evaluate_ner(best_dir, CUR_NER_DIR / "test.jsonl", per_doc=True)

        cfg = {
            "experiment": "Exp M1-A",
            "architecture": "distilbert-base-uncased",
            "dataset": str(CUR_NER_DIR),
            "train_docs": len(train_rows),
            "val_docs": len(val_rows),
            "test_docs": len(test_rows),
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "weight_decay": 0.01,
            "selection_metric": "validation_exact_span_f1 (tie-break val_loss)",
            "best_epoch": best_epoch,
            "best_val_span_f1": best_val_span_f1,
            "best_val_loss": best_val_loss,
            "device": str(device),
            "duration_seconds": duration_s,
            "peak_rss_mb": _peak_rss_mb(),
        }
        (seed_dir / "training_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        (seed_dir / "training_log.json").write_text(json.dumps(history, indent=2) + "\n")
        (seed_dir / "eval_results.json").write_text(
            json.dumps({"validation": val_metrics, "test": test_metrics}, indent=2) + "\n"
        )

        seed_summaries[f"seed_{seed}"] = {
            "config": cfg,
            "history": history,
            "validation": val_metrics,
            "test": test_metrics,
        }
        print(
            f"[Exp M1-A seed={seed}] best_ep={best_epoch} ({duration_s}s) | "
            f"val_span_F1={val_metrics['exact_span_level']['overall']['f1']} | "
            f"test_span_F1={test_metrics['exact_span_level']['overall']['f1']} "
            f"(ENT={test_metrics['exact_span_level']['ENTITY']['f1']}, ATTR={test_metrics['exact_span_level']['ATTR']['f1']})"
        )

    # Compute mean +/- std across seeds
    def _agg(split_key: str, path_fn) -> dict[str, float]:
        vals = [path_fn(seed_summaries[f"seed_{s}"][split_key]) for s in seeds]
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    aggregate = {}
    for sk in ("validation", "test"):
        aggregate[sk] = {
            "token_accuracy": _agg(sk, lambda x: x["token_level"]["accuracy"]),
            "bio_macro_f1": _agg(sk, lambda x: x["token_level"]["bio_macro_f1"]),
            "overall_span_p": _agg(sk, lambda x: x["exact_span_level"]["overall"]["precision"]),
            "overall_span_r": _agg(sk, lambda x: x["exact_span_level"]["overall"]["recall"]),
            "overall_span_f1": _agg(sk, lambda x: x["exact_span_level"]["overall"]["f1"]),
            "entity_span_p": _agg(sk, lambda x: x["exact_span_level"]["ENTITY"]["precision"]),
            "entity_span_r": _agg(sk, lambda x: x["exact_span_level"]["ENTITY"]["recall"]),
            "entity_span_f1": _agg(sk, lambda x: x["exact_span_level"]["ENTITY"]["f1"]),
            "attr_span_p": _agg(sk, lambda x: x["exact_span_level"]["ATTR"]["precision"]),
            "attr_span_r": _agg(sk, lambda x: x["exact_span_level"]["ATTR"]["recall"]),
            "attr_span_f1": _agg(sk, lambda x: x["exact_span_level"]["ATTR"]["f1"]),
        }

    # Select best seed strictly by validation span F1
    best_seed = max(
        seeds,
        key=lambda s: (
            seed_summaries[f"seed_{s}"]["validation"]["exact_span_level"]["overall"]["f1"],
            -seed_summaries[f"seed_{s}"]["config"]["best_val_loss"],
        ),
    )

    m1_summary = {
        "total_duration_seconds": round(time.perf_counter() - t_all, 2),
        "best_seed_by_val_span_f1": best_seed,
        "aggregate_mean_std": aggregate,
        "seeds": seed_summaries,
    }
    (M1_OUT_ROOT / "exp_m1_a_summary.json").write_text(json.dumps(m1_summary, indent=2) + "\n")
    return m1_summary


def run_exp_m2_a(
    seed: int = 42,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 5e-5,
    batch002_weight: float = 2.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = _get_device()
    _set_seed(seed)

    train_rows = _load_jsonl(CUR_REL_DIR / "train.jsonl")
    val_rows = _load_jsonl(CUR_REL_DIR / "validation.jsonl")
    assert len(train_rows) == 655 and len(val_rows) == 98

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
    loss_fn_per_sample = nn.CrossEntropyLoss(weight=class_weights_t, reduction="none")
    loss_fn_eval = nn.CrossEntropyLoss(weight=class_weights_t)

    b2_matched = 0

    class _WeightedRelDataset(Dataset):
        def __init__(self, rows: list[dict], b2_w: float) -> None:
            nonlocal b2_matched
            self.rows = []
            for r in rows:
                is_b2 = r.get("provenance", {}).get("batch") == "manual_review_batch_002"
                if is_b2 and b2_w != 1.0:
                    b2_matched += 1
                self.rows.append({
                    "input_ids": r["input_ids"],
                    "attention_mask": r["attention_mask"],
                    "labels": r["label"],
                    "sample_weights": b2_w if is_b2 else 1.0,
                })
        def __len__(self) -> int: return len(self.rows)
        def __getitem__(self, idx: int) -> dict: return self.rows[idx]

    base_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def _collate(features: list[dict]) -> dict:
        copied = [dict(f) for f in features]
        sw = torch.tensor([f.pop("sample_weights") for f in copied], dtype=torch.float32)
        batch = base_collator(copied)
        batch["sample_weights"] = sw
        return batch

    train_loader = DataLoader(_WeightedRelDataset(train_rows, batch002_weight), batch_size=batch_size, shuffle=True, collate_fn=_collate)
    val_loader = DataLoader(_WeightedRelDataset(val_rows, 1.0), batch_size=batch_size, shuffle=False, collate_fn=_collate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps
    )

    best_dir = M2_OUT_ROOT / "best_model"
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
            sw = batch["sample_weights"].to(device)
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            per_sample = loss_fn_per_sample(out.logits, labels)
            loss = (per_sample * sw).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tr_loss += float(loss.item())
        tr_loss /= max(1, len(train_loader))

        # Validation evaluation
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
                val_loss += float(loss_fn_eval(out.logits, labels).item())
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

    # Evaluate saved best checkpoint on all suites at raw argmax and fixed threshold 0.55
    best_tok = AutoTokenizer.from_pretrained(str(best_dir))
    best_model = AutoModelForSequenceClassification.from_pretrained(str(best_dir))
    best_model.eval()

    suites = {
        "curated_validation": evaluate_relation_suite(best_model, best_tok, val_rows, threshold=PROD_THRESHOLD),
        "legacy_v2_test_diagnostic": evaluate_relation_suite(best_model, best_tok, _load_jsonl(V2_REL_TEST), threshold=PROD_THRESHOLD),
        "batch_001_diagnostic": evaluate_relation_suite(best_model, best_tok, _load_batch001_as_marked(best_tok), threshold=PROD_THRESHOLD),
        "curated_test": evaluate_relation_suite(best_model, best_tok, _load_jsonl(CUR_REL_DIR / "test.jsonl"), threshold=PROD_THRESHOLD),
    }

    # Save per-example predictions on Batch 001 and curated test for full traceability
    def _save_preds(rows_in: list[dict]) -> list[dict]:
        id2l = {int(k): v for k, v in best_model.config.id2label.items()}
        out_p = []
        with torch.no_grad():
            for r in rows_in:
                enc = best_tok(r["marked_text"], truncation=True, max_length=256, return_tensors="pt")
                probs = torch.softmax(best_model(**enc).logits[0], dim=-1).numpy()
                idx = int(np.argmax(probs))
                raw = id2l[idx]
                conf = float(probs[idx])
                final = "UNKNOWN" if (raw not in ("NO_RELATION", "UNKNOWN") and conf < PROD_THRESHOLD) else raw
                out_p.append({
                    "pair_id": r["pair_id"],
                    "true_label": r["label_str"],
                    "raw_pred": raw,
                    "raw_conf": round(conf, 4),
                    "final_pred_0_55": final,
                    "probs": {REL_LABELS[i]: round(float(probs[i]), 4) for i in range(len(REL_LABELS))},
                    "marked_text": r["marked_text"],
                })
        return out_p

    preds_dump = {
        "curated_validation": _save_preds(val_rows),
        "batch_001_diagnostic": _save_preds(_load_batch001_as_marked(best_tok)),
        "curated_test": _save_preds(_load_jsonl(CUR_REL_DIR / "test.jsonl")),
    }

    cfg = {
        "experiment": "Exp M2-A",
        "architecture": "distilbert-base-uncased (+4 entity markers)",
        "dataset": str(CUR_REL_DIR),
        "train_pairs": len(train_rows),
        "val_pairs": len(val_rows),
        "batch002_weighted_rows": b2_matched,
        "batch002_weight": batch002_weight,
        "sqrt_class_weights": {REL_LABELS[i]: round(float(weight_vec[i]), 4) for i in range(len(REL_LABELS))},
        "fixed_threshold": PROD_THRESHOLD,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "weight_decay": 0.01,
        "selection_metric": "validation_macro_f1 (tie-break val_loss)",
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "best_val_loss": best_val_loss,
        "device": str(device),
        "duration_seconds": duration_s,
        "peak_rss_mb": _peak_rss_mb(),
    }
    (M2_OUT_ROOT / "training_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (M2_OUT_ROOT / "training_log.json").write_text(json.dumps(history, indent=2) + "\n")
    (M2_OUT_ROOT / "eval_results.json").write_text(json.dumps(suites, indent=2) + "\n")
    (M2_OUT_ROOT / "eval_predictions.json").write_text(json.dumps(preds_dump, indent=2) + "\n")

    print(f"[Exp M2-A] best_ep={best_epoch} ({duration_s}s) | val_macro_F1={best_val_f1}, val_loss={best_val_loss}")
    for k, v in suites.items():
        m = v["threshold_0_55"]
        print(
            f"  {k} (n={m['n']}): acc={m['accuracy']}, macroF1(6)={m['macro_f1_6class']}, "
            f"macroF1(present)={m['macro_f1_present_classes']}, UNK_F1={m['unknown_recognition']['f1']}, "
            f"dir_err={m['directional_errors']}"
        )
    return {"config": cfg, "history": history, "suites": suites}


def run_e2e_comparison(ner_dir: Path, rel_dir: Path, label: str) -> list[dict[str, Any]]:
    pipeline = TextToERDPipeline(ner_model_dir=ner_dir, rel_model_dir=rel_dir)
    results = []
    for name, prompt in E2E_SCENARIOS:
        out = pipeline.run(prompt)
        facts = out.get("extracted_facts", {})
        schema = out.get("relational_schema", {})
        ent_by_id = {e["id"]: e.get("canonical_hint") or e.get("raw_name") for e in facts.get("entities", [])}
        entities = [e.get("canonical_hint") or e.get("raw_name") for e in facts.get("entities", [])]
        rels = [
            f"{ent_by_id.get(r.get('source_entity_id'), r.get('source_entity_id'))} -> "
            f"{ent_by_id.get(r.get('target_entity_id'), r.get('target_entity_id'))} ({r.get('cardinality')})"
            for r in facts.get("relationships", [])
        ]
        junctions = [t["name"] for t in schema.get("tables", []) if t.get("is_junction")]
        unresolved = len(schema.get("unresolved_items", []))
        sql = out.get("sql_ddl", "")
        sql_ok = bool(sql.strip())
        sql_err = None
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
            "config": label,
            "scenario": name,
            "entities": entities,
            "relationships": rels,
            "junction_tables": junctions,
            "unresolved_count": unresolved,
            "sqlite_fk_exec_ok": sql_ok,
            "sqlite_error": sql_err,
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Wave 1 controlled experiments.")
    parser.add_argument("--skip-m1", action="store_true")
    parser.add_argument("--skip-m2", action="store_true")
    args = parser.parse_args()

    m1_res = None if args.skip_m1 else run_exp_m1_a()
    m2_res = None if args.skip_m2 else run_exp_m2_a()

    # Run E2E comparisons: (1) Prod NER + Exp M2-A, (2) Best Exp M1-A + Exp M2-A
    best_m1_seed = m1_res["best_seed_by_val_span_f1"] if m1_res else 42
    best_m1_dir = M1_OUT_ROOT / f"seed_{best_m1_seed}" / "best_model"
    exp_m2_dir = M2_OUT_ROOT / "best_model"

    print("\nRunning E2E Strategy E scenarios (Prod NER + Exp M2-A)...")
    e2e_m2_only = run_e2e_comparison(PROD_NER_DIR, exp_m2_dir, "prod_ner_plus_exp_m2_a")
    print("Running E2E Strategy E scenarios (Exp M1-A + Exp M2-A)...")
    e2e_both = run_e2e_comparison(best_m1_dir, exp_m2_dir, f"exp_m1_a_seed{best_m1_seed}_plus_exp_m2_a")

    e2e_dump = {"prod_ner_plus_exp_m2_a": e2e_m2_only, "exp_m1_a_plus_exp_m2_a": e2e_both}
    (M2_OUT_ROOT / "e2e_results.json").write_text(json.dumps(e2e_dump, indent=2) + "\n")
    for cfg_name, items in e2e_dump.items():
        print(f"\n=== E2E: {cfg_name} ===")
        for s in items:
            print(f"  {s['scenario']}: entities={s['entities']} | rels={s['relationships']} | junc={s['junction_tables']} | unres={s['unresolved_count']} | sql_ok={s['sqlite_fk_exec_ok']}")


if __name__ == "__main__":
    main()
