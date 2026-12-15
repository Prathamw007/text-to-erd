#!/usr/bin/env python3
"""Controlled local training & evaluation for P2.2 DistilBertFactoredRelation.

Strictly isolated:
- Reads ONLY from `data/processed/relation_factored_v1/` (and Batch 001 CSV as
  external diagnostic).
- Writes ONLY into `models/exp_relation_factored_v1/`.
- Never modifies Wave 3 checkpoints, ONNX artifacts, production code, or datasets.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import resource
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_curated_baseline import _load_batch001_as_marked
from src.ml.relation_transformer.factored_model import (
    DIR_ID2LABEL,
    DIR_LABELS,
    EXIST_ID2LABEL,
    EXIST_LABELS,
    MASKED_IGNORE_INDEX,
    SIX_CLASS_LABELS,
    DistilBertFactoredRelation,
    decode_factored_logits,
)

DATASET_DIR = ROOT / "data" / "processed" / "relation_factored_v1"
OUTPUT_DIR = ROOT / "models" / "exp_relation_factored_v1"
WAVE3_MODEL_DIR = ROOT / "models" / "relation_distilbert_wave3" / "best_model"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class _FactoredRelDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_length: int = 256) -> None:
        self.items: list[dict[str, Any]] = []
        for r in rows:
            enc = tokenizer(r["marked_text"], truncation=True, max_length=max_length)
            self.items.append(
                {
                    "pair_id": r["pair_id"],
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                    "exist_id": int(r["exist_id"]),
                    "dir_12_masked_id": int(r["dir_12_masked_id"]),
                    "dir_21_masked_id": int(r["dir_21_masked_id"]),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


def _make_collate_fn(pad_id: int):
    def _collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = []
        attention_mask = []
        for x in batch:
            pad_n = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * pad_n)
            attention_mask.append(x["attention_mask"] + [0] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "exist_labels": torch.tensor([x["exist_id"] for x in batch], dtype=torch.long),
            "dir_12_labels": torch.tensor([x["dir_12_masked_id"] for x in batch], dtype=torch.long),
            "dir_21_labels": torch.tensor([x["dir_21_masked_id"] for x in batch], dtype=torch.long),
        }

    return _collate


def _compute_sqrt_weights(labels: list[int], num_classes: int, cap: float = 3.0) -> list[float]:
    arr = np.array([y for y in labels if y != MASKED_IGNORE_INDEX], dtype=np.int64)
    present = np.unique(arr)
    raw = compute_class_weight(class_weight="balanced", classes=present, y=arr)
    vec = np.ones(num_classes, dtype=np.float32)
    for cls_id, w in zip(present, raw):
        vec[int(cls_id)] = min(float(w) ** 0.5, cap)
    return [round(float(v), 4) for v in vec]


def _score_classification(
    y_true: list[str],
    y_pred: list[str],
    labels: tuple[str, ...],
) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(labels), zero_division=0
    )
    per_class = {
        lbl: {
            "precision": round(float(pi), 4),
            "recall": round(float(ri), 4),
            "f1": round(float(fi), 4),
            "support": int(si),
        }
        for lbl, pi, ri, fi, si in zip(labels, p, r, f1, sup)
    }
    present_f1s = [float(fi) for fi, si in zip(f1, sup) if int(si) > 0]
    acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / max(1, len(y_true))
    return {
        "n": len(y_true),
        "accuracy": round(float(acc), 4),
        "macro_f1_all_labels": round(float(np.mean(f1)), 4),
        "macro_f1_present_labels": round(float(np.mean(present_f1s)) if present_f1s else 0.0, 4),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(labels),
            "matrix": cm.tolist(),
        },
    }


def _cardinality_safety_rates(y_true_six: list[str], y_pred_six: list[str]) -> dict[str, Any]:
    non_mn_n = sum(1 for y in y_true_six if y != "M:N")
    false_mn = sum(1 for yt, yp in zip(y_true_six, y_pred_six) if yt != "M:N" and yp == "M:N")

    non_unk_rel_n = sum(1 for y in y_true_six if y not in ("NO_RELATION", "UNKNOWN"))
    unnecessary_unk = sum(
        1
        for yt, yp in zip(y_true_six, y_pred_six)
        if yt not in ("NO_RELATION", "UNKNOWN") and yp == "UNKNOWN"
    )

    unk_n = sum(1 for y in y_true_six if y == "UNKNOWN")
    false_certainty_unk = sum(
        1
        for yt, yp in zip(y_true_six, y_pred_six)
        if yt == "UNKNOWN" and yp not in ("UNKNOWN", "NO_RELATION")
    )

    dir_flips = sum(
        1
        for yt, yp in zip(y_true_six, y_pred_six)
        if (yt == "1:N" and yp == "N:1") or (yt == "N:1" and yp == "1:N")
    )

    return {
        "false_mn_count": false_mn,
        "false_mn_rate": round(false_mn / max(1, non_mn_n), 4),
        "unnecessary_unknown_count": unnecessary_unk,
        "unnecessary_unknown_rate": round(unnecessary_unk / max(1, non_unk_rel_n), 4),
        "false_certainty_on_unknown_count": false_certainty_unk,
        "false_certainty_on_unknown_rate": round(false_certainty_unk / max(1, unk_n), 4),
        "direction_flip_count": dir_flips,
    }


@torch.no_grad()
def evaluate_factored_model(
    model: DistilBertFactoredRelation,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    *,
    device: torch.device,
    batch_size: int = 16,
    exist_threshold: float = 0.50,
    dir_threshold: float = 0.50,
    exist_weights_t: torch.Tensor | None = None,
    dir_weights_t: torch.Tensor | None = None,
    has_factored_gold: bool = True,
) -> dict[str, Any]:
    model.eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate = _make_collate_fn(pad_id)

    # Support both factored JSONL rows and 6-class-only rows (like Batch 001)
    norm_rows = []
    for r in rows:
        if has_factored_gold:
            norm_rows.append(r)
        else:
            norm_rows.append(
                {
                    **r,
                    "exist_id": 0 if r["label_str"] == "NO_RELATION" else 1,
                    "dir_12_masked_id": MASKED_IGNORE_INDEX,
                    "dir_21_masked_id": MASKED_IGNORE_INDEX,
                }
            )

    ds = _FactoredRelDataset(norm_rows, tokenizer)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

    all_decoded: list[dict[str, Any]] = []
    loss_total_sum = loss_exist_sum = loss_d12_sum = loss_d21_sum = 0.0
    n_batches = 0

    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        if has_factored_gold:
            out = model(
                ids,
                mask,
                exist_labels=batch["exist_labels"].to(device),
                dir_12_labels=batch["dir_12_labels"].to(device),
                dir_21_labels=batch["dir_21_labels"].to(device),
                exist_class_weights=exist_weights_t,
                dir_class_weights=dir_weights_t,
            )
            loss_total_sum += float(out.loss.item())
            loss_exist_sum += float(out.loss_exist.item())
            loss_d12_sum += float(out.loss_dir_12.item())
            loss_d21_sum += float(out.loss_dir_21.item())
            n_batches += 1
        else:
            out = model(ids, mask)

        all_decoded.extend(
            decode_factored_logits(
                out.exist_logits,
                out.dir_12_logits,
                out.dir_21_logits,
                exist_threshold=exist_threshold,
                dir_threshold=dir_threshold,
            )
        )

    y_pred_six = [d["mapped_six_class"] for d in all_decoded]
    y_true_six = [
        r["mapped_six_class"] if has_factored_gold else r["label_str"] for r in rows
    ]
    six_metrics = _score_classification(y_true_six, y_pred_six, SIX_CLASS_LABELS)
    safety = _cardinality_safety_rates(y_true_six, y_pred_six)

    result: dict[str, Any] = {
        "mapped_six_class": six_metrics,
        "safety_rates": safety,
        "contradiction_gated_count": sum(1 for d in all_decoded if d["contradiction_gated"]),
        "predictions": [
            {
                "pair_id": r["pair_id"],
                "marked_text": r["marked_text"],
                "gold_six_class": yt,
                "pred_six_class": d["mapped_six_class"],
                "exist_pred": d["exist"],
                "dir_12_pred": d["dir_12"],
                "dir_21_pred": d["dir_21"],
                "exist_probs": d["exist_probs"],
                "dir_12_probs": d["dir_12_probs"],
                "dir_21_probs": d["dir_21_probs"],
                **(
                    {
                        "gold_exist": r["exist"],
                        "gold_dir_12": r["dir_12"],
                        "gold_dir_21": r["dir_21"],
                    }
                    if has_factored_gold
                    else {}
                ),
            }
            for r, yt, d in zip(rows, y_true_six, all_decoded)
        ],
    }

    if has_factored_gold:
        y_true_ex = [r["exist"] for r in rows]
        y_pred_ex = [d["exist"] for d in all_decoded]
        exist_metrics = _score_classification(y_true_ex, y_pred_ex, EXIST_LABELS)

        # Evaluate directional heads strictly on ground-truth exist==YES rows
        yes_indices = [i for i, r in enumerate(rows) if r["exist"] == "YES"]
        y_true_d12 = [rows[i]["dir_12"] for i in yes_indices]
        y_pred_d12 = [all_decoded[i]["dir_12_raw"] for i in yes_indices]
        y_true_d21 = [rows[i]["dir_21"] for i in yes_indices]
        y_pred_d21 = [all_decoded[i]["dir_21_raw"] for i in yes_indices]

        d12_metrics = _score_classification(y_true_d12, y_pred_d12, DIR_LABELS)
        d21_metrics = _score_classification(y_true_d21, y_pred_d21, DIR_LABELS)

        # Balanced selection criterion across all 3 heads + mapped 6-class macro-F1
        selection_score = round(
            (
                exist_metrics["macro_f1_present_labels"]
                + d12_metrics["macro_f1_present_labels"]
                + d21_metrics["macro_f1_present_labels"]
                + six_metrics["macro_f1_present_labels"]
            )
            / 4.0,
            4,
        )

        result.update(
            {
                "losses": {
                    "total": round(loss_total_sum / max(1, n_batches), 4),
                    "exist": round(loss_exist_sum / max(1, n_batches), 4),
                    "dir_12": round(loss_d12_sum / max(1, n_batches), 4),
                    "dir_21": round(loss_d21_sum / max(1, n_batches), 4),
                },
                "head_exist": exist_metrics,
                "head_dir_12_on_exist_yes": d12_metrics,
                "head_dir_21_on_exist_yes": d21_metrics,
                "selection_score": selection_score,
            }
        )

    return result


@torch.no_grad()
def evaluate_wave3_baseline(
    rows: list[dict[str, Any]],
    *,
    device: torch.device,
    threshold: float = 0.55,
    has_factored_gold: bool = True,
) -> dict[str, Any]:
    """Evaluate existing production 6-class Wave 3 model on identical rows for fair comparison."""
    tok = AutoTokenizer.from_pretrained(str(WAVE3_MODEL_DIR), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(WAVE3_MODEL_DIR), local_files_only=True
    ).to(device)
    model.eval()

    id2label = {int(k): v for k, v in model.config.id2label.items()}
    y_true = [r["mapped_six_class"] if has_factored_gold else r["label_str"] for r in rows]
    y_pred: list[str] = []

    for r in rows:
        enc = tok(r["marked_text"], return_tensors="pt", truncation=True, max_length=256)
        logits = model(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
        ).logits[0]
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        idx = int(np.argmax(probs))
        lbl = id2label[idx]
        conf = float(probs[idx])
        if lbl not in ("NO_RELATION", "UNKNOWN") and conf < threshold:
            lbl = "UNKNOWN"
        y_pred.append(lbl)

    return {
        "model_dir": str(WAVE3_MODEL_DIR.relative_to(ROOT)),
        "threshold": threshold,
        "mapped_six_class": _score_classification(y_true, y_pred, SIX_CLASS_LABELS),
        "safety_rates": _cardinality_safety_rates(y_true, y_pred),
    }


def train_and_evaluate(
    *,
    dataset_dir: Path = DATASET_DIR,
    output_dir: Path = OUTPUT_DIR,
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 5e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.10,
    dropout: float = 0.2,
    seed: int = 42,
    exist_threshold: float = 0.50,
    dir_threshold: float = 0.50,
) -> dict[str, Any]:
    _set_seed(seed)
    device = torch.device("cpu")
    output_dir.mkdir(parents=True, exist_ok=True)
    best_model_dir = output_dir / "best_model"

    train_rows = _load_jsonl(dataset_dir / "train.jsonl")
    val_rows = _load_jsonl(dataset_dir / "validation.jsonl")
    test_rows = _load_jsonl(dataset_dir / "test.jsonl")
    probe_rows = _load_jsonl(dataset_dir / "contrastive_val_probe.jsonl")

    # Initialize from offline cached distilbert-base-uncased + existing 4 markers
    base_tok = AutoTokenizer.from_pretrained(str(WAVE3_MODEL_DIR), local_files_only=True)
    model, tokenizer = DistilBertFactoredRelation.from_base_pretrained(
        "distilbert-base-uncased",
        tokenizer=base_tok,
        dropout=dropout,
        local_files_only=True,
    )
    model.to(device)

    exist_weights = _compute_sqrt_weights([r["exist_id"] for r in train_rows], len(EXIST_LABELS))
    # Combine dir_12 + dir_21 active labels (identical symmetric counts in augmented train)
    dir_weights = _compute_sqrt_weights(
        [r["dir_12_masked_id"] for r in train_rows] + [r["dir_21_masked_id"] for r in train_rows],
        len(DIR_LABELS),
    )
    exist_weights_t = torch.tensor(exist_weights, dtype=torch.float32, device=device)
    dir_weights_t = torch.tensor(dir_weights, dtype=torch.float32, device=device)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate = _make_collate_fn(pad_id)
    train_ds = _FactoredRelDataset(train_rows, tokenizer)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, len(train_loader) * epochs)
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_val_loss = float("inf")
    best_epoch = 0

    t0 = time.perf_counter()
    print(
        f"Starting P2.2 factored training: train={len(train_rows)}, val={len(val_rows)}, "
        f"epochs={epochs}, bs={batch_size}, lr={lr}, seed={seed}, device={device}"
    )
    print(f"Sqrt class weights -> exist={exist_weights}, dir={dir_weights}")

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tr_tot = tr_ex = tr_d12 = tr_d21 = 0.0
        n_steps = 0

        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                exist_labels=batch["exist_labels"].to(device),
                dir_12_labels=batch["dir_12_labels"].to(device),
                dir_21_labels=batch["dir_21_labels"].to(device),
                exist_class_weights=exist_weights_t,
                dir_class_weights=dir_weights_t,
            )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            tr_tot += float(out.loss.item())
            tr_ex += float(out.loss_exist.item())
            tr_d12 += float(out.loss_dir_12.item())
            tr_d21 += float(out.loss_dir_21.item())
            n_steps += 1

        val_eval = evaluate_factored_model(
            model,
            tokenizer,
            val_rows,
            device=device,
            batch_size=batch_size,
            exist_threshold=exist_threshold,
            dir_threshold=dir_threshold,
            exist_weights_t=exist_weights_t,
            dir_weights_t=dir_weights_t,
            has_factored_gold=True,
        )

        ep_sec = round(time.perf_counter() - ep_t0, 2)
        val_score = val_eval["selection_score"]
        val_loss = val_eval["losses"]["total"]

        ep_record = {
            "epoch": epoch,
            "duration_seconds": ep_sec,
            "train_losses": {
                "total": round(tr_tot / max(1, n_steps), 4),
                "exist": round(tr_ex / max(1, n_steps), 4),
                "dir_12": round(tr_d12 / max(1, n_steps), 4),
                "dir_21": round(tr_d21 / max(1, n_steps), 4),
            },
            "val_losses": val_eval["losses"],
            "val_exist_macro_f1": val_eval["head_exist"]["macro_f1_present_labels"],
            "val_dir_12_macro_f1": val_eval["head_dir_12_on_exist_yes"]["macro_f1_present_labels"],
            "val_dir_21_macro_f1": val_eval["head_dir_21_on_exist_yes"]["macro_f1_present_labels"],
            "val_mapped_6class_acc": val_eval["mapped_six_class"]["accuracy"],
            "val_mapped_6class_macro_f1_present": val_eval["mapped_six_class"]["macro_f1_present_labels"],
            "val_mapped_6class_macro_f1_all": val_eval["mapped_six_class"]["macro_f1_all_labels"],
            "val_false_mn_rate": val_eval["safety_rates"]["false_mn_rate"],
            "val_unnecessary_unknown_rate": val_eval["safety_rates"]["unnecessary_unknown_rate"],
            "selection_score": val_score,
        }
        history.append(ep_record)

        improved = (val_score > best_score) or (
            abs(val_score - best_score) < 1e-6 and val_loss < best_val_loss
        )
        if improved:
            best_score = val_score
            best_val_loss = val_loss
            best_epoch = epoch
            model.save_pretrained(best_model_dir, tokenizer=tokenizer)

        print(
            f"Epoch {epoch:2d}/{epochs} ({ep_sec:5.1f}s) | "
            f"tr_loss={ep_record['train_losses']['total']:.4f} "
            f"(ex={ep_record['train_losses']['exist']:.3f}, d12={ep_record['train_losses']['dir_12']:.3f}, d21={ep_record['train_losses']['dir_21']:.3f}) | "
            f"val_loss={val_loss:.4f} | "
            f"exF1={ep_record['val_exist_macro_f1']:.4f} d12F1={ep_record['val_dir_12_macro_f1']:.4f} "
            f"d21F1={ep_record['val_dir_21_macro_f1']:.4f} 6clsF1={ep_record['val_mapped_6class_macro_f1_present']:.4f} "
            f"sel={val_score:.4f}{'*' if improved else ''}"
        )

    total_duration = round(time.perf_counter() - t0, 2)
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1)

    # Reload best checkpoint cleanly for final evaluation
    best_model, best_tok = DistilBertFactoredRelation.from_pretrained(
        best_model_dir, map_location=device
    )
    best_model.to(device)

    val_final = evaluate_factored_model(
        best_model, best_tok, val_rows, device=device,
        exist_threshold=exist_threshold, dir_threshold=dir_threshold,
        exist_weights_t=exist_weights_t, dir_weights_t=dir_weights_t,
        has_factored_gold=True,
    )
    test_final = evaluate_factored_model(
        best_model, best_tok, test_rows, device=device,
        exist_threshold=exist_threshold, dir_threshold=dir_threshold,
        exist_weights_t=exist_weights_t, dir_weights_t=dir_weights_t,
        has_factored_gold=True,
    )
    probe_final = evaluate_factored_model(
        best_model, best_tok, probe_rows, device=device,
        exist_threshold=exist_threshold, dir_threshold=dir_threshold,
        exist_weights_t=exist_weights_t, dir_weights_t=dir_weights_t,
        has_factored_gold=True,
    )

    batch001_rows = _load_batch001_as_marked(best_tok)
    batch001_final = evaluate_factored_model(
        best_model, best_tok, batch001_rows, device=device,
        exist_threshold=exist_threshold, dir_threshold=dir_threshold,
        has_factored_gold=False,
    )

    # Fair side-by-side comparison vs. Wave 3 production model
    wave3_val = evaluate_wave3_baseline(val_rows, device=device, has_factored_gold=True)
    wave3_test = evaluate_wave3_baseline(test_rows, device=device, has_factored_gold=True)
    wave3_probe = evaluate_wave3_baseline(probe_rows, device=device, has_factored_gold=True)
    wave3_b001 = evaluate_wave3_baseline(batch001_rows, device=device, has_factored_gold=False)

    training_config = {
        "experiment": "exp_relation_factored_v1",
        "architecture": "DistilBertFactoredRelation",
        "encoder": "distilbert-base-uncased (+4 entity markers)",
        "pooling": "cls_concat_e1_mean_e2_mean (2304 -> dropout -> 3 heads)",
        "dataset_dir": str(dataset_dir.relative_to(ROOT)),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "test_rows": len(test_rows),
        "probe_rows": len(probe_rows),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "warmup_ratio": warmup_ratio,
        "dropout": dropout,
        "exist_threshold": exist_threshold,
        "dir_threshold": dir_threshold,
        "sqrt_class_weights": {
            "exist": dict(zip(EXIST_LABELS, exist_weights)),
            "dir_12_and_21": dict(zip(DIR_LABELS, dir_weights)),
        },
        "selection_criterion": "mean(exist_macro_f1, dir_12_macro_f1, dir_21_macro_f1, mapped_6class_present_macro_f1) tie-break val_loss",
        "best_epoch": best_epoch,
        "best_selection_score": best_score,
        "best_val_loss": best_val_loss,
        "device": str(device),
        "torch_version": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
        "duration_seconds": total_duration,
        "peak_rss_mb": peak_rss_mb,
    }

    eval_summary = {
        "best_epoch": best_epoch,
        "selection_score": best_score,
        "factored_validation": {k: v for k, v in val_final.items() if k != "predictions"},
        "wave3_validation": wave3_val,
        "factored_test": {k: v for k, v in test_final.items() if k != "predictions"},
        "wave3_test": wave3_test,
        "factored_contrastive_probe": {k: v for k, v in probe_final.items() if k != "predictions"},
        "wave3_contrastive_probe": wave3_probe,
        "external_diagnostic_batch_001": {
            "note": "External human-reviewed diagnostic only (NOT used for training or checkpoint selection).",
            "factored": {k: v for k, v in batch001_final.items() if k != "predictions"},
            "wave3": wave3_b001,
            "factored_predictions": batch001_final["predictions"],
        },
    }

    (output_dir / "training_config.json").write_text(
        json.dumps(training_config, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "evaluation_results.json").write_text(
        json.dumps(eval_summary, indent=2) + "\n", encoding="utf-8"
    )

    print(f"\nTraining complete in {total_duration}s (peak RSS {peak_rss_mb} MB). Best epoch: {best_epoch}")
    print(f"Saved artifacts to {output_dir}")
    return eval_summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train P2.2 DistilBertFactoredRelation locally.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    train_and_evaluate(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
