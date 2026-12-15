"""Prepare v3 dataset (v2 train + Batch 002 human-reviewed) and train Candidate A & B."""

from __future__ import annotations

import csv
import json
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ml.relation_transformer.data_preparation import (
    ENTITY_MARKER_TOKENS,
    format_marked_sentence,
)
from src.ml.relation_transformer.evaluate import compute_relation_metrics

LABELS = ["NO_RELATION", "1:1", "1:N", "N:1", "M:N", "UNKNOWN"]
LABEL2ID = {lbl: i for i, lbl in enumerate(LABELS)}
ID2LABEL = {i: lbl for i, lbl in enumerate(LABELS)}

V2_DIR = ROOT / "data/processed/relation_transformer_v2"
V3_DIR = ROOT / "data/processed/relation_transformer_v3"
BATCH002_CSV = ROOT / "data/annotation/manual_review_batch_002.csv"


def _flip_label(lbl: str) -> str:
    if lbl == "1:N":
        return "N:1"
    if lbl == "N:1":
        return "1:N"
    return lbl


def _find_first_mention(text: str, entity_phrase: str) -> dict | None:
    base = re.escape(entity_phrase.lower())
    pattern = rf"\b{base}(?:s|es)?\b"
    if entity_phrase.lower().endswith("y"):
        pattern = rf"\b(?:{base}|{re.escape(entity_phrase[:-1].lower())}ies)\b"
    elif entity_phrase.lower().endswith("s"):
        pattern = rf"\b{base}\b"
    m = re.search(pattern, text, re.I)
    if not m:
        return None
    return {
        "text": text[m.start() : m.end()],
        "start_char": m.start(),
        "end_char": m.end(),
    }


def prepare_v3_dataset() -> tuple[list[dict], list[dict], list[dict]]:
    V3_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    tokenizer.add_special_tokens({"additional_special_tokens": ENTITY_MARKER_TOKENS})

    v2_train = [
        json.loads(line)
        for line in (V2_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for r in v2_train:
        r["sample_weight"] = 1.0

    with BATCH002_CSV.open("r", encoding="utf-8", newline="") as f:
        b2_rows = list(csv.DictReader(f))

    b2_records: list[dict] = []
    unmatched: list[str] = []
    for r in b2_rows:
        rid = r["review_id"]
        desc = r["description"]
        ea = r["entity_a"]
        eb = r["entity_b"]
        lbl = r["human_label"]
        assert r["adjudication_status"] == "human_reviewed", f"{rid} not human_reviewed"
        assert lbl in LABEL2ID, f"{rid} invalid label {lbl}"

        ma = _find_first_mention(desc, ea)
        mb = _find_first_mention(desc, eb)
        if ma is None or mb is None:
            unmatched.append(rid)
            continue

        # Validate exact spans
        assert desc[ma["start_char"] : ma["end_char"]] == ma["text"]
        assert desc[mb["start_char"] : mb["end_char"]] == mb["text"]

        # Preserve left-to-right [E1]...[E2] convention, flipping directional label if reversed
        if ma["start_char"] < mb["start_char"]:
            e1, e2 = ma, mb
            oriented_lbl = lbl
        else:
            e1, e2 = mb, ma
            oriented_lbl = _flip_label(lbl)

        marked = format_marked_sentence(desc, 0, e1, e2)
        enc = tokenizer(marked, truncation=True, max_length=256)
        b2_records.append(
            {
                "pair_id": rid,
                "doc_id": f"batch002_{rid}",
                "domain": "batch_002_human_verified",
                "sentence_index": 0,
                "source_entity_id": "ent_a",
                "target_entity_id": "ent_b",
                "source_entity_name": ea,
                "target_entity_name": eb,
                "marked_text": marked,
                "label_str": oriented_lbl,
                "label": LABEL2ID[oriented_lbl],
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "provenance": {
                    "source_type": "human_verified",
                    "annotation_status": "human_reviewed",
                    "batch": "manual_review_batch_002",
                },
                "experimental_draft_smoke_test": False,
                "sample_weight": 1.0,
            }
        )

    if unmatched:
        raise RuntimeError(f"Unmatched Batch 002 rows (must inspect): {unmatched}")

    combined_train = v2_train + b2_records
    with (V3_DIR / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in combined_train:
            f.write(json.dumps(r) + "\n")

    # Keep validation and test splits unchanged from v2
    shutil.copyfile(V2_DIR / "validation.jsonl", V3_DIR / "validation.jsonl")
    shutil.copyfile(V2_DIR / "test.jsonl", V3_DIR / "test.jsonl")

    val_rows = [
        json.loads(line)
        for line in (V3_DIR / "validation.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    test_rows = [
        json.loads(line)
        for line in (V3_DIR / "test.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    meta = {
        "task": "Model 2 v3 6-Class Relation & Cardinality Classification (v2 + Batch 002)",
        "entity_marker_tokens": ENTITY_MARKER_TOKENS,
        "label_list": LABELS,
        "provenance_breakdown_train": {
            "synthetic_draft_v2": len(v2_train),
            "human_verified_batch_002": len(b2_records),
        },
        "splits": {
            "train": {
                "num_pairs": len(combined_train),
                "label_counts": dict(Counter(r["label_str"] for r in combined_train)),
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
    (V3_DIR / "dataset_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"Prepared v3 dataset: train={len(combined_train)} (v2={len(v2_train)} + b2={len(b2_records)}), val={len(val_rows)}, test={len(test_rows)}")
    return combined_train, val_rows, test_rows


def train_candidate(
    name: str,
    output_dir: Path,
    train_rows: list[dict],
    val_rows: list[dict],
    test_rows: list[dict],
    batch002_weight: float,
    epochs: int = 10,
    batch_size: int = 16,
    learning_rate: float = 5e-5,
    weight_decay: float = 0.01,
    seed: int = 42,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    tokenizer.add_special_tokens({"additional_special_tokens": ENTITY_MARKER_TOKENS})

    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model.resize_token_embeddings(len(tokenizer))
    model = model.to(device)

    train_labels = np.array([r["label"] for r in train_rows])
    present_classes = np.unique(train_labels)
    raw_weights = compute_class_weight(
        class_weight="balanced", classes=present_classes, y=train_labels
    )
    weight_vec = np.ones(len(LABELS), dtype=np.float32)
    for cls_id, w in zip(present_classes, raw_weights):
        weight_vec[int(cls_id)] = min(float(w) ** 0.5, 5.0)
    class_weights_t = torch.tensor(weight_vec, device=device)
    loss_fn_per_sample = nn.CrossEntropyLoss(weight=class_weights_t, reduction="none")
    loss_fn_eval = nn.CrossEntropyLoss(weight=class_weights_t)

    class _WeightedDataset(Dataset):
        def __init__(self, rows: list[dict], b2_weight: float) -> None:
            self.rows = []
            for r in rows:
                is_b2 = r.get("provenance", {}).get("batch") == "manual_review_batch_002"
                self.rows.append(
                    {
                        "input_ids": r["input_ids"],
                        "attention_mask": r["attention_mask"],
                        "labels": r["label"],
                        "sample_weights": b2_weight if is_b2 else 1.0,
                    }
                )

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> dict:
            return self.rows[idx]

    base_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def _collate(features: list[dict]) -> dict:
        copied = [dict(f) for f in features]
        sw = torch.tensor([f.pop("sample_weights") for f in copied], dtype=torch.float32)
        batch = base_collator(copied)
        batch["sample_weights"] = sw
        return batch

    train_loader = DataLoader(
        _WeightedDataset(train_rows, batch002_weight),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate,
    )
    val_loader = DataLoader(
        _WeightedDataset(val_rows, 1.0),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate,
    )
    test_loader = DataLoader(
        _WeightedDataset(test_rows, 1.0),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps
    )

    def _eval(loader: DataLoader) -> dict:
        model.eval()
        total_loss = 0.0
        preds_all: list[int] = []
        labels_all: list[int] = []
        with torch.no_grad():
            for batch in loader:
                labels = batch["labels"].to(device)
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                total_loss += float(loss_fn_eval(out.logits, labels).item())
                preds_all.extend(torch.argmax(out.logits, dim=-1).cpu().tolist())
                labels_all.extend(labels.cpu().tolist())
        m = compute_relation_metrics(np.array(preds_all), np.array(labels_all), label_list=LABELS)
        m["loss"] = round(total_loss / max(1, len(loader)), 4)
        return m

    best_dir = output_dir / "best_model"
    best_dir.mkdir(parents=True, exist_ok=True)
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            labels = batch["labels"].to(device)
            sw = batch["sample_weights"].to(device)
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            per_item = loss_fn_per_sample(out.logits, labels)
            loss = (per_item * sw).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        train_loss = round(running_loss / max(1, len(train_loader)), 4)
        val_m = _eval(val_loader)
        val_f1 = float(val_m["macro_f1"])
        val_loss = float(val_m["loss"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_f1": val_f1,
                "val_accuracy": val_m["accuracy"],
            }
        )
        print(f"[{name}] Epoch {epoch:2d}/{epochs} train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_macro_f1={val_f1:.4f} val_acc={val_m['accuracy']:.4f}")
        if val_f1 > best_val_f1 or (val_f1 == best_val_f1 and val_loss < best_val_loss):
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = epoch
            model.save_pretrained(str(best_dir))
            tokenizer.save_pretrained(str(best_dir))

    # Reload best checkpoint and evaluate on val & test
    best_model = AutoModelForSequenceClassification.from_pretrained(str(best_dir)).to(device)
    model = best_model
    best_val_m = _eval(val_loader)
    test_m = _eval(test_loader)

    summary = {
        "candidate": name,
        "model_name": "distilbert-base-uncased",
        "device": str(device),
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "seed": seed,
            "class_weight_mode": "sqrt_balanced",
            "class_weights": [round(float(x), 4) for x in weight_vec],
            "batch002_sample_weight": batch002_weight,
            "label_list": LABELS,
        },
        "best_epoch": best_epoch,
        "history": history,
        "best_validation_metrics": best_val_m,
        "test_metrics": test_m,
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    train_rows, val_rows, test_rows = prepare_v3_dataset()
    train_candidate(
        name="v3_cand_a_weight1",
        output_dir=ROOT / "models/relation_distilbert_v3_cand_a",
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        batch002_weight=1.0,
    )
    train_candidate(
        name="v3_cand_b_weight4",
        output_dir=ROOT / "models/relation_distilbert_v3_cand_b",
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        batch002_weight=4.0,
    )


if __name__ == "__main__":
    main()
