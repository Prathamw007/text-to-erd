"""DistilBERT 5-class Relation & Cardinality fine-tuning pipeline for Model 2."""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np

from .data_preparation import (
    ENTITY_MARKER_TOKENS,
    REL_ID2LABEL,
    REL_LABEL2ID,
    REL_LABEL_LIST,
)
from .evaluate import compute_relation_metrics

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path("data/processed/relation_transformer")
DEFAULT_OUTPUT_DIR = Path("models/relation_distilbert_smoke")


def load_relation_split(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def check_relation_draft_guard(records: list[dict], allow_draft_smoke_test: bool) -> bool:
    has_drafts = any(
        r.get("provenance", {}).get("annotation_status") != "human_verified"
        or r.get("experimental_draft_smoke_test", False)
        for r in records
    )
    if has_drafts and not allow_draft_smoke_test:
        raise ValueError(
            "Dataset contains 'draft_unverified' records. "
            "Pass --allow-draft-smoke-test to run experimental smoke-test training."
        )
    if has_drafts:
        logger.warning(
            "EXPERIMENTAL DRAFT SMOKE-TEST TRAINING (Model 2): records are 'draft_unverified'. "
            "Do NOT report metrics as production-quality performance."
        )
    return has_drafts


def train_relation_model(
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    model_name: str = "distilbert-base-uncased",
    epochs: int = 10,
    batch_size: int = 16,
    learning_rate: float = 5e-5,
    weight_decay: float = 0.01,
    seed: int = 42,
    allow_draft_smoke_test: bool = False,
    class_weight_mode: str = "balanced",
    label_list: list[str] | None = None,
) -> dict[str, object]:
    """Fine-tune DistilBERT for multi-class relation & cardinality classification."""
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

    meta_path = data_dir / "dataset_metadata.json"
    if label_list is not None:
        active_labels = list(label_list)
    elif meta_path.exists():
        meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
        active_labels = list(meta_obj.get("label_list", REL_LABEL_LIST))
    else:
        active_labels = list(REL_LABEL_LIST)

    active_label2id = {lbl: i for i, lbl in enumerate(active_labels)}
    active_id2label = {i: lbl for i, lbl in enumerate(active_labels)}

    train_rows = load_relation_split(data_dir / "train.jsonl")
    val_rows = load_relation_split(data_dir / "validation.jsonl")
    test_rows = load_relation_split(data_dir / "test.jsonl")

    has_drafts = check_relation_draft_guard(
        train_rows + val_rows + test_rows,
        allow_draft_smoke_test=allow_draft_smoke_test,
    )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.add_special_tokens({"additional_special_tokens": ENTITY_MARKER_TOKENS})

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(active_labels),
        id2label=active_id2label,
        label2id=active_label2id,
    )
    model.resize_token_embeddings(len(tokenizer))
    model = model.to(device)

    train_labels = np.array([r["label"] for r in train_rows])
    present_classes = np.unique(train_labels)
    raw_weights = compute_class_weight(
        class_weight="balanced", classes=present_classes, y=train_labels
    )
    weight_vec = np.ones(len(active_labels), dtype=np.float32)
    for cls_id, w in zip(present_classes, raw_weights):
        val = float(w) ** 0.5 if class_weight_mode == "sqrt_balanced" else float(w)
        weight_vec[int(cls_id)] = min(val, 5.0)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weight_vec, device=device))

    class _RelDataset(Dataset):
        def __init__(self, rows: list[dict]) -> None:
            self.rows = [
                {
                    "input_ids": r["input_ids"],
                    "attention_mask": r["attention_mask"],
                    "labels": r["label"],
                }
                for r in rows
            ]

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> dict:
            return self.rows[idx]

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_loader = DataLoader(
        _RelDataset(train_rows), batch_size=batch_size, shuffle=True, collate_fn=collator
    )
    val_loader = DataLoader(
        _RelDataset(val_rows), batch_size=batch_size, shuffle=False, collate_fn=collator
    )
    test_loader = DataLoader(
        _RelDataset(test_rows), batch_size=batch_size, shuffle=False, collate_fn=collator
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps
    )

    def _eval_loader(loader: DataLoader, collect_probs: bool = False) -> dict[str, object]:
        model.eval()
        total_loss = 0.0
        preds_all: list[int] = []
        labels_all: list[int] = []
        probs_all: list[float] = []
        with torch.no_grad():
            for batch in loader:
                labels = batch["labels"].to(device)
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                loss = loss_fn(out.logits, labels)
                total_loss += float(loss.item())
                probs = torch.softmax(out.logits, dim=-1).cpu()
                pred_ids = torch.argmax(probs, dim=-1)
                preds_all.extend(pred_ids.tolist())
                labels_all.extend(labels.cpu().tolist())
                if collect_probs:
                    max_p = probs[torch.arange(len(pred_ids)), pred_ids].tolist()
                    probs_all.extend(max_p)
        metrics = compute_relation_metrics(
            np.array(preds_all), np.array(labels_all), label_list=active_labels
        )
        metrics["loss"] = round(total_loss / max(1, len(loader)), 4)
        if collect_probs:
            sweep = []
            for thresh in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
                kept = [
                    (p, l)
                    for p, l, conf in zip(preds_all, labels_all, probs_all)
                    if conf >= thresh
                ]
                correct_k = sum(1 for p, l in kept if p == l)
                sweep.append(
                    {
                        "threshold": thresh,
                        "kept": len(kept),
                        "total": len(labels_all),
                        "coverage": round(len(kept) / max(1, len(labels_all)), 4),
                        "precision_on_kept": round(correct_k / len(kept), 4) if kept else 0.0,
                    }
                )
            metrics["threshold_sweep"] = sweep
        return metrics

    best_dir = output_dir / "best_model"
    best_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, object]] = []
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            labels = batch["labels"].to(device)
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            loss = loss_fn(out.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        train_loss = round(running_loss / max(1, len(train_loader)), 4)
        val_metrics = _eval_loader(val_loader)
        val_f1 = float(val_metrics["macro_f1"])
        val_loss = float(val_metrics["loss"])

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_f1": val_f1,
                "val_accuracy": val_metrics["accuracy"],
            }
        )
        logger.info(
            "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_macro_F1=%.4f | val_acc=%.4f",
            epoch,
            epochs,
            train_loss,
            val_loss,
            val_f1,
            val_metrics["accuracy"],
        )

        if val_f1 > best_val_f1 or (val_f1 == best_val_f1 and val_loss < best_val_loss):
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = epoch
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

    model = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
    final_val = _eval_loader(val_loader, collect_probs=True)
    final_test = _eval_loader(test_loader, collect_probs=False)

    summary = {
        "model_name": model_name,
        "device": str(device),
        "experimental_draft_smoke_test": has_drafts,
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "seed": seed,
            "class_weight_mode": class_weight_mode,
            "label_list": active_labels,
            "class_weights": [round(float(w), 4) for w in weight_vec],
        },
        "best_epoch": best_epoch,
        "history": history,
        "best_validation_metrics": final_val,
        "test_metrics": final_test,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT relation & cardinality model.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--class-weight-mode", type=str, default="balanced", choices=["balanced", "sqrt_balanced"])
    parser.add_argument("--allow-draft-smoke-test", action="store_true")
    args = parser.parse_args()

    summary = train_relation_model(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        class_weight_mode=args.class_weight_mode,
        allow_draft_smoke_test=args.allow_draft_smoke_test,
    )
    print(json.dumps({"best_epoch": summary["best_epoch"], "best_validation_metrics": summary["best_validation_metrics"], "test_metrics": summary["test_metrics"]}, indent=2))


if __name__ == "__main__":
    main()
