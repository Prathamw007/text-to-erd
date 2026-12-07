"""DistilBERT BIO token-classification fine-tuning pipeline for Model 1."""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np

from .evaluate import compute_ner_metrics
from .label_alignment import ID2LABEL, LABEL2ID, LABEL_LIST

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path("data/processed/ner")
DEFAULT_OUTPUT_DIR = Path("models/ner_distilbert_smoke")


def load_processed_split(path: Path) -> list[dict]:
    """Load a processed BIO JSONL split."""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def check_draft_guard(
    records: list[dict], allow_draft_smoke_test: bool
) -> bool:
    """Enforce explicit opt-in before training on draft_unverified records."""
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
            "EXPERIMENTAL DRAFT SMOKE-TEST TRAINING: records are 'draft_unverified'. "
            "Do NOT report metrics as production-quality performance."
        )
    return has_drafts


def train_ner_model(
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    model_name: str = "distilbert-base-uncased",
    epochs: int = 8,
    batch_size: int = 8,
    learning_rate: float = 5e-5,
    weight_decay: float = 0.01,
    seed: int = 42,
    allow_draft_smoke_test: bool = False,
) -> dict[str, object]:
    """Fine-tune DistilBERT for 5-class BIO token classification and save best checkpoint."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        DataCollatorForTokenClassification,
        get_linear_schedule_with_warmup,
    )

    train_records = load_processed_split(data_dir / "train.jsonl")
    val_records = load_processed_split(data_dir / "validation.jsonl")
    test_records = load_processed_split(data_dir / "test.jsonl")

    has_drafts = check_draft_guard(
        train_records + val_records + test_records,
        allow_draft_smoke_test=allow_draft_smoke_test,
    )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    class _BIODataset(Dataset):
        def __init__(self, rows: list[dict]) -> None:
            self.rows = [
                {
                    "input_ids": r["input_ids"],
                    "attention_mask": r["attention_mask"],
                    "labels": r["labels"],
                }
                for r in rows
            ]

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> dict:
            return self.rows[idx]

    collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
    train_loader = DataLoader(
        _BIODataset(train_records), batch_size=batch_size, shuffle=True, collate_fn=collator
    )
    val_loader = DataLoader(
        _BIODataset(val_records), batch_size=batch_size, shuffle=False, collate_fn=collator
    )
    test_loader = DataLoader(
        _BIODataset(test_records), batch_size=batch_size, shuffle=False, collate_fn=collator
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps
    )

    def _eval_loader(loader: DataLoader) -> dict[str, object]:
        model.eval()
        total_loss = 0.0
        all_preds: list[np.ndarray] = []
        all_labels: list[np.ndarray] = []
        with torch.no_grad():
            for batch in loader:
                batch_dev = {k: v.to(device) for k, v in batch.items()}
                out = model(**batch_dev)
                total_loss += float(out.loss.item())
                pred_ids = torch.argmax(out.logits, dim=-1).cpu().numpy()
                lbl_ids = batch_dev["labels"].cpu().numpy()
                for p_row, l_row in zip(pred_ids, lbl_ids):
                    all_preds.append(p_row)
                    all_labels.append(l_row)

        # Pad ragged sequences only per-batch; compute_ner_metrics iterates row by row
        metrics = compute_ner_metrics(
            np.array(all_preds, dtype=object), np.array(all_labels, dtype=object)
        )
        metrics["loss"] = round(total_loss / max(1, len(loader)), 4)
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
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch_dev)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(out.loss.item())

        train_loss = round(running_loss / max(1, len(train_loader)), 4)
        val_metrics = _eval_loader(val_loader)
        val_f1 = float(val_metrics["f1"])
        val_loss = float(val_metrics["loss"])

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_f1,
            "val_entity": val_metrics["ENTITY"],
            "val_attr": val_metrics["ATTR"],
            "val_token_accuracy": val_metrics["token_accuracy"],
        }
        history.append(epoch_record)
        logger.info(
            "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_F1=%.4f (P=%.4f, R=%.4f)",
            epoch,
            epochs,
            train_loss,
            val_loss,
            val_f1,
            val_metrics["precision"],
            val_metrics["recall"],
        )

        if val_f1 > best_val_f1 or (val_f1 == best_val_f1 and val_loss < best_val_loss):
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = epoch
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

    # Load best checkpoint for final validation & test evaluation
    best_model = AutoModelForTokenClassification.from_pretrained(best_dir).to(device)
    model = best_model
    final_val = _eval_loader(val_loader)
    final_test = _eval_loader(test_loader)

    summary = {
        "model_name": model_name,
        "device": str(device),
        "experimental_draft_smoke_test": has_drafts,
        "warning": (
            "Experimental smoke-test trained on draft_unverified synthetic records. "
            "Not production-quality performance."
            if has_drafts
            else "Trained on human_verified records."
        ),
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "seed": seed,
            "label_list": LABEL_LIST,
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
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT BIO NER model.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow-draft-smoke-test",
        action="store_true",
        help="Explicitly allow training on draft_unverified records.",
    )
    args = parser.parse_args()

    summary = train_ner_model(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        allow_draft_smoke_test=args.allow_draft_smoke_test,
    )
    print(json.dumps({"best_epoch": summary["best_epoch"], "best_validation_metrics": summary["best_validation_metrics"], "test_metrics": summary["test_metrics"]}, indent=2))


if __name__ == "__main__":
    main()
