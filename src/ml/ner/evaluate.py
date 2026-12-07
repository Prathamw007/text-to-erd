"""Span-level (entity and attribute) BIO evaluation for Model 1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .label_alignment import ID2LABEL, IGNORE_INDEX


def decode_bio_spans(tags: list[str]) -> set[tuple[int, int, str]]:
    """Decode a sequence of BIO tags into (start_idx, end_idx_exclusive, entity_type) spans."""
    spans: set[tuple[int, int, str]] = set()
    cur_start: int | None = None
    cur_type: str | None = None

    for idx, tag in enumerate(tags):
        if tag == "O" or "-" not in tag:
            if cur_start is not None and cur_type is not None:
                spans.add((cur_start, idx, cur_type))
                cur_start, cur_type = None, None
            continue

        prefix, ent_type = tag.split("-", 1)
        if prefix == "B":
            if cur_start is not None and cur_type is not None:
                spans.add((cur_start, idx, cur_type))
            cur_start, cur_type = idx, ent_type
        elif prefix == "I":
            if cur_type != ent_type:
                if cur_start is not None and cur_type is not None:
                    spans.add((cur_start, idx, cur_type))
                cur_start, cur_type = idx, ent_type
        else:
            if cur_start is not None and cur_type is not None:
                spans.add((cur_start, idx, cur_type))
                cur_start, cur_type = None, None

    if cur_start is not None and cur_type is not None:
        spans.add((cur_start, len(tags), cur_type))
    return spans


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def compute_ner_metrics(
    predictions: np.ndarray, label_ids: np.ndarray
) -> dict[str, object]:
    """Compute span-level P/R/F1 (overall, ENTITY, ATTR) and non-ignored token accuracy."""
    pred_arr = np.asarray(predictions)
    if pred_arr.ndim == 3:
        pred_ids = np.argmax(pred_arr, axis=-1)
    else:
        pred_ids = pred_arr

    labels_arr = np.asarray(label_ids)

    total_tokens = 0
    correct_tokens = 0
    counts: dict[str, dict[str, int]] = {
        "ENTITY": {"tp": 0, "fp": 0, "fn": 0},
        "ATTR": {"tp": 0, "fp": 0, "fn": 0},
    }

    for pred_seq, label_seq in zip(pred_ids, labels_arr):
        true_tags: list[str] = []
        pred_tags: list[str] = []
        for p_id, l_id in zip(pred_seq.tolist(), label_seq.tolist()):
            if l_id == IGNORE_INDEX:
                continue
            total_tokens += 1
            if p_id == l_id:
                correct_tokens += 1
            true_tags.append(ID2LABEL[int(l_id)])
            pred_tags.append(ID2LABEL[int(p_id)])

        true_spans = decode_bio_spans(true_tags)
        pred_spans = decode_bio_spans(pred_tags)

        for ent_type in ("ENTITY", "ATTR"):
            t_set = {s for s in true_spans if s[2] == ent_type}
            p_set = {s for s in pred_spans if s[2] == ent_type}
            counts[ent_type]["tp"] += len(t_set & p_set)
            counts[ent_type]["fp"] += len(p_set - t_set)
            counts[ent_type]["fn"] += len(t_set - p_set)

    overall_tp = counts["ENTITY"]["tp"] + counts["ATTR"]["tp"]
    overall_fp = counts["ENTITY"]["fp"] + counts["ATTR"]["fp"]
    overall_fn = counts["ENTITY"]["fn"] + counts["ATTR"]["fn"]

    overall = _prf(overall_tp, overall_fp, overall_fn)
    return {
        "precision": overall["precision"],
        "recall": overall["recall"],
        "f1": overall["f1"],
        "token_accuracy": round(correct_tokens / total_tokens, 4) if total_tokens else 0.0,
        "overall": overall,
        "ENTITY": _prf(**counts["ENTITY"]),
        "ATTR": _prf(**counts["ATTR"]),
    }


def evaluate_saved_model(
    model_dir: Path,
    split_path: Path,
    allow_draft_smoke_test: bool = False,
) -> dict[str, object]:
    """Load a saved DistilBERT token-classification checkpoint and evaluate on a split."""
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification

    records = [
        json.loads(line)
        for line in split_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    has_drafts = any(
        r.get("provenance", {}).get("annotation_status") != "human_verified"
        for r in records
    )
    if has_drafts and not allow_draft_smoke_test:
        raise ValueError(
            f"{split_path} contains draft_unverified records. "
            "Pass --allow-draft-smoke-test to evaluate in experimental mode."
        )

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForTokenClassification.from_pretrained(str(model_dir))
    model.eval()

    collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
    features = [
        {
            "input_ids": r["input_ids"],
            "attention_mask": r["attention_mask"],
            "labels": r["labels"],
        }
        for r in records
    ]
    batch = collator(features)

    with torch.no_grad():
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )

    metrics = compute_ner_metrics(
        outputs.logits.cpu().numpy(), batch["labels"].cpu().numpy()
    )
    metrics["loss"] = round(float(outputs.loss.item()), 4)
    metrics["num_documents"] = len(records)
    metrics["experimental_draft_smoke_test"] = has_drafts
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved DistilBERT NER model.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--split-path", type=Path, required=True)
    parser.add_argument("--allow-draft-smoke-test", action="store_true")
    args = parser.parse_args()

    result = evaluate_saved_model(
        model_dir=args.model_dir,
        split_path=args.split_path,
        allow_draft_smoke_test=args.allow_draft_smoke_test,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
