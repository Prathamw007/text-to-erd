"""Train controlled semantic_v2 candidate checkpoints for Model 1 (NER) and Model 2 (Relation).

Outputs ONLY to isolated experimental directories:
  - models/ner_distilbert_semantic_v2/
  - models/relation_distilbert_semantic_v2/

Uses provenance-weighted loss for Model 2 (batch002_weight=2.5 via train_candidate)
so human-reviewed Batch 002 supervision is preserved alongside v3_clean and semantic_v2
hard-negative contrastive pairs.

Never modifies or promotes existing smoke/v2/v3/semantic_v1/ONNX checkpoints.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_relation_v3_experiment import train_candidate
from src.ml.ner.train import train_ner_model

NER_V2_DATA_DIR = Path("data/processed/semantic_ner_v2")
NER_V2_OUT_DIR = Path("models/ner_distilbert_semantic_v2")

REL_V2_DATA_DIR = Path("data/processed/semantic_relation_v2")
REL_V2_OUT_DIR = Path("models/relation_distilbert_semantic_v2")


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    print("Training candidate Model 1: ner_distilbert_semantic_v2...")
    ner_summary = train_ner_model(
        data_dir=NER_V2_DATA_DIR,
        output_dir=NER_V2_OUT_DIR,
        model_name="distilbert-base-uncased",
        epochs=12,
        batch_size=8,
        learning_rate=5e-5,
        weight_decay=0.01,
        seed=42,
        allow_draft_smoke_test=True,
    )
    print("Model 1 semantic_v2 complete:", json.dumps(ner_summary.get("test_metrics", {}), indent=2))

    print("Training candidate Model 2: relation_distilbert_semantic_v2 (batch002_weight=2.5)...")
    rel_train = _load_jsonl(REL_V2_DATA_DIR / "train.jsonl")
    rel_val = _load_jsonl(REL_V2_DATA_DIR / "validation.jsonl")
    rel_test = _load_jsonl(REL_V2_DATA_DIR / "test.jsonl")

    rel_summary = train_candidate(
        name="relation_distilbert_semantic_v2",
        output_dir=REL_V2_OUT_DIR,
        train_rows=rel_train,
        val_rows=rel_val,
        test_rows=rel_test,
        batch002_weight=2.5,
        epochs=10,
        batch_size=16,
        learning_rate=5e-5,
        weight_decay=0.01,
        seed=42,
    )
    print("Model 2 semantic_v2 complete:", json.dumps(rel_summary.get("test_metrics", {}), indent=2))


if __name__ == "__main__":
    main()
