"""Train separate semantic candidate checkpoints for Model 1 (NER) and Model 2 (Relation).

Outputs ONLY to new experimental directories:
  - models/ner_distilbert_semantic_v1/
  - models/relation_distilbert_semantic_v1/

Never modifies or promotes existing smoke/v2/v3/ONNX checkpoints.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ml.ner.train import train_ner_model
from src.ml.relation_transformer.prepare_v2 import REL_V2_LABEL_LIST
from src.ml.relation_transformer.train import train_relation_model

NER_DATA_DIR = Path("data/processed/semantic_ner_v1")
NER_OUT_DIR = Path("models/ner_distilbert_semantic_v1")

REL_DATA_DIR = Path("data/processed/semantic_relation_v1")
REL_OUT_DIR = Path("models/relation_distilbert_semantic_v1")


def main() -> None:
    print("Training candidate Model 1: ner_distilbert_semantic_v1...")
    ner_summary = train_ner_model(
        data_dir=NER_DATA_DIR,
        output_dir=NER_OUT_DIR,
        model_name="distilbert-base-uncased",
        epochs=12,
        batch_size=8,
        learning_rate=5e-5,
        weight_decay=0.01,
        seed=42,
        allow_draft_smoke_test=True,
    )
    print("Model 1 training complete:", json.dumps(ner_summary.get("test_metrics", {}), indent=2))

    print("Training candidate Model 2: relation_distilbert_semantic_v1...")
    rel_summary = train_relation_model(
        data_dir=REL_DATA_DIR,
        output_dir=REL_OUT_DIR,
        model_name="distilbert-base-uncased",
        epochs=8,
        batch_size=16,
        learning_rate=3e-5,
        weight_decay=0.01,
        seed=42,
        allow_draft_smoke_test=True,
        class_weight_mode="sqrt_balanced",
        label_list=REL_V2_LABEL_LIST,
    )
    print("Model 2 training complete:", json.dumps(rel_summary.get("test_metrics", {}), indent=2))


if __name__ == "__main__":
    main()
