#!/usr/bin/env python3
"""Export P3A.2 seed-13 Champion Model 1 (NER) to ONNX.

Source checkpoint:
  models/exp_ner_p3a2_v1/seed_13/best_model/

Output directory:
  models/onnx/ner_p3a2/

Uses the exact same ONNX opset-17 eager-attention contract as
`scripts/export_onnx_models.py`:
  Inputs:
    - input_ids:      int64[batch_size, sequence_length]
    - attention_mask: int64[batch_size, sequence_length]
  Outputs:
    - logits:         float32[batch_size, sequence_length, 5]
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import AutoModelForTokenClassification

from scripts.export_onnx_models import _export_single_model

SRC_DIR = ROOT / "models" / "exp_ner_p3a2_v1" / "seed_13" / "best_model"
OUT_DIR = ROOT / "models" / "onnx" / "ner_p3a2"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_ner_p3a2_onnx(
    src_dir: Path = SRC_DIR,
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    if not src_dir.exists() or not (src_dir / "config.json").exists():
        raise FileNotFoundError(f"P3A.2 NER checkpoint not found or incomplete at {src_dir}")

    meta = _export_single_model(
        src_dir=src_dir,
        out_dir=out_dir,
        model_cls=AutoModelForTokenClassification,
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size", 1: "sequence_length"},
        },
        sample_text=(
            "A university has multiple departments, and each department offers "
            "many courses with a unique course code and title."
        ),
        model_role="ner_p3a2_seed13",
    )
    onnx_path = out_dir / "model.onnx"
    meta["source_checkpoint"] = str(src_dir.relative_to(ROOT))
    meta["onnx_path"] = str(onnx_path.relative_to(ROOT))
    meta["onnx_sha256"] = _sha256(onnx_path)
    meta["onnx_size_bytes"] = onnx_path.stat().st_size
    (out_dir / "export_metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return meta


if __name__ == "__main__":
    info = export_ner_p3a2_onnx()
    print(json.dumps(info, indent=2))
