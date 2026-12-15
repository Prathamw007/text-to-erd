#!/usr/bin/env python3
"""Export Stage 2 Champion Factored Model 2 to ONNX and validate PyTorch vs ONNX parity.

Source checkpoint:
  models/exp_relation_factored_stage2_dir_only/best_model/

Output directory:
  models/onnx/relation_factored_stage2/

Exports a single self-contained ONNX opset-17 model with:
  Inputs:
    - input_ids:      int64[batch_size, sequence_length]
    - attention_mask: int64[batch_size, sequence_length]
  Outputs:
    - exist_logits:   float32[batch_size, 2]
    - dir_12_logits:  float32[batch_size, 3]
    - dir_21_logits:  float32[batch_size, 3]
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from transformers import AutoTokenizer, DistilBertConfig, DistilBertModel

from src.ml.relation_transformer.factored_model import (
    DIR_LABELS,
    EXIST_LABELS,
    DistilBertFactoredRelation,
    decode_factored_logits,
)

SRC_DIR = ROOT / "models" / "exp_relation_factored_stage2_dir_only" / "best_model"
OUT_DIR = ROOT / "models" / "onnx" / "relation_factored_stage2"
OPSET_VERSION = 17


class _FactoredOnnxWrapper(nn.Module):
    """Pure-tensor wrapper around DistilBertFactoredRelation for clean ONNX tracing.

    Reproduces `[CLS] ⊕ mean([E1]) ⊕ mean([E2])` pooling and the three linear heads
    without data-dependent Python `.item()` control flow. Input marker-span validity
    is enforced deterministically in NumPy before invoking ONNX Runtime.
    """

    def __init__(self, model: DistilBertFactoredRelation) -> None:
        super().__init__()
        self.encoder = model.encoder
        self.e1_open_id = int(model.e1_open_id)
        self.e1_close_id = int(model.e1_close_id)
        self.e2_open_id = int(model.e2_open_id)
        self.e2_close_id = int(model.e2_close_id)
        self.exist_head = model.exist_head
        self.dir_12_head = model.dir_12_head
        self.dir_21_head = model.dir_21_head

    def _pool_span(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        open_id: int,
        close_id: int,
    ) -> torch.Tensor:
        active = attention_mask.to(dtype=torch.bool)
        open_pos = ((input_ids == open_id) & active).to(torch.int64).argmax(dim=1)
        close_pos = ((input_ids == close_id) & active).to(torch.int64).argmax(dim=1)

        seq_len = hidden_states.shape[1]
        positions = torch.arange(seq_len, device=hidden_states.device, dtype=torch.int64).unsqueeze(0)
        span_mask = (
            (positions > open_pos.unsqueeze(1))
            & (positions < close_pos.unsqueeze(1))
            & active
        )
        span_counts = span_mask.sum(dim=1, keepdim=True).to(hidden_states.dtype).clamp(min=1.0)
        weighted = hidden_states * span_mask.unsqueeze(-1).to(hidden_states.dtype)
        return weighted.sum(dim=1) / span_counts

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        cls_repr = hidden[:, 0, :]
        e1_repr = self._pool_span(hidden, input_ids, attention_mask, self.e1_open_id, self.e1_close_id)
        e2_repr = self._pool_span(hidden, input_ids, attention_mask, self.e2_open_id, self.e2_close_id)
        fused = torch.cat([cls_repr, e1_repr, e2_repr], dim=-1)
        return (
            self.exist_head(fused),
            self.dir_12_head(fused),
            self.dir_21_head(fused),
        )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_factored_onnx(
    src_dir: Path = SRC_DIR,
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    if not (src_dir / "factored_model.pt").exists() or not (src_dir / "factored_config.json").exists():
        raise FileNotFoundError(f"Incomplete factored checkpoint at {src_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy config + factored_config + tokenizer files
    shutil.copy2(src_dir / "config.json", out_dir / "config.json")
    shutil.copy2(src_dir / "factored_config.json", out_dir / "factored_config.json")
    tokenizer = AutoTokenizer.from_pretrained(str(src_dir), local_files_only=True)
    tokenizer.save_pretrained(str(out_dir))

    # Load model with eager attention for clean ONNX opset 17 tracing
    meta = json.loads((src_dir / "factored_config.json").read_text(encoding="utf-8"))
    enc_cfg = DistilBertConfig.from_pretrained(str(src_dir), local_files_only=True)
    enc_cfg._attn_implementation = "eager"
    encoder = DistilBertModel(enc_cfg)
    pt_model = DistilBertFactoredRelation(
        encoder,
        e1_open_id=meta["e1_open_id"],
        e1_close_id=meta["e1_close_id"],
        e2_open_id=meta["e2_open_id"],
        e2_close_id=meta["e2_close_id"],
        dropout=meta.get("dropout", 0.2),
    )
    state = torch.load(src_dir / "factored_model.pt", map_location="cpu", weights_only=True)
    pt_model.load_state_dict(state)
    pt_model.eval()

    wrapper = _FactoredOnnxWrapper(pt_model)
    wrapper.eval()

    sample_texts = [
        "Each [E1]department[/E1] employs multiple [E2]professors[/E2].",
        "A [E1]student[/E1] enrolls in many [E2]courses[/E2], and each course has many students.",
    ]
    enc = tokenizer(
        sample_texts,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]

    onnx_path = out_dir / "model.onnx"
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (input_ids, attention_mask),
            str(onnx_path),
            export_params=True,
            opset_version=OPSET_VERSION,
            do_constant_folding=True,
            input_names=["input_ids", "attention_mask"],
            output_names=["exist_logits", "dir_12_logits", "dir_21_logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "exist_logits": {0: "batch_size"},
                "dir_12_logits": {0: "batch_size"},
                "dir_21_logits": {0: "batch_size"},
            },
            dynamo=False,
        )

    # Verify ONNX graph integrity
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # Quick smoke parity on sample batch
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    ort_sess = ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    with torch.no_grad():
        pt_out = pt_model(input_ids=input_ids, attention_mask=attention_mask)
    ort_outs = ort_sess.run(
        ["exist_logits", "dir_12_logits", "dir_21_logits"],
        {
            "input_ids": input_ids.numpy().astype(np.int64),
            "attention_mask": attention_mask.numpy().astype(np.int64),
        },
    )
    smoke_diffs = {
        "exist_max_abs_diff": float(np.max(np.abs(pt_out.exist_logits.numpy() - ort_outs[0]))),
        "dir_12_max_abs_diff": float(np.max(np.abs(pt_out.dir_12_logits.numpy() - ort_outs[1]))),
        "dir_21_max_abs_diff": float(np.max(np.abs(pt_out.dir_21_logits.numpy() - ort_outs[2]))),
    }

    # Check exact parity on decode_factored_logits
    pt_dec = decode_factored_logits(pt_out.exist_logits, pt_out.dir_12_logits, pt_out.dir_21_logits)
    ort_dec = decode_factored_logits(
        torch.from_numpy(ort_outs[0]),
        torch.from_numpy(ort_outs[1]),
        torch.from_numpy(ort_outs[2]),
    )
    assert [d["mapped_six_class"] for d in pt_dec] == [d["mapped_six_class"] for d in ort_dec]

    metadata = {
        "model_role": "relation_factored",
        "architecture": "DistilBertFactoredRelation",
        "source_checkpoint": str(src_dir.relative_to(ROOT)),
        "onnx_path": str(onnx_path.relative_to(ROOT)),
        "onnx_sha256": _sha256(onnx_path),
        "onnx_size_bytes": onnx_path.stat().st_size,
        "opset_version": OPSET_VERSION,
        "torch_version": torch.__version__,
        "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__,
        "vocab_size": len(tokenizer),
        "marker_ids": {
            "e1_open_id": meta["e1_open_id"],
            "e1_close_id": meta["e1_close_id"],
            "e2_open_id": meta["e2_open_id"],
            "e2_close_id": meta["e2_close_id"],
        },
        "inputs": {
            "input_ids": {"dtype": "int64", "shape": ["batch_size", "sequence_length"]},
            "attention_mask": {"dtype": "int64", "shape": ["batch_size", "sequence_length"]},
        },
        "outputs": {
            "exist_logits": {"dtype": "float32", "shape": ["batch_size", len(EXIST_LABELS)]},
            "dir_12_logits": {"dtype": "float32", "shape": ["batch_size", len(DIR_LABELS)]},
            "dir_21_logits": {"dtype": "float32", "shape": ["batch_size", len(DIR_LABELS)]},
        },
        "smoke_parity": smoke_diffs,
    }
    (out_dir / "onnx_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


if __name__ == "__main__":
    info = export_factored_onnx()
    print(json.dumps(info, indent=2))
