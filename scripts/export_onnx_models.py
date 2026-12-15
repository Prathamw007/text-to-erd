"""Export production Model 1 (NER) and Model 2 (Relation v2) checkpoints to ONNX."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import onnx
import onnxruntime as ort
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

NER_SRC_DIR = Path("models/ner_distilbert_smoke/best_model")
NER_OUT_DIR = Path("models/onnx/ner_smoke")

REL_SRC_DIR = Path("models/relation_distilbert_v2/best_model")
REL_OUT_DIR = Path("models/onnx/relation_v2")

OPSET_VERSION = 17


class _LogitsWrapper(torch.nn.Module):
    """Wrap Hugging Face model forward so ONNX exports a clean logits tensor."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def _copy_config_and_tokenizer(src_dir: Path, out_dir: Path) -> AutoTokenizer:
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_dir / "config.json", out_dir / "config.json")
    tokenizer = AutoTokenizer.from_pretrained(src_dir)
    tokenizer.save_pretrained(out_dir)
    return tokenizer


def _export_single_model(
    *,
    src_dir: Path,
    out_dir: Path,
    model_cls,
    dynamic_axes: dict[str, dict[int, str]],
    sample_text: str,
    model_role: str,
) -> dict:
    tokenizer = _copy_config_and_tokenizer(src_dir, out_dir)
    hf_model = model_cls.from_pretrained(src_dir, attn_implementation="eager")
    hf_model.eval()
    wrapper = _LogitsWrapper(hf_model)
    wrapper.eval()

    enc = tokenizer(
        [sample_text, sample_text + " Extra context."],
        padding=True,
        truncation=True,
        max_length=128,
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
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    extra_tokens = list(getattr(tokenizer, "added_tokens_encoder", {}).keys())
    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    metadata = {
        "model_role": model_role,
        "source_checkpoint": str(src_dir),
        "onnx_path": str(onnx_path),
        "opset_version": OPSET_VERSION,
        "torch_version": torch.__version__,
        "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__,
        "architectures": config.get("architectures", []),
        "id2label": config.get("id2label", {}),
        "label2id": config.get("label2id", {}),
        "vocab_size": len(tokenizer),
        "special_tokens_map": tokenizer.special_tokens_map,
        "added_tokens_ids": {
            tok: tokenizer.convert_tokens_to_ids(tok) for tok in extra_tokens
        },
        "inputs": {
            "input_ids": {"dtype": "int64", "shape": ["batch_size", "sequence_length"]},
            "attention_mask": {
                "dtype": "int64",
                "shape": ["batch_size", "sequence_length"],
            },
        },
        "outputs": {
            "logits": {
                "dtype": "float32",
                "shape": (
                    ["batch_size", "sequence_length", len(config.get("id2label", {}))]
                    if "TokenClassification" in "".join(config.get("architectures", []))
                    else ["batch_size", len(config.get("id2label", {}))]
                ),
            }
        },
    }
    (out_dir / "export_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def main() -> None:
    ner_meta = _export_single_model(
        src_dir=NER_SRC_DIR,
        out_dir=NER_OUT_DIR,
        model_cls=AutoModelForTokenClassification,
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size", 1: "sequence_length"},
        },
        sample_text="Each department offers multiple courses with a course code.",
        model_role="model1_ner",
    )
    rel_meta = _export_single_model(
        src_dir=REL_SRC_DIR,
        out_dir=REL_OUT_DIR,
        model_cls=AutoModelForSequenceClassification,
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"},
        },
        sample_text="Each [E1] department [/E1] offers multiple [E2] courses [/E2].",
        model_role="model2_relation_v2",
    )
    print(json.dumps({"ner": ner_meta, "relation_v2": rel_meta}, indent=2))


if __name__ == "__main__":
    main()
