# ONNX Export and PyTorch Parity Validation Report

## 1. Summary & Readiness Verdict

Both active production checkpoints—**Model 1 (`ner_distilbert_smoke`)** and **Model 2 (`relation_distilbert_v2`)**—were exported to ONNX (opset `17`) and validated against PyTorch on CPU (`CPUExecutionProvider`).

- **Model 1 (`models/onnx/ner_smoke/`):** Ready for ONNX Runtime integration from an execution-parity perspective (`max_abs_logit_diff <= 1.431e-05`, `100%` token-level and span-level parity). *Note: This checkpoint is `ner_distilbert_smoke`; ONNX conversion validates numerical/functional parity with PyTorch, not NER training quality.*
- **Model 2 (`models/onnx/relation_v2/`):** Ready for ONNX Runtime integration (`max_abs_logit_diff <= 4.05e-06`, `100%` 6-class, marker-token, Strategy E, and `0.55`-threshold parity).

Production inference (`src/inference/pipeline.py`) remains on PyTorch as requested.

---

## 2. Model Checkpoint Inventory & Package Versions

### Environment
- **Python:** `3.14.4`
- **Platform:** `macOS-27.2.1-arm64-arm-64bit-Mach-O`
- **PyTorch:** `2.15.0` (unchanged)
- **Transformers:** `5.26.0` (unchanged)
- **Installed into `.venv`:** `onnx==1.23.2`, `onnxruntime==1.32.0`, `onnxscript==0.7.2` (plus transitive `onnx_ir==1.2.0`, `ml_dtypes==0.7.0`, `protobuf==7.37.0`, `flatbuffers==25.12.19`).

### Source Checkpoints (Unmodified)
- **Model 1:** `models/ner_distilbert_smoke/best_model` (`DistilBertForTokenClassification`, `vocab_size=30522`, 5 labels: `O`, `B-ENTITY`, `I-ENTITY`, `B-ATTR`, `I-ATTR`, `253.18 MB` safetensors).
- **Model 2:** `models/relation_distilbert_v2/best_model` (`DistilBertForSequenceClassification`, `vocab_size=30526`, 6 labels: `NO_RELATION`, `1:1`, `1:N`, `N:1`, `M:N`, `UNKNOWN`, `255.45 MB` safetensors, marker tokens `[E1]=30522`, `[/E1]=30523`, `[E2]=30524`, `[/E2]=30525`).

---

## 3. Export Commands & Exported Artifacts

### Commands
```bash
.venv/bin/python scripts/export_onnx_models.py
.venv/bin/python scripts/validate_onnx_parity.py
```

### Artifacts Created
- [scripts/export_onnx_models.py](file:///Users/pratham/Desktop/Projects/text-to-erd/scripts/export_onnx_models.py)
- [scripts/validate_onnx_parity.py](file:///Users/pratham/Desktop/Projects/text-to-erd/scripts/validate_onnx_parity.py)
- `models/onnx/ner_smoke/`:
  - `model.onnx` (`253.28 MB`)
  - `config.json`, `tokenizer.json`, `tokenizer_config.json`, `export_metadata.json`
- `models/onnx/relation_v2/`:
  - `model.onnx` (`255.55 MB`)
  - `config.json`, `tokenizer.json`, `tokenizer_config.json`, `export_metadata.json`

---

## 4. Model Input / Output Signatures

Both models were exported with `torch.onnx.export(..., opset_version=17, do_constant_folding=True, dynamo=False)` using `attn_implementation="eager"` and dynamic batch/sequence axes:

| Model | Inputs | Output |
|---|---|---|
| **Model 1 (`ner_smoke`)** | `input_ids`: `int64[batch_size, sequence_length]`<br>`attention_mask`: `int64[batch_size, sequence_length]` | `logits`: `float32[batch_size, sequence_length, 5]` |
| **Model 2 (`relation_v2`)** | `input_ids`: `int64[batch_size, sequence_length]`<br>`attention_mask`: `int64[batch_size, sequence_length]` | `logits`: `float32[batch_size, 6]` |

Marker token IDs in `models/onnx/relation_v2/` match PyTorch exactly: `[E1]=30522`, `[/E1]=30523`, `[E2]=30524`, `[/E2]=30525`.

---

## 5. Numerical & Prediction Parity Results

Both `model.onnx` graphs passed `onnx.checker.check_model(...)`.

### Model 1 (`ner_smoke`)
| Case | Batch × Seq Len | Max Abs Logit Diff | Max Abs Prob Diff | Token Prediction Match |
|---|---:|---:|---:|---:|
| Short input | `1 × 7` | `2.62e-06` | `5.4e-07` | `7/7` (`100%`) |
| Long input | `1 × 120` | `5.25e-06` | `3.6e-07` | `120/120` (`100%`) |
| Batched input | `3 × 68` | `1.431e-05` | `2.09e-06` | `143/143` (`100%`) |

### Model 2 (`relation_v2`)
| Case | Batch × Seq Len | Max Abs Logit Diff | Max Abs Prob Diff | Class Prediction Match |
|---|---:|---:|---:|---:|
| Short marked input | `1 × 11` | `2.86e-06` | `4.8e-07` | `1/1` (`100%`) |
| Long marked input | `1 × 37` | `1.46e-06` | `2.4e-07` | `1/1` (`100%`) |
| Batched marked input | `3 × 13` | `4.05e-06` | `8.3e-07` | `3/3` (`100%`) |

---

## 6. End-to-End Example Comparisons (PyTorch vs. ONNX Runtime)

All 8 representative prompts were run through `TextToERDPipeline` using identical preprocessing, Strategy E, `0.55` threshold, cross-sentence reconciliation, SQL DDL, and Mermaid serialization:

| Scenario | Entities Match | Attributes Match | Relationships Match | SQL & Mermaid Identical |
|---|---|---|---|---|
| **University** | Yes | Yes | Yes (`university→department` `1:N`, `department→course` `1:N`, `department→student` `1:N`, `student→course` `M:N`) | Yes |
| **E-Commerce** | Yes | Yes | Yes (`customer→account` `1:N`, `customer→order` `1:N`, `order→order_item` `1:N`, `order_item→product` `N:1`) | Yes |
| **Hospital** | Yes | Yes | Yes | Yes |
| **Teacher-Student** | Yes | Yes | Yes | Yes |
| **Library** | Yes | Yes | Yes (`library→book` `1:N`, `member→book` `UNKNOWN` @ `0.5473`) | Yes |
| **Inventory** | Yes | Yes | Yes (`warehouse→item` `1:N`, `supplier→item` `M:N` @ `0.6437`) | Yes |
| **Airline** | Yes | Yes | Yes (`airline→flight` `1:N`, `passenger→flight` `M:N` @ `0.6498`) | Yes |
| **Book-Page-Line** | Yes | Yes | Yes (`student→book` `1:N`, `book→page` `1:N`, `page→line` `1:N`, `line→word` `1:N`, `word→token` `1:1` @ `0.6576`) | Yes |

---

## 7. CPU Performance Comparison

- **Runtime configuration:** PyTorch (`torch_num_threads=4`, `torch.no_grad()`) vs. ONNX Runtime `1.32.0` (`CPUExecutionProvider`, `ORT_ENABLE_ALL`).
- **Procedure:** `10` warm-up runs followed by `50` measured runs per configuration.

| Workload | Batch × Seq Len | PyTorch Avg / Median (ms) | ONNX Avg / Median (ms) |
|---|---:|---:|---:|
| **Model 1 (`ner_smoke`) single** | `1 × 68` | `11.137` / `11.151` | `7.631` / `7.664` |
| **Model 1 (`ner_smoke`) batch** | `3 × 68` | `21.995` / `22.073` | `17.886` / `17.295` |
| **Model 2 (`relation_v2`) single** | `1 × 12` | `7.053` / `6.777` | `2.896` / `2.864` |
| **Model 2 (`relation_v2`) batch** | `4 × 13` | `9.830` / `9.742` | `6.608` / `6.288` |

---

## 8. Known Limitations

1. **Model 1 smoke checkpoint quality:** `ner_distilbert_smoke` is a smoke checkpoint; ONNX parity confirms identical outputs to PyTorch, not higher NER accuracy.
2. **FP32 artifact size:** The exported FP32 `.onnx` models (`253.28 MB` and `255.55 MB`) are roughly the same size as `.safetensors`; INT8 quantization was not performed in this step.
3. **Production pipeline unchanged:** `src/inference/pipeline.py` still runs PyTorch by default until an explicit ONNX Runtime backend integration step is scheduled.
