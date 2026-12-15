# Wave 3 Isolated ONNX Export & PyTorch Parity Report

This report documents the isolated ONNX export and PyTorch↔ONNX parity validation for the approved experimental Model 1 (`Exp M1-A seed_7`) and Model 2 (`Wave 3 contrastive_v1 seed_42`) checkpoints under `models/onnx_exp_wave3/`.

- **Reproducible Export & Parity Script:** [export_and_validate_onnx_wave3.py](file:///Users/pratham/Desktop/Projects/text-to-erd/scripts/export_and_validate_onnx_wave3.py)
- **Machine-Readable Parity Output:** [parity_report.json](file:///Users/pratham/Desktop/Projects/text-to-erd/models/onnx_exp_wave3/parity_report.json)
- **Safeguards Verified:** Existing production ONNX files (`models/onnx/ner_smoke/model.onnx` `e3ba8cf80b7f8862`, `models/onnx/relation_v2/model.onnx` `4a89de05137081ed`) SHA-256 verified untouched; production checkpoints, `src/` defaults, datasets, and Vercel config unmodified; no deployment, promotion, commit, or push performed.

---

## 1. Export Details & Artifact Inventory

Both models were exported using the exact production contract (`opset=17`, `attn_implementation="eager"`, `dynamo=False`, `onnx.checker.check_model` verified, `input_names=["input_ids", "attention_mask"]`, `output_names=["logits"]`, dynamic batch & sequence axes).

| Role | Source PyTorch Checkpoint | Isolated ONNX Output Dir | `model.onnx` Size | SHA-256 (prefix) | Contract & Vocab |
|---|---|---|---:|---|---|
| **Model 1 (NER)** | `models/exp_ner_distilbert_curated_v1/seed_7/best_model` | `models/onnx_exp_wave3/ner/` | `265,585,823 B` (`253.28 MB`) | `0e40a7650e55726f` | `distilbert`, vocab `30522`, 5 BIO labels (`O, B-ENTITY, I-ENTITY, B-ATTR, I-ATTR`) |
| **Model 2 (Relation)** | `models/exp_relation_wave3_contrastive_v1/best_model` | `models/onnx_exp_wave3/relation/` | `267,964,170 B` (`255.55 MB`) | `c854f9bc95811fc9` | `distilbert`, vocab `30526` (+4 markers `[E1], [/E1], [E2], [/E2]`), 6 labels |
| **Combined Total** | | `models/onnx_exp_wave3/` | **`508.83 MB`** | | **Byte-for-byte identical size to current prod `models/onnx/`** |

- Both directories preserve `model.onnx`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, and `export_metadata.json` — matching the exact layout of `models/onnx/ner_smoke/` and `models/onnx/relation_v2/`.

---

## 2. PyTorch vs ONNX Parity Validation Results

All comparisons used identical tokenized `input_ids` and `attention_mask` tensors on CPU (`CPUExecutionProvider`, `intra_op=1`, `inter_op=1`).

### 2.1 Model 1 (NER) Parity (`23` inputs: all `9` curated test docs + all `14` E2E prompts, `837` tokens)

| Metric | Result |
|---|---:|
| Max absolute logit difference | **`2.122e-05`** |
| Mean absolute logit difference | **`1.025e-06`** |
| Max absolute confidence difference | **`7.391e-06`** |
| Predicted token label agreement | **`100.0%`** (`837 / 837`) |
| Exact extracted span agreement | **`100.0%`** (`23 / 23`, `0` mismatches) |

### 2.2 Model 2 (Relation) Parity (`138` inputs: `98` curated val + `30` Batch 001 + `4` Wave 3 probe + `6` edge cases)

| Metric | Result |
|---|---:|
| Predicted classes exercised | **All 6 (`NO_RELATION, 1:1, 1:N, N:1, M:N, UNKNOWN`)** |
| Max absolute logit difference | **`2.074e-05`** |
| Mean absolute logit difference | **`1.527e-06`** |
| Max absolute confidence difference | **`7.987e-06`** |
| Raw predicted class agreement | **`100.0%`** (`138 / 138`) |
| Final post-threshold (`0.55`) cardinality agreement | **`100.0%`** (`138 / 138`, `0` mismatches) |

#### Explicit Edge-Case Parity Check (`publisher → book` and `manager → budget`)

| Edge Case ID | PyTorch Pred (Conf → Card) | ONNX Pred (Conf → Card) | Max Logit Diff | Exact Match |
|---|---|---|---:|---|
| `bookstore_pub_book` (`[E2]book[/E2] listings`) | `NO_RELATION` (`0.64913` → `NO_RELATION`) | `NO_RELATION` (`0.64913` → `NO_RELATION`) | `6.437e-06` | **PASS** |
| `bookstore_pub_book_listings` (`[E2]book listings[/E2]`) | `UNKNOWN` (`0.68710` → `UNKNOWN`) | `UNKNOWN` (`0.68710` → `UNKNOWN`) | `6.914e-06` | **PASS** |
| `bookstore_auth_book` | `UNKNOWN` (`0.69598` → `UNKNOWN`) | `UNKNOWN` (`0.69598` → `UNKNOWN`) | `3.099e-06` | **PASS** |
| `norel_mgr_budget_full` | `UNKNOWN` (`0.97906` → `UNKNOWN`) | `UNKNOWN` (`0.97906` → `UNKNOWN`) | `3.815e-06` | **PASS** |
| `norel_mgr_budget_clause` | `1:N` (`0.58158` → `1:N`) | `1:N` (`0.58158` → `1:N`) | `5.722e-06` | **PASS** |
| `norel_budget_vacation` | `NO_RELATION` (`0.96725` → `NO_RELATION`) | `NO_RELATION` (`0.96725` → `NO_RELATION`) | `1.431e-06` | **PASS** |

### 2.3 Full End-to-End Pipeline Parity (`TextToERDPipeline` PyTorch vs ONNX)

- Tested across **8 representative scenarios** (`University`, `Library`, `Inventory`, `Airline`, `Online_Bookstore`, `Strict_1to1_Bidirectional`, `Contrastive_BarePlural_UNKNOWN`, `Contrastive_TwoSided_MN`):
- **Result:** **`8 / 8` (`100.0%`) exact agreement** — byte-for-byte identical relationships, cardinalities, SQL DDL, and Mermaid ERD.

---

## 3. Torch-Free ONNX Runtime & Vercel Compatibility Validation

Verified in an isolated Python subprocess with `sys.modules["torch"] = None` (hard-blocking any PyTorch import) and `TEXT_TO_ERD_INFERENCE_BACKEND=onnx`:

| Runtime Metric | Measured Value |
|---|---|
| PyTorch imported? | **No (`torch` hard-blocked; `[transformers] PyTorch was not found`)** |
| Active backend reported | `onnx` |
| Cold-start pipeline load (both ONNX sessions + tokenizers + spaCy) | **`345.4 ms`** |
| First end-to-end inference | **`33.4 ms`** |
| Warm end-to-end latency (`12` calls across `6` prompts) | Median **`23.1 ms`**, Mean **`23.4 ms`**, p95 **`32.4 ms`** (`14.3–34.1 ms`) |
| Peak process RSS (both models loaded + running E2E) | **`877.0 MB`** |
| Vercel backend contract compatibility | **100% compatible** — identical input/output tensor names (`input_ids`, `attention_mask` → `logits`), identical opset (`17`), identical FP32 artifact size (`508.83 MB`), zero PyTorch runtime dependency. |

---

## 4. Failures & Warnings

- **Parity / Runtime Failures:** **0** (`100%` agreement across all 23 NER inputs, 138 Relation inputs, 6 edge cases, and 8 E2E scenarios).
- **Non-blocking Export Warnings:** Standard PyTorch legacy TorchScript ONNX exporter warnings (`TracerWarning` on `masking_utils.py`, `UserWarning` on `aten::index` in opset 17) — identical to the existing production ONNX export and verified harmless by `2.1e-5` max logit diff across all dynamic sequence lengths.

---

## 5. Recommendation

**APPROVED FOR NEXT PHASE (PRODUCTION PROMOTION PLANNING — NOT YET PROMOTED).**

Both `models/onnx_exp_wave3/ner/` and `models/onnx_exp_wave3/relation/` achieve **100.0% numerical & behavioural parity** with PyTorch (`max logit diff ~2.1e-5`), run completely **torch-free** in `23.1 ms` median E2E latency (`345 ms` cold load, `877 MB` peak RSS), and match our existing Vercel ONNX backend contract and bundle footprint (`508.83 MB`) byte-for-byte.

Stopping here as requested — production ONNX artifacts and configuration remain untouched until explicit promotion approval.
