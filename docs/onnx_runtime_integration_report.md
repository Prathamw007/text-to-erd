# ONNX Runtime Integration Report

## 1. Summary

ONNX Runtime (`CPUExecutionProvider`, `ORT_ENABLE_ALL`) is now integrated into the FastAPI inference pipeline as an experimental runtime selectable via `TEXT_TO_ERD_INFERENCE_BACKEND`, while keeping PyTorch (`pytorch`) as the production default.

- **Default runtime (`TEXT_TO_ERD_INFERENCE_BACKEND` unset or `pytorch`):** `models/ner_distilbert_smoke/best_model` + `models/relation_distilbert_v2/best_model` (or `v3_cand_c` via `TEXT_TO_ERD_REL_MODEL=v3_cand_c`).
- **Experimental ONNX runtime (`TEXT_TO_ERD_INFERENCE_BACKEND=onnx`):** `models/onnx/ner_smoke` + `models/onnx/relation_v2`.
- **Shared preprocessing & post-processing:** Both backends reuse identical tokenization, WordPiece subword/BIO decoding, Model 2 marker tokens (`[E1]=30522`, `[/E1]=30523`, `[E2]=30524`, `[/E2]=30525`), six-class `id2label` mapping, `0.55` confidence threshold, Strategy E, cross-sentence reconciliation, schema generation, SQL DDL, and Mermaid serialization.
- **No silent fallback:** Missing ONNX files (`503` / `FileNotFoundError`), missing `onnxruntime` (`503` / `RuntimeError`), invalid backend names (`400` / `ValueError`), and selecting Candidate C (`v3_cand_c`) with `onnx` (`400` / `ValueError`) fail explicitly.

---

## 2. Files Modified / Added

| File | Change |
|---|---|
| [src/inference/pipeline.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/inference/pipeline.py) | Added `INFERENCE_BACKEND_ENV_VAR`, `VALID_INFERENCE_BACKENDS`, `DEFAULT_INFERENCE_BACKEND = "pytorch"`, `DEFAULT_ONNX_NER_MODEL_DIR`, `DEFAULT_ONNX_REL_MODEL_DIR`, `resolve_inference_backend`, and `resolve_runtime_model_dirs` (rejecting Candidate C + `onnx`). Updated `TextToERDPipeline.__init__` and extracted `_predict_ner_probs` / `_predict_rel_probs` so both runtimes share identical pre/post-processing. |
| [src/api/main.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/api/main.py) | Updated `/api/health` to validate runtime configuration (`configuration_error` / `missing_models`) and report `inference_backend`, `device`, `ner_model`, and `rel_model`; mapped `RuntimeError`/`FileNotFoundError` to `503` and `ValueError` to `400` on `/api/generate-erd`. |
| [pyproject.toml](file:///Users/pratham/Desktop/Projects/text-to-erd/pyproject.toml) | Added PEP 621 `[project]` metadata and `[project.optional-dependencies]` `onnx` group (`onnx>=1.23.2`, `onnxruntime>=1.32.0`, `onnxscript>=0.7.2`) without modifying `torch` or `transformers`. |
| [tests/test_inference_and_api.py](file:///Users/pratham/Desktop/Projects/text-to-erd/tests/test_inference_and_api.py) | Added `test_inference_backend_selection_and_error_handling` and `test_onnx_vs_pytorch_full_eight_examples_and_api_parity`. |
| [docs/onnx_runtime_integration_report.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/onnx_runtime_integration_report.md) | This integration report. |

---

## 3. Configuration & Switching

Default PyTorch:
```bash
.venv/bin/uvicorn src.api.main:app --reload
```

Experimental ONNX:
```bash
TEXT_TO_ERD_INFERENCE_BACKEND=onnx .venv/bin/uvicorn src.api.main:app --reload
```

Check active runtime via `GET /api/health`:
- PyTorch response: `{"status": "ok", "inference_backend": "pytorch", "device": "cpu", "ner_model": "models/ner_distilbert_smoke/best_model", "rel_model": "models/relation_distilbert_v2/best_model"}`
- ONNX response: `{"status": "ok", "inference_backend": "onnx", "device": "cpu (onnxruntime)", "ner_model": "models/onnx/ner_smoke", "rel_model": "models/onnx/relation_v2"}`

Because `get_pipeline()` uses `@lru_cache(maxsize=1)`, switching runtimes requires restarting the backend process.

---

## 4. Test & Parity Results

- **Complete backend pytest suite (`.venv/bin/pytest -v`):** **`53 passed, 1 warning in 11.20s`** (`0` failed, `0` skipped).
  - Covers default PyTorch selection, explicit ONNX selection, invalid backend (`tensorrt` → `400` / `configuration_error`), Candidate C + ONNX incompatibility (`400` / `configuration_error`), missing ONNX export (`503` / `missing_models`), missing `onnxruntime` package (`RuntimeError`), and full 8-example parity + `/api/rebuild-schema` parity.
- **Live `uvicorn` process switching (`:8011` `pytorch` vs `:8012` `onnx`):**
  - Both servers started cleanly, reported exact `inference_backend` and model paths on `/api/health`, and returned identical University schema tables (`university`, `department`, `course`, `student`, `student_course`) and SQL DDL (`768` chars).
- **8-example API parity (`University`, `E-Commerce`, `Hospital`, `Teacher-Student`, `Library`, `Inventory`, `Airline`, `Book-Page-Line`):**
  - `100%` match between PyTorch and ONNX across extracted entities, attributes, relationship labels, `UNKNOWN` preservation, relational tables, PKs, FKs, junction tables, Mermaid ERD, SQL DDL (with SQLite `PRAGMA foreign_keys = ON`), and confidence values within `<= 1e-3`.

---

## 5. CPU Benchmarks

### Per-Model Inference (`scripts/validate_onnx_parity.py`, `10` warmup, `50` measured runs)

| Workload | Batch × Seq Len | PyTorch Avg / Median (ms) | ONNX Avg / Median (ms) |
|---|---:|---:|---:|
| Model 1 (`ner_smoke`) single | `1 × 68` | `13.464` / `12.941` | `9.522` / `9.271` |
| Model 1 (`ner_smoke`) batch | `3 × 68` | `23.586` / `23.508` | `19.335` / `19.258` |
| Model 2 (`relation_v2`) single | `1 × 12` | `7.754` / `7.569` | `3.593` / `3.732` |
| Model 2 (`relation_v2`) batch | `4 × 13` | `10.314` / `10.031` | `6.465` / `6.040` |

### End-to-End `TextToERDPipeline` (University prompt, `3` warmup, `15` measured runs)

| Metric | PyTorch (`cpu`) | ONNX Runtime (`cpu`) |
|---|---:|---:|
| Pipeline load time | `1047.5 ms` | `339.1 ms` |
| Full E2E avg latency | `57.64 ms` | `35.83 ms` |
| Full E2E median latency | `56.78 ms` | `35.20 ms` |

---

## 6. Remaining Limitations

1. **Candidate C not exported to ONNX:** `TEXT_TO_ERD_REL_MODEL=v3_cand_c` is supported only with `TEXT_TO_ERD_INFERENCE_BACKEND=pytorch`; combining it with `onnx` returns HTTP `400` / `configuration_error`.
2. **FP32 ONNX artifacts:** Exported `.onnx` files remain FP32 (`253.28 MB` and `255.55 MB`); INT8 quantization is not yet performed.
3. **Process-level runtime cache:** Changing `TEXT_TO_ERD_INFERENCE_BACKEND` requires a backend restart.
