# Model 2 Candidate C Integration Report

## 1. Summary

Model 2 **v3 Candidate C** (`models/relation_distilbert_v3_cand_c/best_model`) is now integrated into the backend as a configurable experimental option alongside the production baseline **Model 2 v2** (`models/relation_distilbert_v2/best_model`).

- **Default model:** `v2` (`models/relation_distilbert_v2/best_model`) remains the default when `TEXT_TO_ERD_REL_MODEL` is unset or empty.
- **Shared inference path:** Both `v2` and `v3_cand_c` execute the exact same preprocessing, `[E1]` / `[/E1]` / `[E2]` / `[/E2]` marker handling, Hugging Face `id2label` six-class mapping (`NO_RELATION`, `1:1`, `1:N`, `N:1`, `M:N`, `UNKNOWN`), `0.55` confidence threshold, Strategy E multi-mention relationship reconciliation (`use_multi_mention_relations=True`), deterministic schema generation, and `/api/generate-erd` response contract.
- **Frontend & datasets:** Untouched. No checkpoints were retrained or modified.

---

## 2. Files Modified / Added

| File | Change |
|---|---|
| [src/inference/pipeline.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/inference/pipeline.py) | Added `REL_MODEL_ENV_VAR = "TEXT_TO_ERD_REL_MODEL"`, `REL_MODEL_PRESETS` (`"v2"`, `"v3_cand_c"`), `resolve_rel_model_dir(rel_model: str \| Path \| None = None) -> Path`, explicit checkpoint directory + `config.json` validation raising `FileNotFoundError`, and `self.rel_model_dir` tracking in `TextToERDPipeline.__init__`. |
| [src/api/main.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/api/main.py) | Updated `/api/health` (`health()`) to resolve `resolve_rel_model_dir()`, check that the resolved directory and `config.json` exist (returning `"status": "missing_models"` if absent, or `"status": "ok"` with `"rel_model": str(pipe.rel_model_dir)`), and updated `/api/generate-erd` (`generate_erd()`) to map `FileNotFoundError` to HTTP `503`. |
| [tests/test_inference_and_api.py](file:///Users/pratham/Desktop/Projects/text-to-erd/tests/test_inference_and_api.py) | Added `test_rel_model_env_selection_and_validation` and `test_v2_vs_v3_cand_c_api_end_to_end_compatibility`. |
| [docs/model2_candidate_c_integration_report.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/model2_candidate_c_integration_report.md) | This integration report. |

---

## 3. Configuration Instructions

Model 2 selection is controlled via the `TEXT_TO_ERD_REL_MODEL` environment variable (or programmatically via `TextToERDPipeline(rel_model_dir=...)`).

### Supported Values for `TEXT_TO_ERD_REL_MODEL`

| Value | Resolved Checkpoint Path | Notes |
|---|---|---|
| Unset / empty / `v2` | `models/relation_distilbert_v2/best_model` | Default production baseline |
| `v3_cand_c` | `models/relation_distilbert_v3_cand_c/best_model` | Experimental Candidate C |
| Custom directory path | Path supplied by caller | Must exist and contain `config.json`; otherwise raises `FileNotFoundError` (HTTP `503` in API) |

### Running the Backend

Default (`v2`):

```bash
.venv/bin/uvicorn src.api.main:app --reload
```

Experimental (`v3_cand_c`):

```bash
TEXT_TO_ERD_REL_MODEL=v3_cand_c .venv/bin/uvicorn src.api.main:app --reload
```

Verify active model via `/api/health`:

```bash
curl -s http://127.0.0.1:8000/api/health
```

> [!NOTE]
> `get_pipeline()` in `src/api/main.py` uses `@lru_cache(maxsize=1)`. `TEXT_TO_ERD_REL_MODEL` is read when the backend starts (or after `get_pipeline.cache_clear()` in tests), so changing the model requires restarting the server process.

---

## 4. Tests Executed & Results

### Full Pytest Suite

Command:

```bash
.venv/bin/pytest -v
```

Result: **`48 passed, 1 warning in 11.54s`** (`0` failed, `0` skipped).

Key newly added integration tests in `tests/test_inference_and_api.py`:

- `test_rel_model_env_selection_and_validation` — **PASSED**: verifies default resolution to `v2`, preset selection for `v3_cand_c`, custom path resolution, clear `FileNotFoundError` when checkpoint or `config.json` is missing, and `/api/health` / `/api/generate-erd` handling.
- `test_v2_vs_v3_cand_c_api_end_to_end_compatibility` — **PASSED**: exercises both `v2` and `v3_cand_c` through FastAPI `/api/health` and `/api/generate-erd`, verifying identical response keys, six-class `id2label` mapping, `0.55` threshold behavior, `UNKNOWN` preservation, FK/junction generation, and SQLite execution with `PRAGMA foreign_keys = ON`.

---

## 5. Side-by-Side End-to-End API Comparison (`0.55` Threshold, Strategy E Enabled)

Both models were executed through FastAPI `/api/generate-erd` and `/api/health` on the five benchmark scenarios with identical prompts and `0.55` threshold:

| Scenario | Default `v2` (`models/relation_distilbert_v2/best_model`) | Experimental `v3_cand_c` (`models/relation_distilbert_v3_cand_c/best_model`) | Key Difference |
|---|---|---|---|
| **Library** | `library → book`: `1:N` (`0.9294`)<br>`member → book`: `UNKNOWN` (`0.5473`)<br>FKs: `1`, Junctions: `[]`, Unresolved: `1` | `library → book`: `1:N` (`0.7580`)<br>`member → book`: `M:N` (`0.7248`)<br>FKs: `3`, Junctions: `['member_book']`, Unresolved: `0` | Candidate C recovers `member → book` (`M:N`) and generates `member_book` junction table. |
| **Inventory** | `warehouse → item`: `1:N` (`0.9271`)<br>`supplier → item`: `M:N` (`0.6437`)<br>FKs: `3`, Junctions: `['supplier_item']`, Unresolved: `0` | `warehouse → item`: `1:N` (`0.7777`)<br>`supplier → item`: `M:N` (`0.8160`)<br>FKs: `3`, Junctions: `['supplier_item']`, Unresolved: `0` | Both produce the same schema; Candidate C has higher confidence on `supplier → item` (`M:N`). |
| **Airline** | `airline → flight`: `1:N` (`0.9006`)<br>`passenger → flight`: `M:N` (`0.6498`)<br>FKs: `3`, Junctions: `['passenger_flight']`, Unresolved: `0` | `airline → flight`: `1:N` (`0.7943`)<br>`passenger → flight`: `UNKNOWN` (`0.5144`)<br>FKs: `1`, Junctions: `[]`, Unresolved: `1` | Regression on Candidate C at `0.55`: `passenger → flight` falls below threshold (`0.5144`) and becomes `UNKNOWN`. |
| **University** | `university → department`: `1:N` (`0.9206`)<br>`department → course`: `1:N` (`0.9225`)<br>`department → student`: `1:N` (`0.9118`)<br>`student → course`: `M:N` (`0.9411`)<br>FKs: `5`, Junctions: `['student_course']`, Unresolved: `0` | `university → department`: `1:N` (`0.7450`)<br>`department → course`: `1:N` (`0.8662`)<br>`department → student`: `UNKNOWN` (`0.5211`)<br>`student → course`: `M:N` (`0.8897`)<br>FKs: `4`, Junctions: `['student_course']`, Unresolved: `1` | Regression on Candidate C at `0.55`: `department → student` falls below threshold (`0.5211`) and becomes `UNKNOWN`. |
| **Book–Page–Line–Word–Token** | `student → book`: `1:N` (`0.9210`)<br>`book → page`: `1:N` (`0.9234`)<br>`page → line`: `1:N` (`0.8784`)<br>`line → word`: `1:N` (`0.8394`)<br>`word → token`: `1:1` (`0.6576`)<br>FKs: `5`, Junctions: `[]`, Unresolved: `0` | `student → book`: `1:N` (`0.6350`)<br>`book → page`: `1:N` (`0.7715`)<br>`page → line`: `1:N` (`0.6417`)<br>`line → word`: `1:N` (`0.5601`)<br>`word → token`: `UNKNOWN` (`0.3135`)<br>FKs: `4`, Junctions: `[]`, Unresolved: `1` | Regression on Candidate C: `word → token` drops to `UNKNOWN` (`0.3135`) instead of `1:1`. |

Both configurations preserve identical API response structure (`extracted_facts`, `relational_schema`, `sql_ddl`, `mermaid_erd`, `unresolved_items`, `diagnostics`) and valid foreign-key / junction-table SQL generation.

---

## 6. Remaining Limitations

1. **Candidate C borderline / low-confidence regressions at `0.55`:** Compared to `v2`, Candidate C converts `passenger → flight` (`Airline`, `0.5144`), `department → student` (`University`, `0.5211`), and `word → token` (`Book-Page-Line-Word-Token`, `0.3135`) to `UNKNOWN`, so `v2` remains the production default while `v3_cand_c` is available for controlled A/B testing and further data/calibration work.
2. **Process-level pipeline caching:** Because `get_pipeline()` uses `@lru_cache(maxsize=1)`, switching `TEXT_TO_ERD_REL_MODEL` requires restarting the FastAPI backend process (no hot-swap API endpoint or per-request model toggle was added).
3. **Checkpoint storage dependency:** Both preset paths depend on locally stored checkpoints under `models/relation_distilbert_v2/best_model` and `models/relation_distilbert_v3_cand_c/best_model` (excluded from Git commits).
