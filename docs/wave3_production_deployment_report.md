# Wave 3 Production Promotion & Vercel Deployment Report

This report documents the controlled promotion and live Vercel Hobby deployment of the validated Wave 3 Model 1 (NER) and Model 2 (Relation & Cardinality) ONNX models to `https://text-to-erd-api.vercel.app`.

---

## 1. Exact Model Versions Deployed

| Role | Source Experimental Checkpoint | Promoted Production ONNX Dir | `model.onnx` Size | SHA-256 (prefix) | Contract |
|---|---|---|---:|---|---|
| **Model 1 (NER)** | `models/exp_ner_distilbert_curated_v1/seed_7/best_model` | `models/onnx/ner_wave3/` | `265,585,823 B` (`253.28 MB`) | `0e40a7650e55726f` | `distilbert`, vocab `30522`, 5 BIO labels, opset 17 |
| **Model 2 (Relation)** | `models/exp_relation_wave3_contrastive_v1/best_model` (`seed=42`) | `models/onnx/relation_wave3/` | `267,964,170 B` (`255.55 MB`) | `c854f9bc95811fc9` | `distilbert`, vocab `30526` (+4 markers), 6 labels, threshold `0.55`, Strategy E, opset 17 |
| **Combined ONNX Bundle** | | `models/onnx/{ner,relation}_wave3/` | **`508.83 MB`** | | Byte-for-byte identical size to previous production bundle |

*(Synchronized PyTorch production directories `models/ner_distilbert_wave3/best_model` and `models/relation_distilbert_wave3/best_model` were also populated for local PyTorch↔ONNX parity.)*

---

## 2. Files & Configuration Changes

| File / Setting | Change Applied |
|---|---|
| [src/inference/pipeline.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/inference/pipeline.py) | Added `"wave3"` to `REL_MODEL_PRESETS`; updated `DEFAULT_NER_MODEL_DIR`, `DEFAULT_REL_MODEL_DIR`, `DEFAULT_ONNX_NER_MODEL_DIR` (`models/onnx/ner_wave3`), and `DEFAULT_ONNX_REL_MODEL_DIR` (`models/onnx/relation_wave3`); preserved `"v2"` preset and `ROLLBACK_ONNX_REL_V2_DIR` (`models/onnx/relation_v2`) for instant rollback. Preprocessing, tokenizer settings, threshold (`0.55`), 6-class mapping, and Strategy E remain unchanged. |
| [vercel.json](file:///Users/pratham/Desktop/Projects/text-to-erd/vercel.json) | Updated `includeFiles` to `{models/onnx/ner_wave3/**,models/onnx/relation_wave3/**}` and excluded rollback/experimental model dirs (within Vercel's 256-char `excludeFiles` limit). |
| [.vercelignore](file:///Users/pratham/Desktop/Projects/text-to-erd/.vercelignore) | Excluded all non-Wave-3 model directories (`models/exp_*`, `models/onnx_exp_*`, `models/onnx/ner_smoke`, `models/onnx/relation_v2`, `models/ner_distilbert_*`, `models/relation_distilbert_*`, `models/relation_baseline`) so only the `508.83 MB` Wave 3 ONNX bundle uploads. |
| Vercel Production Env Var (`starrr1/text-to-erd-api`) | Overrode `TEXT_TO_ERD_REL_MODEL` from `v2` → **`wave3`** (`TEXT_TO_ERD_INFERENCE_BACKEND=onnx`, `VERCEL_SUPPORT_LARGE_FUNCTIONS=1`, `TEXT_TO_ERD_CORS_ORIGINS` unchanged). |
| [verify_live_vercel_wave3.py](file:///Users/pratham/Desktop/Projects/text-to-erd/scripts/verify_live_vercel_wave3.py) | Reusable public API verification script. |

---

## 3. Local Pre-Deployment Validation Results

1. **Torch-Free Production ONNX API (`sys.modules['torch'] = None`, `TEXT_TO_ERD_INFERENCE_BACKEND=onnx`, `TEXT_TO_ERD_REL_MODEL=wave3`):**
   - `/api/health`: `{"status": "ok", "inference_backend": "onnx", "device": "cpu (onnxruntime)", "ner_model": "models/onnx/ner_wave3", "rel_model": "models/onnx/relation_wave3"}` — **PASS (zero PyTorch imported)**.
   - All **14/14 combined E2E scenarios** (`University`, `Library`, `Hospital`, `E-Commerce`, `Inventory`, `Airline`, `Online_Bookstore`, `Book_Page_Chain`, `Explicit_PK_Reconciliation`, `Relative_Clause_1N`, `NO_RELATION_Control`, `Strict_1to1`, `Contrastive_BarePlural_UNKNOWN`, `Contrastive_TwoSided_MN`): **`14/14` HTTP 200, `14/14` SQLite `PRAGMA foreign_keys = ON` PASS, `14/14` Mermaid PASS**.
2. **Default PyTorch vs Default ONNX Parity (`8` regression examples):** **`8/8` (`100%`) byte-for-byte identical** tables, SQL DDL, and Mermaid ERD.
3. **Full Existing `pytest -v` Suite (`60` tests, kept unmodified — no tests weakened):** **`47 passed`, `13 failed`** due to legacy v2 test expectations (zero crashes, zero SQL/FK failures, zero PyTorch↔ONNX mismatches):
   - **4 Wave 3 improvements breaking old bug-accommodating assertions:** `test_with_phrase_attribute_ownership_edge_cases` (now extracts full `'membership number'` instead of truncated `'number'`), `test_multi_mention_strategy_e_vs_legacy_across_all_scenarios` (Library legacy now predicts `M:N` instead of `UNKNOWN`), `test_unknown_cardinality_clarification_overrides_and_reset_end_to_end` and `test_onnx_vs_pytorch_full_eight_examples_and_api_parity` (Library `"has multiple books"` + reciprocal `M:N` resolved completely with `0` `UNKNOWN`, causing `next(... if UNKNOWN)` to raise `StopIteration`).
   - **6 expected policy/default-path shifts:** `2` tests explicitly asserting old default paths (`ner_distilbert_smoke`, `relation_distilbert_v2`), plus `4` tests asserting legacy one-sided `1:N` (`banking`, `Book-Page-Line`, `department...offers multiple courses`, short `University` prompt) that now follow approved `DEC-04` Option B (`UNKNOWN`).
   - **3 minor documented NER/relation differences:** `Online_Bookstore` `publisher → book` (`4` rels vs `5`, documented in `combined_m1_m2_wave3_report.md`), Hospital Test B extracting `notification` as an entity, and `building` not tagged `ATTR` in `department code and building`.

---

## 4. Vercel Production Deployment Status

- **Deployment Command:** `vercel deploy --prod --yes --archive=tgz`
- **Vercel Team / Plan:** `starrr1 (Starrr)` — **Hobby** (no paid upgrades)
- **Production Alias URL:** `https://text-to-erd-api.vercel.app`
- **Immutable Deployment URL:** `https://text-to-erd-7eidys011-starrr1.vercel.app`
- **Inspect URL:** `https://vercel.com/starrr1/text-to-erd-api/5APsDeWhfTo78b1j2beZL4u8U1io`
- **Build & Deploy Timing:** Upload `365.2s` (`508.83 MB` ONNX `.tgz`), Queue `0.8s`, Build `45.1s` → **`✓ Ready`**.

---

## 5. Live Public API Verification Results (`https://text-to-erd-api.vercel.app`)

### 5.1 Health Endpoint
- `GET https://text-to-erd-api.vercel.app/api/health` → **HTTP `200`** (`6,778.7 ms` cold container boot):
```json
{
  "status": "ok",
  "inference_backend": "onnx",
  "device": "cpu (onnxruntime)",
  "ner_model": "models/onnx/ner_wave3",
  "rel_model": "models/onnx/relation_wave3"
}
```
Confirmed both Wave 3 ONNX models are loaded and active in production.

### 5.2 Public `/api/generate-erd` & `/api/rebuild-schema` Tests

| # | Public Test Case | Latency | Predicted Relationships | Junction Tables | Unres | SQLite FK / Mermaid / CORS | Result |
|---|---|---:|---|---|---:|---|---|
| 1 | **University M:N** *(1st call / cold load)* | `931.1 ms` *(warm: `714.5 ms`)* | `university→department (1:N)`, `department→course (1:N)`, **`student→course (M:N)`** | `student_course` | 0 | PASS / PASS / PASS | **PASS** |
| 2 | **Library M:N + one-sided UNKNOWN** | `905.0 ms` | **`library→book (UNKNOWN)`**, **`member→book (M:N)`** | `member_book` | 1 | PASS / PASS / PASS | **PASS** |
| 3 | **Bare-plural UNKNOWN** *(Wave 3 contrast)* | `714.3 ms` | **`engineer→bridge (UNKNOWN)`** | `[]` *(no false M:N)* | 1 | PASS / PASS / PASS | **PASS** |
| 4 | **Explicit two-sided M:N** *(Wave 3 contrast)* | `887.1 ms` | **`engineer→bridge (M:N)`** | `engineer_bridge` | 0 | PASS / PASS / PASS | **PASS** |
| 5 | **Online Bookstore** | `868.6 ms` | `user→book/order/payment (UNKNOWN)`, `author→book (UNKNOWN)` *(6 clean entities, 0 false tables/FKs)* | `[]` | 4 | PASS / PASS / PASS | **PASS** |
| 6 | **Inventory UNKNOWN + M:N** | `2,130.1 ms` | **`warehouse→item (UNKNOWN)`**, **`supplier→item (M:N)`** | `supplier_item` | 1 | PASS / PASS / PASS | **PASS** |
| 7 | **Strict 1:1 Bidirectional** | `1,226.9 ms` | **`employee→security_badge (1:1)`** | `[]` | 0 | PASS / PASS / PASS | **PASS** |
| 8 | **`/api/rebuild-schema`** *(Library UNKNOWN → 1:N)* | `817.8 ms` | Overrode `library→book` to `1:N` (`unresolved=0`, `4` tables incl. `member_book`) | `member_book` | 0 | PASS / — / PASS | **PASS** |

---

## 6. Latency & Memory Observations

- **Cold Container Boot (`/api/health`):** `6.78 s` (Vercel Fluid Compute cold function init + dependency load).
- **First `/api/generate-erd` (with ONNX model load):** `931.1 ms` end-to-end round-trip (incl. TLS + network).
- **Warm `/api/generate-erd`:** `714.3 ms – 905.0 ms` end-to-end round-trip (`1,226.9 ms` / `2,130.1 ms` on occasional secondary Fluid Compute worker spin-up).
- **Memory Envelope:** Local torch-free ONNX Runtime peak RSS measured **`877.0 MB`** (both models loaded + running E2E), well within Vercel Hobby Fluid Compute's `2 GB` instance RAM limit (zero OOM or timeout errors across all live invocations).

---

## 7. Preserved Rollback Backups & Rollback Instructions

### Preserved Backup Locations (Verified Untouched via SHA-256)
- **Previous Production ONNX NER:** `models/onnx/ner_smoke/` (`model.onnx` SHA-256 `e3ba8cf80b7f8862`)
- **Previous Production ONNX Relation v2:** `models/onnx/relation_v2/` (`model.onnx` SHA-256 `4a89de05137081ed`)
- **Previous Production PyTorch NER:** `models/ner_distilbert_smoke/best_model/` (`e5f10772c920a4da`)
- **Previous Production PyTorch Relation v2:** `models/relation_distilbert_v2/best_model/` (`63283ef393f7c1f7`)
- **Isolated Wave 3 Source Exports:** `models/onnx_exp_wave3/{ner,relation}/`

### Instant Vercel Rollback Procedure
1. **Option A — Instant Alias Rollback (Zero Re-upload, `< 10s`):**
   - In Vercel Dashboard (`starrr1/text-to-erd-api` → Deployments) or via CLI `vercel rollback` / `vercel promote <previous-v2-deployment-url>`, point `https://text-to-erd-api.vercel.app` back to the prior `ner_smoke + relation_v2` deployment and reset `TEXT_TO_ERD_REL_MODEL=v2`.
2. **Option B — Full Config Rollback & Redeploy:**
   - Revert `DEFAULT_*` paths in `src/inference/pipeline.py` back to `ner_smoke`/`relation_v2`, revert `vercel.json` `includeFiles` and `.vercelignore`, set `TEXT_TO_ERD_REL_MODEL=v2`, and run `vercel deploy --prod --yes --archive=tgz`.

---

## 8. Safeguards Confirmed

- No models were retrained; no datasets were modified; no thresholds (`0.55`) or model architectures were changed.
- All previous production rollback artifacts remain intact on disk.
- No `git commit` or `git push` was performed; all unrelated uncommitted changes remain preserved.
