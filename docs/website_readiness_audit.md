# Text-to-ERD Website Readiness Audit (`docs/website_readiness_audit.md`)

**Date:** 2026-12-07  
**Scope:** Read-only end-to-end audit of backend, ML inference pipeline, deterministic schema engine, serializers, and React/Vite frontend.  
**Verification Basis:** Clearly distinguishes **Tested Behaviour** (`.venv/bin/pytest -v`: **33 passed, 0 skipped**; `TestClient(app)` API + SQLite `PRAGMA foreign_keys = ON` runs) from **Code Inspection** (`frontend/src/App.jsx`, `frontend/src/components/MermaidDiagram.jsx`, `src/api/main.py`, `src/inference/pipeline.py`).

---

## 1. Current Application Architecture

```text
React + Vite UI (frontend/src/App.jsx, port 5173)
  │  POST /api/generate-erd  (Vite proxy -> 127.0.0.1:8000)
  ▼
FastAPI Backend (src/api/main.py)
  │  get_pipeline().run(req.text)
  ▼
TextToERDPipeline (src/inference/pipeline.py)
  ├─ Model 1: DistilBERT NER (models/ner_distilbert_smoke/best_model) + WordPiece reconstruction
  ├─ Ownership: spaCy en_core_web_sm dependency & clause attachment (ambiguities -> unresolved)
  └─ Model 2: DistilBERT Relation (models/relation_distilbert_smoke/best_model [v1]) -> ExtractedFacts
  ▼
Deterministic Schema Engine (src/engine/schema_generator.py + validator.py)
  ├─ Surrogate PKs, FKs (1:1, 1:N, N:1), M:N Junction Tables, Unresolved Items & Diagnostics
  └─ Serializers (src/engine/serializers.py) -> SQL DDL + Mermaid erDiagram
  ▼
React UI Tabs: ER Diagram (MermaidDiagram.jsx) | Tables | Relationships | SQL DDL | Extracted Facts & Diagnostics
```

---

## 2. Status Summary: Working vs. Partial vs. Missing/Broken

### Fully Working (Tested)
- **Test Suite:** `33 / 33` pytest tests pass (`0` skipped).
- **Model 1 Entity & Attribute Extraction + WordPiece Reconstruction:** Accurately extracts entities/attributes and reconstructs subwords (`subscriber`) and coordinated/NP-PP attribute ownership (`tests/test_inference_and_api.py`).
- **Deterministic Schema Engine & Serializers:** `1:1`, `1:N`, `N:1`, `M:N` junction tables, surrogate PKs, `unresolved_items`, and `diagnostics` work reliably; **100% (`3/3`)** of sample prompts (**University**, **E-Commerce**, **Hospital**) produced valid SQLite DDL (`PRAGMA foreign_keys = ON;`) with **100% Mermaid-to-SQL table parity**.
- **API Health & Empty/Whitespace Rejection:** `GET /api/health` reports model status; `10_spaces` returns HTTP `400` (`"Input paragraph cannot be empty."`).

### Partially Implemented (Tested + Inspected)
- **Model 2 Relationship & Cardinality Predictions (Tested):** Still wired to **v1 smoke-test checkpoint** (`models/relation_distilbert_smoke/best_model`) instead of an improved/retrained Model 2:
  - **University (default homepage example):** Misses `M:N` `student_course` junction table (`junctions=[]`, `unresolved=4`).
  - **E-Commerce:** Invents spurious `product.order_id` (`order -> product 1:N`) across `order_item`.
  - **Hospital:** Invents spurious `doctor.patient_id` (`patient -> doctor 1:N`) across `appointment`.
- **Frontend Loading & Empty States (Code Inspection — `App.jsx`):**
  - Button disables and shows `"Generating..."`, but there is **no** output-area loading skeleton/spinner, and **no** initial empty-state guide before the first generation.
- **Extracted Facts & Diagnostics Tab (Code Inspection — `App.jsx:327-328`):**
  - Displays raw `a.entity_id` (`ent_1`, `ent_2`) instead of human-readable entity names.

### Missing or Broken (Tested + Inspected)
- **BUG 1 — FastAPI `422` Array Error Renders `[object Object]` (Tested API + Inspected `App.jsx:43`):**
  - Sending `< 10` characters returns HTTP `422` where `data.detail` is an array (`[{"type": "string_too_short", ...}]`). `App.jsx` executes `throw new Error(data.detail || ...)` which stringifies to `[object Object]` in the red error banner.
- **BUG 2 — Non-JSON Proxy Error Crashes Parser (`App.jsx:41`):**
  - If the FastAPI backend is down, Vite returns a non-JSON `500` body and `await res.json()` throws `SyntaxError` instead of a clear `"Backend unreachable"` message.
- **BUG 3 — No Empty-Extraction Feedback (Tested API + Inspected `App.jsx`):**
  - Nonsense input (`"asdf qwer zxcv hjkl"`) returns HTTP `200` with `0` tables/entities; the UI switches to an empty diagram/tables view without warning the user that no entities were detected.
- **Missing Demo Features (`App.jsx`, `MermaidDiagram.jsx`):**
  - No `.sql` or `.svg`/`.mmd` file download buttons; no diagram zoom/pan controls; no interactive UI to resolve `unresolved_items` (ambiguous attributes or `UNKNOWN` cardinalities); `navigator.clipboard.writeText` lacks `try/catch` fallback.
  - Note: Browser rendering (`MermaidDiagram.jsx`) was **not** live-tested in Chrome during this read-only audit (verified by code inspection and earlier `npm run build` only).

---

## 3. Prioritised Development Roadmap

### P0 — Critical Blockers
1. **Upgrade / Fix Model 2 Relationship & Intermediary Accuracy (`src/inference/pipeline.py`, Model 2 training data/checkpoint):**
   - Currently `DEFAULT_REL_MODEL_DIR` points to v1 (`models/relation_distilbert_smoke/best_model`), causing missing `M:N` junctions on the default **University** example and spurious FKs (`product.order_id`, `doctor.patient_id`) on **E-Commerce** and **Hospital**.
2. **Fix Frontend `422` & Non-JSON Error Parsing (`frontend/src/App.jsx:41-44`):**
   - Safely parse `res.text()` → `JSON.parse` and format array `data.detail` validation errors instead of displaying `[object Object]`.

### P1 — Important for a Successful Demonstration
3. **Interactive Ambiguity Resolution UI (`frontend/src/App.jsx`, `src/api/main.py`):**
   - Allow users to resolve `AMBIGUOUS_ATTRIBUTE_OWNER` and `UNKNOWN_CARDINALITY` items in the UI and re-run the deterministic schema engine without re-running ML inference.
4. **Loading Skeleton, Empty-State & Zero-Entity Warning (`frontend/src/App.jsx`):**
   - Add an initial onboarding state, output loading indicator, and a clear warning when `entities.length === 0`.
5. **Human-Readable Entity Names in Facts Tab (`frontend/src/App.jsx:327-328`):**
   - Map `a.entity_id` to `entity.canonical_hint` instead of raw `ent_1`.

### P2 — Improvements and Polish
6. **Export / Download Controls (`frontend/src/App.jsx`, `frontend/src/components/MermaidDiagram.jsx`):**
   - Add Download `.sql`, `.mmd`, and `.svg` buttons, Mermaid zoom/pan, and `try/catch` around `navigator.clipboard.writeText`.
7. **Mobile / Narrow-Viewport Tab & Diagram Polish (`frontend/src/App.jsx`):**
   - Improve horizontal scroll hints for wide Mermaid ER diagrams and responsive header badges.

### P3 — Future Enhancements
8. **Confidence Threshold & Model Diagnostics Controls:** Optional UI toggle for `rel_confidence_threshold` and sentence-level span highlighting on the input paragraph.
9. **Extended ER Constructs (`docs/schema-contract.md`):** Support generalizations/ISA, multi-valued attributes, and ternary relationships.

---

## 4. Single Most Important Task to Implement First

**Fix Model 2 relationship accuracy (wire in a cleaned/retrained Model 2 checkpoint + intermediary-entity / post-inference consistency handling in `src/inference/pipeline.py`)** — because all **three** built-in demo examples (`University` missing `student_course`, `E-Commerce` inventing `product.order_id`, `Hospital` inventing `doctor.patient_id`) currently exhibit visible relationship/FK errors on first click.
