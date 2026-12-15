# Text-to-ERD — Final Integrated Regression Report

## 1. Release-Readiness Verdict

**PASS — Ready for ONNX export and deployment.**

All backend unit/integration tests, frontend unit tests, frontend production build, live API state/error checks, and live Chrome E2E regression scenarios passed with zero errors.

---

## 2. Model Configuration Check

Verified directly from `src.inference.pipeline.TextToERDPipeline` and `GET /api/health`:

- **Default Model 2 checkpoint:** `models/relation_distilbert_v2/best_model` (`REL_MODEL_PRESETS["v2"]`).
- **Experimental Candidate C preset:** `models/relation_distilbert_v3_cand_c/best_model` (`TEXT_TO_ERD_REL_MODEL=v3_cand_c`).
- **Confidence threshold:** `0.55` (`rel_confidence_threshold=0.55`).
- **Strategy E multi-mention inference:** `True` (`use_multi_mention_relations=True`).
- **No model retraining or checkpoint modifications** occurred.

---

## 3. Automated Test & Build Results

| Check | Command | Result |
|---|---|---|
| Backend test suite | `.venv/bin/pytest -v` | **51 passed, 1 warning in 10.48s** (`0` failed, `0` skipped) |
| Frontend unit tests | `node --test frontend/src/utils/unknownClarification.test.mjs` | **4 passed, 0 failed** |
| Frontend production build | `npm --prefix frontend run build` | **Succeeded in 2.66s** (1569 modules transformed) |

---

## 4. Scenarios & State Consistency Results

### Live API & SQLite Verification (`http://localhost:8000`)

| Scenario / Check | Result | Observed Output |
|---|---|---|
| `/api/health` | **PASS** | `200`, `status: "ok"`, `ner_model: "models/ner_distilbert_smoke/best_model"`, `rel_model: "models/relation_distilbert_v2/best_model"` |
| **Inventory** | **PASS** | `200`, tables: `['warehouse', 'item', 'supplier', 'supplier_item']`, `3` FKs, `('1:N', 'fk_on_target')` + `('M:N', 'junction_table')`, SQLite `PRAGMA foreign_keys = ON` passed |
| **Multi-UNKNOWN state isolation** | **PASS** | Resolving `r1` (`M:N`) + `r2` (`1:N`) yields `0` unresolved; resetting `r1` only restores `r1` (`unresolved=['r1']`) while preserving `r2` (`1:N`) |
| **Input length validation (`422`)** | **PASS** | `< 10` chars (`"short"`) → `422`; `> 5000` chars → `422` |
| **Missing-model handling (`503`)** | **PASS** | Nonexistent `TEXT_TO_ERD_REL_MODEL` → `/api/health` returns `status: "missing_models"`, `/api/generate-erd` returns `503` |

### Live Chrome E2E Verification (`http://localhost:5173/`)

| Scenario / Check | Result | Observed Output |
|---|---|---|
| **Idle & Input Validation** | **PASS** | **Clear** → `0 chars`, **Generate ERD** disabled; `"short"` (`5` chars) → **Generate ERD** disabled with `"Enter at least 10 characters"` |
| **University** | **PASS** | `5` tables (`university`, `department`, `course`, `student` with only `student_id` PK and no `course_id` FK, and `student_course` junction table) + clean Mermaid ER diagram |
| **Library + UNKNOWN Clarification** | **PASS** | Replaced University results; showed `1 unresolved / 1 total` for `member — book`. `M:N` → added `member_book` junction, `MEMBER_BOOK` Mermaid, and `CREATE TABLE member_book`; `1:N` → removed `member_book` and added `book.member_id` FK; `Reset to UNKNOWN` → restored `Unresolved` with no FK/junction |
| **Hospital + SQL Copy/Download** | **PASS** | Cleared Library results & clarification panel; rendered `5` Hospital tables (`hospital`, `doctor`, `medical_department`, `patient`, `appointment`). **SQL DDL** (`hospital_schema.sql`, `32` lines): **Copy SQL** → `"Copied SQL to clipboard"`; **Download .sql** → `"Downloaded hospital_schema.sql"` |
| **Responsive Layout** | **PASS** | Verified at `390×844` mobile emulation (`scrollWidth: 390`, `innerWidth: 390`, `hasHorizontalOverflow: false`) and `1280×800` desktop |
| **Console & Network** | **PASS** | `0` console errors/warnings; `0` failed requests (`123` requests all `200`/`304`) |

---

## 5. Remaining Known Issues / Notes

1. **Mermaid/Cytoscape bundle size warning:** `vite build` reports chunks `> 500 kB` from bundled `mermaid` / `cytoscape` dependencies (non-blocking; optional future code-splitting optimization).
2. **CORS origin scope:** `src/api/main.py` allows `http://localhost:5173` and `http://127.0.0.1:5173`; deployment origins will need to be configured in `CORSMiddleware` (or via environment variable) during deployment setup.
3. **Process-level pipeline caching:** `get_pipeline()` uses `@lru_cache(maxsize=1)`, so switching `TEXT_TO_ERD_REL_MODEL` requires restarting the backend process.

---

## 6. Current Git Status (`feature/frontend-redesign`)

Modified tracked files:
- `frontend/index.html`
- `frontend/src/App.jsx`
- `frontend/src/components/MermaidDiagram.jsx`
- `frontend/src/index.css`
- `src/api/main.py`
- `src/engine/schema_generator.py`
- `src/inference/pipeline.py`
- `tests/test_inference_and_api.py`
- `tests/test_schema_engine.py`

Untracked additions (docs, frontend modules, annotation/audit files, v3 experiments):
- `frontend/src/api/`, `frontend/src/components/SqlViewer.jsx`, `frontend/src/components/UnknownClarificationPanel.jsx`, `frontend/src/utils/`
- `docs/*`, `data/annotation/*`, `data/processed/relation_transformer_v3*`, `models/relation_distilbert_v3_cand_*`, `scripts/*`
