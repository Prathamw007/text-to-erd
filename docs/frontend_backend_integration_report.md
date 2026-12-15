# Frontend–Backend Integration Report

## 1. Summary

The React/Vite frontend is now connected to the FastAPI backend via `POST /api/generate-erd` using `VITE_API_BASE_URL` (defaulting to `http://localhost:8000`) and the native Fetch API. All existing frontend redesign work on `feature/frontend-redesign` was preserved, and no backend model-loading, threshold, Strategy E, or schema-generation logic was changed.

---

## 2. Files Inspected

- [frontend/src/App.jsx](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/App.jsx)
- [frontend/src/components/MermaidDiagram.jsx](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/components/MermaidDiagram.jsx)
- [frontend/src/index.css](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/index.css)
- [frontend/package.json](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/package.json)
- [frontend/vite.config.js](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/vite.config.js)
- [src/api/main.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/api/main.py)

---

## 3. Files Modified / Added

| File | Change |
|---|---|
| [frontend/src/api/erdApi.js](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/api/erdApi.js) | Added centralized `API_BASE_URL` (`import.meta.env.VITE_API_BASE_URL \|\| "http://localhost:8000"`) and `generateErd(text)` using native `fetch`, with structured handling for network errors, FastAPI `422` validation error arrays, `503` missing-model errors, and non-JSON/unexpected server errors. |
| [frontend/src/App.jsx](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/App.jsx) | Connected submission to `generateErd(text)`, enforced input validity (`10 <= text.trim().length` and `text.length <= 5000`) on both the **Generate ERD** button and `⌘/Ctrl + Enter` shortcut, added duplicate-submit guard (`if (loading) return`), and added inline length validation hints. |
| [frontend/src/components/MermaidDiagram.jsx](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/components/MermaidDiagram.jsx) | Cleared `renderError` when `chart` is empty so stale render warnings do not persist. |
| [docs/frontend_backend_integration_report.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/frontend_backend_integration_report.md) | This integration report. |

No backend files were modified; [src/api/main.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/api/main.py) already configures `CORSMiddleware` with `allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"]`.

---

## 4. API Request & Response Contract

### Request

`POST ${API_BASE_URL}/api/generate-erd` (`Content-Type: application/json`)

```json
{
  "text": "<10 to 5000 character system description>"
}
```

Validated by `GenerateERDRequest` in [src/api/main.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/api/main.py) (`min_length=10`, `max_length=5000`).

### Response (`200 OK`)

```json
{
  "extracted_facts": { "entities": [...], "attributes": [...], "relations": [...] },
  "relational_schema": {
    "tables": [...],
    "foreign_keys": [...],
    "relationship_constraints": [...],
    "unresolved_items": [...],
    "diagnostics": [...]
  },
  "sql_ddl": "...",
  "mermaid_erd": "erDiagram ...",
  "unresolved_items": [...],
  "diagnostics": [...]
}
```

---

## 5. Frontend Interaction Implemented

- **Idle:** Editable textarea, example prompt buttons (`University`, `E-Commerce`, `Hospital`), and `Clear` button. **Generate ERD** is enabled only when `text.trim().length >= 10` and `text.length <= 5000`; shorter inputs display `"Enter at least 10 characters"`.
- **Loading:** Disables **Generate ERD**, shows spinner + `"Generating ERD..."`, guards against duplicate submissions, and renders loading placeholders.
- **Success:** Renders the actual backend response in the balanced **Tables + ERD** split view (plus `Tables`, `ER Diagram`, `SQL DDL`, and `Relationships & Facts` tabs), including table names, columns, data types, `PK`/`FK`/`UNIQUE` badges, FK target references (`table.column`), `Junction` badges, relationship cardinalities, and the zoomable `MermaidDiagram`.
- **Error:** Displays an alert banner for network failures, `422` validation details, `503` missing-model errors, and other HTTP/JSON errors, while keeping the editor usable for retry.

---

## 6. Tests & Build Results

- **Backend pytest suite (`.venv/bin/pytest -v`):** **`48 passed, 1 warning in 11.00s`** (`0` failed, `0` skipped).
- **Frontend production build (`npm --prefix frontend run build`):** **`vite build` succeeded in `2.56s`** (1566 modules transformed; chunk size warning only from bundled Mermaid/Cytoscape assets).

---

## 7. End-to-End Verification Results

Live FastAPI (`http://127.0.0.1:8000`) and Vite (`http://localhost:5173`) servers were started and exercised with `Origin: http://localhost:5173`:

1. **Vite HTML serving:** `GET http://localhost:5173/` → HTTP `200`, `<div id="root">` present.
2. **CORS preflight:** `OPTIONS http://localhost:8000/api/generate-erd` with `Origin: http://localhost:5173` → HTTP `200`, `access-control-allow-origin: http://localhost:5173`.
3. **Validation error (`422`):** `POST` with `{"text": "short"}` → HTTP `422` with FastAPI `detail` list (`formatValidationDetail` extracts readable messages instead of `[object Object]`).
4. **University example prompt:**
   - Input: `"A university has multiple departments. Each department offers multiple courses. Students enroll in courses, and each student can enroll in multiple courses. Each course can have multiple students."`
   - Response: HTTP `200`, `access-control-allow-origin: http://localhost:5173`.
   - Tables returned:
     - `university` (`university_id`)
     - `department` (`department_id`, `university_id`)
     - `course` (`course_id`, `department_id`)
     - `student` (`student_id`, `course_id`)
     - `student_course` (`student_id`, `course_id`, `is_junction: true`)
   - Foreign keys: `5`, Unresolved: `0`.
   - Relationships: `1:N` (`has multiple`), `1:N` (`offers multiple`), `M:N` (`enroll in` via `junction_table`), `1:N` (`can have multiple`).
   - `mermaid_erd`: starts with `erDiagram`.
5. **Second generation (`Hospital` prompt):**
   - Response: HTTP `200`.
   - Tables returned: `['hospital', 'doctor', 'medical_department', 'patient', 'appointment']`.

---

## 8. Remaining Limitations

1. **Live browser DOM/SVG click-through not executed automatically:** Browser automation via Chrome DevTools could not connect (`Could not find DevToolsActivePort`), so visual SVG rendering in Chrome should be spot-checked manually by opening `http://localhost:5173` with both servers running.
2. **CORS origin scope:** Backend CORS allows `http://localhost:5173` and `http://127.0.0.1:5173` (Vite dev server). Running `vite preview` on port `4173` or another origin would require adding that origin to `CORSMiddleware` in `src/api/main.py`.
3. **Deferred features:** SQL download and the interactive UNKNOWN clarification UX remain out of scope for this step.
