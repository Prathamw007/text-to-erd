# Text-to-ERD — Production Deployment Report (Vercel Hobby)

## 1. Deployment Overview

- **Deployment Date:** `2026-12-11`
- **Vercel Team / Plan:** `starrr1 (Starrr)` — **Hobby** (free tier; no paid plan upgrades or paid features enabled)
- **Frontend Project:** `starrr1/text-to-erd-frontend`
  - **Production URL:** `https://text-to-erd-frontend.vercel.app`
  - **Root Directory:** `frontend` (Vite + React)
- **Backend Project:** `starrr1/text-to-erd-api`
  - **Production URL:** `https://text-to-erd-api.vercel.app`
  - **Root Directory:** `.` (FastAPI + ONNX Runtime, `api/index.py` → `src.api.main:app`, Fluid Compute + Large Functions Beta)

---

## 2. Environment Variables & CORS Configuration

### Frontend (`starrr1/text-to-erd-frontend` — Production & Preview)
| Variable | Value |
|---|---|
| `VITE_API_BASE_URL` | `https://text-to-erd-api.vercel.app` |

### Backend (`starrr1/text-to-erd-api` — Production)
| Variable | Value | Purpose |
|---|---|---|
| `TEXT_TO_ERD_INFERENCE_BACKEND` | `onnx` | Runs ONNX Runtime (`CPUExecutionProvider`) without PyTorch |
| `TEXT_TO_ERD_REL_MODEL` | `v2` | Production Model 2 v2 (`models/onnx/relation_v2`, threshold `0.55`, Strategy E) |
| `TEXT_TO_ERD_CORS_ORIGINS` | `https://text-to-erd-frontend.vercel.app,http://localhost:5173` | Explicit CORS origins (no wildcard `*`) |
| `VERCEL_SUPPORT_LARGE_FUNCTIONS` | `1` | Enables Large Functions Beta (`5 GB` uncompressed bundle) |

---

## 3. Public End-to-End Verification Results

### HTTP & CORS Checks
- `GET https://text-to-erd-frontend.vercel.app/`: HTTP `200`; built bundle `/assets/index-CqWq8NS3.js` embeds `https://text-to-erd-api.vercel.app`.
- `GET https://text-to-erd-api.vercel.app/api/health`: HTTP `200` — `{"status":"ok","inference_backend":"onnx","device":"cpu (onnxruntime)","ner_model":"models/onnx/ner_smoke","rel_model":"models/onnx/relation_v2"}`.
- `OPTIONS /api/generate-erd` (`Origin: https://text-to-erd-frontend.vercel.app`): HTTP `200`, `access-control-allow-origin: https://text-to-erd-frontend.vercel.app`.

### Live Chrome Browser E2E (`https://text-to-erd-frontend.vercel.app/`)
| Check | Result | Observed Details |
|---|---|---|
| **Homepage & Console/Network** | **PASS** | HTML/JS/CSS `200`; `0` JS errors; `0` CORS errors (only `/favicon.ico` `404` on initial load). |
| **University ERD** | **PASS** | `POST .../api/generate-erd` (`200`); `5` tables (`university`, `department`, `course`, `student` with no `course_id` FK, `student_course` junction); Mermaid diagram rendered cleanly. |
| **Library + UNKNOWN Clarification** | **PASS** | `member — book` rendered as `Model output: UNKNOWN` (`1 unresolved`). `M:N` → added `member_book` junction + Mermaid `MEMBER_BOOK` (`0 unresolved`); `1:N` → removed `member_book`, added `book.member_id` FK; `Reset to UNKNOWN` → restored `Unresolved` with no FK/junction. |
| **Hospital ERD** | **PASS** | `5` tables (`hospital`, `doctor`, `medical_department`, `patient`, `appointment`). |
| **SQL Preview, Copy & Download** | **PASS** | **SQL DDL** tab (`hospital_schema.sql`, `32` lines): **Copy SQL** → `"Copied SQL to clipboard"`; **Download .sql** → `"Downloaded hospital_schema.sql"`. |
| **Responsive Layout** | **PASS** | Verified at `390×844` mobile emulation (`innerWidth: 390, scrollWidth: 390, hasHorizontalOverflow: false`) and `1280×800` desktop. |

---

## 4. Plan, Quotas & Usage Information

- **Verified Plan:** `vercel whoami` confirms `Active team: starrr1 (Starrr)`, **`Active team plan: Hobby`**. Both `text-to-erd-api` and `text-to-erd-frontend` operate on the Hobby plan with zero paid upgrades or paid add-ons enabled.
- **Hobby Fluid Compute Monthly Allowances** *(no overage billing; project pauses if exceeded)*:
  - **Active CPU:** `4 CPU-hours / month`
  - **Provisioned Memory:** `360 GB-hours / month` (`2 GB` RAM / `1 vCPU` per instance)
  - **Invocations:** `1,000,000 / month`
- **Dashboard Meter Note:** Vercel CLI (`69.0.0`) does not output live billing-meter percentages; exact monthly consumption must be viewed in the Vercel Dashboard under **Usage**.

---

## 5. Outstanding Issues & Operational Notes

1. **Missing `favicon.ico` (`404`):** `frontend/public/favicon.ico` is not present, causing a harmless browser `404` on `/favicon.ico`.
2. **CLI-based backend deploys:** Because `models/onnx/` is untracked in Git (`> 100 MB` `.onnx` files), backend redeployments with model changes must use `vercel deploy --prod --yes --archive=tgz` (or `vercel redeploy` for env-var-only updates).
3. **Model 1 smoke checkpoint:** `models/onnx/ner_smoke` remains an ONNX export of `ner_distilbert_smoke`.
