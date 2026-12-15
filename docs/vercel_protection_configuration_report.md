# Text-to-ERD — Vercel Protection Configuration Report

**Date:** 2026-12-13  
**Git Branch:** `feature/frontend-redesign` (all uncommitted work preserved; no commit, push, or deployment performed)  
**Vercel CLI:** `69.0.0`, authenticated as `starrr001` on team `starrr1` (**Hobby** plan)

---

## 1. Verified Linked Vercel Projects

| Role | Workspace Directory | Vercel Project Name | Project ID |
|---|---|---|---|
| **Backend (FastAPI + ONNX)** | `.` | `starrr1/text-to-erd-api` | `prj_mh9iDfLDGKEjXHmlY5diJm1lhbor` |
| **Frontend + BFF Proxy** | `frontend/` | `starrr1/text-to-erd-frontend` | `prj_Qnk012g9AWQur3kcV0YLo4NE6BKA` |

---

## 2. Automated Changes Performed via Vercel CLI

1. **Generated & synchronized shared secret (`TEXT_TO_ERD_INTERNAL_SECRET`):**
   - Generated a fresh 32-byte (`64`-char hex) random secret in memory using `openssl rand -hex 32` without printing it or writing it to disk.
   - Piped the identical value directly via `stdin` to both **`text-to-erd-api`** and **`text-to-erd-frontend`**:
     - `Production, Preview`: stored as **Secret** (`--sensitive`, hidden in Vercel UI).
     - `Development`: stored as **Config** (`--no-sensitive`, per Vercel's requirement for pullable Development env vars; remains server-only).
2. **Configured `INTERNAL_API_BASE_URL` on `text-to-erd-frontend`:**
   - Set to `https://text-to-erd-api.vercel.app` (`Secret` on `Production, Preview`; `Config` on `Development`).
3. **Separated `TURNSTILE_ALLOWED_HOSTNAMES` on `text-to-erd-frontend`:**
   - `Production, Preview`: `text-to-erd-frontend.vercel.app`
   - `Development`: `localhost,127.0.0.1`
4. **Removed obsolete `VITE_API_BASE_URL` from `text-to-erd-frontend`:**
   - Deleted from both `Production` and `Preview`.

---

## 3. Verified Environment Variable Matrix (Values Redacted)

### Project 1: `starrr1/text-to-erd-api` (Backend) — Complete

| Variable | Type | Environments | Status |
|---|---|---|---|
| `TEXT_TO_ERD_INTERNAL_SECRET` | Secret (Hidden) / Config (Dev) | `Production, Preview` + `Development` | Configured (matches frontend) |
| `TEXT_TO_ERD_INFERENCE_BACKEND` | Secret (Hidden) | `Production` | Preserved (`onnx`) |
| `TEXT_TO_ERD_REL_MODEL` | Secret (Hidden) | `Production` | Preserved (`wave3`) |
| `TEXT_TO_ERD_CORS_ORIGINS` | Secret (Hidden) | `Production` | Preserved |
| `VERCEL_SUPPORT_LARGE_FUNCTIONS` | Secret (Hidden) | `Production` | Preserved |

### Project 2: `starrr1/text-to-erd-frontend` (Frontend + BFF)

| Variable | Visibility | Type | Environments | Status |
|---|---|---|---|---|
| `INTERNAL_API_BASE_URL` | Server-only | Secret / Config (Dev) | `Production, Preview` + `Development` | Configured |
| `TEXT_TO_ERD_INTERNAL_SECRET` | Server-only | Secret / Config (Dev) | `Production, Preview` + `Development` | Configured (matches backend) |
| `UPSTASH_REDIS_REST_URL` | Server-only | Secret (Hidden) | `Production`, `Preview`, `Development` | Present (configured by user) |
| `UPSTASH_REDIS_REST_TOKEN` | Server-only | Secret (Hidden) | `Production`, `Preview`, `Development` | Present (configured by user) |
| `TURNSTILE_SECRET_KEY` | Server-only | Secret (Hidden) | `Preview, Production` | Present & separated |
| `TURNSTILE_SECRET_KEY` | Server-only | Config (Vercel Dev) | `Development` | Present & separated |
| `TURNSTILE_ALLOWED_HOSTNAMES` | Server-only | Config | `Production, Preview` | Configured (`text-to-erd-frontend.vercel.app`) |
| `TURNSTILE_ALLOWED_HOSTNAMES` | Server-only | Config | `Development` | Configured (`localhost,127.0.0.1`) |
| `VITE_TURNSTILE_SITE_KEY` | **Public** | Config | **`Development, Preview, Production`** | **Action needed for Development** (see §4) |
| `VITE_API_BASE_URL` | *(Obsolete)* | — | — | Removed from `Production` & `Preview` |

---

## 4. Remaining Configuration Item Before Deployment

- **Production & Preview are fully configured.** All 7 required variables on `text-to-erd-frontend` and `TEXT_TO_ERD_INTERNAL_SECRET` + existing Wave3/ONNX settings on `text-to-erd-api` are in place.
- **One Development-scope mismatch detected:**
  - `TURNSTILE_SECRET_KEY` is already properly separated into `Preview, Production` vs `Development`.
  - However, **`VITE_TURNSTILE_SITE_KEY` is still a single shared variable across `Development, Preview, Production`**.
  - If `Development` uses the Development widget's Secret Key with the Production widget's Site Key, local Turnstile verification will fail due to a sitekey/secret mismatch.
  - **Fix (1 command, public Development Site Key only):**
    ```bash
    vercel env add VITE_TURNSTILE_SITE_KEY --cwd frontend --environment development --no-sensitive --force --yes
    ```
    Paste your **Development** Turnstile widget's public Site Key when prompted. This splits `Development` onto its own Site Key while leaving `Production, Preview` on the Production Site Key.

---

## 5. Verification Results

| Check | Result |
|---|---|
| `npm --prefix frontend run build` | **PASS** (2.40 s) |
| `node --test frontend/api/_tests/protection.test.mjs` | **14 / 14 PASSED** |
| `.venv/bin/pytest tests/test_api_protection.py tests/test_schema_engine.py -v` | **11 / 11 PASSED** |
| Production bundle secret scan (`frontend/dist/`) | **CLEAN** — zero secrets, Upstash URLs, or internal backend references |

---

## 6. Deployment Readiness

No deployment has been triggered. Once you split `VITE_TURNSTILE_SITE_KEY` for `Development` (or confirm Production-only cutover) and give explicit approval, deployment will follow the zero-downtime order:
1. Deploy `text-to-erd-frontend` first (activates BFF proxy + `X-Internal-API-Secret`).
2. Deploy `text-to-erd-api` second (activates `403` enforcement on direct backend calls).
3. Run live post-deploy verification (`403` on direct backend call, `403` without Turnstile token, normal website ERD generation + UNKNOWN clarification).
