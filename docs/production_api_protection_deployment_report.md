# Text-to-ERD — Production API Protection Deployment Report

**Date:** 2026-12-14  
**Git Branch:** `feature/frontend-redesign` (no commits, pushes, model changes, or env-var edits performed)  
**Vercel Account / Plan:** `starrr001` · team `starrr1` · **Hobby**

---

## 1. Active Production Deployments

| Project | Deployment ID | Deployment URL | Production Alias | Deployed Timestamp | Build Duration | Region / Functions | Status |
|---|---|---|---|---|---:|---|---|
| `starrr1/text-to-erd-frontend` *(redeployed after Upstash credential fix)* | `dpl_287Fnjm22S2TcDG9WWuV1zvh5s6k` | `https://text-to-erd-frontend-5m8qh0yh8-starrr1.vercel.app` | `https://text-to-erd-frontend.vercel.app` | `2026-12-14 10:40:50 IST` (`05:10:50 UTC`) | 20 s | `iad1` · `api/generate-erd`, `api/rebuild-schema` | **Ready** |
| `starrr1/text-to-erd-api` *(unchanged)* | `dpl_3BfWrjEUFdHchLSXvxZSze3wrpYK` | `https://text-to-erd-gwl5kq4gg-starrr1.vercel.app` | `https://text-to-erd-api.vercel.app` | `2026-12-14 10:28:08 IST` (`04:58:08 UTC`) | 45 s (4m 53s total) | `iad1` · `api/index` (708.09 MB) | **Ready** |

*(Deployment history note: Prior frontend deployment `dpl_3g2xNxhQiuwXw7Bzi1Ueo3NWUKo3` predated the Upstash Read/Write credential update and failed closed with `503 RATE_LIMITER_UNAVAILABLE`. Redeploying `starrr1/text-to-erd-frontend` as `dpl_287Fnjm22S2TcDG9WWuV1zvh5s6k` resolved the issue immediately with zero backend redeployment.)*

---

## 2. Active Model Confirmation

Live `GET https://text-to-erd-api.vercel.app/api/health` confirmed the existing **ONNX + Wave3** production models remain active and untouched:

```json
{
  "status": "ok",
  "inference_backend": "onnx",
  "models_loaded": false,
  "ner_model": "models/onnx/ner_wave3",
  "rel_model": "models/onnx/relation_wave3"
}
```

---

## 3. Live Production Verification Results

| # | Check | Status | Actual Observed Result / Evidence |
|---|---|---|---|
| 1 | Frontend deployment succeeds & bundle is secret-free | **PASS (Live)** | `dpl_287Fnjm22S2TcDG9WWuV1zvh5s6k` aliased to `https://text-to-erd-frontend.vercel.app`; `GET /` → `200 OK`; live `/assets/index-CzkcTjYL.js` scanned clean (`0` secrets, `0` Upstash URLs, `0` backend URLs) and includes Turnstile loader. |
| 2 | `/api/health` returns HTTP 200 and confirms ONNX + Wave3 | **PASS (Live)** | `200 OK`, `inference_backend: "onnx"`, `ner_model: "models/onnx/ner_wave3"`, `rel_model: "models/onnx/relation_wave3"`, `models_loaded: false`. |
| 3 | Live `/api/rebuild-schema` no longer returns `RATE_LIMITER_UNAVAILABLE` | **PASS (Live)** | `POST https://text-to-erd-frontend.vercel.app/api/rebuild-schema` returned **`HTTP 200 OK`** with tables `["student", "course", "student_course"]`, `unresolved_items: 0`, valid SQLite `PRAGMA foreign_keys = ON`, valid `erDiagram`, and `X-Backend-CPU-Ms` stripped. |
| 4 | Same-origin BFF successfully forwards to backend | **PASS (Live)** | Proven by live `200 OK` from `/api/rebuild-schema`: frontend BFF attached Production `TEXT_TO_ERD_INTERNAL_SECRET`, authenticated to `https://text-to-erd-api.vercel.app`, and returned the full deterministic schema response. |
| 5 | Direct unauthenticated backend requests rejected (`403`) | **PASS (Live)** | Direct `POST https://text-to-erd-api.vercel.app/api/generate-erd` without secret → **`403`**; wrong secret → **`403`**; `models_loaded` remained `false`. |
| 6 | Live Upstash Redis rate limiting works | **PASS (Live & Isolated)** | Confirmed live Upstash `PING` → `"PONG"`, Read/Write Lua `EVAL` → `rw_eval_ok: true`, and live `/api/rebuild-schema` recorded `@upstash/ratelimit` sliding-window key `text_to_erd:rl:rebuild:min:<ip-redacted>:29953751` in Upstash Redis. Burst `5/min`, `25/hr`, `300/day` `429` enforcement verified in `frontend/api/_tests/protection.test.mjs` (`14/14`) without polluting live counters. |
| 7 | Turnstile verification works | **PASS (Live Rejection) / Human Check for Pass** | Live `POST /api/generate-erd` missing token → **`403 TURNSTILE_REQUIRED`**; invalid token → **`403 TURNSTILE_FAILED`** (verified via live Cloudflare Siteverify). *(Passing a real Turnstile challenge is intentionally not automated.)* |
| 8 | Real ERD-generation request (`/api/generate-erd`) | **READY FOR 1-CLICK HUMAN BROWSER CHECK** | Because `/api/generate-erd` is gated by live Cloudflare Turnstile, automated tools intentionally do not solve or bypass Turnstile. All upstream/downstream hops (Turnstile Siteverify, Upstash Read/Write Lua `EVAL`, BFF→backend `X-Internal-API-Secret` handshake, and backend ONNX Wave3 models) are live-verified; open `https://text-to-erd-frontend.vercel.app` in your browser and click **Generate ERD** once to confirm end-to-end generation + CPU budget recording. |
| 9 | Daily (`7 min / 420,000 ms`) & Monthly (`207 min / 12,420,000 ms`) CPU budgets active | **ACTIVE (Not Exhausted Live) / PASS (Isolated)** | Read/Write Lua `EVAL` verified live against Upstash; exhaustion, 15-request concurrency tests, and UTC daily (`00:00 UTC`) + monthly (1st of month `00:00 UTC`) resets verified in `protection.test.mjs` (`14/14`) without consuming real production budgets. |
| 10 | Redis failures fail closed with HTTP 503 | **PASS (Live & Isolated)** | Observed live prior to credential update (`503 RATE_LIMITER_UNAVAILABLE`, zero secrets leaked) and verified in `protection.test.mjs`. |
| 11 | CORS & request hardening (`413`/`422`) | **PASS (Live)** | Allowed origin `https://text-to-erd-frontend.vercel.app` → `200` with ACAO; disallowed origin → `400` without ACAO; `>64 KB` payload → `413` on both BFF and backend; short text → `422`. |

---

## 4. Remaining Risks & Final User Check

1. **Final human smoke check (~10 seconds):** Visit [https://text-to-erd-frontend.vercel.app](https://text-to-erd-frontend.vercel.app) in your browser and click **Generate ERD** once with the default University prompt (and try clicking an UNKNOWN clarification option on a Library prompt). That verifies a genuine human Cloudflare Turnstile token passes end-to-end and records the first real `text_to_erd:cpu_budget:day:YYYY-MM-DD` and `text_to_erd:cpu_budget:YYYY-MM` entries in Upstash Redis.
2. **Calendar-month UTC reset vs Vercel signup billing day:** Mitigated by the simultaneous **7-minute/day CPU cap** (`420,000 ms`), **300 generations/day** global cap, and **30-minute Vercel reserve**.
3. **Uncommitted working tree:** All local code and docs remain uncommitted on `feature/frontend-redesign` per instructions; ready for a clean commit once your browser smoke check passes.
