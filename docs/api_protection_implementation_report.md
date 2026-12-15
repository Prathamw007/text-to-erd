# Text-to-ERD — API Abuse Protection Implementation Report

**Status:** Implemented and verified locally. **Not deployed yet** — awaiting user dashboard setup (Upstash Redis Free + Cloudflare Turnstile Free), Vercel environment variable entry, and deployment approval.

---

## 1. Summary of Architecture Implemented

All production browser requests flow through same-origin Node.js Serverless Functions (`frontend/api/`) on `text-to-erd-frontend`, which enforce human verification, rate limits, and dual daily/monthly CPU budgets **before** forwarding authenticated server-to-server requests to `text-to-erd-api`.

```mermaid
flowchart LR
    U["Browser\n(text-to-erd-frontend.vercel.app)\nPublic Turnstile sitekey only"]
    BFF["Frontend BFF Functions\nfrontend/api/generate-erd.js\nfrontend/api/rebuild-schema.js"]
    CF["Cloudflare Turnstile\nSiteverify (Free)"]
    UP["Upstash Redis REST (Free)\n5/min · 25/hr · 300/day\n7 min/day + 207 min/mo CPU"]
    API["FastAPI + ONNX Backend\ntext-to-erd-api.vercel.app\nX-Internal-API-Secret (HMAC)\n64 KB cap · Process CPU timing"]

    U -->|"POST /api/generate-erd\n{text, turnstileToken}"| BFF
    BFF -->|"1. Verify token"| CF
    BFF -->|"2. Check rate limits +\natomic dual CPU reserve"| UP
    BFF -->|"3. POST /api/generate-erd\nX-Internal-API-Secret"| API
    API -->|"ERD JSON +\nX-Backend-CPU-Ms"| BFF
    BFF -->|"4. Atomic dual CPU reconcile"| UP
    BFF -->|"ERD JSON (internal headers stripped)"| U
```

---

## 2. Files Created & Modified

### Backend (`src/api/` & `tests/`)
- [src/api/main.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/api/main.py)
  - **Constant-time shared secret auth (`verify_internal_api_secret`):** Enforces `X-Internal-API-Secret` via `hmac.compare_digest()` on `/api/generate-erd` and `/api/rebuild-schema` before `get_pipeline()` or inference runs. Rejects missing/invalid secrets with **`HTTP 403 Forbidden`**. Fails closed (`HTTP 503`) if `VERCEL_ENV=production` and `TEXT_TO_ERD_INTERNAL_SECRET` is unset.
  - **64 KB raw body limit (`BodySizeLimitMiddleware`):** Pure ASGI middleware rejecting payloads `> 65,536` bytes (`HTTP 413 Payload Too Large`) on both `Content-Length` and chunked streams before JSON parsing, registered inside `CORSMiddleware`.
  - **Bounded `/api/rebuild-schema` validation:** Caps `entities` (60), `attributes` (250), `relationships` (150), `ambiguities` (150), `cardinality_overrides` (150), and `input.raw_text` (5,000 chars) → `HTTP 422`. Preserves `/api/generate-erd` `10..5000` char validation.
  - **Lightweight `GET /api/health`:** Checks config and model file existence only — **never calls `get_pipeline()`**, preventing unauthenticated cold-start model loads (`~877 MB` ONNX). Reports `models_loaded: bool`.
  - **Process CPU measurement:** Serializes in-process inference via `_inference_lock` and reports exact process user+system CPU milliseconds via internal `X-Backend-CPU-Ms` header (see [monthly_cpu_budget_report.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/monthly_cpu_budget_report.md)).
- [tests/test_api_protection.py](file:///Users/pratham/Desktop/Projects/text-to-erd/tests/test_api_protection.py) — 6 pytest tests verifying `403`, fail-closed production mode, zero model load on `/api/health`, `413` fixed/chunked bodies, `/api/rebuild-schema` bounds, and concurrent CPU attribution lock.

### Frontend BFF Proxy (`frontend/api/` & `frontend/vercel.json`)
- [frontend/vercel.json](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/vercel.json) — Sets `maxDuration: 60` on `api/generate-erd.js` and `maxDuration: 15` on `api/rebuild-schema.js`.
- [frontend/api/generate-erd.js](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/api/generate-erd.js) — Enforces POST-only, 64 KB cap (`413`), `10..5000` char validation (`422`), Cloudflare Turnstile verification (`403`/`503`), Upstash rate limits (`429`/`503`), atomic dual **7 min/day + 207 min/month** CPU reservation (`429`/`503`), authenticated backend forwarding (`{ text }` only), and atomic dual CPU reconciliation. Strips `X-Backend-CPU-Ms` before replying.
- [frontend/api/rebuild-schema.js](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/api/rebuild-schema.js) — Lightweight clarification proxy enforcing 64 KB cap (`413`), array bounds (`422`), soft per-IP limit (`60/min`), and `X-Internal-API-Secret` forwarding. Requires **no Turnstile** and consumes **neither** daily request caps **nor** daily/monthly CPU budgets.
- [frontend/api/_lib/clientIp.js](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/api/_lib/clientIp.js) — Extracts client IP from trusted proxy headers (`x-vercel-forwarded-for`, then `x-real-ip`); ignores spoofable client-supplied `x-forwarded-for`.
- [frontend/api/_lib/body.js](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/api/_lib/body.js) — Strict 64 KB raw stream/header body guard (`HTTP 413`).
- [frontend/api/_lib/turnstile.js](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/api/_lib/turnstile.js) — Server-side Cloudflare Siteverify client with hostname check (`TURNSTILE_ALLOWED_HOSTNAMES`) and fail-closed `503` handling.
- [frontend/api/_lib/upstash.js](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/api/_lib/upstash.js) — Shared `@upstash/redis` + `@upstash/ratelimit` client enforcing `5/IP/min`, `25/IP/hr`, atomic `300/UTC-day` global cap, `60/IP/min` rebuild limit, and atomic dual **7 min/day (`420,000 ms`) + 207 min/month (`12,420,000 ms`)** CPU budgets. Fails closed (`HTTP 503`) if Upstash is misconfigured or unreachable.
- [frontend/api/_lib/backend.js](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/api/_lib/backend.js) — Server-to-server proxy helper attaching `X-Internal-API-Secret`, reading `X-Backend-CPU-Ms`, and sanitizing upstream errors.
- [frontend/api/_tests/protection.test.mjs](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/api/_tests/protection.test.mjs) — 14 Node.js tests covering all security controls, rate limits, Turnstile, dual daily/monthly CPU budget concurrency & UTC resets, Redis outage fail-closed behavior, lightweight rebuild usability while exhausted, and frontend `429` handling.

### Frontend UI (`frontend/src/` & `frontend/package.json`)
- [frontend/package.json](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/package.json) — Added free-tier-compatible `@upstash/redis` and `@upstash/ratelimit`.
- [frontend/src/api/erdApi.js](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/api/erdApi.js) — Calls same-origin `/api/generate-erd` and `/api/rebuild-schema` (removed `VITE_API_BASE_URL`); forwards `turnstileToken` on generation; throws typed `ApiError` for `403`, `413`, `422`, `429` (distinguishing rate limits, `DAILY_CPU_BUDGET_EXHAUSTED`, and `MONTHLY_CPU_BUDGET_EXHAUSTED`), and `503`.
- [frontend/src/components/TurnstileWidget.jsx](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/components/TurnstileWidget.jsx) — Explicit-render Cloudflare Turnstile component (`theme: "light"`, `appearance: "interaction-only"`) using only public `VITE_TURNSTILE_SITE_KEY`, with automatic post-submission reset.
- [frontend/src/App.jsx](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/App.jsx) — Integrates `TurnstileWidget` into the generation form and renders distinct amber banners for **Daily capacity reached**, **Monthly capacity reached**, and **Rate limit reached** while keeping existing schemas and UNKNOWN cardinality clarifications usable.

---

## 3. Local Verification Results

| Verification Check | Result |
|---|---|
| `node --test frontend/api/_tests/protection.test.mjs` (14 tests) | **14 / 14 PASSED** |
| `.venv/bin/pytest tests/test_api_protection.py -v` (6 tests) | **6 / 6 PASSED** |
| `.venv/bin/pytest tests/test_schema_engine.py -v` (5 tests) | **5 / 5 PASSED** |
| Real ONNX Wave 3 E2E (`TEXT_TO_ERD_INTERNAL_SECRET` + `/api/health` + `403` + `/api/generate-erd` + `/api/rebuild-schema` + CORS) | **PASS** (`models_loaded: False` on `/api/health` and after `403`; `cold_cpu_ms=569`, `warm_cpu_ms=70`; SQLite FK valid; UNKNOWN resolved) |
| `npm --prefix frontend run build` | **PASS** (2.40 s) |
| Production bundle secret scan (`frontend/dist/`) | **CLEAN** — zero occurrences of `text-to-erd-api.vercel.app`, `TEXT_TO_ERD_INTERNAL_SECRET`, `TURNSTILE_SECRET_KEY`, `UPSTASH_REDIS_REST_*`, `INTERNAL_API_BASE_URL`, or `X-Internal-API-Secret` |

---

## 4. Exact Upstash Redis Free-Tier Configuration

> **Security Rule:** Never paste credentials into source files or commit them to Git. Enter them directly in the Vercel Dashboard under Environment Variables.

### Step 1 — Create the Free Redis Database (if not yet created)
1. Sign in at [console.upstash.com](https://console.upstash.com).
2. In the left sidebar, click **Redis** → **Create Database**.
3. Configure:
   - **Name:** `text-to-erd-protection` (or any descriptive name).
   - **Primary Region:** Choose **US East (N. Virginia) `us-east-1`** (closest to Vercel's default `iad1` Washington, D.C. region for lowest REST latency).
   - **Type:** **Regional** (do **not** select Global multi-region).
   - **Eviction:** Leave **disabled** (rate-limit and CPU keys have explicit TTLs and should not be evicted early).
   - **Plan:** Select the **Free** plan (`10,000` commands/day, \$0 — do **not** enable Pay-as-you-go, Pro, or Fixed plans).
4. Click **Create**.

### Step 2 — Locate the 2 Required Credentials
1. Open your newly created database in the Upstash Console.
2. Scroll down to the **REST API** section (select the **`.env`** or **REST** tab — do **NOT** copy the `redis://` TCP connection string and do **NOT** use the Read-Only token, because rate limiting and Lua budget updates require read+write permissions).
3. Copy these exact two values:
   - **`UPSTASH_REDIS_REST_URL`** — HTTPS endpoint (e.g., `https://<your-db>.upstash.io`). **Classification: Server-Only Secret** (keep server-side on `text-to-erd-frontend`).
   - **`UPSTASH_REDIS_REST_TOKEN`** — Read/Write REST Bearer token. **Classification: Server-Only Secret** (never expose to browser JS).

*(Note: Our code also recognizes Vercel Marketplace's `KV_REST_API_URL` / `KV_REST_API_TOKEN` aliases automatically if you ever link Upstash via Vercel Storage, but setting `UPSTASH_REDIS_REST_URL` and `UPSTASH_REDIS_REST_TOKEN` directly on `text-to-erd-frontend` is simplest and keeps everything on Upstash's direct Free tier.)*

---

## 5. Exact Cloudflare Turnstile Free Configuration

### Step 1 — Create the Turnstile Widget (if not yet created)
1. Sign in at [dash.cloudflare.com](https://dash.cloudflare.com).
2. In the left sidebar, click **Turnstile** (you do **not** need to add a domain/DNS zone to Cloudflare to use Turnstile).
3. Click **Add widget**.
4. Configure:
   - **Widget Name:** `Text-to-ERD Production`
   - **Hostname Management:** Click **Add Hostnames**, enter:
     - `text-to-erd-frontend.vercel.app`
     - *(Optional: also add `localhost` if you want to test the Turnstile widget locally, or leave `VITE_TURNSTILE_SITE_KEY` unset locally to bypass the widget during local development.)*
   - **Widget Mode:** Select **Managed** (Free — verifies normal visitors silently and only prompts if suspicious traffic is detected).
   - **Pre-clearance:** Leave **No** (default).
5. Click **Create**.

### Step 2 — Locate the 2 Required Credentials
On the widget confirmation page (or later via **Turnstile → your widget → Settings**):
1. **Site Key** (`0x4AAAAAAA...`):
   - Env var name: **`VITE_TURNSTILE_SITE_KEY`**
   - **Classification: Public value** (intentionally embedded in browser JS so the Turnstile widget can initialize).
2. **Secret Key** (`0x4AAAAAAA...`):
   - Env var name: **`TURNSTILE_SECRET_KEY`**
   - **Classification: Server-Only Secret** (used strictly inside `frontend/api/generate-erd.js` when calling Cloudflare's Siteverify endpoint; never bundled into browser JS).
3. **Allowed Hostname Verification (recommended config value):**
   - Env var name: **`TURNSTILE_ALLOWED_HOSTNAMES`**
   - Value: `text-to-erd-frontend.vercel.app`
   - **Classification: Server-Only Config** (ensures tokens issued for any other domain are rejected with `HTTP 403`).

---

## 6. Shared Internal Secret (Generated Locally)

Generate one cryptographically random 32-byte hex secret locally on your machine (never paste it into code or Git):
```bash
openssl rand -hex 32
```
Enter the **exact same 64-character hex value** as **`TEXT_TO_ERD_INTERNAL_SECRET`** in **both** Vercel projects (`text-to-erd-api` and `text-to-erd-frontend`).

---

## 7. Exact Vercel Environment Variables by Project

### Project 1: `text-to-erd-api` (Backend — root directory `.`)
*Vercel Dashboard → `text-to-erd-api` → Settings → Environment Variables*

| Environment Variable | Public or Server-Only Secret? | Vercel Scope | Value | Status |
|---|---|---|---|---|
| `TEXT_TO_ERD_INTERNAL_SECRET` | **Server-Only Secret** | Production | 64-char hex from `openssl rand -hex 32` (must match frontend) | **Add now** |
| `TEXT_TO_ERD_INFERENCE_BACKEND` | Server-Only Config | Production | `onnx` | Already set (keep) |
| `TEXT_TO_ERD_REL_MODEL` | Server-Only Config | Production | `wave3` | Already set (keep) |
| `TEXT_TO_ERD_CORS_ORIGINS` | Server-Only Config | Production | `https://text-to-erd-frontend.vercel.app` | Already set (keep) |

*(Upstash and Cloudflare Turnstile credentials do **NOT** belong on `text-to-erd-api`; all rate limiting, Turnstile verification, and CPU budget Redis calls live cleanly in `text-to-erd-frontend`'s BFF functions.)*

### Project 2: `text-to-erd-frontend` (Frontend + BFF — root directory `frontend/`)
*Vercel Dashboard → `text-to-erd-frontend` → Settings → Environment Variables*

| Environment Variable | Public or Server-Only Secret? | Vercel Scope | Value | Status |
|---|---|---|---|---|
| `INTERNAL_API_BASE_URL` | **Server-Only Config** | Production | `https://text-to-erd-api.vercel.app` | **Add now** |
| `TEXT_TO_ERD_INTERNAL_SECRET` | **Server-Only Secret** | Production | Exact same 64-char hex as `text-to-erd-api` | **Add now** |
| `UPSTASH_REDIS_REST_URL` | **Server-Only Secret** | Production | Upstash REST URL (`https://<db>.upstash.io`) | **Add now** |
| `UPSTASH_REDIS_REST_TOKEN` | **Server-Only Secret** | Production | Upstash Read/Write REST Token | **Add now** |
| `TURNSTILE_SECRET_KEY` | **Server-Only Secret** | Production | Cloudflare Turnstile Secret Key | **Add now** |
| `TURNSTILE_ALLOWED_HOSTNAMES` | **Server-Only Config** | Production | `text-to-erd-frontend.vercel.app` | **Add now** |
| `VITE_TURNSTILE_SITE_KEY` | **Public (Browser-Visible)** | Production | Cloudflare Turnstile Site Key | **Add now** |
| `VITE_API_BASE_URL` | *(Obsolete Public Var)* | Production | *(Previously `https://text-to-erd-api.vercel.app`)* | **Delete** (no longer used) |

---

## 8. Recommended Zero-Downtime Deployment Order (After Your Approval)

1. Complete Upstash Free database creation and Cloudflare Turnstile widget creation.
2. Add the environment variables listed above to `text-to-erd-frontend` and `text-to-erd-api` in Vercel Dashboard (and remove `VITE_API_BASE_URL` from `text-to-erd-frontend`).
3. Deploy `text-to-erd-frontend` first so live browser traffic switches to the same-origin BFF proxy with `X-Internal-API-Secret`.
4. Deploy `text-to-erd-api` second so `X-Internal-API-Secret` enforcement activates immediately without breaking live visitors.
5. Run live verification:
   - Direct `POST https://text-to-erd-api.vercel.app/api/generate-erd` → **`403 Forbidden`**
   - Direct `POST https://text-to-erd-frontend.vercel.app/api/generate-erd` without Turnstile token → **`403 Forbidden`**
   - `GET https://text-to-erd-api.vercel.app/api/health` → **`200 OK`** with lightweight `models_loaded` status
   - Normal visit to `https://text-to-erd-frontend.vercel.app` → ERD generation, UNKNOWN clarification, SQL preview/download, and Mermaid diagram all work cleanly.
