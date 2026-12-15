# Text-to-ERD — API Abuse Protection Architecture Review

This report reviews the current frontend/backend architecture, identifies how unauthenticated callers can abuse the live inference backend (`https://text-to-erd-api.vercel.app`), and recommends the **simplest effective \$0 protection design** compatible with the existing Vercel Hobby deployment.

**Status:** Review and recommendation only. No files, environment variables, or Vercel settings have been modified.

---

## 1. Current Architecture Audit

### 1.1 How the Frontend Calls the Backend
- **Frontend project:** `starrr1/text-to-erd-frontend` (`https://text-to-erd-frontend.vercel.app`), a Vite + React 19 SPA rooted at `frontend/`.
- **API client ([erdApi.js](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/api/erdApi.js)):** Reads `import.meta.env.VITE_API_BASE_URL` (`https://text-to-erd-api.vercel.app`) at build time and sends browser `fetch()` requests directly to:
  - `POST https://text-to-erd-api.vercel.app/api/generate-erd`
  - `POST https://text-to-erd-api.vercel.app/api/rebuild-schema`
- **Local dev proxy ([vite.config.js](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/vite.config.js)):** Already proxies `/api` → `http://127.0.0.1:8000` during `vite dev`.
- **Server-side function support on the frontend project:** **Yes.** Even though `frontend/` is a Vite SPA (not Next.js), **Vercel natively deploys Node.js Serverless Functions placed in `frontend/api/*.js`** on the same origin (`https://text-to-erd-frontend.vercel.app/api/*`) at **\$0 on the Hobby plan** (included in the 1M monthly invocations allowance). Server-side environment variables on `text-to-erd-frontend` (without the `VITE_` prefix) are **never bundled into browser JavaScript**.

### 1.2 Current Backend Controls ([src/api/main.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/api/main.py))

| Control | Current Status | Gap / Risk |
|---|---|---|
| **Authentication** | **None** | Any external script (`curl`, Python, bot) can call `/api/generate-erd` and `/api/rebuild-schema` directly. |
| **Rate Limiting** | **None** | Repeated automated calls can exhaust Vercel Hobby Fluid Compute (`4 CPU-hours/month`, `360 GB-hours/month`) and pause the app. |
| **Bot / Human Verification** | **None** | No Cloudflare Turnstile or challenge gate on expensive ONNX inference. |
| **CORS** | Configured (`https://text-to-erd-frontend.vercel.app`, `http://localhost:5173`; wildcard `*` rejected) | **Not authentication.** Only browsers enforce CORS; `curl`/Python scripts ignore CORS headers or forge `Origin`. |
| **Request-Size Limits** | `/api/generate-erd`: `text` `10..5000` chars (`422`); `/api/rebuild-schema`: **no explicit size cap** | `/api/rebuild-schema` accepts arbitrarily large `extracted_facts` dicts (up to Vercel's `4.5 MB` body limit); `5000`-char inputs can spawn many Model 2 pairs. |
| **Health Endpoint Abuse** | `GET /api/health` calls `get_pipeline()` | Unauthenticated `GET /api/health` pings force cold-start loading of both ONNX models (`~877 MB` RAM). |
| **Backend URL Exposure** | `VITE_API_BASE_URL` baked into public JS bundle | Backend URL (`text-to-erd-api.vercel.app`) is trivially discoverable in browser DevTools. |

---

## 2. Recommended Design — BFF Proxy + Shared Secret + Cloudflare Turnstile + Rate Limiting (\$0)

The cleanest, lowest-complexity architecture that keeps visitors' UX smooth while blocking direct API calls and automated compute abuse uses **four complementary layers**:

```mermaid
flowchart LR
    B["Visitor Browser\n(text-to-erd-frontend.vercel.app)\nPublic Turnstile sitekey only"]
    BFF["Frontend Vercel Function (BFF)\nfrontend/api/generate-erd.js\n1. Per-IP + daily rate limit\n2. Verify Turnstile token\n3. Attach X-Internal-API-Secret"]
    CF["Cloudflare Turnstile\nsiteverify API (Free)"]
    RL["Upstash Redis Free Tier\n(10k cmds/day, optional)\nor In-Memory Fallback"]
    API["FastAPI + ONNX Backend\ntext-to-erd-api.vercel.app\n1. Constant-time check X-Internal-API-Secret\n2. Body-size & payload caps\n3. Run ONNX inference"]

    B -->|"POST /api/generate-erd\n{text, turnstileToken}"| BFF
    BFF -->|"Verify token\n(TURNSTILE_SECRET_KEY)"| CF
    BFF -->|"Check IP + global quota"| RL
    BFF -->|"POST /api/generate-erd\nHeader: X-Internal-API-Secret"| API
    API -->|"ERD JSON"| BFF
    BFF -->|"ERD JSON"| B
```

### Layer 1 — Same-Origin Frontend BFF Proxy (`frontend/api/`) + Shared Secret Header
- Add two tiny serverless proxy functions inside the existing frontend project:
  - `frontend/api/generate-erd.js`
  - `frontend/api/rebuild-schema.js`
- Switch `frontend/src/api/erdApi.js` to call same-origin paths (`/api/generate-erd`, `/api/rebuild-schema`) instead of `VITE_API_BASE_URL`.
  - **Bonus:** The backend URL (`INTERNAL_API_BASE_URL=https://text-to-erd-api.vercel.app`) is moved to a **server-only** env var on `text-to-erd-frontend` and disappears completely from client-side JS! Local `vite dev` keeps working via the existing `vite.config.js` `/api` proxy.
- Store a 32-byte random `TEXT_TO_ERD_INTERNAL_SECRET` as a **Secret** env var on **both** `text-to-erd-frontend` and `text-to-erd-api`.
- The BFF attaches `X-Internal-API-Secret: <secret>` when forwarding to FastAPI.
- FastAPI middleware/dependency validates `X-Internal-API-Secret` using `hmac.compare_digest()` on `/api/generate-erd` and `/api/rebuild-schema` **before** calling `get_pipeline()`, rejecting missing/wrong headers with **`HTTP 403 Forbidden`** (when `TEXT_TO_ERD_INTERNAL_SECRET` is configured; stays optional when unset for smooth local development!).
- **Result:** Direct calls to `https://text-to-erd-api.vercel.app/api/generate-erd` are immediately rejected with `403` and consume **zero ONNX compute**.

### Layer 2 — Cloudflare Turnstile on `/api/generate-erd` (Free, Invisible/Managed UX)
- **Why Turnstile:** Free (up to 1M validations/month), does **not** require moving DNS to Cloudflare, works cleanly with React/Vite, and in **Managed (Non-Interactive)** mode passes normal human visitors silently without puzzles.
- **How it works:**
  1. Frontend loads Turnstile widget with public `VITE_TURNSTILE_SITE_KEY` and gets a single-use `turnstileToken`.
  2. Frontend sends `{ text, turnstileToken }` to `POST /api/generate-erd` (BFF).
  3. `frontend/api/generate-erd.js` verifies `turnstileToken` + client IP against `https://challenges.cloudflare.com/turnstile/v0/siteverify` using server-only `TURNSTILE_SECRET_KEY`, checking `success === true` and `hostname === "text-to-erd-frontend.vercel.app"`.
  4. Widget resets automatically after each generation so subsequent generations get a fresh single-use token.
- **UX Note:** Do **not** require Turnstile on `/api/rebuild-schema` (it is deterministic sub-5ms Python math used when users click UNKNOWN clarification buttons — keep it fast behind the BFF shared secret + rate limit + payload cap).

### Layer 3 — Rate Limiting + Global Daily Compute Cap
- **Important serverless caveat:** Pure in-memory rate limiting resets on cold starts and does not coordinate across parallel Vercel Fluid Compute instances.
- **Recommended \$0 Durable Option — Upstash Redis Free Tier (`@upstash/ratelimit`):**
  - Free tier includes `10,000` Redis commands/day (HTTP REST, zero persistent sockets, first-class Vercel integration).
  - Enforce in `frontend/api/generate-erd.js` (and softer limits on `rebuild-schema.js`):
    - **Per-IP burst limit:** `5 requests / minute` and `25 requests / hour` → `HTTP 429 Too Many Requests` (`Retry-After` header).
    - **Global daily safety cap:** e.g. `300–500 inferences / day` across all visitors so even a distributed botnet **cannot** exhaust your `4 CPU-hours/month` Hobby quota.
- **Zero-External-DB Fallback (if skipping Upstash initially):** Use Turnstile (stops automated loops) + a lightweight per-instance sliding-window limiter in the BFF + Vercel's built-in **Attack Challenge Mode** (free in Vercel Dashboard → Firewall if under active attack). Upstash can be plugged in anytime with ~15 lines of code.

### Layer 4 — Backend Payload & Health-Check Hardening (`src/api/main.py`)
1. **Raw request body size guard:** Reject raw HTTP bodies `> 64 KB` (`413 Payload Too Large`) via lightweight ASGI/FastAPI middleware before JSON deserialization.
2. **Tighten input bounds:**
   - `/api/generate-erd`: consider tightening `max_length` from `5000` → `2500`–`3000` chars (covers multi-paragraph system specs while capping worst-case Model 2 pair explosion).
   - `/api/rebuild-schema`: validate bounded counts (e.g., max `50` entities, max `100` relationships, max `100` overrides).
3. **Protect `/api/health` from cold-start abuse:** Make unauthenticated `GET /api/health` check file existence (`model.onnx` + `config.json`) **without** calling `get_pipeline()`, and only run full model-load verification when `X-Internal-API-Secret` is supplied (or via a separate authenticated check). That prevents random crawlers from waking up `877 MB` ONNX sessions just by pinging `/api/health`.
4. **Tighten CORS on backend:** Once all production traffic flows server-to-server through the frontend BFF, browser requests no longer need direct CORS access to `text-to-erd-api.vercel.app` (keep only `http://localhost:5173` for local dev if desired).

---

## 3. Why Simpler Alternatives Are Insufficient

| Alternative | Why It Fails Alone |
|---|---|
| **CORS only** | Completely bypassed by `curl`/Python/Node scripts. |
| **API key in `VITE_*` frontend env var** | Exposed in plain text in the downloaded JS bundle; trivially copied in seconds. |
| **`Referer` / `Origin` header check** | Trivially spoofed (`curl -H "Origin: https://text-to-erd-frontend.vercel.app"`). |
| **Vercel Deployment Protection** | On Hobby, Standard Protection covers Preview deployments (not public Production), and Password/Vercel Auth blocks normal public visitors. |
| **Backend-only Turnstile (without BFF + shared secret)** | Works for `/api/generate-erd` alone, **but** leaves `/api/rebuild-schema` and `/api/health` exposed directly, exposes the backend URL, and couples Cloudflare HTTP calls into your Python ML runtime. The thin BFF proxy + shared secret is cleaner, faster, and hides the backend completely. |

---

## 4. Phased Implementation Plan (Ready When Approved)

### Phase 1 — Backend Protection (`src/api/main.py` + `tests/`)
1. Add optional `TEXT_TO_ERD_INTERNAL_SECRET` constant-time header check (`X-Internal-API-Secret`) on `/api/generate-erd` and `/api/rebuild-schema` (`403` on missing/invalid when env var is set; local dev/tests unaffected when unset).
2. Add `64 KB` raw body size limit middleware (`413`) and `/api/rebuild-schema` structural bounds.
3. Make unauthenticated `/api/health` lightweight (file check only; skip `get_pipeline()` unless authenticated or in local dev).
4. Add unit/API tests covering `403` missing/wrong secret, `200` valid secret, `413` oversized body, and lightweight `/api/health`.

### Phase 2 — Frontend BFF Proxy + Turnstile + Rate Limiting (`frontend/`)
1. Create `frontend/api/generate-erd.js` (rate limit → Turnstile `siteverify` → forward with `X-Internal-API-Secret` to `INTERNAL_API_BASE_URL`) and `frontend/api/rebuild-schema.js` (rate limit → forward with `X-Internal-API-Secret`).
2. Update `frontend/src/api/erdApi.js` to default to same-origin `""` (calling `/api/generate-erd` and `/api/rebuild-schema`) and pass `turnstileToken`, plus handle `403`/`429` cleanly in UI error messages.
3. Add Cloudflare Turnstile (Managed/Invisible widget) to `frontend/src/App.jsx` using public `VITE_TURNSTILE_SITE_KEY` (gracefully disabled in local dev when `VITE_TURNSTILE_SITE_KEY` is unset).

### Phase 3 — Vercel Env Vars & Verification (Zero Cost)
1. **User setup (2 minutes, free):** Create a free Cloudflare Turnstile widget (hostname `text-to-erd-frontend.vercel.app`) to get `sitekey` + `secret key`, and optionally a free Upstash Redis DB via Vercel Marketplace.
2. Set `TEXT_TO_ERD_INTERNAL_SECRET` on **both** Vercel projects; set `INTERNAL_API_BASE_URL`, `TURNSTILE_SECRET_KEY`, `VITE_TURNSTILE_SITE_KEY` (and optional Upstash env vars) on `text-to-erd-frontend`; remove `VITE_API_BASE_URL` from `text-to-erd-frontend`.
3. Redeploy backend and frontend, then verify:
   - Direct `curl POST https://text-to-erd-api.vercel.app/api/generate-erd` → **`403 Forbidden`**
   - Direct `curl POST https://text-to-erd-frontend.vercel.app/api/generate-erd` without valid Turnstile token → **`403 Forbidden`**
   - Burst requests → **`429 Too Many Requests`**
   - Normal visitor using `https://text-to-erd-frontend.vercel.app` → seamless ERD generation, UNKNOWN clarification, SQL preview/download, and Mermaid diagram!
