# Text-to-ERD — Daily (7-Minute) & Monthly (210-Minute) CPU Usage Budget Report

**Status:** Implemented and verified locally. **Not deployed yet** — awaiting user review and deployment approval.

---

## 1. Budget Policy (Dual Simultaneous Limits)

Vercel Hobby provides approximately **4 hours (240 minutes)** of Fluid Active CPU per 30-day billing period. Both budgets below apply **simultaneously** on every expensive ERD-generation request (`POST /api/generate-erd`):

- **Daily estimated CPU budget:** **7 minutes (420 seconds / 420,000 ms)** per UTC day (resets automatically at `00:00:00 UTC`).
- **Monthly nominal CPU budget:** **210 minutes (12,600 seconds / 12,600,000 ms)** — corresponding to `7 min/day × 30 days`, leaving **30 minutes** of Vercel Hobby's 240-minute allowance unused.
- **Monthly effective cutoff:** **207 minutes (12,420,000 ms)** — includes a **3-minute (180,000 ms) internal safety buffer** inside the 210-minute cap so in-flight completions and minor measurement drift cannot push cumulative monthly usage past 210 minutes.
- **Exhaustion behavior:** If **either** the 7-minute daily budget **or** the 207-minute monthly budget would be exceeded, new ERD-generation requests are rejected immediately with **`HTTP 429 Too Many Requests`** (`DAILY_CPU_BUDGET_EXHAUSTED` or `MONTHLY_CPU_BUDGET_EXHAUSTED`) before touching the FastAPI backend or loading ONNX models.

---

## 2. CPU Measurement Method & Concurrency Investigation

### 2.1 Why HTTP Duration and Thread CPU Time Are Insufficient

Empirical benchmark against the actual Wave 3 ONNX pipeline (`models/onnx/ner_wave3` + `models/onnx/relation_wave3`, run on local multi-core CPU):

| Workload | Wall-Clock Duration (`perf_counter`) | Calling Thread CPU (`thread_time`) | Process CPU (`getrusage` / `process_time`) | Ratio (`Process / Wall`) |
|---|---:|---:|---:|---:|
| Cold ONNX model load | 604.97 ms | 422.35 ms | **494.05 ms** | 0.82× |
| Short prompt (2 sentences) | 30.35 ms | 20.34 ms | **103.20 ms** | **3.40×** |
| Medium prompt (University) | 38.31 ms | 38.01 ms | **210.58 ms** | **5.50×** |
| Long prompt (Bookstore) | 75.84 ms | 75.81 ms | **373.49 ms** | **4.92×** |

**Key findings:**
1. **HTTP duration is invalid as a CPU proxy:** It includes network/queue latency on slow calls, while **under-counting multi-threaded ONNX Runtime CPU usage by 3.4×–5.5×** on active inference calls.
2. **`time.thread_time()` is also insufficient:** ONNX Runtime (`CPUExecutionProvider`) executes matrix operations across native C++ intra-op worker threads that are invisible to the calling Python thread's `thread_time()`.
3. **`resource.getrusage(resource.RUSAGE_SELF)` (`ru_utime + ru_stime`) captures full process CPU time**, including Python, spaCy Cython, and all ONNX Runtime C++ worker threads.

### 2.2 Concurrency Attribution Limitation & Chosen Solution

- **Limitation of `getrusage(RUSAGE_SELF)`:** Process CPU counters are process-wide. If two `/api/generate-erd` requests executed simultaneously inside the same Python worker process, each request's `Δ(ru_utime + ru_stime)` would include CPU burned by the other request (double-counting).
- **Implemented mitigation in [src/api/main.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/api/main.py):**
  - `get_pipeline()` + `pipe.run(req.text)` are guarded by an in-process `threading.Lock()` (`_inference_lock`).
  - Because only one ONNX inference executes per Python process at a time, `Δ(ru_utime + ru_stime)` is **directly attributed to that exact request** (including cold-start model loading CPU on the first request in a fresh serverless container!), while also preventing intra-container ONNX thread contention and peak-RAM spikes (`~877 MB` per session).
  - Across multiple concurrent Vercel Fluid Compute containers, each container has its own isolated OS process and independent `getrusage`, and Upstash Redis coordinates both daily and monthly budgets atomically across all containers.
- **Transport to BFF:** FastAPI emits the measured integer milliseconds in an internal response header `X-Backend-CPU-Ms` (even on `400`/`503` errors thrown mid-inference). The frontend BFF reads `X-Backend-CPU-Ms`, reconciles Upstash Redis, and **strips the header** before returning the JSON response to the browser.
- **Measurement classification:** **Directly measured process CPU time + conservative estimation multiplier (`1.25×`).** Direct OS process CPU (`ru_utime + ru_stime`) measures the Python/spaCy/ONNX workload directly, and a `1.25×` multiplier accounts for unmeasured ASGI/HTTP framing, JSON serialization, Node.js BFF execution, and minor variance against Vercel Fluid Active CPU billing.

---

## 3. Upstash Redis Architecture, Key Structure & Reset Logic

Implemented in [frontend/api/_lib/upstash.js](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/api/_lib/upstash.js), reusing the **exact same `@upstash/redis` REST singleton** used for per-IP (`5/min`, `25/hr`) and global (`300/day`) request rate limiting. Upstash credentials (`UPSTASH_REDIS_REST_URL` and `UPSTASH_REDIS_REST_TOKEN`) are configured strictly as server-only secrets on the **`text-to-erd-frontend`** Vercel project (see [api_protection_implementation_report.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/api_protection_implementation_report.md) for step-by-step Upstash setup instructions).

### 3.1 Redis Keys & Reset Schedules

| Budget | Redis Key | Cap | Reset Schedule | Timezone | TTL |
|---|---|---:|---|---|---:|
| **Daily CPU Budget** | `text_to_erd:cpu_budget:day:YYYY-MM-DD` | **420,000 ms** (7 min) | Automatic daily rollover at `00:00:00 UTC` | **UTC** | 48 hours (`172,800 s`) |
| **Monthly CPU Budget** | `text_to_erd:cpu_budget:YYYY-MM` | **12,420,000 ms** effective (207 min inside 210 min nominal) | Automatic calendar-month rollover on the 1st at `00:00:00 UTC` | **UTC** | 40 days (`3,456,000 s`) |

Both keys store integer milliseconds charged + currently reserved. No external cron jobs are required.

### 3.2 Atomic Dual-Key Reserve-and-Reconcile Lua Scripts (Concurrency-Safe)

Both limits are checked and updated together in **single indivisible Redis Lua transactions**, eliminating both race conditions and partial-update bugs while adding **zero** extra Redis commands:

1. **Phase 1 — Atomic Dual Reservation (`CPU_DUAL_RESERVE_SCRIPT`, before calling FastAPI):**
   - `KEYS = [dayKey, monthKey]`
   - Reads both `day_current` and `month_current` inside one atomic `EVAL`.
   - Checks monthly first (`month_current + 5000 > 12420000` → returns `{0, 'monthly'}` without mutating either key → `HTTP 429 MONTHLY_CPU_BUDGET_EXHAUSTED` with `Retry-After` until 1st of next UTC month).
   - Checks daily next (`day_current + 5000 > 420000` → returns `{0, 'daily'}` without mutating either key → `HTTP 429 DAILY_CPU_BUDGET_EXHAUSTED` with `Retry-After` until next `00:00:00 UTC`).
   - Only when **both** caps allow the `5,000 ms` pre-reservation does the script atomically execute `INCRBY` on **both** `dayKey` and `monthKey` and ensure their TTLs are set.
2. **Phase 2 — Atomic Dual Reconciliation (`CPU_DUAL_RECONCILE_SCRIPT`, in `finally` after backend returns):**
   - Computes `finalChargeMs = max(100, ceil(backendCpuMs * 1.25))`.
   - If the backend timed out or failed without returning `X-Backend-CPU-Ms`, keeps `finalChargeMs = 5,000 ms` (fail-safe: never refunds on unknown failures).
   - Computes `deltaMs = finalChargeMs - 5000` and atomically adjusts **both** exact keys captured at reservation time (`reservation.dayKey`, `reservation.monthKey`), clamping each at `>= 0` (safe even when a request straddles UTC midnight or month-end).

### 3.3 Safety Margins Summary

| Safety Mechanism | Value | Purpose |
|---|---:|---|
| Daily CPU Cap (`DAILY_CPU_BUDGET_MS`) | **7 min (`420,000 ms`)** | Prevents burning a full month's quota in a single traffic spike |
| Vercel Hobby Reserve | 30 min | Unallocated portion of Vercel's 240-min monthly allowance |
| Monthly Internal Cutoff Buffer (`CPU_SAFETY_BUFFER_MS`) | 3 min (`180,000 ms`) | Effective monthly cutoff at `207 min` (`12,420,000 ms`) absorbs in-flight overruns |
| CPU Overhead Multiplier (`CPU_SAFETY_MULTIPLIER`) | `1.25×` | Covers FastAPI/ASGI framing, JSON serialization, Node BFF overhead, and billing drift |
| Pre-Execution Reservation (`CPU_PRE_RESERVE_MS`) | `5,000 ms` | Atomically prevents concurrent bursts from exceeding either daily or monthly caps |
| Minimum Charge Floor (`CPU_MIN_CHARGE_MS`) | `100 ms` | Prevents near-zero rounding from under-charging short requests |
| Failed/Timeout Backend Fallback | `5,000 ms` | Retains full reservation on both keys when `X-Backend-CPU-Ms` is absent |
| Upstash Outage Handling | Fail-closed (`HTTP 503`) | Never permits untracked inference if Redis is down or unconfigured |

---

## 4. Lightweight Endpoint Preservation & Frontend UX

- **Unblocked lightweight endpoints:**
  - `GET /api/health` never loads models and never checks or charges either CPU budget.
  - `POST /api/rebuild-schema` performs deterministic Python schema rebuilds (no ML inference), requires no Turnstile challenge, and **continues working normally even when the 7-min daily CPU budget, 207-min monthly CPU budget, and 300/day request cap are all 100% exhausted**.
- **Frontend handling ([erdApi.js](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/api/erdApi.js), [App.jsx](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/App.jsx)):**
  - Displays distinct amber banners for **"Daily capacity reached"** (`DAILY_CPU_BUDGET_EXHAUSTED`, resumes at `00:00 UTC`) and **"Monthly capacity reached"** (`MONTHLY_CPU_BUDGET_EXHAUSTED`, shows next UTC month reset date) while keeping existing diagrams and cardinality clarifications fully interactive.
  - Zero Redis credentials, internal secrets, raw millisecond counters, or backend URLs are exposed to the browser.

---

## 5. Tests Performed & Results

All tests executed locally against [tests/test_api_protection.py](file:///Users/pratham/Desktop/Projects/text-to-erd/tests/test_api_protection.py) and [frontend/api/_tests/protection.test.mjs](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/api/_tests/protection.test.mjs):

| Scenario | Test Coverage | Result |
|---|---|---|
| Daily & monthly budget constants | Verified `DAILY_CPU_BUDGET_MS = 420,000` (7 min), `MONTHLY_CPU_BUDGET_MS = 12,600,000` (210 min), `EFFECTIVE_MONTHLY_CPU_CAP_MS = 12,420,000` (207 min), `1.25×` multiplier, `5,000 ms` reserve | **PASS** |
| Normal request while both budgets remain | Verified single atomic dual reservation + reconciliation (`240 ms → 300 ms`) on **both** `text_to_erd:cpu_budget:day:YYYY-MM-DD` and `text_to_erd:cpu_budget:YYYY-MM`, plus header stripping | **PASS** |
| Daily 7-minute exhaustion & 00:00 UTC reset | Exhausted `2026-12-13` at `23:59:59Z` while monthly budget had >200 min left → `HTTP 429` (`DAILY_CPU_BUDGET_EXHAUSTED`, `Retry-After: 1`, monthly untouched, 0 backend calls); advanced 1 s to `2026-12-14T00:00:00Z` → daily reset to `250 ms`, monthly accumulated cleanly, `HTTP 200` | **PASS** |
| Monthly 207-minute exhaustion & UTC month reset | Exhausted `2026-12` at `2026-12-31T23:59:59Z` → `HTTP 429` (`MONTHLY_CPU_BUDGET_EXHAUSTED`, 0 backend calls); advanced 1 s to `2027-01-01T00:00:00Z` → `HTTP 200` on new `2027-01` key | **PASS** |
| Concurrency near 7-minute daily cap | Launched **15 simultaneous requests** with `11,000 ms` remaining under `420,000 ms` (`5,000 ms` reserve each) → **exactly 2 admitted**, **13 rejected with `429 DAILY_CPU_BUDGET_EXHAUSTED`**, final daily total strictly `<= 420,000 ms` | **PASS** |
| Concurrency near 207-minute monthly cap | Launched **15 simultaneous requests** with `11,000 ms` remaining under `12,420,000 ms` → **exactly 2 admitted**, **13 rejected with `429 MONTHLY_CPU_BUDGET_EXHAUSTED`**, final monthly total strictly `<= 12,420,000 ms` | **PASS** |
| Backend concurrency CPU attribution | 3 parallel FastAPI requests verified serialized by `_inference_lock` with zero overlap and accurate `X-Backend-CPU-Ms >= 1` | **PASS** |
| Backend timeout without CPU header | Simulated `AbortError` → `504` and conservative `5,000 ms` reservation retained on **both** daily and monthly keys | **PASS** |
| Upstash Redis failure / missing credentials | Simulated Redis outage & missing env vars → `HTTP 503` fail-closed, 0 backend calls, zero secret leakage | **PASS** |
| Frontend `429` handling | Verified `erdApi.js` surfaces both `DAILY_CPU_BUDGET_EXHAUSTED` and `MONTHLY_CPU_BUDGET_EXHAUSTED` cleanly via `ApiError` | **PASS** |
| Lightweight endpoints during total exhaustion | Verified `GET /api/health` (zero model load) and `POST /api/rebuild-schema` (`200`) continue working when daily CPU, monthly CPU, and daily request limits are all exhausted | **PASS** |

---

## 6. Remaining Risks & Limitations

1. **Billing-cycle date offset:** Monthly keys reset on the 1st of each calendar month (UTC), whereas Vercel Hobby's 30-day billing cycle starts on the account signup day. Because the **7-minute daily CPU cap** (`420,000 ms/day`) now strictly bounds daily burn across every 24-hour UTC window, even across a calendar-month boundary no sudden multi-day burst can exhaust Vercel's 240-minute 30-day rolling window (`30 × 7 min = 210 min`, preserving the 30-minute reserve!).
2. **Container cold-start import CPU before the first route runs:** Python module import time (`fastapi`, `spacy`, `onnxruntime`, `transformers`) occurs at ASGI startup before `generate_erd()` executes, outside `_inference_lock`. `get_pipeline()` (the ~494 ms ONNX session + spaCy model load) *is* measured inside `_inference_lock`, and the `1.25×` multiplier + 3-min monthly buffer + 30-min Vercel reserve absorb startup import overhead.
3. **In-process serialization latency:** `_inference_lock` serializes concurrent ONNX requests within a single Python container (separate Fluid Compute containers still execute in parallel), preventing intra-container thread contention and RAM spikes.
4. **Upstash Free Tier command budget:** Checking/reserving BOTH daily and monthly CPU budgets runs inside a **single** Lua `EVAL`, and reconciling both runs inside a **single** Lua `EVAL` — keeping total Redis usage at ~`6–8` commands per valid generation (~`2,400` commands/day at the 300/day hard cap, well within Upstash Free Tier's `10,000` commands/day).
