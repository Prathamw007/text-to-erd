import assert from "node:assert/strict";
import { Readable } from "node:stream";
import test from "node:test";

import { extractTrustedClientIp } from "../_lib/clientIp.js";
import {
  CPU_PRE_RESERVE_MS,
  CPU_SAFETY_BUFFER_MS,
  CPU_SAFETY_MULTIPLIER,
  DAILY_CPU_BUDGET_MINUTES,
  DAILY_CPU_BUDGET_MS,
  EFFECTIVE_MONTHLY_CPU_CAP_MS,
  GLOBAL_DAILY_GENERATION_LIMIT,
  MONTHLY_CPU_BUDGET_MINUTES,
  MONTHLY_CPU_BUDGET_MS,
  PER_IP_PER_HOUR_LIMIT,
  PER_IP_PER_MINUTE_LIMIT,
  getUtcCpuDayKey,
  getUtcMonthKey,
  reserveMonthlyCpuBudget,
} from "../_lib/upstash.js";
import { createGenerateErdHandler } from "../generate-erd.js";
import { createRebuildSchemaHandler } from "../rebuild-schema.js";
import { ApiError, generateErd, rebuildSchema } from "../../src/api/erdApi.js";

/**
 * Atomic in-memory Redis emulator matching Upstash Redis Lua script execution.
 * Because JS is single-threaded and each `eval` runs synchronously before yielding,
 * `Promise.all` tests accurately exercise atomic reservation and check-then-increment semantics.
 */
class MockUpstashRedis {
  constructor({ failOnEval = false } = {}) {
    this.store = new Map();
    this.ttls = new Map();
    this.failOnEval = failOnEval;
    this.evalCount = 0;
  }

  async eval(script, keys, args) {
    this.evalCount += 1;
    if (this.failOnEval) {
      throw new Error("Simulated Upstash Redis network failure (secret-url-redacted)");
    }

    const key = keys[0];

    // 1. Global daily generation cap script
    if (script.includes("redis.call('INCR', key)")) {
      const limit = Number(args[0]);
      const ttl = Number(args[1]);
      const current = Number(this.store.get(key) ?? 0);
      if (current >= limit) {
        return [0, current];
      }
      const updated = current + 1;
      this.store.set(key, updated);
      if (!this.ttls.has(key)) this.ttls.set(key, ttl);
      return [1, updated];
    }

    // 2. Atomic dual daily + monthly CPU budget reservation script
    if (script.includes("redis.call('INCRBY', day_key, reserve)")) {
      const dayKey = keys[0];
      const monthKey = keys[1];
      const reserve = Number(args[0]);
      const dailyCap = Number(args[1]);
      const monthlyCap = Number(args[2]);
      const dailyTtl = Number(args[3]);
      const monthlyTtl = Number(args[4]);

      const dayCurrent = Number(this.store.get(dayKey) ?? 0);
      const monthCurrent = Number(this.store.get(monthKey) ?? 0);

      if (monthCurrent + reserve > monthlyCap) {
        return [0, "monthly", dayCurrent, monthCurrent];
      }
      if (dayCurrent + reserve > dailyCap) {
        return [0, "daily", dayCurrent, monthCurrent];
      }

      const dayUpdated = dayCurrent + reserve;
      const monthUpdated = monthCurrent + reserve;
      this.store.set(dayKey, dayUpdated);
      this.store.set(monthKey, monthUpdated);
      if (!this.ttls.has(dayKey)) this.ttls.set(dayKey, dailyTtl);
      if (!this.ttls.has(monthKey)) this.ttls.set(monthKey, monthlyTtl);
      return [1, "ok", dayUpdated, monthUpdated];
    }

    // 3. Atomic dual daily + monthly CPU budget reconciliation script
    if (script.includes("local day_updated = day_current + delta")) {
      const dayKey = keys[0];
      const monthKey = keys[1];
      const delta = Number(args[0]);
      const dailyTtl = Number(args[1]);
      const monthlyTtl = Number(args[2]);

      const dayUpdated = Math.max(0, Number(this.store.get(dayKey) ?? 0) + delta);
      const monthUpdated = Math.max(0, Number(this.store.get(monthKey) ?? 0) + delta);
      this.store.set(dayKey, dayUpdated);
      this.store.set(monthKey, monthUpdated);
      if (!this.ttls.has(dayKey)) this.ttls.set(dayKey, dailyTtl);
      if (!this.ttls.has(monthKey)) this.ttls.set(monthKey, monthlyTtl);
      return [dayUpdated, monthUpdated];
    }

    throw new Error(`Unexpected Lua script in MockUpstashRedis: ${script.slice(0, 60)}`);
  }
}

class MockSlidingWindowLimiter {
  constructor(limit, windowMs, { fail = false } = {}) {
    this.limitCount = limit;
    this.windowMs = windowMs;
    this.fail = fail;
    this.hits = new Map();
  }

  async limit(identifier) {
    if (this.fail) {
      throw new Error("Simulated Upstash Ratelimit outage");
    }
    const now = Date.now();
    const list = (this.hits.get(identifier) || []).filter(
      (ts) => now - ts < this.windowMs
    );
    if (list.length >= this.limitCount) {
      this.hits.set(identifier, list);
      return { success: false, reset: list[0] + this.windowMs };
    }
    list.push(now);
    this.hits.set(identifier, list);
    return { success: true, reset: now + this.windowMs };
  }
}

function makeMockLimiters({
  minLimit = PER_IP_PER_MINUTE_LIMIT,
  hourLimit = PER_IP_PER_HOUR_LIMIT,
  rebuildLimit = 60,
  fail = false,
} = {}) {
  return {
    perMinute: new MockSlidingWindowLimiter(minLimit, 60_000, { fail }),
    perHour: new MockSlidingWindowLimiter(hourLimit, 3_600_000, { fail }),
    rebuildPerMinute: new MockSlidingWindowLimiter(rebuildLimit, 60_000, { fail }),
  };
}

function makeReq({
  method = "POST",
  headers = {},
  body = null,
  rawString = null,
  remoteAddress = "127.0.0.1",
} = {}) {
  if (rawString !== null) {
    const stream = Readable.from([Buffer.from(rawString, "utf8")]);
    stream.method = method;
    stream.headers = headers;
    stream.socket = { remoteAddress };
    return stream;
  }
  return {
    method,
    headers,
    body,
    socket: { remoteAddress },
  };
}

function makeRes() {
  const headers = {};
  let statusCode = 200;
  let bodyText = "";
  return {
    setHeader(k, v) {
      headers[k.toLowerCase()] = v;
    },
    status(code) {
      statusCode = code;
      return this;
    },
    send(payload) {
      bodyText = payload;
      return this;
    },
    get statusCode() {
      return statusCode;
    },
    get headers() {
      return headers;
    },
    json() {
      return JSON.parse(bodyText);
    },
  };
}

const BASE_ENV = {
  VERCEL: "1",
  VERCEL_ENV: "production",
  INTERNAL_API_BASE_URL: "https://internal-private-backend.example",
  TEXT_TO_ERD_INTERNAL_SECRET: "top-secret-shared-key-xyz",
  TURNSTILE_SECRET_KEY: "cf-secret-key-xyz",
  TURNSTILE_ALLOWED_HOSTNAMES: "text-to-erd-frontend.vercel.app",
};

const SAMPLE_ERD_RESPONSE = {
  extracted_facts: { entities: [], attributes: [], relationships: [], ambiguities: [] },
  relational_schema: {
    tables: [{ id: "tbl_1", name: "university", columns: [] }],
    foreign_keys: [],
    relationship_constraints: [],
    unresolved_items: [],
    diagnostics: [],
  },
  sql_ddl: "CREATE TABLE university (university_id INTEGER PRIMARY KEY);",
  mermaid_erd: "erDiagram",
  unresolved_items: [],
  diagnostics: [],
};

function makeTurnstileFetch({ success = true, hostname = "text-to-erd-frontend.vercel.app" } = {}) {
  return async () => ({
    ok: true,
    json: async () => ({ success, hostname }),
  });
}

function makeBackendFetch({
  status = 200,
  data = SAMPLE_ERD_RESPONSE,
  cpuMs = 240,
  delayMs = 0,
  onCall = null,
} = {}) {
  return async (url, init) => {
    if (onCall) onCall(url, init);
    if (delayMs > 0) {
      await new Promise((r) => setTimeout(r, delayMs));
    }
    const respHeaders = new Headers();
    if (cpuMs !== null && cpuMs !== undefined) {
      respHeaders.set("X-Backend-CPU-Ms", String(cpuMs));
    }
    return {
      ok: status >= 200 && status < 300,
      status,
      headers: respHeaders,
      json: async () => data,
    };
  };
}

test("daily (7 min) and monthly (207 min effective / 210 min nominal) CPU budget constants are exact", () => {
  assert.equal(DAILY_CPU_BUDGET_MINUTES, 7);
  assert.equal(DAILY_CPU_BUDGET_MS, 420_000);
  assert.equal(MONTHLY_CPU_BUDGET_MINUTES, 210);
  assert.equal(MONTHLY_CPU_BUDGET_MS, 12_600_000);
  assert.equal(CPU_SAFETY_BUFFER_MS, 180_000);
  assert.equal(EFFECTIVE_MONTHLY_CPU_CAP_MS, 12_420_000);
  assert.equal(CPU_SAFETY_MULTIPLIER, 1.25);
  assert.equal(CPU_PRE_RESERVE_MS, 5000);
});

test("trusted IP extraction ignores spoofable X-Forwarded-For and prefers x-vercel-forwarded-for", () => {
  const req = makeReq({
    headers: {
      "x-forwarded-for": "1.1.1.1, 2.2.2.2",
      "x-vercel-forwarded-for": "198.51.100.42",
    },
  });
  assert.equal(extractTrustedClientIp(req, { VERCEL: "1" }), "198.51.100.42");

  // Spoofed X-Forwarded-For alone on Vercel must NOT be trusted
  const spoofedOnly = makeReq({
    headers: { "x-forwarded-for": "9.9.9.9" },
  });
  assert.equal(extractTrustedClientIp(spoofedOnly, { VERCEL: "1" }), "unknown");
});

test("normal generate-erd forwards secret, strips turnstileToken & X-Backend-CPU-Ms, and reconciles CPU budget", async () => {
  const redis = new MockUpstashRedis();
  const limiters = makeMockLimiters();
  const captured = [];
  const fixedNow = new Date("2026-12-13T12:00:00.000Z");

  const handler = createGenerateErdHandler({
    env: BASE_ENV,
    redis,
    limiters,
    now: () => fixedNow,
    turnstileFetchImpl: makeTurnstileFetch({ success: true }),
    backendFetchImpl: makeBackendFetch({
      cpuMs: 240,
      onCall: (url, init) => captured.push({ url, init }),
    }),
  });

  const req = makeReq({
    headers: { "x-vercel-forwarded-for": "203.0.113.7" },
    body: {
      text: "A university has many departments and offers courses.",
      turnstileToken: "valid-cf-token",
    },
  });
  const res = makeRes();

  await handler(req, res);

  assert.equal(res.statusCode, 200);
  assert.deepEqual(res.json(), SAMPLE_ERD_RESPONSE);
  // Internal CPU header must NEVER leak to browser
  assert.equal(res.headers["x-backend-cpu-ms"], undefined);

  // Verify backend received shared secret and sanitized payload (no turnstileToken)
  assert.equal(captured.length, 1);
  assert.equal(
    captured[0].url,
    "https://internal-private-backend.example/api/generate-erd"
  );
  assert.equal(
    captured[0].init.headers["X-Internal-API-Secret"],
    "top-secret-shared-key-xyz"
  );
  assert.deepEqual(JSON.parse(captured[0].init.body), {
    text: "A university has many departments and offers courses.",
  });

  // 240 ms * 1.25 safety multiplier = 300 ms charged in BOTH UTC daily and monthly keys
  const dayKey = getUtcCpuDayKey(fixedNow);
  const monthKey = getUtcMonthKey(fixedNow);
  assert.equal(dayKey, "text_to_erd:cpu_budget:day:2026-12-13");
  assert.equal(monthKey, "text_to_erd:cpu_budget:2026-12");
  assert.equal(redis.store.get(dayKey), 300);
  assert.equal(redis.store.get(monthKey), 300);
});

test("invalid, missing, or wrong-hostname Turnstile tokens are rejected with 403 before touching Redis or backend", async () => {
  const redis = new MockUpstashRedis();
  const limiters = makeMockLimiters();
  let backendCalled = false;

  const handlerBadToken = createGenerateErdHandler({
    env: BASE_ENV,
    redis,
    limiters,
    turnstileFetchImpl: makeTurnstileFetch({ success: false }),
    backendFetchImpl: makeBackendFetch({
      onCall: () => {
        backendCalled = true;
      },
    }),
  });

  // Missing token
  const resMissing = makeRes();
  await handlerBadToken(
    makeReq({
      headers: { "x-vercel-forwarded-for": "203.0.113.8" },
      body: { text: "A university has many departments." },
    }),
    resMissing
  );
  assert.equal(resMissing.statusCode, 403);
  assert.equal(backendCalled, false);
  assert.equal(redis.evalCount, 0);

  // Invalid token rejected by Siteverify
  const resInvalid = makeRes();
  await handlerBadToken(
    makeReq({
      headers: { "x-vercel-forwarded-for": "203.0.113.8" },
      body: { text: "A university has many departments.", turnstileToken: "bogus" },
    }),
    resInvalid
  );
  assert.equal(resInvalid.statusCode, 403);
  assert.equal(backendCalled, false);
  assert.equal(redis.evalCount, 0);

  // Hostname mismatch
  const handlerWrongHost = createGenerateErdHandler({
    env: BASE_ENV,
    redis,
    limiters,
    turnstileFetchImpl: makeTurnstileFetch({
      success: true,
      hostname: "attacker-site.example",
    }),
    backendFetchImpl: makeBackendFetch({
      onCall: () => {
        backendCalled = true;
      },
    }),
  });
  const resWrongHost = makeRes();
  await handlerWrongHost(
    makeReq({
      headers: { "x-vercel-forwarded-for": "203.0.113.8" },
      body: { text: "A university has many departments.", turnstileToken: "tok" },
    }),
    resWrongHost
  );
  assert.equal(resWrongHost.statusCode, 403);
  assert.equal(resWrongHost.json().code, "TURNSTILE_HOSTNAME_MISMATCH");
  assert.equal(backendCalled, false);
});

test("rate limits return HTTP 429 for 5/IP/min, 25/IP/hr, and 300/day global cap", async () => {
  // 1. 5/IP/min burst cap
  const redisMin = new MockUpstashRedis();
  const handlerMin = createGenerateErdHandler({
    env: BASE_ENV,
    redis: redisMin,
    limiters: makeMockLimiters(),
    turnstileFetchImpl: makeTurnstileFetch({ success: true }),
    backendFetchImpl: makeBackendFetch({ cpuMs: 100 }),
  });

  for (let i = 0; i < PER_IP_PER_MINUTE_LIMIT; i += 1) {
    const r = makeRes();
    await handlerMin(
      makeReq({
        headers: { "x-vercel-forwarded-for": "198.51.100.10" },
        body: { text: "A university has many departments.", turnstileToken: "ok" },
      }),
      r
    );
    assert.equal(r.statusCode, 200);
  }
  const r6 = makeRes();
  await handlerMin(
    makeReq({
      headers: {
        "x-vercel-forwarded-for": "198.51.100.10",
        "x-forwarded-for": "8.8.8.8", // Spoofed header must NOT bypass limit
      },
      body: { text: "A university has many departments.", turnstileToken: "ok" },
    }),
    r6
  );
  assert.equal(r6.statusCode, 429);
  assert.equal(r6.json().code, "RATE_LIMIT_MINUTE");
  assert.ok(Number(r6.headers["retry-after"]) >= 1);

  // 2. 25/IP/hr cap (raise per-minute mock window so hourly limit triggers)
  const redisHr = new MockUpstashRedis();
  const handlerHr = createGenerateErdHandler({
    env: BASE_ENV,
    redis: redisHr,
    limiters: makeMockLimiters({ minLimit: 100, hourLimit: PER_IP_PER_HOUR_LIMIT }),
    turnstileFetchImpl: makeTurnstileFetch({ success: true }),
    backendFetchImpl: makeBackendFetch({ cpuMs: 100 }),
  });
  for (let i = 0; i < PER_IP_PER_HOUR_LIMIT; i += 1) {
    const r = makeRes();
    await handlerHr(
      makeReq({
        headers: { "x-vercel-forwarded-for": "198.51.100.20" },
        body: { text: "A university has many departments.", turnstileToken: "ok" },
      }),
      r
    );
    assert.equal(r.statusCode, 200);
  }
  const r26 = makeRes();
  await handlerHr(
    makeReq({
      headers: { "x-vercel-forwarded-for": "198.51.100.20" },
      body: { text: "A university has many departments.", turnstileToken: "ok" },
    }),
    r26
  );
  assert.equal(r26.statusCode, 429);
  assert.equal(r26.json().code, "RATE_LIMIT_HOUR");

  // 3. Global 300/day cap across distinct IPs
  const redisDay = new MockUpstashRedis();
  const fixedNow = new Date("2026-12-13T10:00:00.000Z");
  redisDay.store.set("text_to_erd:rl:gen:day:2026-12-13", GLOBAL_DAILY_GENERATION_LIMIT);
  const handlerDay = createGenerateErdHandler({
    env: BASE_ENV,
    redis: redisDay,
    limiters: makeMockLimiters(),
    now: () => fixedNow,
    turnstileFetchImpl: makeTurnstileFetch({ success: true }),
    backendFetchImpl: makeBackendFetch({ cpuMs: 100 }),
  });
  const r301 = makeRes();
  await handlerDay(
    makeReq({
      headers: { "x-vercel-forwarded-for": "203.0.113.99" },
      body: { text: "A university has many departments.", turnstileToken: "ok" },
    }),
    r301
  );
  assert.equal(r301.statusCode, 429);
  assert.equal(r301.json().code, "DAILY_GLOBAL_LIMIT");
});

test("monthly 210-minute CPU budget blocks exhausted requests with 429 and resets automatically on UTC month rollover", async () => {
  const redis = new MockUpstashRedis();
  let backendCalls = 0;
  let currentTime = new Date("2026-12-31T23:59:59.000Z");

  // Pre-fill December budget right at the effective cutoff (12,420,000 ms)
  redis.store.set("text_to_erd:cpu_budget:2026-12", EFFECTIVE_MONTHLY_CPU_CAP_MS - 1000);

  const handler = createGenerateErdHandler({
    env: BASE_ENV,
    redis,
    limiters: makeMockLimiters(),
    now: () => currentTime,
    turnstileFetchImpl: makeTurnstileFetch({ success: true }),
    backendFetchImpl: makeBackendFetch({
      cpuMs: 200,
      onCall: () => {
        backendCalls += 1;
      },
    }),
  });

  // Exhausted in December -> HTTP 429, backend never invoked
  const resDec = makeRes();
  await handler(
    makeReq({
      headers: { "x-vercel-forwarded-for": "198.51.100.50" },
      body: { text: "A library has many books.", turnstileToken: "ok" },
    }),
    resDec
  );
  assert.equal(resDec.statusCode, 429);
  assert.equal(resDec.json().code, "MONTHLY_CPU_BUDGET_EXHAUSTED");
  assert.equal(resDec.json().reset_date_utc, "2027-01-01T00:00:00.000Z");
  assert.equal(backendCalls, 0);

  // Advance clock by 1 second to 2027-01-01T00:00:00.000Z -> new UTC month key resets budget!
  currentTime = new Date("2027-01-01T00:00:00.000Z");
  const resJan = makeRes();
  await handler(
    makeReq({
      headers: { "x-vercel-forwarded-for": "198.51.100.50" },
      body: { text: "A library has many books.", turnstileToken: "ok" },
    }),
    resJan
  );
  assert.equal(resJan.statusCode, 200);
  assert.equal(backendCalls, 1);
  assert.equal(redis.store.get("text_to_erd:cpu_budget:day:2027-01-01"), 250);
  assert.equal(redis.store.get("text_to_erd:cpu_budget:2027-01"), 250); // 200 * 1.25
});

test("daily 7-minute CPU budget blocks exhausted requests with 429 even when monthly budget remains, and resets at 00:00 UTC", async () => {
  const redis = new MockUpstashRedis();
  let backendCalls = 0;
  let currentTime = new Date("2026-12-13T23:59:59.000Z");

  // Exhaust daily 7-minute cap (420,000 ms) while monthly usage is low (419,000 ms << 12,420,000 ms)
  redis.store.set("text_to_erd:cpu_budget:day:2026-12-13", DAILY_CPU_BUDGET_MS - 1000);
  redis.store.set("text_to_erd:cpu_budget:2026-12", DAILY_CPU_BUDGET_MS - 1000);

  const handler = createGenerateErdHandler({
    env: BASE_ENV,
    redis,
    limiters: makeMockLimiters(),
    now: () => currentTime,
    turnstileFetchImpl: makeTurnstileFetch({ success: true }),
    backendFetchImpl: makeBackendFetch({
      cpuMs: 200,
      onCall: () => {
        backendCalls += 1;
      },
    }),
  });

  // Blocked by daily cap -> HTTP 429, monthly key untouched, backend never invoked
  const resBeforeMidnight = makeRes();
  await handler(
    makeReq({
      headers: { "x-vercel-forwarded-for": "198.51.100.51" },
      body: { text: "A library has many books.", turnstileToken: "ok" },
    }),
    resBeforeMidnight
  );
  assert.equal(resBeforeMidnight.statusCode, 429);
  assert.equal(resBeforeMidnight.json().code, "DAILY_CPU_BUDGET_EXHAUSTED");
  assert.equal(resBeforeMidnight.json().reset_date_utc, "2026-12-14T00:00:00.000Z");
  assert.equal(Number(resBeforeMidnight.headers["retry-after"]), 1);
  assert.equal(backendCalls, 0);
  assert.equal(redis.store.get("text_to_erd:cpu_budget:2026-12"), DAILY_CPU_BUDGET_MS - 1000);

  // Advance clock 1 second to 00:00:00 UTC next day -> daily resets while monthly keeps accumulating
  currentTime = new Date("2026-12-14T00:00:00.000Z");
  const resAfterMidnight = makeRes();
  await handler(
    makeReq({
      headers: { "x-vercel-forwarded-for": "198.51.100.51" },
      body: { text: "A library has many books.", turnstileToken: "ok" },
    }),
    resAfterMidnight
  );
  assert.equal(resAfterMidnight.statusCode, 200);
  assert.equal(backendCalls, 1);
  assert.equal(redis.store.get("text_to_erd:cpu_budget:day:2026-12-14"), 250);
  assert.equal(
    redis.store.get("text_to_erd:cpu_budget:2026-12"),
    DAILY_CPU_BUDGET_MS - 1000 + 250
  );
});

test("concurrent requests near the 7-minute daily CPU budget cannot exceed 420,000 ms via race conditions", async () => {
  const redis = new MockUpstashRedis();
  const fixedNow = new Date("2026-12-15T14:00:00.000Z");
  const dayKey = getUtcCpuDayKey(fixedNow);
  const monthKey = getUtcMonthKey(fixedNow);

  // Leave 11,000 ms remaining under daily 420,000 ms cap (reserve = 5,000 ms -> max 2 admitted)
  redis.store.set(dayKey, DAILY_CPU_BUDGET_MS - 11_000);
  redis.store.set(monthKey, DAILY_CPU_BUDGET_MS - 11_000);

  let backendCalls = 0;
  const handler = createGenerateErdHandler({
    env: BASE_ENV,
    redis,
    limiters: makeMockLimiters({ minLimit: 100, hourLimit: 100 }),
    now: () => fixedNow,
    turnstileFetchImpl: makeTurnstileFetch({ success: true }),
    backendFetchImpl: makeBackendFetch({
      cpuMs: 1200, // 1200 * 1.25 = 1500 ms reconciled
      delayMs: 25,
      onCall: () => {
        backendCalls += 1;
      },
    }),
  });

  const responses = await Promise.all(
    Array.from({ length: 15 }, (_, idx) => {
      const res = makeRes();
      const req = makeReq({
        headers: { "x-vercel-forwarded-for": `203.0.113.${idx + 1}` },
        body: { text: "A university has many departments.", turnstileToken: "ok" },
      });
      return handler(req, res).then(() => res);
    })
  );

  const succeeded = responses.filter((r) => r.statusCode === 200);
  const rejected = responses.filter(
    (r) =>
      r.statusCode === 429 &&
      r.json().code === "DAILY_CPU_BUDGET_EXHAUSTED"
  );

  assert.equal(succeeded.length, 2);
  assert.equal(rejected.length, 13);
  assert.equal(backendCalls, 2);
  assert.equal(redis.store.get(dayKey), DAILY_CPU_BUDGET_MS - 11_000 + 3000);
  assert.equal(redis.store.get(monthKey), DAILY_CPU_BUDGET_MS - 11_000 + 3000);
  assert.ok(redis.store.get(dayKey) <= DAILY_CPU_BUDGET_MS);
});

test("concurrent requests near the monthly CPU budget cannot exceed the effective cap via race conditions", async () => {
  const redis = new MockUpstashRedis();
  const fixedNow = new Date("2026-12-15T12:00:00.000Z");
  const monthKey = getUtcMonthKey(fixedNow);

  // Leave exactly 11,000 ms remaining under the effective cap; each request reserves 5,000 ms
  // So at most 2 concurrent requests can be admitted (2 * 5,000 = 10,000 <= 11,000)
  redis.store.set(monthKey, EFFECTIVE_MONTHLY_CPU_CAP_MS - 11_000);

  let backendCalls = 0;
  const handler = createGenerateErdHandler({
    env: BASE_ENV,
    redis,
    limiters: makeMockLimiters({ minLimit: 100, hourLimit: 100 }),
    now: () => fixedNow,
    turnstileFetchImpl: makeTurnstileFetch({ success: true }),
    backendFetchImpl: makeBackendFetch({
      cpuMs: 1200, // 1200 * 1.25 = 1500 ms actual charge after completion
      delayMs: 25, // Keep requests overlapping in flight
      onCall: () => {
        backendCalls += 1;
      },
    }),
  });

  const responses = await Promise.all(
    Array.from({ length: 15 }, (_, idx) => {
      const res = makeRes();
      const req = makeReq({
        headers: { "x-vercel-forwarded-for": `203.0.113.${idx + 1}` },
        body: { text: "A university has many departments.", turnstileToken: "ok" },
      });
      return handler(req, res).then(() => res);
    })
  );

  const succeeded = responses.filter((r) => r.statusCode === 200);
  const rejected = responses.filter(
    (r) =>
      r.statusCode === 429 &&
      r.json().code === "MONTHLY_CPU_BUDGET_EXHAUSTED"
  );

  assert.equal(succeeded.length, 2);
  assert.equal(rejected.length, 13);
  assert.equal(backendCalls, 2);
  // Final reconciled value = (cap - 11000) + 2 * 1500 = cap - 8000 (strictly <= cap)
  assert.equal(
    redis.store.get(monthKey),
    EFFECTIVE_MONTHLY_CPU_CAP_MS - 11_000 + 3000
  );
  assert.ok(redis.store.get(monthKey) <= EFFECTIVE_MONTHLY_CPU_CAP_MS);
});

test("backend timeout without X-Backend-CPU-Ms retains conservative 5s reservation", async () => {
  const redis = new MockUpstashRedis();
  const fixedNow = new Date("2026-12-16T08:00:00.000Z");
  const monthKey = getUtcMonthKey(fixedNow);

  const handler = createGenerateErdHandler({
    env: BASE_ENV,
    redis,
    limiters: makeMockLimiters(),
    now: () => fixedNow,
    turnstileFetchImpl: makeTurnstileFetch({ success: true }),
    backendFetchImpl: async () => {
      const err = new Error("Aborted");
      err.name = "AbortError";
      throw err;
    },
  });

  const res = makeRes();
  await handler(
    makeReq({
      headers: { "x-vercel-forwarded-for": "198.51.100.77" },
      body: { text: "A university has many departments.", turnstileToken: "ok" },
    }),
    res
  );
  assert.equal(res.statusCode, 504);
  assert.equal(redis.store.get(getUtcCpuDayKey(fixedNow)), CPU_PRE_RESERVE_MS);
  assert.equal(redis.store.get(monthKey), CPU_PRE_RESERVE_MS);
});

test("Upstash Redis outages fail safely (503) and never expose Redis credentials or run inference", async () => {
  let backendCalled = false;

  // Case 1: Redis throws on eval
  const failingRedis = new MockUpstashRedis({ failOnEval: true });
  const handler1 = createGenerateErdHandler({
    env: BASE_ENV,
    redis: failingRedis,
    limiters: makeMockLimiters({ fail: true }),
    turnstileFetchImpl: makeTurnstileFetch({ success: true }),
    backendFetchImpl: makeBackendFetch({
      onCall: () => {
        backendCalled = true;
      },
    }),
  });
  const res1 = makeRes();
  await handler1(
    makeReq({
      headers: { "x-vercel-forwarded-for": "198.51.100.88" },
      body: { text: "A university has many departments.", turnstileToken: "ok" },
    }),
    res1
  );
  assert.equal(res1.statusCode, 503);
  assert.equal(backendCalled, false);
  assert.ok(!JSON.stringify(res1.json()).includes("secret-url-redacted"));

  // Case 2: Missing Redis credentials on budget tracker fails closed
  const budgetFail = await reserveMonthlyCpuBudget({ env: {} });
  assert.equal(budgetFail.ok, false);
  assert.equal(budgetFail.status, 503);
});

test("oversized payloads (>64 KB) return 413 on both generate-erd and rebuild-schema", async () => {
  const redis = new MockUpstashRedis();
  const limiters = makeMockLimiters();
  const genHandler = createGenerateErdHandler({
    env: BASE_ENV,
    redis,
    limiters,
    turnstileFetchImpl: makeTurnstileFetch({ success: true }),
    backendFetchImpl: makeBackendFetch(),
  });
  const rbHandler = createRebuildSchemaHandler({
    env: BASE_ENV,
    redis,
    limiters,
    backendFetchImpl: makeBackendFetch(),
  });

  const bigJson = JSON.stringify({ text: "a".repeat(70_000) });

  const r1 = makeRes();
  await genHandler(makeReq({ rawString: bigJson }), r1);
  assert.equal(r1.statusCode, 413);

  const r2 = makeRes();
  await rbHandler(makeReq({ rawString: bigJson }), r2);
  assert.equal(r2.statusCode, 413);
});

test("lightweight /api/rebuild-schema continues working without Turnstile even when daily CPU, monthly CPU & daily request budgets are exhausted", async () => {
  const redis = new MockUpstashRedis();
  const fixedNow = new Date("2026-12-20T12:00:00.000Z");
  redis.store.set("text_to_erd:cpu_budget:day:2026-12-20", DAILY_CPU_BUDGET_MS);
  redis.store.set("text_to_erd:cpu_budget:2026-12", EFFECTIVE_MONTHLY_CPU_CAP_MS);
  redis.store.set("text_to_erd:rl:gen:day:2026-12-20", GLOBAL_DAILY_GENERATION_LIMIT);

  let receivedSecret = "";
  const rbHandler = createRebuildSchemaHandler({
    env: BASE_ENV,
    redis,
    limiters: makeMockLimiters(),
    now: () => fixedNow,
    backendFetchImpl: makeBackendFetch({
      cpuMs: null,
      onCall: (_url, init) => {
        receivedSecret = init.headers["X-Internal-API-Secret"];
      },
    }),
  });

  const res = makeRes();
  await rbHandler(
    makeReq({
      headers: { "x-vercel-forwarded-for": "198.51.100.66" },
      body: {
        extracted_facts: { entities: [], attributes: [], relationships: [], ambiguities: [] },
        cardinality_overrides: { rel_1: "M:N" },
      },
    }),
    res
  );

  assert.equal(res.statusCode, 200);
  assert.equal(receivedSecret, "top-secret-shared-key-xyz");
  assert.deepEqual(res.json(), SAMPLE_ERD_RESPONSE);
});

test("frontend erdApi.js uses same-origin paths and surfaces HTTP 429 monthly capacity & rate-limit details cleanly", async () => {
  const origFetch = globalThis.fetch;
  try {
    // 1. Monthly CPU budget exhausted (429)
    let calledUrl = "";
    globalThis.fetch = async (url) => {
      calledUrl = url;
      return {
        ok: false,
        status: 429,
        headers: new Headers({ "Retry-After": "86400" }),
        json: async () => ({
          detail: "Monthly processing capacity has been reached.",
          code: "MONTHLY_CPU_BUDGET_EXHAUSTED",
          retry_after_seconds: 86400,
          reset_date_utc: "2027-01-01T00:00:00.000Z",
        }),
      };
    };

    await assert.rejects(
      () => generateErd("A university has many departments.", { turnstileToken: "t1" }),
      (err) => {
        assert.ok(err instanceof ApiError);
        assert.equal(err.status, 429);
        assert.equal(err.code, "MONTHLY_CPU_BUDGET_EXHAUSTED");
        assert.equal(err.resetDateUtc, "2027-01-01T00:00:00.000Z");
        assert.match(err.message, /Monthly processing capacity/i);
        return true;
      }
    );
    assert.equal(calledUrl, "/api/generate-erd");

    // 1b. Daily 7-minute CPU budget exhausted (429)
    globalThis.fetch = async (url) => {
      calledUrl = url;
      return {
        ok: false,
        status: 429,
        headers: new Headers({ "Retry-After": "3600" }),
        json: async () => ({
          detail: "Daily processing capacity has been reached for today (UTC).",
          code: "DAILY_CPU_BUDGET_EXHAUSTED",
          retry_after_seconds: 3600,
          reset_date_utc: "2026-12-14T00:00:00.000Z",
        }),
      };
    };

    await assert.rejects(
      () => generateErd("A university has many departments.", { turnstileToken: "t2" }),
      (err) => {
        assert.ok(err instanceof ApiError);
        assert.equal(err.status, 429);
        assert.equal(err.code, "DAILY_CPU_BUDGET_EXHAUSTED");
        assert.equal(err.resetDateUtc, "2026-12-14T00:00:00.000Z");
        assert.match(err.message, /Daily processing capacity/i);
        return true;
      }
    );

    // 2. Rebuild schema uses same-origin path without Turnstile token
    let rebuildBody = null;
    globalThis.fetch = async (url, init) => {
      calledUrl = url;
      rebuildBody = JSON.parse(init.body);
      return {
        ok: true,
        status: 200,
        headers: new Headers(),
        json: async () => SAMPLE_ERD_RESPONSE,
      };
    };
    const rebuilt = await rebuildSchema({ entities: [] }, { rel_1: "1:N" });
    assert.equal(calledUrl, "/api/rebuild-schema");
    assert.deepEqual(rebuildBody, {
      extracted_facts: { entities: [] },
      cardinality_overrides: { rel_1: "1:N" },
    });
    assert.deepEqual(rebuilt, SAMPLE_ERD_RESPONSE);
  } finally {
    globalThis.fetch = origFetch;
  }
});
