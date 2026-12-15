/**
 * Vercel Serverless BFF Proxy for POST /api/generate-erd
 *
 * Defense-in-depth pipeline (executes before touching the ML backend):
 *  1. Enforce POST method and 64 KB raw body limit (HTTP 413)
 *  2. Validate input text bounds (10..5000 chars, HTTP 422)
 *  3. Verify Cloudflare Turnstile token via Siteverify (HTTP 403 / 503)
 *  4. Enforce Upstash rate limits: 5/IP/min, 25/IP/hr, 300/UTC-day global (HTTP 429)
 *  5. Atomically reserve against the 210-min/month UTC CPU budget (HTTP 429)
 *  6. Forward { text } to private FastAPI backend with X-Internal-API-Secret
 *  7. Reconcile measured backend process CPU time (X-Backend-CPU-Ms) in Upstash
 *     and strip internal headers before returning the exact ERD JSON contract.
 */

import { forwardToBackend, sendJson } from "./_lib/backend.js";
import {
  MAX_BODY_BYTES,
  RequestBodyError,
  readJsonBodyWithLimit,
} from "./_lib/body.js";
import { extractTrustedClientIp } from "./_lib/clientIp.js";
import { verifyTurnstileToken } from "./_lib/turnstile.js";
import {
  checkGenerationRateLimits,
  reconcileMonthlyCpuBudget,
  reserveMonthlyCpuBudget,
} from "./_lib/upstash.js";

const MIN_TEXT_LENGTH = 10;
const MAX_TEXT_LENGTH = 5000;

export const config = {
  api: {
    bodyParser: false,
  },
};

export function createGenerateErdHandler(deps = {}) {
  return async function generateErdHandler(req, res) {
    const env = deps.env || process.env;
    const now = typeof deps.now === "function" ? deps.now() : new Date();
    const fetchImpl = deps.fetchImpl || globalThis.fetch;

    if (String(req.method || "").toUpperCase() !== "POST") {
      return sendJson(
        res,
        405,
        { detail: "Method not allowed. Use POST." },
        { Allow: "POST" }
      );
    }

    let body;
    try {
      body = await readJsonBodyWithLimit(req, MAX_BODY_BYTES);
    } catch (err) {
      if (err instanceof RequestBodyError) {
        return sendJson(res, err.status, { detail: err.message });
      }
      return sendJson(res, 400, { detail: "Invalid request payload." });
    }

    const text = body?.text;
    if (typeof text !== "string") {
      return sendJson(res, 422, {
        detail: "text: Field must be a string.",
      });
    }
    if (text.length < MIN_TEXT_LENGTH) {
      return sendJson(res, 422, {
        detail: `text: String should have at least ${MIN_TEXT_LENGTH} characters`,
      });
    }
    if (text.length > MAX_TEXT_LENGTH) {
      return sendJson(res, 422, {
        detail: `text: String should have at most ${MAX_TEXT_LENGTH} characters`,
      });
    }

    const clientIp = extractTrustedClientIp(req, env);

    // 1. Cloudflare Turnstile human verification
    const turnstileCheck = await (deps.verifyTurnstileToken ||
      verifyTurnstileToken)({
      token: body?.turnstileToken,
      remoteIp: clientIp,
      env,
      fetchImpl: deps.turnstileFetchImpl || fetchImpl,
    });
    if (!turnstileCheck.ok) {
      return sendJson(res, turnstileCheck.status, {
        detail: turnstileCheck.message,
        code: turnstileCheck.code,
      });
    }

    // 2. Upstash per-IP (5/min, 25/hr) + global daily (300/day) rate limits
    const rateCheck = await (deps.checkGenerationRateLimits ||
      checkGenerationRateLimits)(clientIp, {
      env,
      redis: deps.redis,
      limiters: deps.limiters,
      now,
    });
    if (!rateCheck.ok) {
      return sendJson(
        res,
        rateCheck.status,
        {
          detail: rateCheck.message,
          code: rateCheck.code,
          retry_after_seconds: rateCheck.retryAfterSeconds,
        },
        rateCheck.retryAfterSeconds
          ? { "Retry-After": rateCheck.retryAfterSeconds }
          : {}
      );
    }

    // 3. Atomic 210-minute/month UTC CPU budget reservation
    const cpuReservation = await (deps.reserveMonthlyCpuBudget ||
      reserveMonthlyCpuBudget)({
      env,
      redis: deps.redis,
      now,
      config: deps.cpuBudgetConfig,
    });
    if (!cpuReservation.ok) {
      return sendJson(
        res,
        cpuReservation.status,
        {
          detail: cpuReservation.message,
          code: cpuReservation.code,
          retry_after_seconds: cpuReservation.retryAfterSeconds,
          reset_date_utc: cpuReservation.resetDateUtc,
        },
        cpuReservation.retryAfterSeconds
          ? { "Retry-After": cpuReservation.retryAfterSeconds }
          : {}
      );
    }

    // 4. Forward sanitized payload ({ text } only) to private FastAPI backend
    let backendCpuMs = null;
    try {
      const upstream = await (deps.forwardToBackend || forwardToBackend)(
        "/api/generate-erd",
        { text },
        {
          env,
          fetchImpl: deps.backendFetchImpl || fetchImpl,
          timeoutMs: deps.timeoutMs ?? 55000,
        }
      );
      backendCpuMs = upstream.backendCpuMs;
      return sendJson(res, upstream.status, upstream.data);
    } finally {
      await (deps.reconcileMonthlyCpuBudget || reconcileMonthlyCpuBudget)(
        cpuReservation,
        backendCpuMs,
        { env, redis: deps.redis }
      );
    }
  };
}

export default createGenerateErdHandler();
