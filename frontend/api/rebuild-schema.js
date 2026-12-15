/**
 * Vercel Serverless BFF Proxy for POST /api/rebuild-schema
 *
 * Lightweight deterministic schema clarification endpoint:
 *  - Enforces 64 KB raw body limit (HTTP 413) and input array bounds (HTTP 422)
 *  - Applies soft per-IP rate limit (60/min) without requiring Turnstile
 *  - Does NOT consume the daily generation cap or 210-min monthly ML CPU budget
 *  - Forwards to private FastAPI backend with X-Internal-API-Secret
 */

import { forwardToBackend, sendJson } from "./_lib/backend.js";
import {
  MAX_BODY_BYTES,
  RequestBodyError,
  readJsonBodyWithLimit,
} from "./_lib/body.js";
import { extractTrustedClientIp } from "./_lib/clientIp.js";
import { checkRebuildRateLimit } from "./_lib/upstash.js";

const MAX_ENTITIES = 60;
const MAX_ATTRIBUTES = 250;
const MAX_RELATIONSHIPS = 150;
const MAX_AMBIGUITIES = 150;
const MAX_OVERRIDES = 150;
const VALID_CARDINALITIES = new Set(["1:1", "1:N", "N:1", "M:N", "UNKNOWN"]);

export const config = {
  api: {
    bodyParser: false,
  },
};

function validateRebuildPayload(body) {
  const facts = body?.extracted_facts;
  if (!facts || typeof facts !== "object" || Array.isArray(facts)) {
    return "extracted_facts must be a JSON object.";
  }

  const listCaps = [
    ["entities", MAX_ENTITIES],
    ["attributes", MAX_ATTRIBUTES],
    ["relationships", MAX_RELATIONSHIPS],
    ["ambiguities", MAX_AMBIGUITIES],
  ];
  for (const [key, limit] of listCaps) {
    if (key in facts) {
      if (!Array.isArray(facts[key])) {
        return `extracted_facts.${key} must be a list.`;
      }
      if (facts[key].length > limit) {
        return `extracted_facts.${key} exceeds maximum allowed count (${limit}).`;
      }
    }
  }

  const overrides = body?.cardinality_overrides ?? {};
  if (!overrides || typeof overrides !== "object" || Array.isArray(overrides)) {
    return "cardinality_overrides must be a JSON object.";
  }

  const entries = Object.entries(overrides);
  if (entries.length > MAX_OVERRIDES) {
    return `cardinality_overrides exceeds maximum allowed entries (${MAX_OVERRIDES}).`;
  }
  for (const [relId, card] of entries) {
    if (!relId || relId.length > 128) {
      return "Invalid relationship identifier in cardinality_overrides.";
    }
    if (!VALID_CARDINALITIES.has(card)) {
      return `Invalid cardinality override value for '${relId}'.`;
    }
  }

  return null;
}

export function createRebuildSchemaHandler(deps = {}) {
  return async function rebuildSchemaHandler(req, res) {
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

    const validationError = validateRebuildPayload(body);
    if (validationError) {
      return sendJson(res, 422, { detail: validationError });
    }

    const clientIp = extractTrustedClientIp(req, env);
    const rateCheck = await (deps.checkRebuildRateLimit ||
      checkRebuildRateLimit)(clientIp, {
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

    const upstream = await (deps.forwardToBackend || forwardToBackend)(
      "/api/rebuild-schema",
      {
        extracted_facts: body.extracted_facts,
        cardinality_overrides: body.cardinality_overrides || {},
      },
      {
        env,
        fetchImpl: deps.backendFetchImpl || fetchImpl,
        timeoutMs: deps.timeoutMs ?? 12000,
      }
    );

    return sendJson(res, upstream.status, upstream.data);
  };
}

export default createRebuildSchemaHandler();
