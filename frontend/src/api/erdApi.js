/**
 * Frontend API client for Text-to-ERD.
 *
 * Calls same-origin `/api/*` endpoints:
 *  - In production (Vercel), handled by server-side BFF functions in `frontend/api/`.
 *  - In local development (`vite dev`), proxied to `http://127.0.0.1:8000` via `vite.config.js`.
 *
 * No backend URLs, Redis credentials, or internal secrets are bundled into browser code.
 */

export const API_BASE_URL = "";

export class ApiError extends Error {
  constructor(
    message,
    { status = 0, code = "", retryAfterSeconds = null, resetDateUtc = null } = {}
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.retryAfterSeconds = retryAfterSeconds;
    this.resetDateUtc = resetDateUtc;
  }
}

function formatValidationDetail(detail) {
  if (typeof detail === "string") {
    return detail;
  }
  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) => {
        if (typeof item === "string") return item;
        if (item && typeof item === "object") {
          const field = Array.isArray(item.loc)
            ? item.loc.filter((part) => part !== "body").join(".")
            : "";
          return field && item.msg ? `${field}: ${item.msg}` : item.msg;
        }
        return "";
      })
      .filter(Boolean);
    if (messages.length > 0) {
      return messages.join("; ");
    }
  }
  return "";
}

function parseRetryAfter(response, data) {
  if (Number.isFinite(Number(data?.retry_after_seconds))) {
    return Number(data.retry_after_seconds);
  }
  const header = response?.headers?.get?.("Retry-After");
  if (header && Number.isFinite(Number(header))) {
    return Number(header);
  }
  return null;
}

async function postJson(path, payload, { signal } = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (err) {
    if (err?.name === "AbortError") {
      throw err;
    }
    throw new ApiError(
      "Unable to reach the schema service. Please check your connection and try again.",
      { status: 0, code: "NETWORK_ERROR" }
    );
  }

  let data = null;
  try {
    data = await response.json();
  } catch {
    if (!response.ok) {
      throw new ApiError(
        `Request failed with HTTP ${response.status}. Please try again shortly.`,
        { status: response.status }
      );
    }
    throw new ApiError("Received an unexpected response from the server.", {
      status: response.status,
    });
  }

  if (!response.ok) {
    const detailMessage = formatValidationDetail(data?.detail);
    const code = typeof data?.code === "string" ? data.code : "";
    const retryAfterSeconds = parseRetryAfter(response, data);
    const resetDateUtc =
      typeof data?.reset_date_utc === "string" ? data.reset_date_utc : null;

    if (response.status === 429) {
      if (code === "MONTHLY_CPU_BUDGET_EXHAUSTED") {
        throw new ApiError(
          detailMessage ||
            "Monthly processing capacity has been reached. New ERD generation is temporarily paused until the next monthly reset (UTC).",
          { status: 429, code, retryAfterSeconds, resetDateUtc }
        );
      }
      if (code === "DAILY_CPU_BUDGET_EXHAUSTED") {
        throw new ApiError(
          detailMessage ||
            "Daily processing capacity has been reached for today (UTC). New ERD generation will resume at 00:00 UTC.",
          { status: 429, code, retryAfterSeconds, resetDateUtc }
        );
      }
      throw new ApiError(
        detailMessage ||
          "Too many requests right now. Please wait a moment and try again.",
        { status: 429, code: code || "RATE_LIMITED", retryAfterSeconds }
      );
    }

    if (response.status === 403) {
      throw new ApiError(
        detailMessage ||
          "Verification is required to generate an ERD. Please complete the check and try again.",
        { status: 403, code: code || "FORBIDDEN" }
      );
    }

    if (response.status === 413) {
      throw new ApiError(
        detailMessage ||
          "Your request is too large (maximum 64 KB). Please shorten the description and try again.",
        { status: 413, code: "PAYLOAD_TOO_LARGE" }
      );
    }

    if (response.status === 422) {
      throw new ApiError(
        detailMessage
          ? `Validation error (422): ${detailMessage}`
          : "Validation error (422): Please check your description length and format.",
        { status: 422, code: "VALIDATION_ERROR" }
      );
    }

    if (response.status === 503) {
      throw new ApiError(
        detailMessage ||
          "Service is temporarily unavailable. Please try again in a moment.",
        { status: 503, code: code || "SERVICE_UNAVAILABLE" }
      );
    }

    throw new ApiError(
      detailMessage || `Request failed (HTTP ${response.status}). Please try again.`,
      { status: response.status, code }
    );
  }

  return data;
}

export function generateErd(text, { turnstileToken, signal } = {}) {
  const payload = turnstileToken ? { text, turnstileToken } : { text };
  return postJson("/api/generate-erd", payload, { signal });
}

export function rebuildSchema(extractedFacts, cardinalityOverrides, options) {
  return postJson(
    "/api/rebuild-schema",
    {
      extracted_facts: extractedFacts,
      cardinality_overrides: cardinalityOverrides || {},
    },
    options
  );
}
