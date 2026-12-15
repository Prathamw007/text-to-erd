/**
 * Server-to-server proxy helper for calling the private FastAPI backend
 * with X-Internal-API-Secret. Never leaks backend URLs or secrets to clients.
 */

const BACKEND_CPU_MS_HEADER = "x-backend-cpu-ms";

export function resolveBackendConfig(env = process.env) {
  const rawBaseUrl = String(env?.INTERNAL_API_BASE_URL || "").trim();
  const internalSecret = String(env?.TEXT_TO_ERD_INTERNAL_SECRET || "").trim();

  if (!rawBaseUrl) {
    return {
      ok: false,
      status: 503,
      message: "Backend service is not configured.",
    };
  }

  let parsed;
  try {
    parsed = new URL(rawBaseUrl);
  } catch {
    return {
      ok: false,
      status: 503,
      message: "Backend service configuration is invalid.",
    };
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return {
      ok: false,
      status: 503,
      message: "Backend service configuration is invalid.",
    };
  }

  const allowInsecureLocal =
    !env?.VERCEL &&
    String(env?.ALLOW_INSECURE_LOCAL_DEV || "").trim().toLowerCase() === "true";

  if (!internalSecret && !allowInsecureLocal) {
    return {
      ok: false,
      status: 503,
      message: "Backend authentication is not configured.",
    };
  }

  return {
    ok: true,
    baseUrl: `${parsed.protocol}//${parsed.host}`,
    internalSecret,
  };
}

function parseCpuMsHeader(headers) {
  if (!headers) return null;
  let raw = "";
  if (typeof headers.get === "function") {
    raw = headers.get(BACKEND_CPU_MS_HEADER) || "";
  } else {
    raw = headers[BACKEND_CPU_MS_HEADER] || headers["X-Backend-CPU-Ms"] || "";
  }
  const num = Number(String(raw).trim());
  if (!Number.isFinite(num) || num < 0) {
    return null;
  }
  return num;
}

export async function forwardToBackend(
  path,
  payload,
  {
    env = process.env,
    fetchImpl = globalThis.fetch,
    timeoutMs = 55000,
  } = {}
) {
  const cfg = resolveBackendConfig(env);
  if (!cfg.ok) {
    return {
      ok: false,
      status: cfg.status,
      data: { detail: cfg.message },
      backendCpuMs: null,
    };
  }

  if (typeof fetchImpl !== "function") {
    return {
      ok: false,
      status: 503,
      data: { detail: "Backend proxy runtime is unavailable." },
      backendCpuMs: null,
    };
  }

  const headers = {
    "Content-Type": "application/json",
    Accept: "application/json",
  };
  if (cfg.internalSecret) {
    headers["X-Internal-API-Secret"] = cfg.internalSecret;
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  let upstream;
  try {
    upstream = await fetchImpl(`${cfg.baseUrl}${path}`, {
      method: "POST",
      headers,
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
  } catch (err) {
    const isTimeout = err?.name === "AbortError";
    return {
      ok: false,
      status: isTimeout ? 504 : 502,
      data: {
        detail: isTimeout
          ? "Schema generation timed out. Please try a shorter description or retry shortly."
          : "Unable to reach the schema generation service. Please try again shortly.",
      },
      backendCpuMs: null,
    };
  } finally {
    clearTimeout(timer);
  }

  const backendCpuMs = parseCpuMsHeader(upstream.headers);

  let data = null;
  try {
    data = await upstream.json();
  } catch {
    return {
      ok: false,
      status: 502,
      data: { detail: "Schema service returned an invalid response." },
      backendCpuMs,
    };
  }

  // Mask internal authentication or server-configuration errors from browsers
  if (upstream.status === 403) {
    return {
      ok: false,
      status: 502,
      data: { detail: "Internal service authorization failed. Please try again later." },
      backendCpuMs,
    };
  }

  if (upstream.status >= 500) {
    return {
      ok: false,
      status: upstream.status === 503 ? 503 : 502,
      data: {
        detail:
          upstream.status === 503
            ? "Schema generation service is temporarily unavailable."
            : "Schema generation service encountered an unexpected error.",
      },
      backendCpuMs,
    };
  }

  return {
    ok: upstream.ok,
    status: upstream.status,
    data,
    backendCpuMs,
  };
}

export function sendJson(res, status, payload, extraHeaders = {}) {
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.setHeader("Cache-Control", "no-store");
  for (const [k, v] of Object.entries(extraHeaders)) {
    if (v !== undefined && v !== null) {
      res.setHeader(k, String(v));
    }
  }
  res.status(status).send(JSON.stringify(payload));
}
