/**
 * Server-side Cloudflare Turnstile Siteverify helper.
 *
 * Never exposes TURNSTILE_SECRET_KEY to callers and fails closed if Turnstile
 * is misconfigured or unreachable.
 */

const TURNSTILE_SITEVERIFY_URL =
  "https://challenges.cloudflare.com/turnstile/v0/siteverify";
const MAX_TURNSTILE_TOKEN_LENGTH = 2048;
const SITEVERIFY_TIMEOUT_MS = 5000;

function parseAllowedHostnames(raw) {
  if (!raw || typeof raw !== "string") return [];
  return raw
    .split(",")
    .map((h) => h.trim().toLowerCase())
    .filter(Boolean);
}

export async function verifyTurnstileToken({
  token,
  remoteIp,
  env = process.env,
  fetchImpl = globalThis.fetch,
} = {}) {
  const secretKey = String(env?.TURNSTILE_SECRET_KEY || "").trim();

  if (!secretKey) {
    // Allow explicit opt-in bypass ONLY outside Vercel for local developer runs
    const allowLocalBypass =
      !env?.VERCEL &&
      String(env?.ALLOW_INSECURE_LOCAL_DEV || "").trim().toLowerCase() === "true";
    if (allowLocalBypass) {
      return { ok: true, bypassed: true };
    }
    return {
      ok: false,
      status: 503,
      code: "VERIFICATION_UNAVAILABLE",
      message:
        "Human verification service is not configured. Please try again later.",
    };
  }

  if (
    typeof token !== "string" ||
    !token.trim() ||
    token.length > MAX_TURNSTILE_TOKEN_LENGTH
  ) {
    return {
      ok: false,
      status: 403,
      code: "TURNSTILE_REQUIRED",
      message:
        "Human verification is required. Please complete the verification check and try again.",
    };
  }

  if (typeof fetchImpl !== "function") {
    return {
      ok: false,
      status: 503,
      code: "VERIFICATION_UNAVAILABLE",
      message:
        "Human verification service is temporarily unavailable. Please try again shortly.",
    };
  }

  const formBody = new URLSearchParams({
    secret: secretKey,
    response: token.trim(),
  });
  if (remoteIp && remoteIp !== "unknown") {
    formBody.set("remoteip", remoteIp);
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), SITEVERIFY_TIMEOUT_MS);

  let response;
  try {
    response = await fetchImpl(TURNSTILE_SITEVERIFY_URL, {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: formBody.toString(),
      signal: controller.signal,
    });
  } catch {
    return {
      ok: false,
      status: 503,
      code: "VERIFICATION_UNAVAILABLE",
      message:
        "Unable to reach the human verification service. Please try again shortly.",
    };
  } finally {
    clearTimeout(timer);
  }

  if (!response?.ok) {
    return {
      ok: false,
      status: 503,
      code: "VERIFICATION_UNAVAILABLE",
      message:
        "Human verification service returned an unexpected error. Please try again shortly.",
    };
  }

  let data;
  try {
    data = await response.json();
  } catch {
    return {
      ok: false,
      status: 503,
      code: "VERIFICATION_UNAVAILABLE",
      message:
        "Human verification response could not be processed. Please try again shortly.",
    };
  }

  if (!data || data.success !== true) {
    return {
      ok: false,
      status: 403,
      code: "TURNSTILE_FAILED",
      message:
        "Human verification failed or expired. Please complete the verification check and try again.",
    };
  }

  const allowedHostnames = parseAllowedHostnames(
    env?.TURNSTILE_ALLOWED_HOSTNAMES
  );
  if (allowedHostnames.length > 0) {
    const reportedHost = String(data.hostname || "").trim().toLowerCase();
    if (!reportedHost || !allowedHostnames.includes(reportedHost)) {
      return {
        ok: false,
        status: 403,
        code: "TURNSTILE_HOSTNAME_MISMATCH",
        message:
          "Human verification token is not valid for this site. Please refresh and try again.",
      };
    }
  }

  return { ok: true };
}
