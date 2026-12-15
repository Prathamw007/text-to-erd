/**
 * Trusted client IP extraction for Vercel Serverless Functions.
 *
 * Security rule: NEVER trust arbitrary client-supplied X-Forwarded-For entries,
 * because callers can prepend fake IPs to bypass per-IP rate limits.
 * On Vercel, `x-vercel-forwarded-for` is populated by Vercel's edge proxy.
 */

function readHeader(headers, name) {
  if (!headers) return "";
  const lower = name.toLowerCase();
  if (typeof headers.get === "function") {
    return String(headers.get(lower) || "").trim();
  }
  const direct = headers[lower] ?? headers[name];
  if (Array.isArray(direct)) {
    return String(direct[0] || "").trim();
  }
  return typeof direct === "string" ? direct.trim() : "";
}

function normalizeIp(raw) {
  if (!raw || typeof raw !== "string") return "";
  let ip = raw.trim();
  if (!ip) return "";

  // Strip IPv6 brackets and optional port: "[2001:db8::1]:443" -> "2001:db8::1"
  if (ip.startsWith("[")) {
    const closeIdx = ip.indexOf("]");
    if (closeIdx > 1) {
      ip = ip.slice(1, closeIdx);
    }
  } else if (/^\d{1,3}(?:\.\d{1,3}){3}:\d+$/.test(ip)) {
    // Strip IPv4 port: "203.0.113.10:51234" -> "203.0.113.10"
    ip = ip.split(":")[0];
  }

  // Normalize IPv4-mapped IPv6 address
  if (ip.toLowerCase().startsWith("::ffff:")) {
    ip = ip.slice(7);
  }

  // Allow only valid IPv4/IPv6 characters to prevent Redis key injection
  if (!/^[0-9a-fA-F:.]{3,45}$/.test(ip)) {
    return "";
  }
  return ip.toLowerCase();
}

export function extractTrustedClientIp(req, env = process.env) {
  const headers = req?.headers || {};

  // 1. Primary trusted Vercel edge header (overwritten by Vercel edge, not spoofable by clients)
  const vercelForwarded = readHeader(headers, "x-vercel-forwarded-for");
  if (vercelForwarded) {
    const candidate = normalizeIp(vercelForwarded.split(",")[0]);
    if (candidate) return candidate;
  }

  // 2. Trusted edge real-IP header (set by Vercel / Cloudflare proxy)
  const realIp = readHeader(headers, "x-real-ip");
  if (realIp) {
    const candidate = normalizeIp(realIp);
    if (candidate) return candidate;
  }

  // 3. Direct TCP peer address (for local development / non-Vercel Node servers)
  if (!env?.VERCEL) {
    const socketIp = normalizeIp(
      req?.socket?.remoteAddress || req?.connection?.remoteAddress || ""
    );
    if (socketIp) return socketIp;
  }

  return "unknown";
}
