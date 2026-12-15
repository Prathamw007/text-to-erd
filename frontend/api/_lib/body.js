/**
 * Strict raw request body reader with a 64 KB cap (HTTP 413) before JSON parsing.
 */

export const MAX_BODY_BYTES = 64 * 1024; // 64 KB

export class RequestBodyError extends Error {
  constructor(status, message) {
    super(message);
    this.name = "RequestBodyError";
    this.status = status;
  }
}

function readHeader(headers, name) {
  if (!headers) return "";
  const lower = name.toLowerCase();
  if (typeof headers.get === "function") {
    return String(headers.get(lower) || "").trim();
  }
  const value = headers[lower] ?? headers[name];
  if (Array.isArray(value)) return String(value[0] || "").trim();
  return typeof value === "string" ? value.trim() : "";
}

export async function readJsonBodyWithLimit(req, maxBytes = MAX_BODY_BYTES) {
  const contentLengthRaw = readHeader(req?.headers, "content-length");
  if (contentLengthRaw) {
    const contentLength = Number(contentLengthRaw);
    if (!Number.isFinite(contentLength) || contentLength < 0) {
      throw new RequestBodyError(400, "Invalid Content-Length header.");
    }
    if (contentLength > maxBytes) {
      throw new RequestBodyError(
        413,
        `Request body exceeds the ${Math.floor(maxBytes / 1024)} KB size limit.`
      );
    }
  }

  // Handle pre-parsed bodies (e.g. unit tests or runtimes that populate req.body)
  if (req && req.body !== undefined && req.body !== null) {
    if (Buffer.isBuffer(req.body)) {
      if (req.body.byteLength > maxBytes) {
        throw new RequestBodyError(
          413,
          `Request body exceeds the ${Math.floor(maxBytes / 1024)} KB size limit.`
        );
      }
      return parseJsonString(req.body.toString("utf8"));
    }
    if (typeof req.body === "string") {
      if (Buffer.byteLength(req.body, "utf8") > maxBytes) {
        throw new RequestBodyError(
          413,
          `Request body exceeds the ${Math.floor(maxBytes / 1024)} KB size limit.`
        );
      }
      return parseJsonString(req.body);
    }
    if (typeof req.body === "object") {
      const serialized = JSON.stringify(req.body);
      if (Buffer.byteLength(serialized, "utf8") > maxBytes) {
        throw new RequestBodyError(
          413,
          `Request body exceeds the ${Math.floor(maxBytes / 1024)} KB size limit.`
        );
      }
      return req.body;
    }
    throw new RequestBodyError(400, "Request body must be a JSON object.");
  }

  // Stream raw body bytes when bodyParser is disabled
  if (!req || typeof req[Symbol.asyncIterator] !== "function") {
    throw new RequestBodyError(400, "Request body is missing.");
  }

  const chunks = [];
  let totalBytes = 0;

  for await (const chunk of req) {
    const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    totalBytes += buf.byteLength;
    if (totalBytes > maxBytes) {
      throw new RequestBodyError(
        413,
        `Request body exceeds the ${Math.floor(maxBytes / 1024)} KB size limit.`
      );
    }
    chunks.push(buf);
  }

  const rawText = Buffer.concat(chunks).toString("utf8");
  return parseJsonString(rawText);
}

function parseJsonString(raw) {
  if (!raw || !raw.trim()) {
    throw new RequestBodyError(400, "Request body must not be empty.");
  }
  let parsed;
  try {
    parsed = JSON.parse(raw);
  } catch {
    throw new RequestBodyError(400, "Request body must be valid JSON.");
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new RequestBodyError(400, "Request body must be a JSON object.");
  }
  return parsed;
}
