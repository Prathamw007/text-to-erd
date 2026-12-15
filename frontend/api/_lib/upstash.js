/**
 * Shared Upstash Redis REST client for:
 *  1. Generation rate limits:
 *     - 5 requests / IP / minute
 *     - 25 requests / IP / hour
 *     - 300 requests / UTC day (global cap)
 *  2. Lightweight schema-rebuild rate limit (60 / IP / minute; excluded from daily & CPU budgets)
 *  3. Atomic dual daily (7 min / 420 s) + monthly (207 min effective / 210 min nominal) CPU budgets (UTC)
 *
 * Fails closed when Upstash is misconfigured or unreachable so inference cannot run
 * unprotected. Never exposes Redis URLs, tokens, or internal keys to clients.
 */

import { Ratelimit } from "@upstash/ratelimit";
import { Redis } from "@upstash/redis";

// Rate-limit policy constants
export const PER_IP_PER_MINUTE_LIMIT = 5;
export const PER_IP_PER_HOUR_LIMIT = 25;
export const GLOBAL_DAILY_GENERATION_LIMIT = 300;
export const REBUILD_PER_IP_PER_MINUTE_LIMIT = 60;

// Daily & monthly CPU budget constants
// Daily cap: 7 min = 420,000 ms (resets 00:00 UTC)
// Monthly cap: 210 min (7 min/day x 30 days) with 3 min buffer -> 207 min (12,420,000 ms) effective cutoff
export const DAILY_CPU_BUDGET_MINUTES = 7;
export const DAILY_CPU_BUDGET_MS = DAILY_CPU_BUDGET_MINUTES * 60 * 1000; // 420,000 ms
export const MONTHLY_CPU_BUDGET_MINUTES = 210;
export const MONTHLY_CPU_BUDGET_MS = MONTHLY_CPU_BUDGET_MINUTES * 60 * 1000; // 12,600,000 ms
export const CPU_SAFETY_BUFFER_MS = 3 * 60 * 1000; // 180,000 ms (3 min internal safety margin)
export const EFFECTIVE_MONTHLY_CPU_CAP_MS =
  MONTHLY_CPU_BUDGET_MS - CPU_SAFETY_BUFFER_MS; // 12,420,000 ms (207 min cutoff)
export const CPU_SAFETY_MULTIPLIER = 1.25; // 25% overhead margin over measured backend process CPU
export const CPU_PRE_RESERVE_MS = 5000; // 5 s conservative pre-execution reservation per request
export const CPU_MIN_CHARGE_MS = 100; // 100 ms floor per completed inference
export const CPU_DAILY_KEY_TTL_SECONDS = 48 * 60 * 60; // 48 hours
export const CPU_KEY_TTL_SECONDS = 40 * 24 * 60 * 60; // 40 days
const DAILY_KEY_TTL_SECONDS = 48 * 60 * 60; // 48 hours

const GLOBAL_DAILY_INCR_SCRIPT = `
local key = KEYS[1]
local limit = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])
local current = tonumber(redis.call('GET', key) or '0')
if current >= limit then
  return {0, current}
end
local updated = redis.call('INCR', key)
if redis.call('TTL', key) < 0 then
  redis.call('EXPIRE', key, ttl)
end
return {1, updated}
`;

const CPU_DUAL_RESERVE_SCRIPT = `
local day_key = KEYS[1]
local month_key = KEYS[2]
local reserve = tonumber(ARGV[1])
local daily_cap = tonumber(ARGV[2])
local monthly_cap = tonumber(ARGV[3])
local daily_ttl = tonumber(ARGV[4])
local monthly_ttl = tonumber(ARGV[5])

local day_current = tonumber(redis.call('GET', day_key) or '0')
local month_current = tonumber(redis.call('GET', month_key) or '0')

if month_current + reserve > monthly_cap then
  return {0, 'monthly', day_current, month_current}
end
if day_current + reserve > daily_cap then
  return {0, 'daily', day_current, month_current}
end

local day_updated = redis.call('INCRBY', day_key, reserve)
if redis.call('TTL', day_key) < 0 then
  redis.call('EXPIRE', day_key, daily_ttl)
end

local month_updated = redis.call('INCRBY', month_key, reserve)
if redis.call('TTL', month_key) < 0 then
  redis.call('EXPIRE', month_key, monthly_ttl)
end

return {1, 'ok', day_updated, month_updated}
`;

const CPU_DUAL_RECONCILE_SCRIPT = `
local day_key = KEYS[1]
local month_key = KEYS[2]
local delta = tonumber(ARGV[1])
local daily_ttl = tonumber(ARGV[2])
local monthly_ttl = tonumber(ARGV[3])

local day_current = tonumber(redis.call('GET', day_key) or '0')
local day_updated = day_current + delta
if day_updated < 0 then
  day_updated = 0
end
redis.call('SET', day_key, day_updated)
if redis.call('TTL', day_key) < 0 then
  redis.call('EXPIRE', day_key, daily_ttl)
end

local month_current = tonumber(redis.call('GET', month_key) or '0')
local month_updated = month_current + delta
if month_updated < 0 then
  month_updated = 0
end
redis.call('SET', month_key, month_updated)
if redis.call('TTL', month_key) < 0 then
  redis.call('EXPIRE', month_key, monthly_ttl)
end

return {day_updated, month_updated}
`;

let cachedRedis = null;
let cachedCredKey = "";
let cachedLimiters = null;

function resolveUpstashCredentials(env = process.env) {
  const url = String(
    env?.UPSTASH_REDIS_REST_URL || env?.KV_REST_API_URL || ""
  ).trim();
  const token = String(
    env?.UPSTASH_REDIS_REST_TOKEN || env?.KV_REST_API_TOKEN || ""
  ).trim();
  return { url, token };
}

export function getSharedRedis(env = process.env) {
  const { url, token } = resolveUpstashCredentials(env);
  if (!url || !token) {
    return null;
  }
  const credKey = `${url}::${token.length}`;
  if (cachedRedis && cachedCredKey === credKey) {
    return cachedRedis;
  }
  cachedRedis = new Redis({ url, token });
  cachedCredKey = credKey;
  cachedLimiters = null;
  return cachedRedis;
}

function getRateLimiters(redis) {
  if (redis === cachedRedis && cachedLimiters) {
    return cachedLimiters;
  }
  const limiters = {
    perMinute: new Ratelimit({
      redis,
      limiter: Ratelimit.slidingWindow(PER_IP_PER_MINUTE_LIMIT, "1 m"),
      prefix: "text_to_erd:rl:gen:min",
      analytics: false,
    }),
    perHour: new Ratelimit({
      redis,
      limiter: Ratelimit.slidingWindow(PER_IP_PER_HOUR_LIMIT, "1 h"),
      prefix: "text_to_erd:rl:gen:hr",
      analytics: false,
    }),
    rebuildPerMinute: new Ratelimit({
      redis,
      limiter: Ratelimit.slidingWindow(REBUILD_PER_IP_PER_MINUTE_LIMIT, "1 m"),
      prefix: "text_to_erd:rl:rebuild:min",
      analytics: false,
    }),
  };
  if (redis === cachedRedis) {
    cachedLimiters = limiters;
  }
  return limiters;
}

export function getUtcDayKey(now = new Date()) {
  const day = now.toISOString().slice(0, 10); // YYYY-MM-DD (UTC)
  return `text_to_erd:rl:gen:day:${day}`;
}

export function getSecondsUntilNextUtcDay(now = new Date()) {
  const nextDayUtc = Date.UTC(
    now.getUTCFullYear(),
    now.getUTCMonth(),
    now.getUTCDate() + 1,
    0,
    0,
    0,
    0
  );
  return Math.max(1, Math.ceil((nextDayUtc - now.getTime()) / 1000));
}

export function getUtcCpuDayKey(now = new Date()) {
  const day = now.toISOString().slice(0, 10); // YYYY-MM-DD (UTC)
  return `text_to_erd:cpu_budget:day:${day}`;
}

export function getNextUtcDayReset(now = new Date()) {
  const nextDayDate = new Date(
    Date.UTC(
      now.getUTCFullYear(),
      now.getUTCMonth(),
      now.getUTCDate() + 1,
      0,
      0,
      0,
      0
    )
  );
  const retryAfterSeconds = Math.max(
    1,
    Math.ceil((nextDayDate.getTime() - now.getTime()) / 1000)
  );
  return {
    resetIso: nextDayDate.toISOString(),
    retryAfterSeconds,
  };
}

export function getUtcMonthKey(now = new Date()) {
  const ym = now.toISOString().slice(0, 7); // YYYY-MM (UTC)
  return `text_to_erd:cpu_budget:${ym}`;
}

export function getNextUtcMonthReset(now = new Date()) {
  const nextMonthDate = new Date(
    Date.UTC(now.getUTCFullYear(), now.getUTCMonth() + 1, 1, 0, 0, 0, 0)
  );
  const retryAfterSeconds = Math.max(
    1,
    Math.ceil((nextMonthDate.getTime() - now.getTime()) / 1000)
  );
  const formattedUtcDate = nextMonthDate.toLocaleDateString("en-US", {
    month: "long",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC",
  });
  return {
    resetIso: nextMonthDate.toISOString(),
    formattedUtcDate,
    retryAfterSeconds,
  };
}

function secondsUntilReset(resetEpochMs, nowMs, fallbackSeconds) {
  if (!Number.isFinite(resetEpochMs)) return fallbackSeconds;
  return Math.max(1, Math.ceil((resetEpochMs - nowMs) / 1000));
}

function formatRetryWait(seconds) {
  if (seconds < 60) {
    return `${seconds} second${seconds === 1 ? "" : "s"}`;
  }
  const minutes = Math.ceil(seconds / 60);
  if (minutes < 60) {
    return `${minutes} minute${minutes === 1 ? "" : "s"}`;
  }
  const hours = Math.ceil(minutes / 60);
  return `${hours} hour${hours === 1 ? "" : "s"}`;
}

export async function checkGenerationRateLimits(
  clientIp,
  {
    env = process.env,
    redis: injectedRedis = null,
    limiters: injectedLimiters = null,
    now = new Date(),
  } = {}
) {
  const redis = injectedRedis || getSharedRedis(env);
  if (!redis) {
    return {
      ok: false,
      status: 503,
      code: "RATE_LIMITER_UNAVAILABLE",
      message:
        "Rate-limiting service is not configured. ERD generation is temporarily paused.",
    };
  }

  const limiters = injectedLimiters || getRateLimiters(redis);
  const nowMs = now.getTime();

  try {
    // 1. Per-IP burst limit: 5 requests / minute
    const minResult = await limiters.perMinute.limit(clientIp);
    if (!minResult.success) {
      const retryAfter = secondsUntilReset(minResult.reset, nowMs, 60);
      return {
        ok: false,
        status: 429,
        code: "RATE_LIMIT_MINUTE",
        retryAfterSeconds: retryAfter,
        message: `Too many ERD generation requests. Limit is ${PER_IP_PER_MINUTE_LIMIT} per minute — please retry in ${formatRetryWait(retryAfter)}.`,
      };
    }

    // 2. Per-IP hourly limit: 25 requests / hour
    const hourResult = await limiters.perHour.limit(clientIp);
    if (!hourResult.success) {
      const retryAfter = secondsUntilReset(hourResult.reset, nowMs, 3600);
      return {
        ok: false,
        status: 429,
        code: "RATE_LIMIT_HOUR",
        retryAfterSeconds: retryAfter,
        message: `Hourly generation limit reached (${PER_IP_PER_HOUR_LIMIT} requests/hour). Please retry in ${formatRetryWait(retryAfter)}.`,
      };
    }

    // 3. Atomic global daily cap: 300 generation requests / UTC day
    const dayKey = getUtcDayKey(now);
    const dayEval = await redis.eval(
      GLOBAL_DAILY_INCR_SCRIPT,
      [dayKey],
      [GLOBAL_DAILY_GENERATION_LIMIT, DAILY_KEY_TTL_SECONDS]
    );
    const allowed = Array.isArray(dayEval) ? Number(dayEval[0]) === 1 : false;
    if (!allowed) {
      const retryAfter = getSecondsUntilNextUtcDay(now);
      return {
        ok: false,
        status: 429,
        code: "DAILY_GLOBAL_LIMIT",
        retryAfterSeconds: retryAfter,
        message:
          "Daily public generation limit has been reached for today (UTC). Please try again tomorrow after 00:00 UTC.",
      };
    }

    return { ok: true };
  } catch {
    // Fail safely rather than silently allowing unlimited inference requests
    return {
      ok: false,
      status: 503,
      code: "RATE_LIMITER_UNAVAILABLE",
      message:
        "Service protection is temporarily unavailable. Please try again in a moment.",
    };
  }
}

export async function checkRebuildRateLimit(
  clientIp,
  {
    env = process.env,
    redis: injectedRedis = null,
    limiters: injectedLimiters = null,
    now = new Date(),
  } = {}
) {
  const redis = injectedRedis || getSharedRedis(env);
  if (!redis) {
    // Rebuild does not run ML models; still fail-closed on Vercel production if unconfigured
    if (env?.VERCEL_ENV === "production") {
      return {
        ok: false,
        status: 503,
        code: "RATE_LIMITER_UNAVAILABLE",
        message: "Service protection is temporarily unavailable.",
      };
    }
    return { ok: true };
  }

  const limiters = injectedLimiters || getRateLimiters(redis);
  try {
    const result = await limiters.rebuildPerMinute.limit(clientIp);
    if (!result.success) {
      const retryAfter = secondsUntilReset(result.reset, now.getTime(), 60);
      return {
        ok: false,
        status: 429,
        code: "RATE_LIMIT_REBUILD",
        retryAfterSeconds: retryAfter,
        message: `Too many schema update requests. Please retry in ${formatRetryWait(retryAfter)}.`,
      };
    }
    return { ok: true };
  } catch {
    return {
      ok: false,
      status: 503,
      code: "RATE_LIMITER_UNAVAILABLE",
      message:
        "Service protection is temporarily unavailable. Please try again shortly.",
    };
  }
}

export function resolveCpuBudgetConfig(env = process.env) {
  const dailyBudgetMsRaw = Number(env?.DAILY_CPU_BUDGET_MS);
  const dailyCapMs =
    Number.isFinite(dailyBudgetMsRaw) && dailyBudgetMsRaw > 0
      ? Math.round(dailyBudgetMsRaw)
      : DAILY_CPU_BUDGET_MS;

  const budgetMinutes = Number(env?.MONTHLY_CPU_BUDGET_MINUTES);
  const totalBudgetMs =
    Number.isFinite(budgetMinutes) && budgetMinutes > 0
      ? Math.round(budgetMinutes * 60 * 1000)
      : MONTHLY_CPU_BUDGET_MS;

  const bufferMsRaw = Number(env?.CPU_BUDGET_SAFETY_BUFFER_MS);
  const bufferMs =
    Number.isFinite(bufferMsRaw) && bufferMsRaw >= 0 && bufferMsRaw < totalBudgetMs
      ? Math.round(bufferMsRaw)
      : Math.min(CPU_SAFETY_BUFFER_MS, Math.floor(totalBudgetMs * 0.1));

  const effectiveCapMs = Math.max(1000, totalBudgetMs - bufferMs);

  const reserveMsRaw = Number(env?.CPU_BUDGET_PRE_RESERVE_MS);
  const reserveMs =
    Number.isFinite(reserveMsRaw) && reserveMsRaw > 0
      ? Math.round(reserveMsRaw)
      : CPU_PRE_RESERVE_MS;

  const multiplierRaw = Number(env?.CPU_BUDGET_SAFETY_MULTIPLIER);
  const multiplier =
    Number.isFinite(multiplierRaw) && multiplierRaw >= 1.0 && multiplierRaw <= 5.0
      ? multiplierRaw
      : CPU_SAFETY_MULTIPLIER;

  return {
    dailyCapMs,
    totalBudgetMs,
    bufferMs,
    effectiveCapMs,
    reserveMs,
    multiplier,
  };
}

export async function reserveMonthlyCpuBudget({
  env = process.env,
  redis: injectedRedis = null,
  now = new Date(),
  config: injectedConfig = null,
} = {}) {
  const redis = injectedRedis || getSharedRedis(env);
  if (!redis) {
    return {
      ok: false,
      status: 503,
      code: "BUDGET_TRACKER_UNAVAILABLE",
      message:
        "Capacity tracking service is not configured. ERD generation is temporarily paused.",
    };
  }

  const cfg = injectedConfig || resolveCpuBudgetConfig(env);
  const dayKey = getUtcCpuDayKey(now);
  const monthKey = getUtcMonthKey(now);

  try {
    const evalResult = await redis.eval(
      CPU_DUAL_RESERVE_SCRIPT,
      [dayKey, monthKey],
      [
        cfg.reserveMs,
        cfg.dailyCapMs,
        cfg.effectiveCapMs,
        CPU_DAILY_KEY_TTL_SECONDS,
        CPU_KEY_TTL_SECONDS,
      ]
    );
    const allowed = Array.isArray(evalResult) && Number(evalResult[0]) === 1;
    if (!allowed) {
      const reason = Array.isArray(evalResult) ? String(evalResult[1] || "") : "";
      if (reason === "daily") {
        const dayReset = getNextUtcDayReset(now);
        return {
          ok: false,
          status: 429,
          code: "DAILY_CPU_BUDGET_EXHAUSTED",
          retryAfterSeconds: dayReset.retryAfterSeconds,
          resetDateUtc: dayReset.resetIso,
          message:
            "Daily processing capacity has been reached for today (UTC). New ERD generation will resume at 00:00 UTC. You can still inspect generated schemas and adjust cardinality clarifications.",
        };
      }
      const resetInfo = getNextUtcMonthReset(now);
      return {
        ok: false,
        status: 429,
        code: "MONTHLY_CPU_BUDGET_EXHAUSTED",
        retryAfterSeconds: resetInfo.retryAfterSeconds,
        resetDateUtc: resetInfo.resetIso,
        message: `Monthly processing capacity has been reached for this billing period. New ERD generation is paused until ${resetInfo.formattedUtcDate} (00:00 UTC). You can still inspect generated schemas and adjust cardinality clarifications.`,
      };
    }

    return {
      ok: true,
      dayKey,
      monthKey,
      reservedMs: cfg.reserveMs,
      multiplier: cfg.multiplier,
    };
  } catch {
    // Fail safely when Upstash is unavailable
    return {
      ok: false,
      status: 503,
      code: "BUDGET_TRACKER_UNAVAILABLE",
      message:
        "Capacity tracking is temporarily unavailable. Please try again shortly.",
    };
  }
}

export function computeFinalCpuChargeMs(
  actualBackendCpuMs,
  { reservedMs = CPU_PRE_RESERVE_MS, multiplier = CPU_SAFETY_MULTIPLIER } = {}
) {
  if (
    typeof actualBackendCpuMs !== "number" ||
    !Number.isFinite(actualBackendCpuMs) ||
    actualBackendCpuMs < 0
  ) {
    // If backend failed/timed out without reporting measured CPU, keep the conservative reservation
    return reservedMs;
  }
  return Math.max(
    CPU_MIN_CHARGE_MS,
    Math.ceil(actualBackendCpuMs * multiplier)
  );
}

export async function reconcileMonthlyCpuBudget(
  reservation,
  actualBackendCpuMs,
  { env = process.env, redis: injectedRedis = null } = {}
) {
  if (
    !reservation?.dayKey ||
    !reservation?.monthKey ||
    !Number.isFinite(reservation?.reservedMs)
  ) {
    return { reconciled: false };
  }

  const finalChargeMs = computeFinalCpuChargeMs(actualBackendCpuMs, {
    reservedMs: reservation.reservedMs,
    multiplier: reservation.multiplier ?? CPU_SAFETY_MULTIPLIER,
  });
  const deltaMs = finalChargeMs - reservation.reservedMs;
  if (deltaMs === 0) {
    return { reconciled: true, finalChargeMs, deltaMs: 0 };
  }

  const redis = injectedRedis || getSharedRedis(env);
  if (!redis) {
    return { reconciled: false, finalChargeMs, deltaMs };
  }

  try {
    const updatedPair = await redis.eval(
      CPU_DUAL_RECONCILE_SCRIPT,
      [reservation.dayKey, reservation.monthKey],
      [deltaMs, CPU_DAILY_KEY_TTL_SECONDS, CPU_KEY_TTL_SECONDS]
    );
    const updatedDayMs = Array.isArray(updatedPair)
      ? Number(updatedPair[0])
      : undefined;
    const updatedMonthMs = Array.isArray(updatedPair)
      ? Number(updatedPair[1])
      : undefined;
    return {
      reconciled: true,
      finalChargeMs,
      deltaMs,
      updatedDayMs,
      updatedMonthMs,
    };
  } catch {
    // Do not break a completed user response; conservative reservation remains charged.
    return { reconciled: false, finalChargeMs, deltaMs };
  }
}
