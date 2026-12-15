import { useMemo, useState } from "react";

const SQL_KEYWORDS = new Set([
  "CREATE",
  "TABLE",
  "PRIMARY",
  "KEY",
  "FOREIGN",
  "REFERENCES",
  "ON",
  "DELETE",
  "RESTRICT",
  "CASCADE",
  "SET",
  "NULL",
  "NOT",
  "UNIQUE",
]);

const SQL_TYPES = new Set([
  "INT",
  "INTEGER",
  "BIGINT",
  "SMALLINT",
  "VARCHAR",
  "TEXT",
  "BOOLEAN",
  "BOOL",
  "DATE",
  "TIMESTAMP",
  "DECIMAL",
  "NUMERIC",
  "FLOAT",
]);

export function sanitizeSqlFilename(baseName) {
  const cleaned = String(baseName || "")
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "_")
    .replace(/^_+|_+$/g, "");
  return `${cleaned || "generated"}_schema.sql`;
}

function highlightSqlLine(line) {
  const tokenRegex = /("[^"]*"|\b[A-Za-z_][A-Za-z0-9_]*\b|\d+)/g;
  const parts = [];
  let lastIndex = 0;
  let match;

  while ((match = tokenRegex.exec(line)) !== null) {
    if (match.index > lastIndex) {
      parts.push(line.slice(lastIndex, match.index));
    }
    const token = match[0];
    const upper = token.toUpperCase();
    if (token.startsWith('"')) {
      parts.push(
        <span key={match.index} className="text-emerald-700">
          {token}
        </span>
      );
    } else if (SQL_KEYWORDS.has(upper)) {
      parts.push(
        <span key={match.index} className="font-semibold text-blue-700">
          {token}
        </span>
      );
    } else if (SQL_TYPES.has(upper)) {
      parts.push(
        <span key={match.index} className="font-medium text-violet-700">
          {token}
        </span>
      );
    } else if (/^\d+$/.test(token)) {
      parts.push(
        <span key={match.index} className="text-amber-700">
          {token}
        </span>
      );
    } else {
      parts.push(
        <span key={match.index} className="text-zinc-900">
          {token}
        </span>
      );
    }
    lastIndex = tokenRegex.lastIndex;
  }

  if (lastIndex < line.length) {
    parts.push(line.slice(lastIndex));
  }
  return parts.length > 0 ? parts : " ";
}

export default function SqlViewer({ sql, projectName }) {
  const [actionStatus, setActionStatus] = useState(null);
  const trimmedSql = (sql || "").trim();
  const hasSql = trimmedSql.length > 0;
  const filename = useMemo(() => sanitizeSqlFilename(projectName), [projectName]);
  const lines = useMemo(() => (hasSql ? sql.split("\n") : []), [hasSql, sql]);

  function showFeedback(type, message) {
    setActionStatus({ type, message });
    setTimeout(() => {
      setActionStatus((current) =>
        current?.message === message ? null : current
      );
    }, 2200);
  }

  async function handleCopy() {
    if (!hasSql) return;
    try {
      if (!navigator.clipboard?.writeText) {
        throw new Error("Clipboard API unavailable in this browser.");
      }
      await navigator.clipboard.writeText(sql);
      showFeedback("success", "Copied SQL to clipboard");
    } catch (err) {
      showFeedback(
        "error",
        err?.message || "Failed to copy SQL to clipboard."
      );
    }
  }

  function handleDownload() {
    if (!hasSql) return;
    try {
      const blob = new Blob([sql], { type: "application/sql;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      URL.revokeObjectURL(url);
      showFeedback("success", `Downloaded ${filename}`);
    } catch (err) {
      showFeedback("error", err?.message || "Failed to download SQL file.");
    }
  }

  return (
    <div className="overflow-hidden rounded-lg border border-zinc-200 bg-white">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-200 bg-zinc-50/80 px-4 py-2.5">
        <div className="flex items-center gap-2 text-xs text-zinc-500">
          <span className="font-mono font-medium text-zinc-800">{filename}</span>
          {hasSql && (
            <>
              <span className="text-zinc-300">·</span>
              <span>{lines.length} lines</span>
            </>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {actionStatus && (
            <span
              role="status"
              className={`rounded px-2 py-0.5 text-xs font-medium ${
                actionStatus.type === "error"
                  ? "bg-red-50 text-red-700 border border-red-200"
                  : "bg-emerald-50 text-emerald-700 border border-emerald-200"
              }`}
            >
              {actionStatus.message}
            </span>
          )}

          <button
            type="button"
            onClick={handleCopy}
            disabled={!hasSql}
            className="rounded-md border border-zinc-200 bg-white px-2.5 py-1 text-xs font-medium text-zinc-700 transition-colors hover:bg-zinc-100 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Copy SQL
          </button>

          <button
            type="button"
            onClick={handleDownload}
            disabled={!hasSql}
            className="rounded-md border border-zinc-900 bg-zinc-900 px-2.5 py-1 text-xs font-medium text-white transition-colors hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Download .sql
          </button>
        </div>
      </div>

      {!hasSql ? (
        <div className="px-6 py-12 text-center">
          <p className="text-sm font-medium text-zinc-800">
            No SQL DDL available
          </p>
          <p className="mt-1 text-xs text-zinc-500">
            Generate a schema with at least one entity table to inspect, copy, or download SQL.
          </p>
        </div>
      ) : (
        <div className="max-h-[640px] overflow-auto bg-zinc-50/40 p-4">
          <pre className="font-mono text-xs leading-6 text-zinc-800">
            {lines.map((line, idx) => (
              <div key={idx} className="flex gap-4">
                <span className="w-7 shrink-0 select-none text-right text-zinc-400">
                  {idx + 1}
                </span>
                <code className="min-w-0 flex-1 whitespace-pre">
                  {highlightSqlLine(line)}
                </code>
              </div>
            ))}
          </pre>
        </div>
      )}
    </div>
  );
}
