import { useMemo, useState } from "react";
import { generateErd, rebuildSchema } from "./api/erdApi.js";
import MermaidDiagram from "./components/MermaidDiagram.jsx";
import SqlViewer from "./components/SqlViewer.jsx";
import TurnstileWidget from "./components/TurnstileWidget.jsx";
import UnknownClarificationPanel from "./components/UnknownClarificationPanel.jsx";

const MIN_DESCRIPTION_LENGTH = 10;
const MAX_DESCRIPTION_LENGTH = 5000;
const TURNSTILE_SITE_KEY = (import.meta.env.VITE_TURNSTILE_SITE_KEY || "").trim();

const SAMPLE_PROMPTS = [
  {
    label: "University",
    text: "A university has many departments, and each department has a name and building. Each department offers multiple courses with a unique course code, title, and credits. A department also has many students, where each student has a full name, email, and phone number. Students enroll in many courses, and each course can have many students.",
  },
  {
    label: "E-Commerce",
    text: "Customers create accounts with a unique email and shipping address. A customer can place many orders, where each order records an order date and total amount. Each order contains one or more order items, and each order item references a product with a quantity and unit price.",
  },
  {
    label: "Hospital",
    text: "A hospital employs many doctors, and each doctor belongs to one medical department. Each doctor has a full name, specialty, and unique license number. A patient can book multiple appointments with doctors, and each appointment has an appointment date and notes.",
  },
];

const NAV_VIEWS = [
  { id: "split", label: "Tables + ERD" },
  { id: "tables", label: "Tables" },
  { id: "erd", label: "ER Diagram" },
  { id: "sql", label: "SQL DDL" },
  { id: "details", label: "Relationships & Facts" },
];

function TableCard({ table, fkByColumnId }) {
  return (
    <div className="overflow-hidden rounded-lg border border-zinc-200 bg-white">
      <div className="flex items-center justify-between border-b border-zinc-200 bg-zinc-50/80 px-3.5 py-2.5">
        <div className="flex items-center gap-2 min-w-0">
          <span className="h-2 w-2 shrink-0 rounded-full bg-blue-600" />
          <h3 className="truncate font-mono text-sm font-semibold text-zinc-900">
            {table.name}
          </h3>
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          {table.is_junction && (
            <span className="rounded border border-violet-200 bg-violet-50 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-violet-700">
              Junction
            </span>
          )}
          <span className="rounded bg-zinc-100 px-1.5 py-0.5 font-mono text-[11px] text-zinc-600">
            {table.columns.length} cols
          </span>
        </div>
      </div>

      <div className="divide-y divide-zinc-100">
        {table.columns.map((col) => {
          const fkRef = fkByColumnId[col.id];
          return (
            <div
              key={col.id}
              className={`px-3.5 py-2 text-xs ${
                col.is_primary_key
                  ? "bg-amber-50/30"
                  : col.is_foreign_key
                    ? "bg-blue-50/25"
                    : "bg-white"
              }`}
            >
              <div className="flex items-center justify-between gap-3">
                <div className="flex min-w-0 items-center gap-2">
                  <div className="flex shrink-0 items-center gap-1">
                    {col.is_primary_key && (
                      <span className="rounded border border-amber-300 bg-amber-50 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-amber-800">
                        PK
                      </span>
                    )}
                    {col.is_foreign_key && (
                      <span className="rounded border border-blue-300 bg-blue-50 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-blue-700">
                        FK
                      </span>
                    )}
                    {!col.is_primary_key && !col.is_foreign_key && (
                      <span className="inline-block w-1.5 h-1.5 rounded-full bg-zinc-300 ml-1 mr-1" />
                    )}
                  </div>
                  <span className="truncate font-mono font-medium text-zinc-900">
                    {col.name}
                  </span>
                  {col.unique && !col.is_primary_key && (
                    <span className="rounded border border-zinc-200 bg-zinc-50 px-1.5 py-0.5 font-mono text-[10px] text-zinc-600">
                      UNIQUE
                    </span>
                  )}
                </div>

                <span className="shrink-0 font-mono text-[11px] text-zinc-500">
                  {col.data_type}
                </span>
              </div>

              {fkRef && (
                <div className="mt-1 flex items-center gap-1.5 pl-1 font-mono text-[11px] text-blue-700">
                  <span className="text-blue-400">↳</span>
                  <span>
                    references{" "}
                    <span className="font-semibold">
                      {fkRef.targetTableName}.{fkRef.targetColumnName}
                    </span>
                  </span>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

export default function App() {
  const [text, setText] = useState(SAMPLE_PROMPTS[0].text);
  const [loading, setLoading] = useState(false);
  const [clarifying, setClarifying] = useState(false);
  const [errorInfo, setErrorInfo] = useState(null);
  const [turnstileToken, setTurnstileToken] = useState("");
  const [turnstileResetKey, setTurnstileResetKey] = useState(0);
  const [result, setResult] = useState(null);
  const [originalFacts, setOriginalFacts] = useState(null);
  const [cardinalityOverrides, setCardinalityOverrides] = useState({});
  const [activeView, setActiveView] = useState("split");
  const [copied, setCopied] = useState("");

  const trimmedLength = text.trim().length;
  const isInputValid =
    trimmedLength >= MIN_DESCRIPTION_LENGTH &&
    text.length <= MAX_DESCRIPTION_LENGTH;
  const isTurnstileRequired = Boolean(TURNSTILE_SITE_KEY);
  const isVerificationReady = !isTurnstileRequired || Boolean(turnstileToken);

  function classifyError(err, fallbackMessage) {
    const message = err?.message || fallbackMessage;
    if (err?.status === 429 && err?.code === "MONTHLY_CPU_BUDGET_EXHAUSTED") {
      return {
        kind: "capacity",
        title: "Monthly capacity reached",
        message,
      };
    }
    if (err?.status === 429 && err?.code === "DAILY_CPU_BUDGET_EXHAUSTED") {
      return {
        kind: "capacity",
        title: "Daily capacity reached",
        message,
      };
    }
    if (err?.status === 429) {
      return {
        kind: "rate_limit",
        title: "Rate limit reached",
        message,
      };
    }
    if (err?.status === 403) {
      return {
        kind: "verification",
        title: "Verification required",
        message,
      };
    }
    return {
      kind: "error",
      title: "Generation error",
      message,
    };
  }

  async function runGeneration() {
    if (loading) return;
    if (trimmedLength < MIN_DESCRIPTION_LENGTH) {
      setErrorInfo({
        kind: "error",
        title: "Input too short",
        message: `Please enter at least ${MIN_DESCRIPTION_LENGTH} characters describing your system.`,
      });
      return;
    }
    if (text.length > MAX_DESCRIPTION_LENGTH) {
      setErrorInfo({
        kind: "error",
        title: "Input too long",
        message: `Description exceeds the ${MAX_DESCRIPTION_LENGTH}-character limit.`,
      });
      return;
    }
    if (isTurnstileRequired && !turnstileToken) {
      setErrorInfo({
        kind: "verification",
        title: "Verification required",
        message:
          "Please wait for the verification check to finish before generating an ERD.",
      });
      return;
    }
    setLoading(true);
    setErrorInfo(null);
    const tokenToSend = turnstileToken;
    try {
      const data = await generateErd(text, { turnstileToken: tokenToSend });
      setOriginalFacts(data.extracted_facts);
      setCardinalityOverrides({});
      setResult(data);
    } catch (err) {
      setErrorInfo(
        classifyError(
          err,
          "Request failed. Please check your connection and try again."
        )
      );
    } finally {
      setLoading(false);
      if (isTurnstileRequired) {
        setTurnstileToken("");
        setTurnstileResetKey((k) => k + 1);
      }
    }
  }

  async function applyClarificationOverrides(nextOverrides) {
    if (!originalFacts || clarifying) return;
    setClarifying(true);
    setErrorInfo(null);
    try {
      const data = await rebuildSchema(originalFacts, nextOverrides);
      setCardinalityOverrides(nextOverrides);
      setResult(data);
    } catch (err) {
      setErrorInfo(
        classifyError(
          err,
          "Failed to update schema with selected cardinality."
        )
      );
    } finally {
      setClarifying(false);
    }
  }

  function handleSelectCardinality(relId, cardinality) {
    const nextOverrides = { ...cardinalityOverrides, [relId]: cardinality };
    applyClarificationOverrides(nextOverrides);
  }

  function handleKeepUnresolved(relId) {
    if (!(relId in cardinalityOverrides)) return;
    const nextOverrides = { ...cardinalityOverrides };
    delete nextOverrides[relId];
    applyClarificationOverrides(nextOverrides);
  }

  function handleSubmit(e) {
    e.preventDefault();
    runGeneration();
  }

  function handleKeyDown(e) {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      if (!loading && isInputValid && isVerificationReady) runGeneration();
    }
  }

  function copyText(label, content) {
    navigator.clipboard.writeText(content);
    setCopied(label);
    setTimeout(() => setCopied(""), 1500);
  }

  const schema = result?.relational_schema;
  const facts = result?.extracted_facts;

  const unknownClarificationItems = useMemo(() => {
    const origEntities = originalFacts?.entities || [];
    const entNames = Object.fromEntries(
      origEntities.map((e) => [e.id, e.canonical_hint || e.raw_name])
    );
    return (originalFacts?.relationships || [])
      .filter((r) => r.cardinality === "UNKNOWN")
      .map((r) => ({
        id: r.id,
        entityA: entNames[r.source_entity_id] || r.source_entity_id,
        entityB: entNames[r.target_entity_id] || r.target_entity_id,
        predicateText: r.predicate_text || "",
        evidenceText: r.evidence?.text || "",
      }));
  }, [originalFacts]);

  const nonCardinalityUnresolved = useMemo(
    () =>
      (result?.unresolved_items || []).filter(
        (item) => item.reason !== "UNKNOWN_CARDINALITY"
      ),
    [result]
  );

  const { tableNames, fkByColumnId } = useMemo(() => {
    const tables = schema?.tables || [];
    const tNames = Object.fromEntries(tables.map((t) => [t.id, t.name]));
    const colLookup = {};
    for (const tbl of tables) {
      for (const col of tbl.columns) {
        colLookup[col.id] = { tableName: tbl.name, colName: col.name };
      }
    }
    const fkMap = {};
    for (const fk of schema?.foreign_keys || []) {
      const target = colLookup[fk.to_column_id];
      if (target) {
        fkMap[fk.from_column_id] = {
          targetTableName: target.tableName,
          targetColumnName: target.colName,
          onDelete: fk.on_delete,
        };
      }
    }
    return { tableNames: tNames, fkByColumnId: fkMap };
  }, [schema]);

  return (
    <div className="min-h-screen bg-zinc-50 text-zinc-900">
      {/* Compact Header */}
      <header className="sticky top-0 z-20 border-b border-zinc-200 bg-white/95 backdrop-blur-xs">
        <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between gap-4 px-4 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-md border border-zinc-200 bg-zinc-900 text-white">
              <svg
                viewBox="0 0 20 20"
                fill="none"
                className="h-4 w-4"
                stroke="currentColor"
                strokeWidth="1.75"
              >
                <rect x="2.5" y="3" width="6" height="5" rx="1" />
                <rect x="11.5" y="12" width="6" height="5" rx="1" />
                <path d="M8.5 5.5H14.5V12" />
              </svg>
            </div>
            <div className="flex items-baseline gap-2.5">
              <span className="text-sm font-semibold tracking-tight text-zinc-900">
                Text-to-ERD
              </span>
              <span className="hidden text-xs text-zinc-500 sm:inline">
                DistilBERT NER &amp; Relation Engine
              </span>
            </div>
          </div>

          <nav className="hidden items-center gap-1 md:flex" aria-label="Workspace views">
            {NAV_VIEWS.map((view) => {
              const disabled = !result;
              const active = result && activeView === view.id;
              return (
                <button
                  key={view.id}
                  type="button"
                  disabled={disabled}
                  onClick={() => setActiveView(view.id)}
                  className={`rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors ${
                    active
                      ? "bg-zinc-900 text-white"
                      : disabled
                        ? "cursor-not-allowed text-zinc-300"
                        : "text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900"
                  }`}
                >
                  {view.label}
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-zinc-200 bg-zinc-50 px-2.5 py-1 text-[11px] font-medium text-zinc-600">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
              Local Inference
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1440px] space-y-6 px-4 py-6 sm:px-6">
        {/* Input Section */}
        <section className="rounded-xl border border-zinc-200 bg-white p-5 sm:p-6">
          <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <h1 className="text-lg font-semibold tracking-tight text-zinc-900 sm:text-xl">
                Natural Language to Relational Schema
              </h1>
              <p className="mt-1 text-sm text-zinc-500">
                Describe entities, attributes, and relationships in plain English to generate normalized tables and an ER diagram.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <span className="mr-1 text-xs font-medium text-zinc-400">Examples:</span>
              {SAMPLE_PROMPTS.map((sample) => {
                const isSelected = text.trim() === sample.text.trim();
                return (
                  <button
                    key={sample.label}
                    type="button"
                    onClick={() => {
                      setText(sample.text);
                      setErrorInfo(null);
                    }}
                    className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                      isSelected
                        ? "border-blue-300 bg-blue-50 text-blue-700"
                        : "border-zinc-200 bg-zinc-50 text-zinc-700 hover:bg-zinc-100"
                    }`}
                  >
                    {sample.label}
                  </button>
                );
              })}
            </div>
          </div>

          <form onSubmit={handleSubmit}>
            <label htmlFor="nl-input" className="sr-only">
              System Description Paragraph
            </label>
            <textarea
              id="nl-input"
              rows={4}
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Describe entities, attributes, and relationships in plain English..."
              className="w-full resize-y rounded-lg border border-zinc-300 bg-zinc-50/40 p-3.5 text-sm leading-relaxed text-zinc-900 placeholder:text-zinc-400 focus:border-blue-500 focus:bg-white focus:outline-none focus:ring-2 focus:ring-blue-500/15"
            />

            <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-3 text-xs text-zinc-500">
                <span>{text.length} chars</span>
                {text.length > 0 && trimmedLength < MIN_DESCRIPTION_LENGTH && (
                  <span className="text-amber-700">
                    Enter at least {MIN_DESCRIPTION_LENGTH} characters
                  </span>
                )}
                {text.length > MAX_DESCRIPTION_LENGTH && (
                  <span className="text-red-600">
                    Exceeds {MAX_DESCRIPTION_LENGTH} character limit
                  </span>
                )}
                <span className="hidden text-zinc-300 sm:inline">·</span>
                <span className="hidden sm:inline">Press ⌘/Ctrl + Enter to generate</span>
                {text.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setText("")}
                    className="text-zinc-500 underline decoration-zinc-300 underline-offset-2 hover:text-zinc-800"
                  >
                    Clear
                  </button>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-3">
                {isTurnstileRequired && (
                  <TurnstileWidget
                    siteKey={TURNSTILE_SITE_KEY}
                    resetKey={turnstileResetKey}
                    onToken={(token) => {
                      setTurnstileToken(token);
                      if (token && errorInfo?.kind === "verification") {
                        setErrorInfo(null);
                      }
                    }}
                    onExpire={() => setTurnstileToken("")}
                    onError={(msg) =>
                      setErrorInfo({
                        kind: "verification",
                        title: "Verification check unavailable",
                        message: msg,
                      })
                    }
                  />
                )}

                <button
                  type="submit"
                  disabled={loading || !isInputValid || !isVerificationReady}
                  className="inline-flex items-center gap-2 rounded-lg bg-zinc-900 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-60"
                >
                  {loading && (
                    <svg
                      className="h-4 w-4 animate-spin text-zinc-300"
                      viewBox="0 0 24 24"
                      fill="none"
                    >
                      <circle
                        className="opacity-25"
                        cx="12"
                        cy="12"
                        r="10"
                        stroke="currentColor"
                        strokeWidth="3"
                      />
                      <path
                        className="opacity-75"
                        fill="currentColor"
                        d="M4 12a8 8 0 018-8v3a5 5 0 00-5 5H4z"
                      />
                    </svg>
                  )}
                  {loading
                    ? "Generating ERD..."
                    : isTurnstileRequired && !turnstileToken
                      ? "Verifying..."
                      : "Generate ERD"}
                </button>
              </div>
            </div>
          </form>
        </section>

        {/* Error / Capacity / Rate-Limit Banner */}
        {errorInfo && (
          <div
            role="alert"
            className={`flex items-start justify-between gap-3 rounded-lg border px-4 py-3 text-sm ${
              errorInfo.kind === "capacity" || errorInfo.kind === "rate_limit"
                ? "border-amber-300 bg-amber-50 text-amber-900"
                : "border-red-200 bg-red-50 text-red-800"
            }`}
          >
            <div>
              <span className="font-semibold">{errorInfo.title}:</span>{" "}
              {errorInfo.message}
            </div>
            <button
              type="button"
              onClick={() => setErrorInfo(null)}
              className={`shrink-0 text-xs font-medium hover:underline ${
                errorInfo.kind === "capacity" || errorInfo.kind === "rate_limit"
                  ? "text-amber-800"
                  : "text-red-700"
              }`}
            >
              Dismiss
            </button>
          </div>
        )}

        {/* Loading State */}
        {loading && (
          <section className="rounded-xl border border-zinc-200 bg-white p-6">
            <div className="flex items-center gap-3 text-sm font-medium text-zinc-700">
              <span className="h-2.5 w-2.5 animate-pulse rounded-full bg-blue-600" />
              Running Model 1 (NER), Model 2 (Relation Classification), and Deterministic Schema Engine...
            </div>
            <div className="mt-5 grid gap-5 lg:grid-cols-2">
              <div className="h-64 animate-pulse rounded-lg border border-zinc-200 bg-zinc-100/70" />
              <div className="h-64 animate-pulse rounded-lg border border-zinc-200 bg-zinc-100/70" />
            </div>
          </section>
        )}

        {/* Empty State */}
        {!loading && !result && (
          <section className="rounded-xl border border-dashed border-zinc-300 bg-white px-6 py-12 text-center">
            <div className="mx-auto max-w-lg">
              <p className="text-sm font-semibold text-zinc-900">
                No schema generated yet
              </p>
              <p className="mt-1.5 text-sm text-zinc-500">
                Choose an example prompt above or write your own system description, then click{" "}
                <span className="font-medium text-zinc-800">Generate ERD</span>.
              </p>
              <div className="mt-6 grid grid-cols-1 gap-3 text-left sm:grid-cols-3">
                <div className="rounded-lg border border-zinc-200 bg-zinc-50/70 p-3">
                  <p className="text-xs font-semibold text-zinc-800">Table Cards</p>
                  <p className="mt-0.5 text-xs text-zinc-500">
                    Columns, SQL types, PK/FK badges, and foreign key targets.
                  </p>
                </div>
                <div className="rounded-lg border border-zinc-200 bg-zinc-50/70 p-3">
                  <p className="text-xs font-semibold text-zinc-800">ER Diagram</p>
                  <p className="mt-0.5 text-xs text-zinc-500">
                    Zoomable Mermaid diagram with cardinalities and junction tables.
                  </p>
                </div>
                <div className="rounded-lg border border-zinc-200 bg-zinc-50/70 p-3">
                  <p className="text-xs font-semibold text-zinc-800">SQL &amp; Audit</p>
                  <p className="mt-0.5 text-xs text-zinc-500">
                    Deterministic DDL, unresolved items, and model diagnostics.
                  </p>
                </div>
              </div>
            </div>
          </section>
        )}

        {/* Results Workspace */}
        {!loading && result && schema && (
          <section className="space-y-4">
            {/* Interactive UNKNOWN Cardinality Clarifications */}
            {unknownClarificationItems.length > 0 && (
              <UnknownClarificationPanel
                items={unknownClarificationItems}
                overrides={cardinalityOverrides}
                updating={clarifying}
                onSelectCardinality={handleSelectCardinality}
                onKeepUnresolved={handleKeepUnresolved}
              />
            )}

            {/* Other Unresolved Ambiguities Alert (e.g. attribute ownership) */}
            {nonCardinalityUnresolved.length > 0 && (
              <div className="rounded-lg border border-amber-300 bg-amber-50/80 px-4 py-3">
                <div className="flex items-center justify-between gap-2">
                  <h2 className="text-xs font-semibold uppercase tracking-wide text-amber-900">
                    Unresolved Ambiguities ({nonCardinalityUnresolved.length})
                  </h2>
                  <span className="text-xs text-amber-700">
                    Preserved explicitly rather than guessed
                  </span>
                </div>
                <ul className="mt-2 space-y-1 text-xs text-amber-900">
                  {nonCardinalityUnresolved.map((item) => (
                    <li key={item.id} className="flex items-start gap-2">
                      <span className="rounded border border-amber-300 bg-white px-1.5 py-0.5 font-mono text-[10px] font-semibold text-amber-800">
                        {item.reason}
                      </span>
                      <span className="pt-0.5">{item.message}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {/* Summary & View Switcher Bar */}
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-zinc-200 bg-white px-4 py-2.5">
              <div className="flex flex-wrap items-center gap-4 text-xs text-zinc-600">
                <span>
                  <strong className="font-mono text-zinc-900">{schema.tables.length}</strong>{" "}
                  tables
                </span>
                <span>
                  <strong className="font-mono text-zinc-900">
                    {schema.relationship_constraints.length}
                  </strong>{" "}
                  relationships
                </span>
                <span>
                  <strong className="font-mono text-zinc-900">
                    {schema.foreign_keys.length}
                  </strong>{" "}
                  foreign keys
                </span>
                <span>
                  <strong className="font-mono text-zinc-900">
                    {result.unresolved_items?.length || 0}
                  </strong>{" "}
                  unresolved
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-1 rounded-md border border-zinc-200 bg-zinc-50 p-0.5">
                {NAV_VIEWS.map((view) => (
                  <button
                    key={view.id}
                    type="button"
                    onClick={() => setActiveView(view.id)}
                    className={`rounded px-2.5 py-1 text-xs font-medium transition-colors ${
                      activeView === view.id
                        ? "bg-white text-zinc-900 shadow-2xs"
                        : "text-zinc-600 hover:text-zinc-900"
                    }`}
                  >
                    {view.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Split View: Equal-weight Tables + ER Diagram */}
            {activeView === "split" && (
              <div className="grid grid-cols-1 gap-5 lg:grid-cols-12 lg:items-start">
                <div className="space-y-3 lg:col-span-5 xl:col-span-5">
                  <div className="flex items-center justify-between px-0.5">
                    <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-500">
                      Tables ({schema.tables.length})
                    </h2>
                    <span className="text-xs text-zinc-400">
                      PK &amp; FK references
                    </span>
                  </div>
                  <div className="space-y-3">
                    {schema.tables.map((tbl) => (
                      <TableCard
                        key={tbl.id}
                        table={tbl}
                        fkByColumnId={fkByColumnId}
                      />
                    ))}
                  </div>
                </div>

                <div className="space-y-3 lg:col-span-7 xl:col-span-7 lg:sticky lg:top-20">
                  <div className="flex items-center justify-between px-0.5">
                    <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-500">
                      ER Diagram
                    </h2>
                    <span className="text-xs text-zinc-400">
                      Entities, cardinalities &amp; junctions
                    </span>
                  </div>
                  <MermaidDiagram
                    chart={result.mermaid_erd}
                    conceptualChart={result.conceptual_mermaid_erd || ""}
                    unresolvedRelationships={schema.unresolved_relationships || []}
                    onCopy={(activeMermaid) =>
                      copyText("mermaid", activeMermaid || result.mermaid_erd)
                    }
                    copied={copied === "mermaid"}
                  />
                </div>
              </div>
            )}

            {/* Focused Tables View */}
            {activeView === "tables" && (
              <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
                {schema.tables.map((tbl) => (
                  <TableCard
                    key={tbl.id}
                    table={tbl}
                    fkByColumnId={fkByColumnId}
                  />
                ))}
              </div>
            )}

            {/* Focused ER Diagram View */}
            {activeView === "erd" && (
              <MermaidDiagram
                chart={result.mermaid_erd}
                conceptualChart={result.conceptual_mermaid_erd || ""}
                unresolvedRelationships={schema.unresolved_relationships || []}
                onCopy={(activeMermaid) =>
                  copyText("mermaid", activeMermaid || result.mermaid_erd)
                }
                copied={copied === "mermaid"}
              />
            )}

            {/* SQL DDL View */}
            {activeView === "sql" && (
              <SqlViewer
                sql={result.sql_ddl}
                projectName={
                  SAMPLE_PROMPTS.find((s) => s.text.trim() === text.trim())
                    ?.label || schema.tables?.[0]?.name
                }
              />
            )}

            {/* Relationships, Extracted Facts & Diagnostics */}
            {activeView === "details" && (
              <div className="space-y-5">
                <div className="rounded-lg border border-zinc-200 bg-white p-4">
                  <h3 className="mb-3 text-sm font-semibold text-zinc-900">
                    Relationships ({schema.relationship_constraints.length} physical
                    {(schema.unresolved_relationships || []).length > 0
                      ? `, ${(schema.unresolved_relationships || []).length} conceptual UNKNOWN`
                      : ""}
                    )
                  </h3>
                  {schema.relationship_constraints.length === 0 &&
                  (schema.unresolved_relationships || []).length === 0 ? (
                    <p className="text-sm text-zinc-500">No relationships detected.</p>
                  ) : (
                    <ul className="divide-y divide-zinc-100 text-sm">
                      {schema.relationship_constraints.map((rc) => (
                        <li
                          key={rc.id}
                          className="flex flex-wrap items-center justify-between gap-2 py-2.5"
                        >
                          <div>
                            <span className="font-mono font-semibold text-zinc-900">
                              {tableNames[rc.source_table_id]}
                            </span>{" "}
                            <span className="text-zinc-500">— &ldquo;{rc.label}&rdquo; →</span>{" "}
                            <span className="font-mono font-semibold text-zinc-900">
                              {tableNames[rc.target_table_id]}
                            </span>
                          </div>
                          <div className="flex items-center gap-2 text-xs">
                            {rc.source_relationship_id &&
                              cardinalityOverrides[rc.source_relationship_id] && (
                                <span className="rounded border border-emerald-200 bg-emerald-50 px-2 py-0.5 font-mono text-[10px] font-medium text-emerald-700">
                                  Confirmed (was UNKNOWN)
                                </span>
                              )}
                            <span className="rounded border border-blue-200 bg-blue-50 px-2 py-0.5 font-mono font-semibold text-blue-700">
                              {rc.cardinality}
                            </span>
                            <span className="font-mono text-zinc-500">
                              {rc.implementation}
                            </span>
                          </div>
                        </li>
                      ))}
                      {(schema.unresolved_relationships || []).map((urel) => (
                        <li
                          key={urel.id}
                          className="flex flex-wrap items-center justify-between gap-2 py-2.5"
                        >
                          <div>
                            <span className="font-mono font-semibold text-zinc-900">
                              {urel.source_table_name || tableNames[urel.source_table_id]}
                            </span>{" "}
                            <span className="text-amber-700">— &ldquo;{urel.label}&rdquo; —</span>{" "}
                            <span className="font-mono font-semibold text-zinc-900">
                              {urel.target_table_name || tableNames[urel.target_table_id]}
                            </span>
                          </div>
                          <div className="flex items-center gap-2 text-xs">
                            <span className="rounded border border-amber-300 bg-amber-50 px-2 py-0.5 font-mono font-semibold text-amber-800">
                              UNKNOWN
                            </span>
                            <span className="font-mono text-zinc-500">
                              conceptual (no FK/junction)
                            </span>
                          </div>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>

                <div className="grid gap-4 md:grid-cols-2">
                  <div className="rounded-lg border border-zinc-200 bg-white p-4">
                    <h3 className="mb-3 text-sm font-semibold text-zinc-900">
                      Extracted Entities ({facts.entities.length}) &amp; Attributes (
                      {facts.attributes.length})
                    </h3>
                    <ul className="space-y-1.5 text-xs text-zinc-700">
                      {facts.entities.map((e) => (
                        <li key={e.id} className="flex items-center justify-between gap-2">
                          <div>
                            <span className="rounded border border-emerald-200 bg-emerald-50 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-800">
                              ENTITY
                            </span>{" "}
                            <span className="font-mono font-medium">{e.canonical_hint}</span>
                          </div>
                          <span className="font-mono text-zinc-400">
                            conf {e.confidence}
                          </span>
                        </li>
                      ))}
                      {facts.attributes.map((a) => (
                        <li key={a.id} className="flex items-center justify-between gap-2">
                          <div>
                            <span className="rounded border border-sky-200 bg-sky-50 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-sky-800">
                              ATTR
                            </span>{" "}
                            <span className="font-mono">{a.raw_name}</span>{" "}
                            <span className="text-zinc-400">→</span>{" "}
                            <span className="font-mono font-medium">
                              {a.entity_id || "AMBIGUOUS"}
                            </span>
                          </div>
                          <span className="font-mono text-zinc-400">
                            conf {a.confidence}
                          </span>
                        </li>
                      ))}
                    </ul>
                  </div>

                  <div className="rounded-lg border border-zinc-200 bg-white p-4">
                    <h3 className="mb-3 text-sm font-semibold text-zinc-900">
                      Engine Diagnostics ({result.diagnostics.length})
                    </h3>
                    <ul className="space-y-1.5 text-xs text-zinc-700">
                      {result.diagnostics.map((d) => (
                        <li key={d.id} className="leading-relaxed">
                          <span
                            className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                              d.severity === "WARNING"
                                ? "border-amber-200 bg-amber-50 text-amber-800"
                                : "border-zinc-200 bg-zinc-50 text-zinc-700"
                            }`}
                          >
                            {d.code}
                          </span>{" "}
                          <span>{d.message}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>
              </div>
            )}
          </section>
        )}
      </main>
    </div>
  );
}
