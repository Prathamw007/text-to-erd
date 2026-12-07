import { useState } from "react";
import MermaidDiagram from "./components/MermaidDiagram.jsx";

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

export default function App() {
  const [text, setText] = useState(SAMPLE_PROMPTS[0].text);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [activeTab, setActiveTab] = useState("erd");
  const [copied, setCopied] = useState("");

  async function handleGenerate(e) {
    e.preventDefault();
    if (!text.trim()) {
      setError("Please enter a system description paragraph.");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const res = await fetch("/api/generate-erd", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Failed to generate ERD.");
      }
      setResult(data);
    } catch (err) {
      setError(err.message || "Request failed.");
    } finally {
      setLoading(false);
    }
  }

  function copyText(label, content) {
    navigator.clipboard.writeText(content);
    setCopied(label);
    setTimeout(() => setCopied(""), 1500);
  }

  const schema = result?.relational_schema;
  const facts = result?.extracted_facts;
  const tableNames = Object.fromEntries(
    (schema?.tables || []).map((t) => [t.id, t.name])
  );

  return (
    <div className="min-h-screen bg-slate-50">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-4">
          <div>
            <h1 className="text-xl font-bold text-slate-900">Text-to-ERD</h1>
            <p className="text-xs text-slate-500">
              Local DistilBERT NER + Relation Models & Deterministic Schema Engine
            </p>
          </div>
          <span className="rounded-full bg-emerald-50 px-3 py-1 text-xs font-medium text-emerald-700">
            Zero External LLMs
          </span>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-6 px-6 py-6">
        <form
          onSubmit={handleGenerate}
          className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
        >
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <label htmlFor="nl-input" className="text-sm font-semibold text-slate-800">
              System Description Paragraph
            </label>
            <div className="flex items-center gap-2">
              <span className="text-xs text-slate-500">Examples:</span>
              {SAMPLE_PROMPTS.map((sample) => (
                <button
                  key={sample.label}
                  type="button"
                  onClick={() => setText(sample.text)}
                  className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100"
                >
                  {sample.label}
                </button>
              ))}
            </div>
          </div>

          <textarea
            id="nl-input"
            rows={4}
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Describe entities, attributes, and relationships in plain English..."
            className="w-full rounded-lg border border-slate-300 p-3 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-200"
          />

          <div className="mt-3 flex items-center justify-between">
            <span className="text-xs text-slate-500">
              Runs locally on your fine-tuned DistilBERT checkpoints.
            </span>
            <button
              type="submit"
              disabled={loading}
              className="rounded-lg bg-indigo-600 px-5 py-2 text-sm font-semibold text-white shadow-sm hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {loading ? "Generating..." : "Generate ERD"}
            </button>
          </div>
        </form>

        {error && (
          <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800">
            {error}
          </div>
        )}

        {result && (
          <div className="space-y-4">
            {result.unresolved_items?.length > 0 && (
              <div className="rounded-xl border border-amber-300 bg-amber-50 p-4">
                <h2 className="text-sm font-semibold text-amber-900">
                  Unresolved Ambiguities ({result.unresolved_items.length})
                </h2>
                <ul className="mt-2 list-disc space-y-1 pl-5 text-xs text-amber-800">
                  {result.unresolved_items.map((item) => (
                    <li key={item.id}>
                      <span className="font-mono font-semibold">{item.reason}</span>:{" "}
                      {item.message}
                    </li>
                  ))}
                </ul>
              </div>
            )}

            <div className="flex flex-wrap gap-2 border-b border-slate-200 pb-2">
              {[
                { id: "erd", label: "ER Diagram" },
                { id: "tables", label: `Tables (${schema.tables.length})` },
                {
                  id: "relations",
                  label: `Relationships (${schema.relationship_constraints.length})`,
                },
                { id: "sql", label: "SQL DDL" },
                { id: "facts", label: "Extracted Facts & Diagnostics" },
              ].map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`rounded-lg px-3.5 py-1.5 text-sm font-medium ${
                    activeTab === tab.id
                      ? "bg-indigo-600 text-white"
                      : "bg-white text-slate-700 hover:bg-slate-100"
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            {activeTab === "erd" && (
              <div className="space-y-3">
                <div className="flex justify-end">
                  <button
                    type="button"
                    onClick={() => copyText("mermaid", result.mermaid_erd)}
                    className="rounded-md border border-slate-300 bg-white px-3 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    {copied === "mermaid" ? "Copied Mermaid!" : "Copy Mermaid"}
                  </button>
                </div>
                <MermaidDiagram chart={result.mermaid_erd} />
              </div>
            )}

            {activeTab === "tables" && (
              <div className="grid gap-4 md:grid-cols-2">
                {schema.tables.map((tbl) => (
                  <div
                    key={tbl.id}
                    className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm"
                  >
                    <div className="mb-3 flex items-center justify-between">
                      <h3 className="font-mono text-base font-bold text-slate-900">
                        {tbl.name}
                      </h3>
                      {tbl.is_junction && (
                        <span className="rounded bg-purple-100 px-2 py-0.5 text-xs font-semibold text-purple-800">
                          JUNCTION
                        </span>
                      )}
                    </div>
                    <table className="w-full text-left text-xs">
                      <thead>
                        <tr className="border-b border-slate-200 text-slate-500">
                          <th className="py-1.5">Column</th>
                          <th className="py-1.5">Type</th>
                          <th className="py-1.5">Constraints</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {tbl.columns.map((col) => (
                          <tr key={col.id}>
                            <td className="py-1.5 font-mono font-medium text-slate-800">
                              {col.name}
                            </td>
                            <td className="py-1.5 font-mono text-slate-600">
                              {col.data_type}
                            </td>
                            <td className="py-1.5 space-x-1">
                              {col.is_primary_key && (
                                <span className="rounded bg-amber-100 px-1.5 py-0.5 font-semibold text-amber-800">
                                  PK
                                </span>
                              )}
                              {col.is_foreign_key && (
                                <span className="rounded bg-blue-100 px-1.5 py-0.5 font-semibold text-blue-800">
                                  FK
                                </span>
                              )}
                              {col.unique && !col.is_primary_key && (
                                <span className="rounded bg-slate-100 px-1.5 py-0.5 text-slate-700">
                                  UNIQUE
                                </span>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ))}
              </div>
            )}

            {activeTab === "relations" && (
              <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                {schema.relationship_constraints.length === 0 ? (
                  <p className="text-sm text-slate-500">No resolved relationships.</p>
                ) : (
                  <ul className="divide-y divide-slate-100 text-sm">
                    {schema.relationship_constraints.map((rc) => (
                      <li
                        key={rc.id}
                        className="flex flex-wrap items-center justify-between gap-2 py-2.5"
                      >
                        <div>
                          <span className="font-mono font-semibold text-slate-900">
                            {tableNames[rc.source_table_id]}
                          </span>{" "}
                          <span className="text-slate-500">— "{rc.label}" →</span>{" "}
                          <span className="font-mono font-semibold text-slate-900">
                            {tableNames[rc.target_table_id]}
                          </span>
                        </div>
                        <div className="flex items-center gap-2 text-xs">
                          <span className="rounded bg-indigo-100 px-2 py-0.5 font-semibold text-indigo-800">
                            {rc.cardinality}
                          </span>
                          <span className="font-mono text-slate-500">
                            {rc.implementation}
                          </span>
                        </div>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}

            {activeTab === "sql" && (
              <div className="rounded-xl border border-slate-200 bg-slate-900 p-4 text-slate-100">
                <div className="mb-2 flex justify-end">
                  <button
                    type="button"
                    onClick={() => copyText("sql", result.sql_ddl)}
                    className="rounded bg-slate-700 px-3 py-1 text-xs font-medium text-white hover:bg-slate-600"
                  >
                    {copied === "sql" ? "Copied SQL!" : "Copy SQL"}
                  </button>
                </div>
                <pre className="overflow-x-auto text-xs leading-relaxed">
                  {result.sql_ddl}
                </pre>
              </div>
            )}

            {activeTab === "facts" && (
              <div className="grid gap-4 md:grid-cols-2">
                <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                  <h3 className="mb-2 text-sm font-semibold text-slate-800">
                    Extracted Entities ({facts.entities.length}) & Attributes (
                    {facts.attributes.length})
                  </h3>
                  <ul className="space-y-1 text-xs text-slate-700">
                    {facts.entities.map((e) => (
                      <li key={e.id}>
                        <span className="rounded bg-emerald-100 px-1.5 py-0.5 font-semibold text-emerald-800">
                          ENTITY
                        </span>{" "}
                        <span className="font-mono">{e.canonical_hint}</span> (conf:{" "}
                        {e.confidence})
                      </li>
                    ))}
                    {facts.attributes.map((a) => (
                      <li key={a.id}>
                        <span className="rounded bg-sky-100 px-1.5 py-0.5 font-semibold text-sky-800">
                          ATTR
                        </span>{" "}
                        <span className="font-mono">{a.raw_name}</span> →{" "}
                        {a.entity_id || "AMBIGUOUS"} (conf: {a.confidence})
                      </li>
                    ))}
                  </ul>
                </div>

                <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                  <h3 className="mb-2 text-sm font-semibold text-slate-800">
                    Engine Diagnostics ({result.diagnostics.length})
                  </h3>
                  <ul className="space-y-1 text-xs text-slate-700">
                    {result.diagnostics.map((d) => (
                      <li key={d.id}>
                        <span
                          className={`rounded px-1.5 py-0.5 font-semibold ${
                            d.severity === "WARNING"
                              ? "bg-amber-100 text-amber-800"
                              : "bg-slate-100 text-slate-700"
                          }`}
                        >
                          {d.code}
                        </span>{" "}
                        {d.message}
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
