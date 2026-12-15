import {
  buildCardinalityOptions,
  buildClarificationPrompt,
} from "../utils/unknownClarification.js";

export default function UnknownClarificationPanel({
  items,
  overrides,
  updating,
  onSelectCardinality,
  onKeepUnresolved,
}) {
  if (!items || items.length === 0) return null;

  const unresolvedCount = items.filter((item) => !overrides[item.id]).length;

  return (
    <div className="rounded-xl border border-amber-300/90 bg-amber-50/50 p-4 sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-wide text-amber-900">
            Relationship Clarifications ({unresolvedCount} unresolved / {items.length} total)
          </h2>
          <p className="mt-0.5 text-xs text-amber-800">
            Select a cardinality to update tables, foreign keys, ER diagram, and SQL, or leave a relationship unresolved.
          </p>
        </div>
        {updating && (
          <span className="rounded border border-amber-300 bg-white px-2 py-0.5 text-[11px] font-medium text-amber-800">
            Updating schema...
          </span>
        )}
      </div>

      <div className="mt-3 space-y-3">
        {items.map((rel) => {
          const selected = overrides[rel.id] || null;
          const prompt = buildClarificationPrompt({
            entityA: rel.entityA,
            entityB: rel.entityB,
            predicateText: rel.predicateText,
            evidenceText: rel.evidenceText,
          });
          const options = buildCardinalityOptions(rel.entityA, rel.entityB);

          return (
            <div
              key={rel.id}
              data-testid={`clarification-card-${rel.id}`}
              className="rounded-lg border border-zinc-200 bg-white p-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-mono text-sm font-semibold text-zinc-900">
                    {rel.entityA} — {rel.entityB}
                  </span>
                  {rel.predicateText && (
                    <span className="rounded border border-zinc-200 bg-zinc-50 px-2 py-0.5 font-mono text-[11px] text-zinc-600">
                      “{rel.predicateText}”
                    </span>
                  )}
                </div>

                <div className="flex items-center gap-2">
                  <span className="rounded border border-zinc-200 bg-zinc-50 px-2 py-0.5 font-mono text-[10px] text-zinc-600">
                    Model output: UNKNOWN
                  </span>
                  {selected ? (
                    <span className="rounded border border-blue-200 bg-blue-50 px-2 py-0.5 font-mono text-[11px] font-semibold text-blue-700">
                      Confirmed: {selected}
                    </span>
                  ) : (
                    <span className="rounded border border-amber-300 bg-amber-50 px-2 py-0.5 font-mono text-[11px] font-semibold text-amber-800">
                      Unresolved
                    </span>
                  )}
                </div>
              </div>

              <div className="mt-2.5 space-y-1 text-xs leading-relaxed text-zinc-600">
                <p>
                  <span className="font-medium text-zinc-800">Known:</span>{" "}
                  {prompt.known}
                </p>
                <p>
                  <span className="font-medium text-zinc-800">Missing:</span>{" "}
                  {prompt.unknown}
                </p>
                <p className="pt-0.5 font-medium text-zinc-900">
                  Question: {prompt.question}
                </p>
              </div>

              <div className="mt-3 grid gap-2 sm:grid-cols-2">
                {options.map((opt) => {
                  const isActive = selected === opt.value;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      disabled={updating}
                      onClick={() => onSelectCardinality(rel.id, opt.value)}
                      aria-pressed={isActive}
                      className={`rounded-lg border px-3 py-2 text-left transition-colors disabled:opacity-60 ${
                        isActive
                          ? "border-blue-500 bg-blue-50/70 text-zinc-900 ring-1 ring-blue-500/30"
                          : "border-zinc-200 bg-zinc-50/50 text-zinc-700 hover:border-zinc-300 hover:bg-zinc-100/70"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-xs font-semibold text-zinc-900">
                          {opt.label}
                        </span>
                        {isActive && (
                          <span className="text-[10px] font-semibold uppercase tracking-wide text-blue-700">
                            Selected
                          </span>
                        )}
                      </div>
                      <p className="mt-0.5 text-[11px] leading-snug text-zinc-600">
                        {opt.description}
                      </p>
                    </button>
                  );
                })}
              </div>

              <div className="mt-2.5 flex items-center justify-between gap-2">
                <span className="text-[11px] text-zinc-400">
                  {selected
                    ? "You can switch options above or restore UNKNOWN."
                    : "No cardinality is preselected."}
                </span>
                <button
                  type="button"
                  disabled={updating || !selected}
                  onClick={() => onKeepUnresolved(rel.id)}
                  className="rounded-md border border-zinc-200 bg-white px-2.5 py-1 text-xs font-medium text-zinc-700 hover:bg-zinc-50 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {selected ? "Reset to UNKNOWN" : "Keep unresolved"}
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
