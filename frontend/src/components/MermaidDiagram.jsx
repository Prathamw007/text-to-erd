import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import mermaid from "mermaid";

mermaid.initialize({
  startOnLoad: false,
  theme: "base",
  securityLevel: "loose",
  er: {
    useMaxWidth: false,
    layoutDirection: "TB",
    entityPadding: 14,
    fontSize: 13,
  },
  themeVariables: {
    primaryColor: "#f8fafc",
    primaryTextColor: "#18181b",
    primaryBorderColor: "#cbd5e1",
    lineColor: "#64748b",
    secondaryColor: "#eff6ff",
    tertiaryColor: "#ffffff",
    fontFamily:
      'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace',
  },
});

const ZOOM_STEPS = [0.6, 0.75, 0.9, 1, 1.15, 1.3, 1.5];
const SVG_NS = "http://www.w3.org/2000/svg";

function toSvgBox(el, svgEl) {
  const ctm = svgEl.getScreenCTM();
  if (!ctm) return null;
  const inv = ctm.inverse();
  const r = el.getBoundingClientRect();
  if (!r || (r.width === 0 && r.height === 0)) return null;
  const pt1 = svgEl.createSVGPoint();
  pt1.x = r.left;
  pt1.y = r.top;
  const p1 = pt1.matrixTransform(inv);

  const pt2 = svgEl.createSVGPoint();
  pt2.x = r.right;
  pt2.y = r.bottom;
  const p2 = pt2.matrixTransform(inv);

  const x = Math.min(p1.x, p2.x);
  const y = Math.min(p1.y, p2.y);
  const width = Math.abs(p2.x - p1.x);
  const height = Math.abs(p2.y - p1.y);
  return { x, y, width, height, cx: x + width / 2, cy: y + height / 2 };
}

function findEntityBoxes(svgEl) {
  const boxes = new Map();
  const groups = svgEl.querySelectorAll("g");
  for (const g of groups) {
    if (g.closest("[data-conceptual-overlay='true']")) continue;
    const gid = g.getAttribute("id") || "";
    const idMatch = gid.match(/^entity-(.+?)-\d+$/i);
    if (idMatch) {
      const key = idMatch[1].toUpperCase();
      const box = toSvgBox(g, svgEl);
      if (box && !boxes.has(key)) {
        boxes.set(key, box);
      }
      continue;
    }
    // Fallback for Mermaid v11 node groups whose entity name lives in the header label
    if (g.classList.contains("node") || g.getAttribute("data-id")) {
      const labelEl = g.querySelector("text, span, p");
      const rawName = (labelEl?.textContent || g.getAttribute("data-id") || "")
        .trim()
        .toUpperCase();
      if (rawName && /^[A-Z0-9_]+$/.test(rawName) && !boxes.has(rawName)) {
        const box = toSvgBox(g, svgEl);
        if (box && box.width > 20 && box.height > 15) {
          boxes.set(rawName, box);
        }
      }
    }
  }
  return boxes;
}

function segmentIntersectsBox(x1, y1, x2, y2, box, pad = 10) {
  const left = box.x - pad;
  const right = box.x + box.width + pad;
  const top = box.y - pad;
  const bottom = box.y + box.height + pad;
  // Sample along segment for reliable, lightweight intersection check
  for (let i = 1; i <= 9; i++) {
    const t = i / 10;
    const px = x1 + (x2 - x1) * t;
    const py = y1 + (y2 - y1) * t;
    if (px >= left && px <= right && py >= top && py <= bottom) {
      return true;
    }
  }
  return false;
}

function chooseAnchors(srcBox, tgtBox, forceTopArch) {
  if (forceTopArch) {
    return {
      x1: srcBox.cx,
      y1: srcBox.y,
      x2: tgtBox.cx,
      y2: tgtBox.y,
    };
  }
  const dx = tgtBox.cx - srcBox.cx;
  const dy = tgtBox.cy - srcBox.cy;
  if (Math.abs(dx) >= Math.abs(dy)) {
    return dx >= 0
      ? { x1: srcBox.x + srcBox.width, y1: srcBox.cy, x2: tgtBox.x, y2: tgtBox.cy }
      : { x1: srcBox.x, y1: srcBox.cy, x2: tgtBox.x + tgtBox.width, y2: tgtBox.cy };
  }
  return dy >= 0
    ? { x1: srcBox.cx, y1: srcBox.y + srcBox.height, x2: tgtBox.cx, y2: tgtBox.y }
    : { x1: srcBox.cx, y1: srcBox.y, x2: tgtBox.cx, y2: tgtBox.y + tgtBox.height };
}

function injectConceptualOverlay(svgEl, unresolvedRelationships) {
  const existing = svgEl.querySelector("[data-conceptual-overlay='true']");
  if (existing) existing.remove();

  if (!unresolvedRelationships || unresolvedRelationships.length === 0) {
    return;
  }

  const boxes = findEntityBoxes(svgEl);
  if (boxes.size === 0) return;

  // Deduplicate by source_relationship_id / id to guarantee zero duplicate edges
  const seenIds = new Set();
  const edges = [];
  for (const rel of unresolvedRelationships) {
    const dedupKey = rel.source_relationship_id || rel.id;
    if (dedupKey && seenIds.has(dedupKey)) continue;
    if (dedupKey) seenIds.add(dedupKey);
    const srcName = String(rel.source_table_name || "").toUpperCase();
    const tgtName = String(rel.target_table_name || "").toUpperCase();
    const srcBox = boxes.get(srcName);
    const tgtBox = boxes.get(tgtName);
    if (!srcBox || !tgtBox) continue;
    edges.push({ rel, srcName, tgtName, srcBox, tgtBox });
  }
  if (edges.length === 0) return;

  const layer = document.createElementNS(SVG_NS, "g");
  layer.setAttribute("data-conceptual-overlay", "true");
  layer.setAttribute("class", "conceptual-unresolved-layer");

  // Group edges by unordered entity pair for clean multi-edge separation
  const pairTotals = new Map();
  const pairCursors = new Map();
  for (const e of edges) {
    const pk = [e.srcName, e.tgtName].sort().join("::");
    pairTotals.set(pk, (pairTotals.get(pk) || 0) + 1);
  }

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;

  const trackBounds = (x, y) => {
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  };

  let topArchCount = 0;

  for (const { rel, srcName, tgtName, srcBox, tgtBox } of edges) {
    const pk = [srcName, tgtName].sort().join("::");
    const totalForPair = pairTotals.get(pk) || 1;
    const idxInPair = pairCursors.get(pk) || 0;
    pairCursors.set(pk, idxInPair + 1);

    // Check if a straight line between centers cuts through another entity box
    const otherBoxes = [...boxes.entries()]
      .filter(([name]) => name !== srcName && name !== tgtName)
      .map(([, b]) => b);
    const blocked = otherBoxes.some((ob) =>
      segmentIntersectsBox(srcBox.cx, srcBox.cy, tgtBox.cx, tgtBox.cy, ob)
    );

    const { x1, y1, x2, y2 } = chooseAnchors(srcBox, tgtBox, blocked);
    const midX = (x1 + x2) / 2;
    const midY = (y1 + y2) / 2;
    const dx = x2 - x1;
    const dy = y2 - y1;
    const dist = Math.hypot(dx, dy) || 1;
    // Unit normal vector
    const nx = -dy / dist;
    const ny = dx / dist;

    let cx;
    let cy;
    if (blocked) {
      const archLift = 62 + topArchCount * 38;
      topArchCount += 1;
      cx = midX;
      cy = Math.min(y1, y2) - archLift;
    } else if (totalForPair > 1) {
      const centered = idxInPair - (totalForPair - 1) / 2;
      const offset = centered * 46;
      cx = midX + nx * offset;
      cy = midY + ny * offset;
    } else {
      // Gentle arch so conceptual dashed edges stay visually distinct from straight physical lines
      const subtleOffset = Math.min(28, dist * 0.14);
      cx = midX + nx * subtleOffset;
      cy = midY + ny * subtleOffset;
    }

    // Quadratic Bezier midpoint (t = 0.5)
    const labelX = 0.25 * x1 + 0.5 * cx + 0.25 * x2;
    const labelY = 0.25 * y1 + 0.5 * cy + 0.25 * y2;

    const pred = String(rel.label || "relates to").trim();
    const badgeText = `${pred} · UNKNOWN`;
    const badgeW = Math.max(88, badgeText.length * 6.8 + 18);
    const badgeH = 22;

    trackBounds(x1 - 8, y1 - 8);
    trackBounds(x2 + 8, y2 + 8);
    trackBounds(labelX - badgeW / 2 - 8, labelY - badgeH / 2 - 8);
    trackBounds(labelX + badgeW / 2 + 8, labelY + badgeH / 2 + 8);

    const edgeG = document.createElementNS(SVG_NS, "g");
    edgeG.setAttribute("data-testid", `conceptual-edge-${rel.source_relationship_id || rel.id}`);
    edgeG.setAttribute("data-source", srcName);
    edgeG.setAttribute("data-target", tgtName);
    edgeG.setAttribute("data-cardinality", "UNKNOWN");
    edgeG.setAttribute("data-predicate", pred);

    // Dashed curve (no crow's-foot cardinality arrowheads!)
    const path = document.createElementNS(SVG_NS, "path");
    path.setAttribute("d", `M ${x1.toFixed(1)} ${y1.toFixed(1)} Q ${cx.toFixed(1)} ${cy.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}`);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", "#d97706");
    path.setAttribute("stroke-width", "2");
    path.setAttribute("stroke-dasharray", "6 4");
    path.setAttribute("stroke-linecap", "round");
    edgeG.appendChild(path);

    // Neutral hollow circular anchors (explicitly non-cardinality endpoints)
    for (const [ax, ay] of [
      [x1, y1],
      [x2, y2],
    ]) {
      const dot = document.createElementNS(SVG_NS, "circle");
      dot.setAttribute("cx", ax.toFixed(1));
      dot.setAttribute("cy", ay.toFixed(1));
      dot.setAttribute("r", "3.75");
      dot.setAttribute("fill", "#ffffff");
      dot.setAttribute("stroke", "#d97706");
      dot.setAttribute("stroke-width", "2");
      edgeG.appendChild(dot);
    }

    // Predicate + explicit UNKNOWN pill badge
    const pill = document.createElementNS(SVG_NS, "rect");
    pill.setAttribute("x", (labelX - badgeW / 2).toFixed(1));
    pill.setAttribute("y", (labelY - badgeH / 2).toFixed(1));
    pill.setAttribute("width", badgeW.toFixed(1));
    pill.setAttribute("height", String(badgeH));
    pill.setAttribute("rx", "11");
    pill.setAttribute("fill", "#fffbeb");
    pill.setAttribute("stroke", "#f59e0b");
    pill.setAttribute("stroke-width", "1.25");
    edgeG.appendChild(pill);

    const text = document.createElementNS(SVG_NS, "text");
    text.setAttribute("x", labelX.toFixed(1));
    text.setAttribute("y", (labelY + 3.8).toFixed(1));
    text.setAttribute("text-anchor", "middle");
    text.setAttribute("fill", "#92400e");
    text.setAttribute("font-size", "11");
    text.setAttribute("font-weight", "600");
    text.setAttribute(
      "font-family",
      'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace'
    );
    text.textContent = badgeText;
    edgeG.appendChild(text);

    layer.appendChild(edgeG);
  }

  // Expand SVG viewBox gently if any arched conceptual curve extends outside original bounds
  const vbAttr = svgEl.getAttribute("viewBox");
  if (vbAttr && Number.isFinite(minX)) {
    const parts = vbAttr.trim().split(/[\s,]+/).map(Number);
    if (parts.length === 4 && parts.every(Number.isFinite)) {
      const [vx, vy, vw, vh] = parts;
      const newMinX = Math.min(vx, minX - 10);
      const newMinY = Math.min(vy, minY - 10);
      const newMaxX = Math.max(vx + vw, maxX + 10);
      const newMaxY = Math.max(vy + vh, maxY + 10);
      const newW = newMaxX - newMinX;
      const newH = newMaxY - newMinY;
      if (newW > vw || newH > vh || newMinX < vx || newMinY < vy) {
        svgEl.setAttribute(
          "viewBox",
          `${newMinX.toFixed(1)} ${newMinY.toFixed(1)} ${newW.toFixed(1)} ${newH.toFixed(1)}`
        );
        svgEl.setAttribute("width", `${Math.ceil(newW)}`);
        svgEl.setAttribute("height", `${Math.ceil(newH)}`);
        svgEl.style.maxWidth = "none";
      }
    }
  }

  svgEl.appendChild(layer);
}

export default function MermaidDiagram({
  chart,
  conceptualChart = "",
  unresolvedRelationships = [],
  onCopy,
  copied,
}) {
  const id = useId().replace(/:/g, "");
  const containerRef = useRef(null);
  const [diagramMode, setDiagramMode] = useState("conceptual");
  const [svg, setSvg] = useState("");
  const [renderError, setRenderError] = useState("");
  const [zoom, setZoom] = useState(1);

  const hasConceptual = Boolean(conceptualChart);
  const activeMode = hasConceptual ? diagramMode : "physical";
  const activeChart = activeMode === "conceptual" ? conceptualChart : chart;

  useEffect(() => {
    let active = true;
    async function renderChart() {
      if (!activeChart) {
        setSvg("");
        setRenderError("");
        return;
      }
      try {
        setRenderError("");
        const { svg: rendered } = await mermaid.render(
          `erd_${id}_${Date.now()}`,
          activeChart
        );
        if (active) setSvg(rendered);
      } catch (err) {
        if (active) {
          setRenderError(err?.message || "Failed to render Mermaid diagram.");
        }
      }
    }
    renderChart();
    return () => {
      active = false;
    };
  }, [activeChart, id]);

  useLayoutEffect(() => {
    if (!containerRef.current || !svg) return;
    const svgEl = containerRef.current.querySelector("svg");
    if (!svgEl) return;
    injectConceptualOverlay(svgEl, unresolvedRelationships);
  }, [svg, unresolvedRelationships]);

  function stepZoom(delta) {
    setZoom((prev) => {
      const idx = ZOOM_STEPS.findIndex((z) => z >= prev);
      const currentIdx = idx === -1 ? 3 : idx;
      const nextIdx = Math.min(
        ZOOM_STEPS.length - 1,
        Math.max(0, currentIdx + delta)
      );
      return ZOOM_STEPS[nextIdx];
    });
  }

  if (renderError) {
    return (
      <div className="rounded-lg border border-amber-300 bg-amber-50 p-4 text-sm text-amber-900">
        <p className="font-medium">Mermaid render warning: {renderError}</p>
        <pre className="mt-2 overflow-x-auto rounded bg-white p-3 font-mono text-xs text-zinc-700 border border-amber-200">
          {activeChart}
        </pre>
      </div>
    );
  }

  return (
    <div className="flex flex-col overflow-hidden rounded-lg border border-zinc-200 bg-white">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-200 bg-zinc-50/80 px-3.5 py-2">
        <div className="flex flex-wrap items-center gap-2 text-xs text-zinc-500">
          <span className="font-medium text-zinc-700">Entity-Relationship Diagram</span>
          <span className="text-zinc-300">·</span>
          <span>Mermaid</span>
          {unresolvedRelationships.length > 0 && (
            <>
              <span className="text-zinc-300">·</span>
              <span
                data-testid="conceptual-legend"
                className="inline-flex items-center gap-1.5 rounded-full border border-amber-300 bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-900"
              >
                <svg width="20" height="8" viewBox="0 0 20 8" aria-hidden="true">
                  <line
                    x1="1"
                    y1="4"
                    x2="19"
                    y2="4"
                    stroke="#d97706"
                    strokeWidth="2"
                    strokeDasharray="4 3"
                  />
                </svg>
                <span>
                  Dashed = Conceptual ({unresolvedRelationships.length} UNKNOWN)
                </span>
              </span>
            </>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          {hasConceptual && (
            <div
              role="group"
              aria-label="Diagram detail level"
              className="inline-flex items-center rounded-md border border-zinc-200 bg-white p-0.5 text-[11px] font-medium"
            >
              <button
                type="button"
                data-testid="erd-mode-conceptual"
                onClick={() => setDiagramMode("conceptual")}
                aria-pressed={activeMode === "conceptual"}
                className={`rounded px-2 py-0.5 transition-colors ${
                  activeMode === "conceptual"
                    ? "bg-zinc-900 text-white"
                    : "text-zinc-600 hover:bg-zinc-50 hover:text-zinc-900"
                }`}
              >
                Conceptual
              </button>
              <button
                type="button"
                data-testid="erd-mode-physical"
                onClick={() => setDiagramMode("physical")}
                aria-pressed={activeMode === "physical"}
                className={`rounded px-2 py-0.5 transition-colors ${
                  activeMode === "physical"
                    ? "bg-zinc-900 text-white"
                    : "text-zinc-600 hover:bg-zinc-50 hover:text-zinc-900"
                }`}
              >
                Physical
              </button>
            </div>
          )}

          <div className="inline-flex items-center rounded-md border border-zinc-200 bg-white">
            <button
              type="button"
              onClick={() => stepZoom(-1)}
              disabled={zoom <= ZOOM_STEPS[0]}
              title="Zoom out"
              className="px-2 py-1 text-xs font-medium text-zinc-600 hover:bg-zinc-50 disabled:opacity-40"
            >
              −
            </button>
            <button
              type="button"
              onClick={() => setZoom(1)}
              title="Reset zoom"
              className="border-x border-zinc-200 px-2 py-1 font-mono text-[11px] text-zinc-700 hover:bg-zinc-50"
            >
              {Math.round(zoom * 100)}%
            </button>
            <button
              type="button"
              onClick={() => stepZoom(1)}
              disabled={zoom >= ZOOM_STEPS[ZOOM_STEPS.length - 1]}
              title="Zoom in"
              className="px-2 py-1 text-xs font-medium text-zinc-600 hover:bg-zinc-50 disabled:opacity-40"
            >
              +
            </button>
          </div>

          {onCopy && (
            <button
              type="button"
              onClick={() => onCopy(activeChart)}
              className="rounded-md border border-zinc-200 bg-white px-2.5 py-1 text-xs font-medium text-zinc-700 hover:bg-zinc-50"
            >
              {copied ? "Copied" : "Copy Mermaid"}
            </button>
          )}
        </div>
      </div>

      <div className="erd-canvas-grid min-h-[420px] max-h-[720px] overflow-auto p-5">
        <div
          className="inline-block min-w-full origin-top-left transition-transform duration-150"
          style={{
            transform: `scale(${zoom})`,
            transformOrigin: "top left",
          }}
        >
          <div
            ref={containerRef}
            className="flex justify-center [&_svg]:h-auto [&_svg]:max-w-none"
            dangerouslySetInnerHTML={{ __html: svg }}
          />
        </div>
      </div>
    </div>
  );
}
