import { useEffect, useId, useState } from "react";
import mermaid from "mermaid";

mermaid.initialize({
  startOnLoad: false,
  theme: "default",
  securityLevel: "loose",
});

export default function MermaidDiagram({ chart }) {
  const id = useId().replace(/:/g, "");
  const [svg, setSvg] = useState("");
  const [renderError, setRenderError] = useState("");

  useEffect(() => {
    let active = true;
    async function renderChart() {
      if (!chart) {
        setSvg("");
        return;
      }
      try {
        setRenderError("");
        const { svg: rendered } = await mermaid.render(`erd_${id}_${Date.now()}`, chart);
        if (active) setSvg(rendered);
      } catch (err) {
        if (active) setRenderError(err?.message || "Failed to render Mermaid diagram.");
      }
    }
    renderChart();
    return () => {
      active = false;
    };
  }, [chart, id]);

  if (renderError) {
    return (
      <div className="rounded-lg border border-amber-300 bg-amber-50 p-4 text-sm text-amber-900">
        <p className="font-medium">Mermaid render warning: {renderError}</p>
        <pre className="mt-2 overflow-x-auto text-xs text-slate-700">{chart}</pre>
      </div>
    );
  }

  return (
    <div
      className="overflow-x-auto rounded-lg border border-slate-200 bg-white p-4"
      dangerouslySetInnerHTML={{ __html: svg }}
    />
  );
}
