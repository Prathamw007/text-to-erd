# Vercel Hobby Deployment Feasibility Report

## 1. Compatibility Verdict

**Conditionally compatible with Vercel Hobby (via Fluid Compute + Large Functions Beta + Vercel CLI upload).**

- **ASGI compatibility:** `src/api/main.py` exports `app = FastAPI(...)` and is wired via `[tool.vercel] entrypoint = "src.api.main:app"` in [pyproject.toml](file:///Users/pratham/Desktop/Projects/text-to-erd/pyproject.toml).
- **Torch-free dependency set:** `pyproject.toml` pins the `9` ONNX-only runtime packages (`onnxruntime==1.32.0`, `transformers==5.26.0`, `tokenizers==0.23.3`, `spacy==3.8.18`, `en-core-web-sm==3.8.0`, `fastapi==0.165.1`, `uvicorn==0.55.0`, `pydantic==2.14.4`, `numpy==2.5.5`) with **zero `torch` dependency**.
- **Runtime behavior preserved:** Model 1 (`ner_smoke`), Model 2 (`v2`), `0.55` threshold, Strategy E, cross-sentence reconciliation, `UNKNOWN` clarification (`/api/rebuild-schema`), SQL DDL, and Mermaid generation are completely unchanged.

---

## 2. Estimated Uncompressed Bundle Size

| Component | Measured Size |
|---|---:|
| ONNX-only Python dependencies (measured clean venv) | `421 MB` |
| `models/onnx/ner_smoke/` (`model.onnx` + tokenizer + config) | `254 MB` |
| `models/onnx/relation_v2/` (`model.onnx` + tokenizer + config) | `256 MB` |
| Backend application source (`src/`) | `< 1 MB` |
| **Total estimated uncompressed bundle** | **`~931 MB`** |

- **Standard Python limit (`500 MB`):** **Exceeded** (`~931 MB > 500 MB`).
- **Large Functions Beta (`5 GB` with Fluid Compute):** **Fits comfortably** (`~931 MB` uses ~`18.6%` of the `5 GB` limit).

---

## 3. Model Inclusion & Git-Based Build Obstacle

- **Can both ONNX models be included?** **Yes** when deploying via **Vercel CLI** (`vercel deploy`) from a workspace containing `models/onnx/`, using `includeFiles` in [vercel.json](file:///Users/pratham/Desktop/Projects/text-to-erd/vercel.json) and [.vercelignore](file:///Users/pratham/Desktop/Projects/text-to-erd/.vercelignore).
- **Obstacle for Git-push auto-deploy:** `models/onnx/` is currently **untracked in Git** (`git ls-files models/onnx/` is empty), and the two `model.onnx` files (`253.28 MB` and `255.55 MB`) exceed GitHub's `100 MB` single-file push limit. Therefore, a pure GitHub-triggered Vercel build will omit the ONNX models and return `missing_models` / `503`.
- **Simplest zero-cost solutions:**
  1. **Immediate (no code changes):** Deploy with **Vercel CLI (`vercel --prod`)** from the local directory holding `models/onnx/`.
  2. **If Git-push auto-deploy is required later:** Host `models/onnx/` on **Hugging Face Hub** (free public/private model repo) or **GitHub Releases** and download into `/tmp/models/onnx/` on cold start.

---

## 4. Memory Requirements & Cold-Start Expectations

- **Measured ONNX RAM (without `torch`):**
  - Native clean venv (`uvicorn`): **`824.22 MB`** idle / **`836.39 MB`** peak.
  - Docker `python:3.12-slim` (`docker stats`): **`769.9 MiB`** idle / **`770.4 MiB`** peak.
- **Vercel Hobby Fluid Compute allocation:** Fixed at **2 GB RAM / 1 vCPU**, giving **~1.2 GB of memory headroom** above our measured peak RAM.
- **Cold-start expectations:**
  - Local container cold start + `/api/health` model loading took **`1,766.1 ms`** (`2,469.2 ms` native clean venv).
  - On Vercel Fluid Compute (`~931 MB` bundle download/unpack + ONNX `InferenceSession` + `spacy.load("en_core_web_sm")`), cold starts will likely be several seconds (`~3–10 s`), well within `maxDuration: 60` (and Hobby's `300 s` Fluid Compute ceiling), while warm invocations should run in ~`50–250 ms`.

---

## 5. Obstacles to Zero-Cost Hobby Operation

1. **Monthly Hobby quotas:** `4 CPU-hours`, `360 GB-hours` provisioned memory, and `1M` invocations/month with no overages (exceeding pauses the project until reset). At `2 GB` provisioned memory, `360 GB-hours` equals `180` instance-hours/month of active request handling — suitable for demos/academic evaluation, not sustained public traffic.
2. **Large Functions Beta status:** Large Functions (`5 GB`) is currently in **Beta** and requires Fluid Compute.
3. **Git-push model gap:** Requires Vercel CLI deployment unless remote model download is added later.

---

## 6. Local Verification Results

| Check | Command | Result |
|---|---|---|
| Backend test suite | `.venv/bin/pytest -v` | **55 passed, 1 warning in 45.01s** (`0` failed, `0` skipped) |
| Frontend unit tests | `node --test frontend/src/utils/unknownClarification.test.mjs` | **4 passed, 0 failed** |
| Frontend production build | `npm --prefix frontend run build` | **Succeeded in 18.89s** |
| Vercel config & entrypoint | Validated `vercel.json`, `pyproject.toml` `[tool.vercel]`, zero `torch`, zero `localhost`, and ONNX files | **PASS** |
