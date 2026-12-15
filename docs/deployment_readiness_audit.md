# Text-to-ERD — Deployment Readiness Audit

## 1. Executive Summary

- **Dockerization readiness:** **Conditionally ready for staging Dockerization**, with **three concrete deployment blockers** to address before Cloudflare Pages + cloud backend cutover:
  1. **Hardcoded localhost CORS origins** in [src/api/main.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/api/main.py) (`http://localhost:5173`, `http://127.0.0.1:5173`) will block Cloudflare Pages origins.
  2. **Incomplete dependency specification** in [pyproject.toml](file:///Users/pratham/Desktop/Projects/text-to-erd/pyproject.toml) (contains pytest config and optional `[onnx]` extras, but does not list core runtime packages or `en_core_web_sm`).
  3. **Git-ignored model artifacts:** `models/onnx/*` and `models/**/*.safetensors` are excluded from Git, requiring an explicit model packaging or artifact-fetch step in container builds.
- **Model quality caveat:** Model 2 (`v2`) has undergone human-reviewed diagnostics and cross-domain testing, whereas **Model 1 (`ner_distilbert_smoke`) remains an experimental smoke-test checkpoint** trained on 35 synthetic draft documents.
- **Minimum practical backend host:** **2 GB RAM minimum** (4 GB recommended), **1–2 vCPU**, **2–3 GB storage**. Free 512 MB–1 GB instances will OOM under current RSS footprints (`860 MB` PyTorch peak, `1,066 MB` ONNX peak).

---

## 2. Model 1 Quality Readiness (`models/ner_distilbert_smoke/best_model`)

### Provenance & Training Data
- **Source dataset:** `data/processed/ner/` ([dataset_metadata.json](file:///Users/pratham/Desktop/Projects/text-to-erd/data/processed/ner/dataset_metadata.json)) containing **50 total documents** (`pilot.jsonl` + `expansion_batch_001.jsonl`): **`35` train / `8` validation / `7` test**.
- **Provenance flags:** Every split is stamped `source_type: "synthetic_draft"`, `annotation_status: "draft_unverified"`, and `experimental_draft_smoke_test: true` (see [docs/ner-training.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/ner-training.md)).
- **Base architecture:** `distilbert-base-uncased` (`AutoModelForTokenClassification`, 5 BIO labels: `O`, `B-ENTITY`, `I-ENTITY`, `B-ATTR`, `I-ATTR`), trained for 8 epochs (`best_epoch=7`, `lr=5e-5`, `batch_size=8`, `seed=42`).

### Recorded Draft Smoke-Test Metrics ([training_summary.json](file:///Users/pratham/Desktop/Projects/text-to-erd/models/ner_distilbert_smoke/training_summary.json))

| Split (`draft_unverified`) | Overall P / R / F1 | `ENTITY` P / R / F1 | `ATTR` P / R / F1 | Token Acc |
|---|---|---|---|---|
| **Validation (`8` docs)** | `0.9211` / `0.9375` / **`0.9292`** (`TP=105, FP=9, FN=7`) | `0.9375` / `0.9231` / **`0.9302`** | `0.9000` / `0.9574` / **`0.9278`** | `0.9714` |
| **Test (`7` docs)** | `0.8812` / `0.9175` / **`0.8990`** (`TP=89, FP=12, FN=8`) | `0.8545` / `0.8704` / **`0.8624`** (`TP=47, FP=8, FN=7`) | `0.9130` / `0.9767` / **`0.9438`** (`TP=42, FP=4, FN=1`) | `0.9493` |

### Quality Assessment & Limitations
- **Genuine smoke-test checkpoint:** Yes. There is **no human-verified held-out NER evaluation dataset** (`7` synthetic draft test documents across 5 domains is insufficient for statistical production claims).
- **Parity vs. quality distinction:** ONNX export validation (`max_abs_logit_diff <= 1.431e-05`, `100%` token match) proves **runtime equivalence to PyTorch**, **not** production NER generalization.
- **Real-world failure risks:** Overfitting to synthetic draft phrasing across 35 training paragraphs (`13` domains); entity vs. attribute boundary errors (`ENTITY` test precision `0.8545`); degraded recall on unusual compound nouns, passive specifications, or multi-sentence domain descriptions.

---

## 3. Resource Requirements: PyTorch vs. ONNX Runtime

Measured on macOS arm64 (`Apple Silicon`, Python `3.14.4`) using **independent `uvicorn` server processes** (`:8021` PyTorch vs. `:8022` ONNX) and identical University prompt inputs (`3` warm-up + `15` measured `POST /api/generate-erd` requests), plus isolated `resource.getrusage(RUSAGE_SELF).ru_maxrss` runs.

### Runtime Latency & Memory

| Metric | PyTorch (`pytorch` default) | ONNX Runtime (`onnx`) | Notes |
|---|---:|---:|---|
| Isolated pipeline init (`TextToERDPipeline`) | `970.19 ms` | `379.33 ms` | ONNX loads `~2.56×` faster |
| `uvicorn` cold start + `/api/health` | `3,134.4 ms` | `1,859.2 ms` | Includes process boot + model init |
| Complete `/api/generate-erd` API latency (avg / median) | `60.04 ms` / `60.59 ms` | **`39.03 ms` / `38.23 ms`** | `~35%` faster end-to-end API latency |
| `uvicorn` idle RSS (`ps -o rss=`) | `525.41 MB` | `1,055.78 MB` | ONNX eagerly allocates graph arenas |
| `uvicorn` peak RSS (`ps -o rss=`) | **`860.30 MB`** | **`1,066.27 MB`** | Measured across 18 total requests |
| Isolated process peak `ru_maxrss` | `829.12 MB` | `1,042.16 MB` | Consistent with `ps` RSS |

> [!NOTE]
> ONNX Runtime currently consumes **more** peak RSS (`1,066 MB`) than PyTorch (`860 MB`) for two verified reasons:
> 1. [src/inference/pipeline.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/inference/pipeline.py) has a module-level `import torch` (`line 12`), loading `torch` libraries even when `TEXT_TO_ERD_INFERENCE_BACKEND=onnx`.
> 2. ONNX Runtime eagerly materializes + optimizes both FP32 `.onnx` graphs (`510 MB` combined) in RAM at startup, whereas PyTorch `safetensors` mmaps weights lazily.

### Disk Footprint (`du -sh`)

| Artifact / Package | Size | Role |
|---|---:|---|
| `models/ner_distilbert_smoke/best_model` | `254 MB` | PyTorch Model 1 (`safetensors` + tokenizer) |
| `models/relation_distilbert_v2/best_model` | `256 MB` | PyTorch Model 2 (`safetensors` + tokenizer) |
| `models/onnx/ner_smoke` | `254 MB` | ONNX Model 1 (`model.onnx` + tokenizer) |
| `models/onnx/relation_v2` | `256 MB` | ONNX Model 2 (`model.onnx` + tokenizer) |
| `en_core_web_sm` + `spacy` | `15 MB` + `30 MB` | Sentence splitting & dependency parsing |
| `torch` (`.venv` site-packages) | `634 MB` | Currently required at import time by `pipeline.py` |
| `transformers` | `130 MB` | Fast tokenizers & config loading |
| `onnxruntime` + `onnx` | `85 MB` + `33 MB` | ONNX CPU runtime (`onnx` needed only for export/check) |
| `.venv` (full dev + ML + test env) | `1.4 GB` | Development virtual environment |
| `frontend/dist` | `3.7 MB` | Production static bundle for Cloudflare Pages (`node_modules` `240 MB` build-only) |

---

## 4. Deployment Dependency & Configuration Audit

| Area | Current State | Clean Environment Requirement |
|---|---|---|
| **Python runtime** | Local `.venv` uses `3.14.4`; [pyproject.toml](file:///Users/pratham/Desktop/Projects/text-to-erd/pyproject.toml) declares `>=3.11` | Pin container Python (`3.11` or `3.12` LTS recommended for broad Linux wheel support) |
| **Python dependencies** | `pyproject.toml` lists only `[project.optional-dependencies].onnx` and pytest settings | Create pinned production requirements (`fastapi`, `uvicorn`, `pydantic`, `spacy`, `en_core_web_sm`, `transformers`, `tokenizers`, `numpy`, `onnxruntime`, and `torch` until lazy-imported) |
| **Frontend dependencies** | [frontend/package.json](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/package.json) (`react`, `react-dom`, `mermaid`, Vite 6, Tailwind 4) + `package-lock.json` | Reproducible via `npm ci && npm run build` with `VITE_API_BASE_URL` |
| **Environment variables** | `TEXT_TO_ERD_INFERENCE_BACKEND` (`pytorch` / `onnx`), `TEXT_TO_ERD_REL_MODEL` (`v2` / `v3_cand_c`), `VITE_API_BASE_URL` | Pass `TEXT_TO_ERD_INFERENCE_BACKEND=onnx` & `TEXT_TO_ERD_REL_MODEL=v2` to backend; `VITE_API_BASE_URL` at Cloudflare Pages build time |
| **CORS** | Hardcoded `["http://localhost:5173", "http://127.0.0.1:5173"]` in [src/api/main.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/api/main.py) | **Must** be configurable (e.g. env var) for Cloudflare Pages HTTPS origin |
| **Health endpoint** | `GET /api/health` checks active runtime + model presence, caches pipeline via `@lru_cache(maxsize=1)` | Works cleanly as readiness probe; allow `>= 5s` startup grace on modest cloud CPUs |
| **File storage / DB** | Stateless in-memory JSON request/response (`5000` char max); no uploads or persistent DB | No persistent volume required, unless downloading models at startup rather than baking into Docker image |

---

## 5. Recommended Deployment Architecture

- **Frontend (Cloudflare Pages):**
  - Build: `npm ci && npm run build` (inside `frontend/`), output `frontend/dist` (`3.7 MB`).
  - Build env var: `VITE_API_BASE_URL=https://<backend-domain>`.
- **Backend (Containerized FastAPI + ONNX Runtime CPU):**
  - Single Uvicorn worker (`uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 1`) to avoid duplicating `~1.07 GB` model memory across multiple workers.
  - `TEXT_TO_ERD_INFERENCE_BACKEND=onnx` (`models/onnx/ner_smoke` + `models/onnx/relation_v2` + `en_core_web_sm`).
  - Package ONNX artifacts in the Docker image (or fetch verified artifacts at container build time) rather than relying on Git checkout.

### Minimum Practical Compute Requirements
- **RAM:** **2 GB minimum** (4 GB recommended). *512 MB–1 GB free tiers are insufficient for the current `1,066 MB` ONNX peak RSS.*
- **CPU:** **1–2 vCPU** shared/dedicated (`~39 ms` local M-series latency; expect higher on shared cloud vCPUs, still interactive for single-user / demo load).
- **Disk / Container Storage:** **2.5–3 GB minimum** (OS + Python runtime + ONNX models `510 MB`; reduces further once `torch` is removed from ONNX-only image).

---

## 6. Known Blockers & Pre-Dockerization Checklist

1. **[Blocker] Configurable CORS in `src/api/main.py`:** Add env-configured origins before connecting Cloudflare Pages.
2. **[Blocker] Locked runtime dependencies:** Add `requirements-prod.txt` / full `[project].dependencies` including `spacy` + `en_core_web_sm` so clean builds are reproducible.
3. **[Blocker] Model artifact provisioning:** Ensure CI/Docker builds obtain `models/onnx/ner_smoke` and `models/onnx/relation_v2` (`510 MB`), since `models/` is git-ignored.
4. **[High-value optimization before slim containers]:** Guard `import torch` inside `TextToERDPipeline` when `inference_backend == "pytorch"` so an ONNX-only container does not install or load `634 MB` of PyTorch; optionally follow with dynamic INT8 quantization if targeting `1 GB` hosts.
5. **[Model limitation]:** Replace `ner_distilbert_smoke` with a human-verified Model 1 checkpoint in a future ML cycle before making production-accuracy claims.
