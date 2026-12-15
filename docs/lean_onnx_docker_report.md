# Lean ONNX-Only Deployment Container Report

## 1. Executive Summary

The FastAPI backend is now isolated from PyTorch when running `TEXT_TO_ERD_INFERENCE_BACKEND=onnx`, uses memory-tuned ONNX Runtime `SessionOptions`, supports configurable CORS via `TEXT_TO_ERD_CORS_ORIGINS`, and is packaged with `requirements-onnx.txt`, `Dockerfile`, `.dockerignore`, and `docker-compose.yml`.

- **Torch-free ONNX verified:** Tested both in a clean `421 MB` virtual environment and inside the built `text-to-erd-api:latest` (`952 MB`) `python:3.12-slim` Docker container (`import torch` → `ModuleNotFoundError: No module named 'torch'`).
- **Memory & latency improved:** In Docker (`docker stats`), idle RAM was **`769.9 MiB`** and peak RAM was **`770.4 MiB`** (down `~296 MB` from `1,066.27 MB` pre-isolation ONNX, and below PyTorch's `860.30 MB`), with `1,766.1 ms` cold-start `/api/health` readiness and `101.08 ms` avg / `103.42 ms` median API latency inside the macOS Docker VM (`37.28 ms` / `37.17 ms` native).

---

## 2. Files Added & Modified

| File | Change |
|---|---|
| [src/inference/pipeline.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/inference/pipeline.py) | Moved `torch` and `AutoModelFor*` imports inside `TextToERDPipeline.__init__` (`if backend == "pytorch":`), stored `self._torch`, and configured ONNX `SessionOptions` (`ORT_ENABLE_ALL`, `ORT_SEQUENTIAL`, `inter_op_num_threads=1`, `enable_mem_pattern=True`, `enable_cpu_mem_arena=False`). |
| [src/api/main.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/api/main.py) | Added `CORS_ORIGINS_ENV_VAR = "TEXT_TO_ERD_CORS_ORIGINS"`, `DEFAULT_CORS_ORIGINS` (`http://localhost:5173`, `http://127.0.0.1:5173`), and `resolve_cors_origins()` rejecting `"*"`, invalid schemes, or path/query suffixes. |
| [requirements-onnx.txt](file:///Users/pratham/Desktop/Projects/text-to-erd/requirements-onnx.txt) | Pinned ONNX-only production runtime packages (`fastapi==0.165.1`, `uvicorn==0.55.0`, `pydantic==2.14.4`, `numpy==2.5.5`, `onnxruntime==1.32.0`, `spacy==3.8.18`, `en-core-web-sm==3.8.0`, `transformers==5.26.0`, `tokenizers==0.23.3`). |
| [Dockerfile](file:///Users/pratham/Desktop/Projects/text-to-erd/Dockerfile) | `python:3.12-slim` image installing `requirements-onnx.txt`, copying `src/` and `pyproject.toml`, defaulting `TEXT_TO_ERD_INFERENCE_BACKEND=onnx`, exposing `8000`, single-worker `uvicorn`, and `/api/health` `HEALTHCHECK`. |
| [.dockerignore](file:///Users/pratham/Desktop/Projects/text-to-erd/.dockerignore) | Excludes `.git`, `.venv`, `frontend/`, `data/`, `docs/`, `notebooks/`, `scripts/`, `tests/`, and `models/` from build context. |
| [docker-compose.yml](file:///Users/pratham/Desktop/Projects/text-to-erd/docker-compose.yml) | Local staging compose service mounting `./models/onnx:/app/models/onnx:ro` with configurable `TEXT_TO_ERD_CORS_ORIGINS`. |
| [tests/test_inference_and_api.py](file:///Users/pratham/Desktop/Projects/text-to-erd/tests/test_inference_and_api.py) | Added `test_cors_origins_parsing_and_validation` and `test_onnx_startup_works_without_torch_installed`. |
| [docs/lean_onnx_docker_report.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/lean_onnx_docker_report.md) | This report. |

---

## 3. Dependency Isolation & ONNX Session Optimization

- **Verified import behavior:** When `torch` is installed in `.venv`, `transformers` (`AutoTokenizer`) and `spacy` (`thinc`) auto-import `torch` if present. In a clean environment without `torch` (or with `sys.modules["torch"] = None`), `transformers` logs a tokenizer-only notice and `TextToERDPipeline(inference_backend="onnx")` + `src.api.main` run with zero `torch` dependency.
- **SessionOptions selection:** Benchmarked 6 configurations (`ORT_SEQUENTIAL`, `enable_mem_pattern=True/False`, `enable_cpu_mem_arena=True/False`, `intra_op_num_threads=0/2/4`, `inter_op_num_threads=0/1`). Setting `ORT_SEQUENTIAL`, `inter_op_num_threads=1`, `enable_mem_pattern=True`, and `enable_cpu_mem_arena=False` prevented unbounded arena retention while preserving `~6.06 ms` per-pair ONNX latency and `100%` prediction parity.

---

## 4. CORS & Model Artifact Provisioning

- **CORS (`TEXT_TO_ERD_CORS_ORIGINS`):**
  - Unset/empty defaults to `http://localhost:5173,http://127.0.0.1:5173`.
  - Production example for Cloudflare Pages:
    ```bash
    TEXT_TO_ERD_CORS_ORIGINS=https://your-project.pages.dev,https://erd.yourdomain.com
    ```
  - Verified live HTTP preflight: `https://example-app.pages.dev` → `200` (`access-control-allow-origin: https://example-app.pages.dev`); `https://evil.example.com` → `400`.
- **Model provisioning:**
  - Local staging: `docker-compose.yml` mounts `./models/onnx:/app/models/onnx:ro`. Both `models/onnx/ner_smoke` (`model.onnx`, `config.json`, tokenizer) and `models/onnx/relation_v2` (`model.onnx`, `config.json`, tokenizer) are verified at `/api/health` and `/api/generate-erd` (missing artifacts return `missing_models` / HTTP `503`).
  - Cloud deployment: because `models/` is git-ignored, CI/CD must either copy `models/onnx/` into the image during the build stage from object storage/artifact registry or mount an external volume at `/app/models/onnx:ro`.

---

## 5. Resource Measurements Before & After Optimization

Measured on macOS arm64 (`Apple Silicon`) across independent processes (`3` warm-up + `15` measured `POST /api/generate-erd` requests on the University prompt):

| Metric | PyTorch (`.venv`) | Pre-opt ONNX (`.venv` w/ `torch`) | Lean ONNX (clean venv) | Lean ONNX Docker (`text-to-erd-api:latest`) |
|---|---:|---:|---:|---:|
| Dependency / image size | `1.4 GB` venv | `1.4 GB` venv | **`421 MB`** venv | **`952 MB`** image (`510 MB` models mounted `:ro`) |
| Cold start + `/api/health` | `3,134.4 ms` | `1,859.2 ms` | `2,469.2 ms` | **`1,766.1 ms`** |
| Idle RAM (`ps` / `docker stats`) | `525.41 MB` | `1,055.78 MB` | `824.22 MB` | **`769.9 MiB`** |
| Peak RAM (`ps` / `docker stats`) | `860.30 MB` | `1,066.27 MB` | `836.39 MB` | **`770.4 MiB`** |
| Complete API latency (avg / median) | `60.04 ms` / `60.59 ms` | `39.03 ms` / `38.23 ms` | **`37.28 ms` / `37.17 ms`** | `101.08 ms` / `103.42 ms` *(Linux VM)* |

---

## 6. Test Results

- **Full backend pytest suite (`.venv/bin/pytest -v`):** **`55 passed, 1 warning in 15.58s`** (`0` failed, `0` skipped), including `test_cors_origins_parsing_and_validation` and `test_onnx_startup_works_without_torch_installed`.
- **Docker Compose verification (`docker compose up -d` on `text-to-erd-api:latest`, `29.2.0 aarch64`):**
  - `docker compose config` validated; build context `518.11 kB`; image `text-to-erd-api:latest` built (`952 MB`).
  - `docker compose exec -T api python -c "import torch"` confirmed `ModuleNotFoundError: No module named 'torch'`.
  - `/api/health`: `{"status": "ok", "inference_backend": "onnx", "device": "cpu (onnxruntime)", "ner_model": "models/onnx/ner_smoke", "rel_model": "models/onnx/relation_v2"}`.
  - University: `['university', 'department', 'course', 'student', 'student_course']`, `CREATE TABLE student_course` in SQL, `STUDENT_COURSE` in Mermaid.
  - Library + `/api/rebuild-schema`: `1` unresolved → `M:N` (`member_book`) → `1:N` (`['library', 'book', 'member']`) → `UNKNOWN` (`1` unresolved).
  - Container logs: zero errors or tracebacks (`200 OK` across all API & `HEALTHCHECK` calls).

---

## 7. Known Limitations & Staging Readiness

- **Staging readiness:** **Verified and ready for staging deployment.**
- **Minimum host RAM:** Recommend **2 GB RAM** (`770.4 MiB` peak container RAM leaves insufficient headroom on 512 MB tiers; INT8 quantization can be added later if 1 GB tiers are targeted).
- **Model 1 quality caveat:** `models/onnx/ner_smoke` remains an ONNX export of `ner_distilbert_smoke`.
