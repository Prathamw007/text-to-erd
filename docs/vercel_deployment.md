# Vercel Hobby Deployment Guide (FastAPI + ONNX Backend)

## 1. Overview

This guide documents how to deploy the Text-to-ERD FastAPI + ONNX Runtime backend to Vercel's **Hobby** plan using the native Python ASGI runtime, **Fluid Compute**, and **Large Functions (up to 5 GB uncompressed)**.

- **Backend root directory:** Repository root (`.`)
- **Python version:** `>=3.12` (Vercel default Python `3.12`)
- **ASGI entrypoint:** `src.api.main:app` (configured via `[tool.vercel]` in [pyproject.toml](file:///Users/pratham/Desktop/Projects/text-to-erd/pyproject.toml))
- **Frontend:** Separate static Vite/React project (`frontend/`), built with `VITE_API_BASE_URL=https://<your-backend>.vercel.app`.

---

## 2. Configuration Files

| File | Purpose |
|---|---|
| [pyproject.toml](file:///Users/pratham/Desktop/Projects/text-to-erd/pyproject.toml) | Declares `requires-python = ">=3.12"`, the 9 ONNX-only production `dependencies` (no `torch`), and `[tool.vercel] entrypoint = "src.api.main:app"`. |
| [vercel.json](file:///Users/pratham/Desktop/Projects/text-to-erd/vercel.json) | Configures `src/api/main.py` with `maxDuration: 60`, `includeFiles` for `models/onnx/ner_smoke/**` and `models/onnx/relation_v2/**`, and `excludeFiles` for tests, datasets, frontend, and PyTorch checkpoints. |
| [.vercelignore](file:///Users/pratham/Desktop/Projects/text-to-erd/.vercelignore) | Prevents uploading `.venv`, `frontend/`, `data/`, `docs/`, `tests/`, `scripts/`, `notebooks/`, and PyTorch checkpoints during `vercel deploy`. |

---

## 3. Large Functions Beta & Fluid Compute Requirements

Because the uncompressed Python dependencies (`~421 MB`) plus ONNX models (`510 MB`) total **`~931 MB`**, the backend exceeds Vercel's standard `500 MB` Python bundle limit and requires:

1. **Fluid Compute** enabled (default on new Vercel projects; enable under **Project Settings → Functions → Fluid Compute** on existing projects).
2. **Large Functions Beta (up to 5 GB uncompressed):**
   - Automatically enabled for new projects.
   - For existing projects, set environment variable `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` and redeploy.

---

## 4. Model Packaging Strategy (Critical)

`models/onnx/` (`254 MB` + `256 MB` = `510 MB`) is **untracked in Git** and each `model.onnx` exceeds GitHub's `100 MB` file limit.

- **Recommended zero-cost deployment path (Vercel CLI):** Run `vercel deploy` / `vercel --prod` from a local workspace that contains `models/onnx/ner_smoke/` and `models/onnx/relation_v2/`. Because `.onnx` is not in `.gitignore` or `.vercelignore`, `includeFiles` in `vercel.json` packages both directories into the Large Functions bundle.
- **Git-push auto-deploy caveat:** A Git-connected Vercel build from GitHub will **not** contain `models/onnx/` (resulting in `/api/health` → `missing_models` and `/api/generate-erd` → HTTP `503`), unless models are hosted externally (e.g., Hugging Face Hub / GitHub Releases) and downloaded into `/tmp/models/onnx/` at cold start in a future update.

---

## 5. Required Environment Variables

Configure these in **Vercel Project Settings → Environment Variables** (Production & Preview):

| Variable | Value | Notes |
|---|---|---|
| `TEXT_TO_ERD_INFERENCE_BACKEND` | `onnx` | Selects ONNX Runtime (`CPUExecutionProvider`) without PyTorch |
| `TEXT_TO_ERD_REL_MODEL` | `v2` | Selects `models/onnx/relation_v2` |
| `TEXT_TO_ERD_CORS_ORIGINS` | `https://YOUR-FRONTEND.vercel.app` | Comma-separated frontend origins; never use `*` |
| `VERCEL_SUPPORT_LARGE_FUNCTIONS` | `1` | Required on existing projects to enable 5 GB Large Functions |

---

## 6. Deployment Steps (When Ready)

1. Link/create the Vercel backend project at repository root `.` with **Fluid Compute** enabled.
2. Set the environment variables in Section 5.
3. Deploy via **Vercel CLI** so `models/onnx/` is bundled:
   ```bash
   vercel --prod
   ```
4. Verify `/api/health`:
   ```bash
   curl -s https://YOUR-BACKEND.vercel.app/api/health
   ```
   Expected `status: "ok"`, `inference_backend: "onnx"`, `ner_model: "models/onnx/ner_smoke"`, `rel_model: "models/onnx/relation_v2"`.
5. Configure the frontend (`frontend/`) with `VITE_API_BASE_URL=https://YOUR-BACKEND.vercel.app` and redeploy the frontend.

---

## 7. Logs, Memory Monitoring & Hobby Plan Quotas

- **Logs & Memory:** View live runtime logs, cold-start duration, and memory usage in **Vercel Dashboard → Project → Logs / Monitoring** or via `vercel logs <deployment-url>`.
- **Hobby Plan Fluid Compute Limits:**
  - **Instance specs:** Fixed at **2 GB RAM / 1 vCPU** (sufficient for our measured `~770 MiB`–`836 MB` ONNX peak RAM).
  - **Max duration:** Up to **300 seconds** (`vercel.json` sets `maxDuration: 60`).
  - **Monthly free allowances (no overage billing; project pauses when exceeded):**
    - **Active CPU:** `4 CPU-hours / month`
    - **Provisioned Memory:** `360 GB-hours / month`
    - **Invocations:** `1,000,000 / month`
