# Text-to-ERD

**Text-to-ERD** is a hybrid Natural Language to Relational Schema and Entity-Relationship Diagram (ERD) system. Given a plain-English system description, it extracts domain entities, attributes, and relationships, predicts directional cardinalities, and deterministically generates normalized relational tables, primary/foreign keys, junction tables, executable SQL DDL, and both Conceptual and Physical Mermaid ER diagrams.

- **Live Web App:** [https://text-to-erd-frontend.vercel.app](https://text-to-erd-frontend.vercel.app)
- **Backend Health Endpoint:** `https://text-to-erd-api.vercel.app/api/health`
- **License:** [Apache License 2.0](LICENSE)

---

## What It Produces

- **Input:** A natural-language system description (10–5,000 characters), e.g.:
  > *"A University has many Hostel Blocks. A Hostel Block can have many floors. A Floor has many rooms. A room can accommodate a lot of people."*
- **Output:**
  - Structured **entities** and **attributes** (with identifier hints and provenance offsets)
  - Oriented **relationships** with directional multiplicity bounds (`ONE`, `MANY`, `UNKNOWN`) and resolution provenance (`explicit`, `inferred_one_sided_many`, `unresolved_unknown`)
  - Normalized **relational schema** (tables, surrogate/natural PKs, FKs, M:N junction tables)
  - Executable **SQL DDL** (`CREATE TABLE`, `PRIMARY KEY`, `FOREIGN KEY`)
  - **Conceptual ERD** (entity-level relationships + dashed `UNKNOWN` links) and **Physical ERD** (FK columns and junction tables) rendered with Mermaid
  - Interactive **clarification workflow** (`/api/rebuild-schema`) for genuinely `UNKNOWN` cardinalities

---

## Architecture

Text-to-ERD separates learned neural extraction from deterministic relational modeling:

```mermaid
flowchart LR
    A["Plain-English Description"] --> B["spaCy Sentence & Clause Splitting"]
    B --> C["Model 1: DistilBERT NER (ONNX)<br/>ENTITY & ATTR BIO Spans"]
    C --> D["Probability-Gated Rules (R1/R2b/R3)<br/>& Semantic Refinement"]
    D --> E["Entity Normalization,<br/>Lightweight Coreference &<br/>Predicate Orientation"]
    E --> F["Model 2: Factored DistilBERT (ONNX)<br/>exist, dir_12 (E1->E2), dir_21 (E2->E1)"]
    F --> G["Cross-Sentence Directional<br/>Lattice & Cardinality Policy<br/>(closed_world_many / strict)"]
    G --> H["Deterministic Schema Engine<br/>PKs, FKs, Junction Tables"]
    H --> I["SQL DDL + Conceptual &<br/>Physical Mermaid ERDs"]
```

### Pipeline Stages (Verified in Current Code)

1. **Preprocessing & Tokenization** (`src/inference/pipeline.py`, `src/inference/spacy_utils.py`): Sentence splitting, semicolon/comma clause segmentation, and spaCy dependency parsing (`en_core_web_sm`).
2. **Model 1 — Entity & Attribute Extraction** (`models/onnx/ner_p3a2`): Fine-tuned `distilbert-base-uncased` 5-class BIO token classifier (`O`, `B-ENTITY`, `I-ENTITY`, `B-ATTR`, `I-ATTR`) running on ONNX Runtime.
3. **Probability-Gated NER Rules & Semantic Refinement** (`src/inference/semantic_refiner.py`): Combines spaCy syntax with Model 1 probabilities (R1 coordinated plural objects, R2b BIO-split subject rescue, R3 possessive singular attribute rescue) and filters software/system meta-context nouns.
4. **Normalization, Coreference & Predicate Orientation** (`src/engine/schema_generator.py`, `src/inference/coreference.py`, `src/inference/predicate_orientation.py`): Lemmatized singular table names, intra-sentence-precedence lightweight coreference, and active/passive source→target predicate orientation.
5. **Model 2 — Factored Relationship & Directional Cardinality** (`src/ml/relation_transformer/factored_model.py`, `models/onnx/relation_factored_stage2`): Shared DistilBERT encoder with `[CLS] ⊕ mean([E1]) ⊕ mean([E2])` entity-aware pooling and three independent heads:
   - `exist`: `NO` / `YES`
   - `dir_12` (E1→E2): `ONE` / `MANY` / `UNKNOWN`
   - `dir_21` (E2→E1): `ONE` / `MANY` / `UNKNOWN`
6. **Directional Lattice Aggregation & Cardinality Policy** (`src/engine/directional_lattice.py`): Aggregates observations across clauses and sentences per canonical entity pair and predicate cluster. Supports two policies:
   - `closed_world_many` *(product default)*: Maps `MANY + UNKNOWN → 1:N` and `UNKNOWN + MANY → N:1` after cross-sentence aggregation while keeping `ONE + UNKNOWN`, `UNKNOWN + UNKNOWN`, and `CONFLICT` as `UNKNOWN`, and preserving explicit cross-sentence `MANY + MANY → M:N`.
   - `strict` *(comparison baseline)*: Requires explicit bounds in both directions before emitting a concrete cardinality.
7. **Deterministic Schema Engine & Serializers** (`src/engine/schema_generator.py`, `src/engine/serializers.py`): Synthesizes PKs, FKs, and M:N junction tables, preserves `UNKNOWN` relationships conceptually without inventing FKs, and emits SQL DDL + Conceptual/Physical Mermaid ERDs.

---

## Technology Stack

- **Backend & Inference:** Python 3.12+, FastAPI, Uvicorn, Pydantic v2, ONNX Runtime (`onnxruntime`), Hugging Face `transformers` & `tokenizers`, NumPy, spaCy (`en_core_web_sm`)
- **Model Training:** PyTorch (training & ONNX export only — production inference runs torch-free on ONNX Runtime)
- **Models:** Fine-tuned `distilbert-base-uncased` (NER token classification + Factored 3-head relation classification)
- **Frontend:** React 19, Vite 6, Tailwind CSS 4, Mermaid 11
- **Deployment & Abuse Protection:** Vercel (separate frontend BFF + Python backend projects), Upstash Redis (sliding-window rate limits + atomic daily/monthly CPU budgets), Cloudflare Turnstile

---

## Machine Learning Methodology

- **Dataset Curation & Auditing:** Combined curated domain descriptions with human-reviewed annotation batches (`data/annotation/`) and license-verified external academic corpora, audited for BIO offset validity, cardinality policy consistency, deduplication, and train/validation/test leakage.
- **Contrastive Supervision:** Targeted contrastive pairs were constructed to teach Model 2 the distinction between one-sided multiplicity (`UNKNOWN` under strict annotation) and explicitly established two-sided multiplicity (`M:N`).
- **Separate Training (PyTorch):** Model 1 (NER) and Model 2 (Factored Relation) are trained independently in PyTorch with seed selection on validation F1/macro-F1.
- **ONNX Export & Parity Validation:** Trained PyTorch checkpoints are exported to opset-17 ONNX models (`scripts/export_ner_p3a2_onnx.py`, `scripts/export_factored_relation_onnx.py`) and verified against PyTorch for 100% token/span and 3-head decoded label parity. Production inference imports zero PyTorch modules.

---

## Frozen Benchmark Results (`Bench-Gen v1`)

Evaluated locally on the internal frozen 48-example generalization benchmark (`data/benchmarks/bench_gen_v1.json`) using the production ONNX models (`models/onnx/ner_p3a2` + `models/onnx/relation_factored_stage2`).

> **Note:** `Bench-Gen v1` is an internal frozen evaluation benchmark authored under the `strict` cardinality policy. These numbers measure controlled progress on our benchmark suite and are not a claim of universal accuracy on arbitrary real-world text.

| Configuration | Policy | Exact E2E Structural Pass | Entity F1 | Attr F1 (name) | Rel Pair F1 | Card Acc | Card Macro-F1 | False M:N | FK F1 | Junction F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Production ONNX Champion** (`ner_p3a2` + `relation_factored_stage2`) | `strict` | **40 / 48 (83.33%)** | **0.8681** | **0.8814** | **0.8667** | **98.72%** | **0.9802** | **0** | **0.9515** | **0.9333** |
| **Production ONNX Champion** (`ner_p3a2` + `relation_factored_stage2`) | `closed_world_many` | **39 / 48 (81.25%)** | **0.8681** | **0.8814** | **0.8667** | **97.44%** | **0.9713** | **0** | **0.8991** | **0.9333** |

*(Under `closed_world_many`, the 1-example E2E difference vs `strict` is `BG-22`, where one-sided `"Each beekeeper inspects multiple hives"` intentionally resolves to `1:N` instead of `UNKNOWN`.)*

---

## Screenshots

Application screenshots can be placed in `docs/screenshots/` once captured from the live UI.

---

## Installation & Local Setup

### Prerequisites
- Python `>= 3.12`
- Node.js `>= 20` and `npm`

### 1. Backend Setup
```bash
python3 -m venv .venv
source .venv/bin/activate

# Production ONNX-only runtime dependencies (no PyTorch required)
pip install -r requirements-onnx.txt

# Install spaCy English pipeline (if not already installed via pyproject.toml)
python -m spacy download en_core_web_sm
```

*(For model training or ONNX export, install PyTorch and `pip install -e ".[onnx]"` in your local dev environment.)*

### 2. Frontend Setup
```bash
npm --prefix frontend install
```

### 3. Environment Variables
Copy the provided templates and fill in local values as needed:
```bash
cp .env.example .env.local
cp frontend/.env.example frontend/.env.local
```

### 4. Obtain Production ONNX Models
Place the two required ONNX model directories locally (see [Model Acquisition](#model-acquisition) below):
- `models/onnx/ner_p3a2/`
- `models/onnx/relation_factored_stage2/`

### 5. Run Locally
Start the FastAPI backend (ONNX + Factored + `closed_world_many`):
```bash
TEXT_TO_ERD_INFERENCE_BACKEND=onnx \
TEXT_TO_ERD_REL_ARCH=factored \
.venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Start the Vite frontend in a second terminal:
```bash
npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173`. Verify backend health at `http://127.0.0.1:8000/api/health`.

---

## Model Acquisition

Model weights (`~254 MB` per ONNX model) are **not committed to Git**. Production inference requires these two directories:

- `models/onnx/ner_p3a2/` (`model.onnx`, `config.json`, `tokenizer.json`, `tokenizer_config.json`)
- `models/onnx/relation_factored_stage2/` (`model.onnx`, `config.json`, `factored_config.json`, `tokenizer.json`, `tokenizer_config.json`)

**Current status:** External release hosting (GitHub Releases / Hugging Face Hub) has not yet been published. Until versioned model archives are published, the ONNX artifacts must be obtained separately or exported locally from trained checkpoints using:

```bash
PYTHONPATH=. .venv/bin/python scripts/export_ner_p3a2_onnx.py
PYTHONPATH=. .venv/bin/python scripts/export_factored_relation_onnx.py
```

---

## Training, Export, Evaluation & Tests

All scripts are run from the repository root with `PYTHONPATH=.`:

```bash
# Train Model 1 (NER) & Model 2 (Factored Relation) — requires PyTorch
PYTHONPATH=. .venv/bin/python scripts/train_and_eval_stage2_models.py
PYTHONPATH=. .venv/bin/python scripts/train_factored_relation.py

# Export trained PyTorch checkpoints to ONNX
PYTHONPATH=. .venv/bin/python scripts/export_ner_p3a2_onnx.py
PYTHONPATH=. .venv/bin/python scripts/export_factored_relation_onnx.py

# Run frozen Bench-Gen v1 evaluation
PYTHONPATH=. .venv/bin/python scripts/evaluate_bench_gen_v1_p2_3.py

# Run backend ONNX, parity, cardinality policy, and deterministic tests
PYTHONPATH=. .venv/bin/pytest -q \
  tests/test_ner_probability_gated_rules.py \
  tests/test_factored_onnx_runtime.py \
  tests/test_closed_world_cardinality_policy.py \
  tests/test_factored_lattice_and_pipeline.py \
  tests/test_unresolved_conceptual_erd.py \
  tests/test_p3a_1_deterministic_fixes.py \
  tests/test_schema_engine.py \
  tests/test_predicate_orientation.py \
  tests/test_entity_normalization.py \
  tests/test_lightweight_coreference.py

# Run frontend BFF security & CPU-budget tests
node --test frontend/api/_tests/protection.test.mjs

# Build frontend production bundle
npm --prefix frontend run build
```

---

## Deployment Overview (Vercel)

Text-to-ERD deploys as two separate Vercel projects:

1. **Backend (`api/index.py`, root `vercel.json`):** FastAPI + ONNX Runtime (`706 MB` bundle under Vercel Large Functions beta). Requires:
   - `TEXT_TO_ERD_INFERENCE_BACKEND` (`onnx`)
   - `TEXT_TO_ERD_REL_ARCH` (`factored`)
   - `TEXT_TO_ERD_INTERNAL_SECRET` (shared secret validated via constant-time comparison)
   - `TEXT_TO_ERD_CORS_ORIGINS` (allowed frontend origin)
   - `VERCEL_SUPPORT_LARGE_FUNCTIONS` (`1`)
   - Optional: `TEXT_TO_ERD_CARDINALITY_POLICY` (`closed_world_many` default, or `strict`), `TEXT_TO_ERD_NER_MODEL` (`p3a2` default)
2. **Frontend + BFF Proxy (`frontend/`, `frontend/vercel.json`):** React/Vite SPA plus Vercel serverless routes (`frontend/api/generate-erd.js`, `frontend/api/rebuild-schema.js`) enforcing Cloudflare Turnstile, Upstash Redis sliding-window rate limits, atomic daily (`420,000 ms`) and effective monthly (`12,420,000 ms`) CPU budgets, and 64 KB body limits. Requires:
   - `INTERNAL_API_BASE_URL`
   - `TEXT_TO_ERD_INTERNAL_SECRET`
   - `UPSTASH_REDIS_REST_URL`
   - `UPSTASH_REDIS_REST_TOKEN`
   - `TURNSTILE_SECRET_KEY`
   - `TURNSTILE_ALLOWED_HOSTNAMES`
   - `VITE_TURNSTILE_SITE_KEY` *(public)*

---

## Dataset Attribution

Research and evaluation datasets referenced in this repository include open-licensed academic corpora:
- **ER2Text** (`AndreaAvignone/ER2Text`) — Apache License 2.0
- **Mendeley User Stories → Domain Models** — Creative Commons Attribution 4.0 International (CC-BY-4.0)
- **RE'24 Benchmark** (Maxim Bragilovski, Ashley T. van Can, Fabiano Dalpiaz, Arnon Sturm, Zenodo `10.5281/zenodo.12740518`) — CC-BY-4.0
- **Text2UML Golden UML Dataset** (Zenodo `10.5281/zenodo.19599470`) — CC-BY-4.0
- **LaserOverrider/text2uml** (Hugging Face) — Apache License 2.0

---

## Current Limitations & Planned Work

- **Binary relationships only:** N-ary (ternary+) associations and UML inheritance/generalization hierarchies are not modeled in the relational schema engine.
- **Temporal-clause candidate pairs:** Certain complex temporal clauses (e.g., `BG-37` in `Bench-Gen v1`) can still emit spurious candidate pairs; a general syntactic guard is planned as a follow-up.
- **Model artifact hosting:** Public one-command download links for the two ONNX model directories (GitHub Releases / Hugging Face Hub) are planned next.
- **Self-referential and synonym-split entities:** Multi-synonym references to the same entity across paragraphs (e.g., `collector` vs `buyer`) can occasionally split into separate tables.
