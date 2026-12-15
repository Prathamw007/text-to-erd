# Text-to-ERD

**Turn plain-English system descriptions into normalized database schemas, executable SQL, and ER diagrams.**

Text-to-ERD reads a paragraph describing a domain—like a university, hospital, or e-commerce store—identifies the tables, columns, and relationships between them, and generates clean SQL `CREATE TABLE` statements alongside interactive **Conceptual** and **Physical** ER diagrams.

- **Try the Live App:** [https://text-to-erd-frontend.vercel.app](https://text-to-erd-frontend.vercel.app)
- **License:** [Apache 2.0](LICENSE)

---

## Example: What Goes In, What Comes Out

**Input (plain English):**
> *"A University has many Hostel Blocks. A Hostel Block can have many floors. A Floor has many rooms. A room can accommodate a lot of people."*

**Output:**
- **Entities & Relationships:** `university` (1:N) `hostel_block` (1:N) `floor` (1:N) `room` (1:N) `person`
- **Executable SQL DDL:**
  ```sql
  CREATE TABLE university (
      university_id INT PRIMARY KEY
  );

  CREATE TABLE hostel_block (
      hostel_block_id INT PRIMARY KEY,
      university_id INT NOT NULL,
      FOREIGN KEY (university_id) REFERENCES university(university_id) ON DELETE RESTRICT
  );
  -- ...plus floor, room, and person with foreign keys
  ```
- **ER Diagrams:** Switch between a **Conceptual ERD** (clean entities and relationships) and a **Physical ERD** (foreign key columns and many-to-many junction tables).

---

## Key Features

- **Natural Language to SQL & ERD:** Automatically extracts entities, attributes, primary keys, foreign keys, and many-to-many junction tables.
- **Cross-Sentence Understanding:** Combines clues across multiple sentences.
  - *"A student enrolls in many courses."* → infers **1:N** (`course` references `student`).
  - Add *"A course can have many students."* → automatically upgrades to **M:N** and generates a `student_course` junction table.
- **Honest About Ambiguity:** When the text doesn't give enough information to know a cardinality (e.g., *"A library manages books and members"*), Text-to-ERD **does not guess a fake foreign key**. Instead, it draws a dashed `UNKNOWN` link in the diagram and lets you pick `1:1`, `1:N`, `N:1`, or `M:N` with one click to rebuild the schema instantly.
- **Fast, Lightweight Production Runtime:** Trained with PyTorch, but deployed on **ONNX Runtime** with zero PyTorch dependency in production.

---

## How It Works

Instead of asking a large LLM to guess a whole schema in one shot, Text-to-ERD uses two small, specialized DistilBERT models paired with a deterministic database schema engine:

```mermaid
flowchart LR
    A["Plain-English Text"] --> B["1. Find Entities & Attributes<br/>(DistilBERT NER)"]
    B --> C["2. Clean Names & Pronouns<br/>(spaCy + Semantic Rules)"]
    C --> D["3. Predict Relationships &<br/>Directional Cardinality<br/>(Factored DistilBERT)"]
    D --> E["4. Combine Clues Across<br/>Sentences (Lattice)"]
    E --> F["5. Generate Normalized Schema,<br/>SQL DDL & Mermaid ERDs"]
```

1. **Entity & Attribute Extraction (Model 1):** A fine-tuned DistilBERT token classifier identifies which phrases are database tables (`ENTITY`) vs columns (`ATTR`), while filtering out filler words like *"the system"* or *"the platform"*.
2. **Linguistic Cleanup:** spaCy normalizes plural names (`people` → `person`, `hostel blocks` → `hostel_block`), resolves simple cross-sentence pronouns (`it`, `its`, `each`), and keeps relationship labels readable even in passive voice.
3. **Relationship & Cardinality Prediction (Model 2):** For each candidate entity pair, a second fine-tuned DistilBERT model makes three separate predictions:
   - Does a relationship exist? (`YES` / `NO`)
   - How many of B can relate to one A? (`ONE` / `MANY` / `UNKNOWN`)
   - How many of A can relate to one B? (`ONE` / `MANY` / `UNKNOWN`)
4. **Cross-Sentence Aggregation & Schema Generation:** Clues from every sentence are merged before deciding final cardinalities (`1:1`, `1:N`, `N:1`, `M:N`, or `UNKNOWN`). The deterministic schema engine then builds normalized tables, keys, SQL DDL, and Mermaid diagrams.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 19, Vite 6, Tailwind CSS 4, Mermaid 11 |
| **Backend API** | Python 3.12+, FastAPI, Uvicorn, Pydantic v2 |
| **NLP & ML Inference** | ONNX Runtime, Hugging Face `transformers` / `tokenizers`, spaCy (`en_core_web_sm`), NumPy |
| **Model Training** | PyTorch, DistilBERT (`distilbert-base-uncased`) |
| **Hosting & Protection** | Vercel (separate Frontend BFF + Python API), Upstash Redis (rate limits & CPU budgets), Cloudflare Turnstile |

---

## Benchmark Summary

We evaluate Text-to-ERD on an internal frozen benchmark of **48 multi-domain descriptions** (`data/benchmarks/bench_gen_v1.json`) covering varied cardinalities, passive voice, cross-sentence evidence, paraphrases, and genuinely unspecified relationships.

> *Note: This is an internal benchmark used to track progress across model iterations, not a claim of universal accuracy on arbitrary text.*

| Evaluation Mode | Exact End-to-End Schema Match | Entity F1 | Attribute F1 | Relationship Pair F1 | Cardinality Accuracy | False M:N Rate |
|---|---:|---:|---:|---:|---:|---:|
| **Strict Policy** *(benchmark ground truth)* | **40 / 48 (83.33%)** | 0.8681 | 0.8814 | 0.8667 | **98.72%** | **0%** |
| **Product Default** *(one-sided MANY → 1:N)* | **39 / 48 (81.25%)** | 0.8681 | 0.8814 | 0.8667 | **97.44%** | **0%** |

Both ONNX production models achieve **100% prediction parity** with their PyTorch checkpoints (`72/72` documents for NER; `119/119` pairs for relation classification).

---

## Quickstart (Run Locally)

### Prerequisites
- Python **3.12+**
- Node.js **20+** and `npm`

### 1. Install Backend Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-onnx.txt
python -m spacy download en_core_web_sm
```

### 2. Install Frontend Dependencies
```bash
npm --prefix frontend install
```

### 3. Configure Environment Variables (Optional for Local Dev)
```bash
cp .env.example .env.local
cp frontend/.env.example frontend/.env.local
```

### 4. Add the Two Production ONNX Models
Large model weights (`~254 MB` each) are **not stored in Git**. To run inference locally, place these two directories in the repo:
- `models/onnx/ner_p3a2/` (`model.onnx`, `config.json`, `tokenizer.json`, `tokenizer_config.json`)
- `models/onnx/relation_factored_stage2/` (`model.onnx`, `config.json`, `factored_config.json`, `tokenizer.json`, `tokenizer_config.json`)

> **Note on Model Hosting:** Public download archives (GitHub Releases / Hugging Face Hub) are not yet published. If you have trained local PyTorch checkpoints, you can export both ONNX models directly with:
> ```bash
> PYTHONPATH=. .venv/bin/python scripts/export_ner_p3a2_onnx.py
> PYTHONPATH=. .venv/bin/python scripts/export_factored_relation_onnx.py
> ```

### 5. Start the App
In terminal 1 (FastAPI backend):
```bash
TEXT_TO_ERD_INFERENCE_BACKEND=onnx \
TEXT_TO_ERD_REL_ARCH=factored \
.venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

In terminal 2 (React + Vite frontend):
```bash
npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173
```

Open **http://127.0.0.1:5173** in your browser. You can check the active models and health at **http://127.0.0.1:8000/api/health**.

---

## Running Tests & Training Scripts

```bash
# Backend ONNX, parity, cardinality policy, and schema engine tests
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

# Frontend BFF security, rate-limit, and CPU-budget tests
node --test frontend/api/_tests/protection.test.mjs

# Production frontend build
npm --prefix frontend run build
```

Training & benchmark scripts (require PyTorch):
- Train Model 1 (NER) & Stage 2 ablation: `scripts/train_and_eval_stage2_models.py`
- Train Model 2 (Factored Relation): `scripts/train_factored_relation.py`
- Evaluate on frozen `Bench-Gen v1`: `scripts/evaluate_bench_gen_v1_p2_3.py`

---

## Deployment Architecture (Vercel)

Text-to-ERD runs as two Vercel projects so the public website never exposes the ML API directly:

1. **Frontend + BFF Proxy (`frontend/`):** Serves the React app and proxies `/api/generate-erd` and `/api/rebuild-schema` through Vercel serverless functions. Enforces Cloudflare Turnstile, Upstash Redis rate limits, daily (`7 min`) and monthly (`207 min` effective) CPU budgets, and `64 KB` payload limits.
   - Required env vars: `INTERNAL_API_BASE_URL`, `TEXT_TO_ERD_INTERNAL_SECRET`, `UPSTASH_REDIS_REST_URL`, `UPSTASH_REDIS_REST_TOKEN`, `TURNSTILE_SECRET_KEY`, `TURNSTILE_ALLOWED_HOSTNAMES`, `VITE_TURNSTILE_SITE_KEY` *(public)*.
2. **Backend API (`api/index.py`):** Runs FastAPI + ONNX Runtime (`~706 MB` bundle under Vercel Large Functions beta). Rejects requests without a matching `X-Internal-API-Secret` header before loading models.
   - Required env vars: `TEXT_TO_ERD_INFERENCE_BACKEND` (`onnx`), `TEXT_TO_ERD_REL_ARCH` (`factored`), `TEXT_TO_ERD_INTERNAL_SECRET`, `TEXT_TO_ERD_CORS_ORIGINS`, `VERCEL_SUPPORT_LARGE_FUNCTIONS` (`1`).

See `.env.example` and `frontend/.env.example` for safe placeholder templates.

---

## Screenshots

UI screenshots can be added to `docs/screenshots/`.

---

## Dataset Attribution

Evaluation and curated training workflows reference open-licensed academic corpora:
- **ER2Text** (`AndreaAvignone/ER2Text`) — Apache License 2.0
- **Mendeley User Stories → Domain Models** — CC-BY-4.0
- **RE'24 Domain Modeling Benchmark** (Bragilovski, van Can, Dalpiaz, Sturm — Zenodo `10.5281/zenodo.12740518`) — CC-BY-4.0
- **Text2UML Golden UML Dataset** (Zenodo `10.5281/zenodo.19599470`) — CC-BY-4.0
- **LaserOverrider/text2uml** (Hugging Face) — Apache License 2.0

---

## Current Limitations & Planned Improvements

- **Binary relationships only:** Ternary (3-way) relationships and UML inheritance hierarchies are not yet supported.
- **Public model download links:** Hosting the two production ONNX models on GitHub Releases or Hugging Face Hub for one-command setup is planned next.
- **Complex wording edge cases:** Multi-synonym references to the same entity across paragraphs (e.g., calling the same role *"collector"* and *"buyer"*) or complex temporal clauses can occasionally produce extra tables or candidate pairs.
