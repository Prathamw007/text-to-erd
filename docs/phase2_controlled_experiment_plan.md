# Phase 2 — Controlled Model-Improvement Experimental Plan

This plan translates the Phase 1 baseline audit ([curated_training_baseline_report.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/curated_training_baseline_report.md)) and deep error analyses into a prioritized, strictly controlled sequence of experiments for **Model 1 (NER)** and **Model 2 (Relation & Cardinality)** aimed at improving real end-to-end Text-to-ERD schema correctness.

**Status:** Design only. No training executed; no datasets, checkpoints, ONNX artifacts, or production code modified.

---

## 1. Root-Cause Error Analysis

### 1.1 Priority 1 — Why Model 2 (`relation_distilbert_v2`) Fails on `UNKNOWN`

Direct inspection of `relation_transformer_v2/train.jsonl` vs `semantic_relation_v3_curated/train.jsonl` and every missed `UNKNOWN` prediction on `curated/validation` reveals the primary cause is **training data composition and label semantics** (not model capacity):

| Training Dataset | `NO_RELATION` | `1:1` | `1:N` | `N:1` | `M:N` | `UNKNOWN` |
|---|---:|---:|---:|---:|---:|---:|
| `relation_transformer_v2/train.jsonl` (prod v2) | 117 | 22 | 106 | 109 | 72 *(incl. 36 noisy)* | **8** |
| `semantic_relation_v3_curated/train.jsonl` (ready) | 190 | 28 | 114 | 114 | 51 *(cleaned)* | **158** |

- **Root Cause #1 (Extreme `UNKNOWN` starvation & template narrowness in prod v2):** Production Model 2 v2 saw only **8 `UNKNOWN` examples**, all 3–5 word bare-plural sentences (e.g., *"[E1]Groomers[/E1] wash [E2]dogs[/E2]."*). It never saw:
  1. One-sided `A operates several B` (`pred=1:N @ 0.906`, `p_UNK=0.007`),
  2. One-sided `Each A works at one B` (`pred=N:1 @ 0.957`, `p_UNK=0.009`),
  3. One-sided `maintain <plural A> for multiple <plural B>` (`pred=N:1 @ 0.777`, `p_UNK=0.010`),
  4. Prose `where [E1]patients[/E1] schedule [E2]checkups[/E2]` (`pred=NO_RELATION @ 0.742`, `p_UNK=0.007`).
- **Root Cause #2 (Legacy label noise):** Production v2 was trained with 36 unquantified sentences mislabeled `M:N` (driving `5` false `M:N` errors on Batch 001).
- **Root Cause #3 (Overconfident calibration):** On every missed validation `UNKNOWN`, `p_UNK` was `0.005–0.013` while wrong directional predictions averaged `0.76–0.96` confidence — rendering the `0.55` threshold ineffective until `UNKNOWN` is properly represented in training and logits are calibrated on validation.

### 1.2 Priority 2 — Why Model 1 (`ner_distilbert_smoke`) Over-Extracts False Positives

Inspection of all validation/test false positives from `ner_distilbert_smoke` (`ENTITY` test P=`0.7125`, `ATTR` test P=`0.4400`) shows `5` recurring failure buckets — all caused by `ner_distilbert_smoke` having been trained on only `35` legacy draft docs with **zero semantic negative examples**:

1. **Requester organizations (`ENTITY` FPs):** `pharmacy`, `museum`, `harbor authority`, `biotech lab`, `dental clinic`, `workspace operator`.
2. **Software/UI/platform nouns (`ENTITY` FPs):** `application`, `telehealth portal`, `guide website`, `berth management platform`, `sample management system`, `web application`, `esports app`, `engineering platform`.
3. **Descriptive modifiers & temporal nouns (`ENTITY` FPs):** `digital`, `online`, `independent`, `week`, `certified guides`, `historical manuscripts`.
4. **Meta-tracking / summary phrases (`ATTR` FPs):** `customer details`, `inventory`, `booking history`, `docking history`, `slip inventory`, `sample records`, `assay history`.
5. **Transaction nouns misclassified as `ATTR` instead of `ENTITY` (`ATTR` FPs + `ENTITY` FNs):** `payments`, `checkups`, `access requests`, `reviews`, `fuel orders`, `docking fees`.

All 5 buckets are explicitly contrasted as negative (`O`) or corrected (`ENTITY`) examples in `semantic_ner_v3_curated/train.jsonl` (`77` docs).

---

## 2. Lightweight Architecture Assessment (Priority 3)

Within our deployment envelope (CPU-only ONNX Runtime on Vercel Fluid Compute / Large Functions; current DistilBERT FP32 ONNX ≈ `255 MB` per model, ~`30–80 ms` CPU latency):

| Candidate Encoder | Params | Est. FP32 ONNX Size | Specific Weakness Addressed | Deployment Fit |
|---|---:|---:|---|---|
| `distilbert-base-uncased` *(Baseline)* | 66M | ~255 MB | Clean data-only ablation baseline | Proven in prod |
| `microsoft/deberta-v3-small` *(Model 2 candidate)* | 44M | ~170 MB | Disentangled relative attention improves syntactic quantifier-scope & bidirectional-clause sensitivity (`UNKNOWN` vs `1:N`/`N:1`/`M:N`) | Smaller than DistilBERT; verify SentencePiece + ONNX export |
| `google/electra-small-discriminator` *(Model 1 candidate)* | 14M | ~54 MB | Replaced-token-detection pretraining excels at token-level boundary precision & false-positive rejection on small NER datasets | ~4.7× smaller & faster than DistilBERT |
| `microsoft/MiniLM-L12-H384-uncased` *(Backup)* | 33M | ~133 MB | Faster CPU inference if latency/RAM tightens | WordPiece, trivial ONNX export |

**Rule:** Architecture changes are tested **only after** Experiment 1 isolates the pure gain of the curated datasets on DistilBERT.

---

## 3. Prioritized Experimental Plan

All candidate checkpoints will be written to isolated directories (`models/exp_*`), never overwriting production checkpoints. Validation splits (`semantic_ner_v3_curated/validation.jsonl`, `semantic_relation_v3_curated/validation.jsonl`) are used strictly for model selection; `v2/test`, `Batch 001`, and `curated/test` are reported strictly as **diagnostic / previously observed evaluation suites** with zero threshold tuning on them.

### Clear First Experiment — Model 1: `Exp M1-A` (`ner_distilbert_curated_v1`)
- **Hypothesis:** Training the identical `distilbert-base-uncased` NER architecture on `semantic_ner_v3_curated/` (`77` train docs with explicit requester/software/modifier/meta-tracking `O` contrasts and `DEC-05/07/08/09/10` fixes) will substantially raise `ENTITY` and `ATTR` exact-span precision without hurting recall or relying on `semantic_refiner`.
- **Dataset changes:** None (use approved `data/processed/semantic_ner_v3_curated/` as-is).
- **Model/config changes:** Identical `distilbert-base-uncased` (5 BIO labels), `epochs=12`, `batch_size=8`, `lr=5e-5`, `weight_decay=0.01`, `warmup=10%`, run across 3 seeds (`42, 13, 7`) to measure small-dataset variance; select best epoch per seed by `curated/validation` span F1; output to `models/exp_ner_distilbert_curated_v1/`.
- **Evaluation metrics:** `curated/validation` & `curated/test` exact-span P/R/F1 (`ALL`, `ENTITY`, `ATTR`), token macro-F1, per-document F1 on prose-heavy docs (`sem_test_01`, `sem2_test_05`, `sem2_test_06`), plus raw-NER (without `semantic_refiner`) check on the 8 E2E scenarios.
- **Expected improvement:** `curated/test` `ENTITY` span P: `0.71 → ≥ 0.88`, `ATTR` span P: `0.44 → ≥ 0.85`, Overall span F1: `0.7556 → ≥ 0.88`.
- **Risks:** Small train set (`77` docs) may exhibit seed variance or slight recall dip on unseen domain nouns; mitigated by 3-seed evaluation and E2E recall check.
- **Compute:** CPU/MPS ~2–4 minutes per seed (`< 12 min` total for 3 seeds).

### Clear First Experiment — Model 2: `Exp M2-A` (`relation_distilbert_curated_v1`)
- **Hypothesis:** Training `distilbert-base-uncased` (+4 marker tokens) on `semantic_relation_v3_curated/` (`655` train pairs with `158` diverse `UNKNOWN` examples, cleaned legacy `M:N`, and `30` human-reviewed Batch 002 contrasts) will dramatically improve `UNKNOWN` recognition and reduce false `M:N` / overconfident directional errors while preserving directional accuracy on `v2/test` and E2E scenarios.
- **Dataset changes:** None (use approved `data/processed/semantic_relation_v3_curated/` as-is).
- **Model/config changes:** Identical `distilbert-base-uncased` (6 labels, `vocab_size=30526`), sqrt-balanced class weights `min(w^0.5, 5.0)`, moderate `batch002_weight=2.0`, `epochs=10`, `batch_size=16`, `lr=5e-5`, `weight_decay=0.01`, `seed=42` (plus seed check `13, 7`), select best epoch strictly by `curated/validation` macro-F1 (tie-break `val_loss`); evaluate at fixed production threshold `0.55`; output to `models/exp_relation_distilbert_curated_v1/`.
- **Evaluation metrics:** Per-class P/R/F1 + confusion matrices on `curated/validation` (selection), plus diagnostic reporting on `v2/test` (`n=80`), `manual_review_batch_001` (`n=30`), `curated/test` (`n=39`, per-class support), and all 8 E2E Strategy E scenarios (watching Library `M:N` and zero false `M:N` / zero wrong-direction regressions).
- **Expected improvement:** `curated/validation` `UNKNOWN` F1: `0.51 → ≥ 0.78`, `Batch 001` `UNKNOWN` F1: `0.14 → ≥ 0.55`, `curated/test` `UNKNOWN` F1: `0.00 → ≥ 0.65`, false `M:N` on `Batch 001`: `5 → ≤ 1`, while maintaining `v2/test` macro-F1 `≥ 0.72` and `8/8` valid E2E schemas.
- **Risks:** Higher `UNKNOWN` prior (`158/655`) could make the model overly conservative on borderline `1:N`/`M:N` (e.g., Airline/Inventory/Library); monitored explicitly on `curated/validation` directional recall and E2E Strategy E scenarios.
- **Compute:** CPU/MPS ~4–6 minutes per run.

### Follow-Up Experiments (Contingent on Wave 1 Results)

| ID | Model | Focus | Hypothesis & Changes | Primary Risk / Gate | Compute |
|---|---|---|---|---|---|
| **`Exp M2-B`** | Model 2 | Weighting, Loss & Calibration | Sweep `batch002_weight ∈ {1.0, 2.0, 3.0}`, label smoothing `0.05`, and **validation-only temperature scaling** (fitted strictly on `curated/validation` NLL) to reduce overconfident errors on `UNKNOWN` and recover borderline `M:N` without tuning threshold on test sets. | Over-smoothing could compress softmax below `0.55`; gate on `curated/validation` ECE + macro-F1. | ~15 min |
| **`Exp M1-B`** | Model 1 | Small-Data Regularization | Compare `lr=3e-5` (15 epochs) + mild label smoothing (`0.05`) / token class weighting if `Exp M1-A` still shows `ENTITY`↔`ATTR` confusion (`payments`, `orders`, `reviews`) or seed variance. | Class weights could re-introduce FPs; gate on `curated/validation` span precision + F1. | ~10 min |
| **`Exp M2-C`** | Model 2 | Architecture (`deberta-v3-small`) | Test `microsoft/deberta-v3-small` (`44M`, ~`170 MB` ONNX) on `semantic_relation_v3_curated/` **only if** `Exp M2-A/B` still struggles with quantifier scope / one-sided vs two-sided `UNKNOWN`. | Requires downloading weights + verifying SentencePiece tokenizer + ONNX parity. | ~10 min |
| **`Exp M1-C`** | Model 1 | Architecture (`electra-small`) | Test `google/electra-small-discriminator` (`14M`, ~`54 MB` ONNX) on `semantic_ner_v3_curated/` for higher token-level precision and 4.7× smaller ONNX deployment footprint. | Smaller capacity on rare compound nouns; gate on `curated/validation` span F1 + E2E recall. | ~5 min |

---

## 4. Priority 4 — Targeted Dataset Expansion & Pristine Gold v4 Benchmark

To be executed **after** Wave 1 (`Exp M1-A` / `Exp M2-A`) identifies residual errors:

1. **Build a pristine, unseen, scenario-grouped Gold v4 Held-Out Test Set** (separate from `v2/test`, `Batch 001`, and `curated/test`):
   - `~60–80` human-verified relation pairs balanced across all 6 classes (specifically fixing `curated/test`'s `N:1=0`, `1:N=1` sparsity), plus `12–15` multi-style NER documents from completely new domain families (grouped strictly by `scenario_id` / domain so zero entity or template overlap with train/val).
2. **Error-driven contrastive training expansion (only for gaps confirmed after Wave 1):**
   - Expand `1:1` training support (currently smallest class at `28/655`) with contrastive `"a/an"` instance (`UNKNOWN`) vs `"exactly one ... and each ... one"` (`1:1`) pairs.
   - Add `NO_RELATION` unrelated-clause contrasts (where prod v2 scored `0/2` on `Batch 001` and `5/12` on `v2/test`).
   - Add NER contrasts for transaction nouns (`payments`, `orders`, `reviews`, `invoices`) as `ENTITY` vs action-prose properties (`delivery status`, `availability`) as `ATTR` vs meta-summaries (`order history`, `customer details`) as `O`.
3. **Public datasets assessment:** General NER/RE corpora (CoNLL-2003, OntoNotes, TACRED, DocRED) use incompatible taxonomies (`PER/ORG/LOC`, encyclopedic relations without DB cardinality) and would inject label noise rather than fixing software-spec entities or two-sided cardinality. Do **not** mix unrelated public datasets.

---

## 5. Recommended Next Action

Approve **Wave 1 (`Exp M1-A` + `Exp M2-A`)** first — pure DistilBERT controlled training on the approved curated datasets in isolated `models/exp_*` directories — so we measure the exact gain of our dataset curation before touching hyperparameters, architectures, or additional data authoring.
