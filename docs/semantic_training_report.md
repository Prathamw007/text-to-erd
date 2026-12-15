# Semantic Dataset & Candidate Training Report

**Date:** 2026-12-12  
**Branch:** `feature/frontend-redesign`  
**Scripts:**
- v1 builder / trainer: [`scripts/build_semantic_datasets.py`](file:///Users/pratham/Desktop/Projects/text-to-erd/scripts/build_semantic_datasets.py), [`scripts/train_semantic_models.py`](file:///Users/pratham/Desktop/Projects/text-to-erd/scripts/train_semantic_models.py)
- v2 builder / trainer: [`scripts/build_semantic_datasets_v2.py`](file:///Users/pratham/Desktop/Projects/text-to-erd/scripts/build_semantic_datasets_v2.py), [`scripts/train_semantic_models_v2.py`](file:///Users/pratham/Desktop/Projects/text-to-erd/scripts/train_semantic_models_v2.py)

---

## 1. Provenance & Leakage Policy

- Every newly authored contrastive record in `semantic_ner_v1`, `semantic_relation_v1`, `semantic_ner_v2`, and `semantic_relation_v2` is tagged:
  - `provenance.source_type = "synthetic_contrastive_semantic"`
  - `provenance.annotation_status = "candidate_pending_human_review"`
  - `experimental_draft_smoke_test = true`
  None are labeled `"human_verified"`.
- Existing checkpoints (`models/ner_distilbert_smoke/`, `models/relation_distilbert_v2/`, `models/relation_distilbert_v3_cand_c/`, `models/onnx/*`) and existing datasets (`data/processed/ner/`, `data/processed/relation_transformer_v2/`, `data/processed/relation_transformer_v3_clean/`, `data/annotation/manual_review_batch_001.csv`) were never modified.
- Automated assertions confirm **0 exact text overlap** across `train`/`validation`/`test`, **0 unseen-domain overlap** between `train`/`validation` and `test`, and strict exclusion of the Bookstore prompt, Tests A–D, existing demos, and all 30 `Batch 001` descriptions.

---

## 2. Iterative Dataset Development (`semantic_v1` → `semantic_v2`)

### 2.1 `semantic_v1` Summary
- `data/processed/semantic_ner_v1/`: `train=55` (`35` draft + `20` contrastive), `validation=11` (`8 + 3`), `test=4` unseen-domain contrastive docs.
- `data/processed/semantic_relation_v1/`: `train=540` (`434` draft + `30` `human_reviewed` + `76` contrastive), `validation=82` (`72 + 10`), `test=16` unseen-domain contrastive pairs.
- **Error audit of `semantic_v1`:**
  1. Model 1 still tagged leading nouns of summary phrases (`customer details`, `order history`, `patient records`) as `B-ATTR`, split multi-word compounds (`leave requests` → `leave` + `requests`), and missed `"application maintains <ENTITY> for multiple <ENTITY>"`.
  2. Model 2 diluted the 30 human-reviewed `Batch 002` examples (trained without `sample_weight`) and lacked intra-sentence cross-entity hard negatives (`NO_RELATION` between coordinated VP sibling objects and indirect action chains), causing `Batch 001` accuracy to drop (`0.6000` vs. `v3_cand_c`'s `0.7000`).

### 2.2 `semantic_v2` Targeted Corrections
- Added 10 targeted training scenarios, 2 validation scenarios, and 4 additional unseen-domain test scenarios (total **8 unseen test domains**: telehealth, legal, museum, travel, marina, laboratory, credit union, cinema) directly addressing the diagnosed gaps:
  - Compound software modifiers (`<noun> management platform/system/portal`) labeled `O`.
  - Contextual tracking summary lists (`must track <noun> details, <noun> history, <noun> records, attendance, inventory`) labeled `O`.
  - `"An application/portal must maintain <ENTITY> for multiple <ENTITY>"` contrasts.
  - Multi-word transactional entities (`refund requests`, `expense reports`, `support tickets`, `maintenance requests`, `service orders`, `job applications`).
  - Intra-sentence `NO_RELATION` hard negatives (e.g., sibling objects in coordinated verb lists and indirect `A -> B -> C` + `A -> D` chains).
- **Dataset counts (`semantic_v2`):**
  - `data/processed/semantic_ner_v2/`: `train=65` (`35` draft + `30` contrastive), `validation=13` (`8 + 5`), `test=8` unseen-domain contrastive docs.
  - `data/processed/semantic_relation_v2/`: `train=591` (`434` draft + `30` `human_reviewed` + `127` contrastive; `NO_RELATION: 178`, `1:1: 26`, `1:N: 131`, `N:1: 121`, `M:N: 45`, `UNKNOWN: 90`), `validation=89` (`72 + 17`), `test=32` unseen-domain contrastive pairs.

---

## 3. Candidate Training Configurations & Built-In Split Results

| Candidate Checkpoint | Trainer & Recipe | Best Epoch | Built-In Unseen Semantic Test Metrics |
|---|---|---:|---|
| `models/ner_distilbert_semantic_v1/best_model` | `train_ner_model`, `epochs=12`, `bs=8`, `lr=5e-5`, `seed=42` | 10 | `4` docs: Overall F1 `0.9412`, `ENTITY` F1 `0.9492`, `ATTR` F1 `0.8889`, loss `0.0827` |
| `models/relation_distilbert_semantic_v1/best_model` | `train_relation_model`, `epochs=8`, `bs=16`, `lr=3e-5`, `sqrt_balanced`, unweighted | 8 | `16` pairs: Acc `0.7500`, Macro-F1 `0.6611`, `NO_REL` F1 `0.7500`, `UNK` F1 `0.8000` |
| `models/ner_distilbert_semantic_v2/best_model` | `train_ner_model`, `epochs=12`, `bs=8`, `lr=5e-5`, `seed=42` | — | `8` docs: Overall F1 **`0.9593`**, `ENTITY` F1 **`0.9515`**, `ATTR` F1 **`1.0000`**, loss `0.0498` |
| `models/relation_distilbert_semantic_v2/best_model` | `train_candidate`, `epochs=10`, `bs=16`, `lr=5e-5`, `sqrt_balanced`, **`batch002_weight=2.5`** | 8 | `32` pairs: Acc **`0.8438`**, Macro-F1 **`0.8369`**, `NO_REL` F1 **`0.8800`**, `UNK` F1 **`0.8750`**, loss `0.3436` |
