# P3A.2 — Human-Reviewed NER Dataset Integration & Audit Report

**Date:** `2026-12-14`  
**Branch:** `feature/frontend-redesign`  
**Status:** Dataset built and audited (`PASSED`). Model 1 training has **NOT** started; awaiting explicit approval before training.

---

## 1. Artifacts Created & Data Protection Verification

### Newly Created P3A.2 Artifacts
- **Immutable Human Review Record:** `data/annotation/ner_expansion_p3a_2_human_review_record.json` (`34` reviewed documents: `28` approved high-confidence + `6` adjudicated uncertain cases with explicit `O` offsets and rationales).
- **Isolated P3A.2 Dataset Directory:** `data/processed/ner_expansion_p3a_2/`
  - `approved_p3a_2_only.jsonl` (`34` human-reviewed documents in exact curated NER BIO format)
  - `train.jsonl` (`111` documents = `77` frozen curated v3 train + `34` approved P3A.2)
  - `validation.jsonl` (`15` documents — byte-for-byte identical copy of `semantic_ner_v3_curated/validation.jsonl`)
  - `test.jsonl` (`9` documents — byte-for-byte identical copy of `semantic_ner_v3_curated/test.jsonl`)
  - `document_provenance.jsonl` (`135` document-level provenance records across train/validation/test)
  - `dataset_manifest.json` (machine-readable manifest with SHA-256 hashes, counts, class & domain distributions)
- **Reproducible Scripts:**
  - `scripts/build_p3a_2_ner_dataset.py`
  - `scripts/validate_p3a_2_ner_dataset.py`

### Protected Artifacts Verified Unmodified
- `data/annotation/ner_expansion_p3a_1_candidates.jsonl` & `ner_expansion_p3a_1_review_worksheet.csv` (original P3A.1 candidate files untouched).
- `data/processed/semantic_ner_v3_curated/{train,validation,test}.jsonl` (original curated v3 dataset untouched).
- All Model 1 / Model 2 PyTorch & ONNX checkpoints and `data/benchmarks/bench_gen_v1.json` untouched.

---

## 2. Recorded Human Review Decisions (`2026-12-14`)

- **High-Confidence Batch (`28` documents):** `p3a1_ner_001` through `p3a1_ner_028` — all `28` approved as proposed (including explicit `O` verification for pre-nominal role modifiers `lead`, `primary`, `backup`, and `chief` in `p3a1_ner_019`–`021`).
- **Adjudicated Uncertain Cases (`6` documents):**

| Doc ID | Domain | Approved Human Decision | Verified BIO Token Alignment |
|---|---|---|---|
| `p3a1_ner_unc_001` | `real_estate_listings` | `neighborhood` = **`ATTR`** | `B-ATTR` verified |
| `p3a1_ner_unc_002` | `coffee_roastery` | `packages` = **`O`** *(and `coffee` = `O`)* | `O` verified at exact char offsets |
| `p3a1_ner_unc_003` | `hospital_emergency` | `emergency contact` = **`ENTITY`** *(both mentions)* | `B-ENTITY I-ENTITY` verified |
| `p3a1_ner_unc_004` | `ecommerce_addresses` | `address` = **`ENTITY`**; `billing`, `shipping` = **`O`** | `B-ENTITY` on `address`; `O` verified on `billing` & `shipping` |
| `p3a1_ner_unc_005` | `legal_claims` | `audit` = **`ENTITY`** | `B-ENTITY` verified |
| `p3a1_ner_unc_006` | `university_research_grants` | `agency` = **`ENTITY`**; `sponsoring` = **`O`** | `B-ENTITY` on `agency`; `O` verified on `sponsoring` |

---

## 3. Dataset Sizes, Token Counts & BIO Class Distribution

| Split | Docs | Non-Special Tokens | Total Tokens (w/ `[CLS]`/`[SEP]`) | Max Doc Tokens | `ENTITY` Spans | `ATTR` Spans | Distinct Domains |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`approved_p3a_2_only.jsonl`** *(new human-reviewed)* | `34` | `1,646` | `1,714` | `122` | `236` | `97` | `34` |
| **`train.jsonl`** *(curated v3 `77` + P3A.2 `34`)* | **`111`** | **`5,061`** | `5,283` | `122` | **`830`** | **`345`** | **`78`** |
| **`validation.jsonl`** *(frozen curated v3)* | `15` | `624` | `654` | `70` | `107` | `58` | `12` |
| **`test.jsonl`** *(frozen curated v3)* | `9` | `371` | `389` | `52` | `64` | `11` | `9` |
| **Total (`train + val + test`)** | **`135`** | **`6,056`** | **`6,326`** | **`122`** | **`1,001`** | **`414`** | — |

### Token-Level BIO Distribution

| Split | `O` | `B-ENTITY` | `I-ENTITY` | `B-ATTR` | `I-ATTR` | `% O` (Negative Token Ratio) |
|---|---:|---:|---:|---:|---:|---:|
| `approved_p3a_2_only.jsonl` (`34`) | `1,069` | `236` | `154` | `97` | `90` | **`64.95%`** |
| `semantic_ner_v3_curated/train` (`77`) | `2,007` | `594` | `318` | `248` | `248` | `58.77%` |
| **`ner_expansion_p3a_2/train` (`111`)** | **`3,076`** | **`830`** | **`472`** | **`345`** | **`338`** | **`60.78%`** |
| `validation.jsonl` (`15`) | `356` | `107` | `49` | `58` | `54` | `57.05%` |
| `test.jsonl` (`9`) | `267` | `64` | `20` | `11` | `9` | `71.97%` |

*(Notice the P3A.2 batch intentionally shifts the training `O` ratio upward from `58.77% → 60.78%` — moving closer to prose-heavy evaluation text like `test.jsonl` `71.97%` — while adding `34` brand-new domains and bringing `human_reviewed` training coverage from `0/77` to `34/111`.)*

### Annotation Status Provenance in `train.jsonl` (`111` Docs)
- `human_reviewed`: **`34`** (`30.6%` — all P3A.2 additions)
- `candidate_pending_human_review`: `42` (`37.8%` — curated v3 semantic contrastive docs)
- `draft_unverified`: `35` (`31.5%` — original smoke/pilot drafts in curated v3)

---

## 4. Reproducible Validation & Leakage Audit (`scripts/validate_p3a_2_ner_dataset.py`)

Command: `PYTHONPATH=. .venv/bin/python scripts/validate_p3a_2_ner_dataset.py` → **`status: "PASSED"`**

| Check | Result | Details |
|---|---|---|
| Manifest SHA-256 parity (sources + outputs) | **PASS** | 100% match across all source and output files |
| `validation.jsonl` & `test.jsonl` integrity | **PASS** | Byte-for-byte identical to `semantic_ner_v3_curated` |
| Tokenizer + offset + BIO transition alignment | **PASS** | `135/135` docs verified (`0` overlaps, `0` illegal BIO, max length `122 < 512`) |
| Immutable human review decision verification | **PASS** | `34/34` docs verified (`ENTITY`, `ATTR`, and explicit `O` tokens match 100%) |
| Exact duplicate documents | **PASS (`0`)** | `0` duplicate `doc_id`s or normalized texts across all `135` docs |
| Cross-split sentence overlap (`train`↔`val`, `train`↔`test`, `val`↔`test`) | **PASS (`0`)** | `0` overlapping sentences across any split pair |
| Leakage vs. `Bench-Gen v1` (`48` examples) | **PASS (`0`)** | `0` exact sentence overlap (`p3a2` vs `Bench-Gen v1` AND full `111`-doc train vs `Bench-Gen v1`) |
| Near-duplicate 3-gram Jaccard (`pairs >= 0.25`) | **PASS (`0`)** | Internal max `0.0333`; vs curated train `0.0577`; vs val `0.0462`; vs test `0.0164`; vs `Bench-Gen v1` `0.0901` |

### Surface-Term Contextual Contrast Review (Zero Labeling Errors)

The automated conflict checker surfaced **2 intentional, text-grounded contextual contrasts** (neither is a labeling conflict):
1. **`neighborhood`:** Tagged `ENTITY` in `p3a1_ner_004` (*"Each pumping station supplies multiple neighborhoods, and each neighborhood receives service from one pumping station"* — explicit reciprocal relationship) vs `ATTR` in `p3a1_ner_unc_001` (*"Each listing represents one property in a neighborhood..."* — scalar location property, explicitly approved).
2. **`emergency contact`:** Tagged `ENTITY` in `p3a1_ner_unc_003` (*"Each patient registers at most one emergency contact, and each emergency contact stores a contact name and contact phone"* — owns its own attributes and cardinality, explicitly approved) vs `ATTR` in curated v3 `exp_006` (*"registers patients with a patient number and emergency contact"* — flat scalar field).

Both pairs provide valuable contrastive supervision teaching Model 1 to distinguish entities from attributes using surrounding modeling context rather than memorizing surface strings.

---

## 5. Next Step (Awaiting Explicit Approval)

Dataset `data/processed/ner_expansion_p3a_2/` is validated and ready for controlled multi-seed Model 1 NER training (**P3A.3**), keeping production checkpoints (`models/ner_distilbert_wave3/` and `models/onnx/ner_wave3/`) untouched until evaluated against `validation.jsonl`, `test.jsonl`, and `Bench-Gen v1`.
