# External Dataset Research & Candidate Audit (`docs/external-dataset-research.md`)

**Date:** 2026-12-05  
**Scope:** Web research, license triage, quality control, and candidate extraction for Model 1 (Entity/Attribute Extraction) and Model 2 (Relationship & Cardinality Classification).

---

## 1. Discovered Sources & License Classification

### Tier 1 — Permitted for Training & Evaluation (Open Permissive Licenses)

| Source | URL / Location | License | Usable Examples | Domains | Annotation Types |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`AndreaAvignone/ER2Text`** | [github.com/AndreaAvignone/ER2Text](https://github.com/AndreaAvignone/ER2Text) (`data/raw/ER2Text/`) | **Apache-2.0** | **12 unique docs** (13 total; `test5` = `test6` duplicate), **35 binary rels** (`N:1: 22`, `M:N: 7`, `1:N: 6`) | Multimedia, library, boat rental, radiology, server cluster, police control, newspaper, appliances, restoration, e-scooters, online services, airlines | NL problem statements (`description.txt`) + structured `ER_model.txt` (entities, attributes, IDs, `min..max` binary rels, plus unsupported generalizations/ternary rels). |
| **Mendeley User Stories → Domain Models** | `data/raw/Experimental Material - From User Stories to Domain Models Recommending Relationships between Entities/` | **CC BY 4.0** *(standard Mendeley Data license; verify record page before commercial redistribution)* | **7 projects** (`camperplus`, `datahub`, `frictionless`, `planingpoker`, `recycling`, `unibath`, `zooniverse`) | Camp management, data portals, planning poker, recycling, research data, citizen science | User stories + triple-annotated binary entity-pair existence (`_Class Diagram tagging V2 - *.csv`: relation vs. no relation). **No cardinalities.** |

### Tier 2 — Permitted for Research / Evaluation Only

| Source | URL / Location | License | Usable Examples | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **ER2Text `README.md` Academic Disclaimer** | `data/raw/ER2Text/README.md` | **Apache-2.0** (code/data) + Academic disclaimer | Same **12 unique docs / 35 binary rels** | Suitable for research training (with manual span alignment) and out-of-distribution evaluation. |

### Tier 3 — License Unclear (Quarantined — Do Not Use for Training Until Reviewed)

| Source | URL / Location | License Status | Usable Examples | Quality / Overlap Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`Material-RE24-main` (RE'24 / Zenodo)** | [doi.org/10.5281/zenodo.12740518](https://doi.org/10.5281/zenodo.12740518) (`data/raw/Material-RE24-main/`) | **Unclear** (no `LICENSE` file in archive) | **9 projects**, **112 gold-standard binary associations** (**6 non-overlapping** projects after removing `Camperplus`, `Planningpoker`, `Recycling` overlap with Mendeley) | Gold-standard Classes & Associations (`x`, `y` pairs) with **no cardinalities** (`UNKNOWN` only) and no attribute ownership. |
| **`athulyaanilkumar/ER-diagram-Dataset`** | [github.com/athulyaanilkumar/ER-diagram-Dataset](https://github.com/athulyaanilkumar/ER-diagram-Dataset) (`data/external_candidates/raw_repos/ER-diagram-Dataset/`) | **Unclear** (no `LICENSE` file) | Unparsed PDF (`Sample ER and Relational mappings.pdf`) | Requires PDF/image OCR; student submissions may contain errors. |

### Discovered but Not Applicable to Text-to-ERD

| Source | URL / Location | License | Reason Excluded |
| :--- | :--- | :--- | :--- |
| **`salinaria/ERUnderstand`** | [github.com/salinaria/ERUnderstand](https://github.com/salinaria/ERUnderstand) | **MIT** | **0 usable Text-to-ERD examples.** 199 Graphviz-JSON schemas use random 4-letter identifiers (`fwwb`, `hqoi`, `oiks`) and contain no NL problem statements. |
| **NL2ERM (`arXiv:2312.13694`)** | [arxiv.org/abs/2312.13694](https://arxiv.org/abs/2312.13694) | N/A | Paper transforms Spider Text-to-SQL queries into ER models, but no public dataset release was found. |
| **Text-to-SQL Benchmarks (`Spider`, `SQaLe`, Kaggle SQL DBs)** | Hugging Face / Kaggle | Various | NL *questions* (`SELECT` queries) paired with SQL DDL rather than system-description problem statements. |

---

## 2. Extracted Candidate Datasets (`data/external_candidates/`)

Existing datasets, annotations, and model checkpoints were left untouched. Candidate files were written separately with full provenance and QC flags:

1. [`data/external_candidates/er2text_model1_candidates.jsonl`](file:///Users/pratham/Desktop/Projects/text-to-erd/data/external_candidates/er2text_model1_candidates.jsonl) — **12 unique documents** (deduplicated `test5` = `test6`), preserving `description.txt`, parsed entities/attributes from `ER_model.txt`, `unsupported_constructs` counts, and `annotation_status: "external_unaligned_draft"`.
2. [`data/external_candidates/er2text_model2_candidates.jsonl`](file:///Users/pratham/Desktop/Projects/text-to-erd/data/external_candidates/er2text_model2_candidates.jsonl) — **35 binary relationships** (`N:1: 22`, `M:N: 7`, `1:N: 6`) mapped from `ER_model.txt` `min..max` participations, flagged `label_support: "inferred_from_er_model_requires_sentence_grounding"`.
3. [`data/external_candidates/re24_quarantined_candidates.jsonl`](file:///Users/pratham/Desktop/Projects/text-to-erd/data/external_candidates/re24_quarantined_candidates.jsonl) — **9 user-story projects / 112 binary associations** (`cardinality: "UNKNOWN"`), quarantined with `license_tier: "unclear_do_not_use_until_reviewed"` and `overlaps_mendeley_dataset` flags.

---

## 3. Quality Limitations & Recommendations

- **Key Limitation Across All External Sources:** True end-to-end **paragraph → `(entities, attributes, binary cardinalities)`** datasets with character-offset spans are extremely scarce publicly. Most academic corpora either omit cardinalities (Mendeley, RE'24), use random synthetic identifiers (`ERUnderstand`), or lack span alignments (`ER2Text`).
- **Total Usable Examples Discovered:**
  - **Immediately Permitted (`Apache-2.0` / `CC BY 4.0`):** **12** rich multi-sentence ER2Text documents (**35** binary relationships with cardinalities) + **7** Mendeley user-story projects (entity-pair existence only).
  - **Pending License Clarification (`Zenodo 12740518`):** **6** additional non-overlapping RE'24 projects (**Fish&Chips, Grocery, School, Sports, Supermarket, Ticket**).
- **Recommended Next Step:** Use `er2text_model1_candidates.jsonl` (**12 docs**) as an external **out-of-distribution evaluation benchmark** immediately, and manually ground `er2text_model2_candidates.jsonl` (**35 binary pairs**) to exact sentences before adding them to any training split.
