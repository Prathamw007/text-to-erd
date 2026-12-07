# External Dataset Extraction & Compatibility Analysis (`docs/external-dataset-extraction.md`)

**Date:** 2026-12-05  
**Generated Artifacts (Validated):**
- [`data/external_candidates/er2text_model1_aligned.jsonl`](file:///Users/pratham/Desktop/Projects/text-to-erd/data/external_candidates/er2text_model1_aligned.jsonl)
- [`data/external_candidates/er2text_model2_aligned.jsonl`](file:///Users/pratham/Desktop/Projects/text-to-erd/data/external_candidates/er2text_model2_aligned.jsonl)
- [`data/external_candidates/mendeley_binary_relations.jsonl`](file:///Users/pratham/Desktop/Projects/text-to-erd/data/external_candidates/mendeley_binary_relations.jsonl)

*(Existing datasets, annotations, and model checkpoints remain untouched.)*

---

## 1. ER2Text (`Apache-2.0`, 12 Unique Domains)

Deduplicated `test6` (= `test5` server cluster) leaving **12 unique documents** (`test1`–`test5`, `test7`–`test13`). Grounded entities and attributes against `description.txt` using conservative literal/plural/CamelCase surface matching without fabricating spans or synonyms.

- **Model 1 Alignment (`er2text_model1_aligned.jsonl`):**
  - **Entities:** **`66 / 78`** grounded with exact `start_char`/`end_char` spans (`12` ungrounded: e.g., reified `TIME`, `TIME1`, `TIME2`, and subtype labels like `WITH_CABIN`, `FREE_ACCCESS`, `PAID_ARTICLES`).
  - **Attributes:** **`128 / 206`** grounded with exact spans (`78` ungrounded: abbreviated schema codes like `UCode`, `Num_card`, `CodB`, `VAT`, `IATA` where `description.txt` uses paraphrases like *"unique code"*).
  - **Label Separation:** All grounded spans are marked `annotation_status: "external_partially_grounded"`. Because `78` attributes and `12` entities remain ungrounded, these 12 documents **cannot** be fed directly into BIO token-classification training without manual span completion (otherwise ungrounded mentions in text would receive false `O` tags).
- **Model 2 Alignment (`er2text_model2_aligned.jsonl`):**
  - **Binary Relationships:** **`29 / 35`** sentence-grounded (`1:N: 18`, `N:1: 7`, `M:N: 4` after flipping `E1`/`E2` to match left-to-right text order and inverting `1:N <-> N:1`).
  - **Ungrounded Relationships (`6 / 35`):** Excluded from `marked_text` due to missing `TIME*` entity spans or cross-sentence separation (`ungrounded_reason` recorded explicitly).
  - **Label Support:** Tagged `sentence_grounded_inferred_from_er_model` (derived from `ER_model.txt` `min..max` pairs; requires human spot-check before promotion to `human_verified`).

---

## 2. Mendeley User Stories → Domain Models (`CC BY 4.0`, 7 Projects)

Extracted all **730 entity pairs** across `camperplus`, `datahub`, `frictionless`, `planningpoker`, `recycling`, `unibath`, and `zooniverse` into `mendeley_binary_relations.jsonl` using `src/ml/relation_baseline/data_loader.py`:

- **Label Breakdown:**
  - **Unanimous vs. Disagreement:** **`589`** unanimous pairs, **`141`** pairs with annotator disagreement (`Tag_FD`/`Tag_AS`/`Tag_MB` and `New_FD`/`New_AS`/`New_MB` preserved verbatim; `40` diffs between `csv_target` and `target_reconciled_broad`).
  - **Binary Existence Counts:** **`135`** broad positives (`target_reconciled_broad == 1`; **`43`** strict positives `< 1.2`) and **`595`** negatives (`NO_RELATION`).
  - **Text Co-occurrence:** **`304 / 730`** pairs co-occur in at least one user-story line (`cooccurring_user_stories` preserved).
- **Cardinalities:** **None annotated.** All `135` positive pairs are strictly labeled `cardinality: "UNKNOWN"` (`relation_existence: "RELATION"`).
- **How to Supplement Model 2 Without Corrupting 6-Class Labels:**
  1. **Unanimous `NO_RELATION` Mining:** Only unanimous negative pairs (`annotator_disagreement == False`, `binary_label_broad == 0`) that co-occur in a user story can be safely added as `NO_RELATION` examples to Model 2.
  2. **Auxiliary Binary Existence Pretraining / Head:** Use all `730` pairs (or `589` unanimous pairs) to train a binary `RELATION` vs. `NO_RELATION` classifier/head, keeping `135` positive pairs **out** of the 6-class directional head (`1:1`/`1:N`/`N:1`/`M:N`) so `UNKNOWN` is never conflated with directional cardinalities.

---

## 3. Dalpiaz RE24 (`Material-RE24-main`, `Zenodo 10.5281/zenodo.12740518` — Quarantined)

- **License Investigation:** Inspected `Material-RE24-main/README.md` and directory tree — **no `LICENSE` file is included** in the archive, and Zenodo `10.5281/zenodo.12740518` license metadata has not been independently verified for commercial/ML training redistribution. **All RE24 data remains quarantined (`do not train`).**
- **Alignment Audit:** Across the **9 projects** (`6` non-overlapping with Mendeley: `Fish&Chips`, `Grocery`, `School`, `Sports`, `Supermarket`, `Ticket`):
  - **`95 / 96`** gold-standard classes literally match text in `User Stories/*.txt`.
  - **`107 / 112`** gold-standard associations co-occur in at least one user story.
  - **0 cardinalities** are annotated (`UNKNOWN` only).

---

## 4. Compatibility Matrix Against Project Formats

| Criterion | Model 1 (`ExtractedFacts` BIO) | Model 2 (6-Class `[E1]`/`[E2]`) | ER2Text (`Apache-2.0`) | Mendeley (`CC BY 4.0`) | Dalpiaz RE24 (Quarantined) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Raw NL Text** | Paragraph | Sentence | Multi-sentence `description.txt` | User-story list | User-story list |
| **Exact Character Offsets** | Required | Required | **Partial** (`66/78` ents, `128/206` attrs, `29/35` rels) | **Missing** (needs span grounding) | **Missing** (needs span grounding) |
| **Attribute Ownership** | `entity_id` | N/A | Present in `ER_model.txt` (`128` grounded) | **Missing** | **Missing** |
| **6-Class Cardinalities** | N/A | `NO_RELATION, 1:1, 1:N, N:1, M:N, UNKNOWN` | **Yes** (`1:N, N:1, M:N` on `29` grounded rels; no `NO_RELATION`) | **No** (binary existence only) | **No** (positive pairs only) |
| **Unsupported Constructs** | Flat only | Binary only | Generalizations, ternary, rel attrs, multi-valued, composite | None (class diagram pairs) | None (class diagram pairs) |

---

## 5. Validation & Exact Usable Counts

All three generated JSONL files passed automated validation (`format_marked_sentence` + exact substring checks `raw_text[start_char:end_char] == text` + unique IDs):

- **Immediately Usable for Model 2 (with sentence grounding / review):**
  - **ER2Text:** **`29`** sentence-grounded binary relationships (`1:N: 18`, `N:1: 7`, `M:N: 4`) from `er2text_model2_aligned.jsonl`.
  - **Mendeley:** **`304`** user-story co-occurring entity pairs (subset of **`730`** total pairs; **`595`** `NO_RELATION` negatives for binary/negative supplementation, **`135`** `RELATION` positives with `UNKNOWN` cardinality).
- **Requires Manual Span Completion Before Model 1 Training:**
  - **ER2Text:** **`12`** documents (`66` grounded entities, `128` grounded attributes; `78` paraphrased attributes still need manual span tagging).
- **Quarantined (License Unclear):**
  - **Dalpiaz RE24:** **`6`** non-overlapping projects (`96` classes, `112` associations) — held out until Zenodo license is confirmed.
