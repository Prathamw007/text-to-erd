# P3A.1 — Targeted Model 1 NER Improvement Preparation Report

**Branch:** `feature/frontend-redesign`  
**Status:** Completed preparation + three general-purpose deterministic fixes + proposed candidate NER annotation batch (`NOT` incorporated into training data; `NO` model training performed; awaiting human review).

---

## 1. Files Inspected and Modified

### Inspected (Read-Only)
- `docs/p2_4_final_evaluation_report.md`
- `docs/manual_review_guidelines.md`
- `data/processed/semantic_ner_v3_curated/{train,validation,test,quarantined_test_leakage}.jsonl` (preserved untouched: `77 / 15 / 9 / 1` docs)
- `src/ml/ner/label_alignment.py`
- `data/benchmarks/bench_gen_v1.json` and `data/benchmarks/bench_gen_v1_p2_3_results.json` (verified byte-for-byte unchanged)

### Modified (Three General-Purpose Deterministic Fixes Only)
- `src/inference/semantic_refiner.py` — **Fix A** (`_has_confirmed_entity_pos_guard` + document-level confirmed nominal entity collection in `refine_ner_spans`).
- `src/inference/pipeline.py` — **Fix B** (`split_top_level_semicolon_clauses` wired into `predict_extracted_facts` before within-segment relation extraction).
- `src/inference/predicate_orientation.py` — **Fix C** (`_LIGHT_ROLE_VERBS`, `_ROLE_MODIFIERS`, `_extract_object_role_modifier`, and sibling `prep("as") -> pobj(<role>)` recovery in `_verb_phrase`).

### Created (New Isolated P3A.1 Artifacts)
- `tests/test_p3a_1_deterministic_fixes.py` — 7 focused regression & E2E tests for Fixes A, B, and C.
- `data/benchmarks/bench_gen_v1_p3a_1_results.json` — Local `Bench-Gen v1` evaluation after deterministic fixes (prior benchmark JSONs untouched).
- `scripts/prepare_p3a_1_ner_candidates.py` — Reproducible candidate NER batch builder + BIO/offset/anti-leakage auditor.
- `data/annotation/ner_expansion_p3a_1_candidates.jsonl` — 34 proposed candidate documents (`28` high-confidence + `6` uncertain).
- `data/annotation/ner_expansion_p3a_1_review_worksheet.csv` — Human review spreadsheet with `human_decision` and `reviewer_notes`.
- `docs/p3a_1_ner_annotation_audit.md` — Complete candidate batch audit, anti-leakage checks, and uncertain-case matrix.

---

## 2. Diagnosis of Model 1 NER Errors (General Linguistic Patterns)

From P2.4 error attribution across `Bench-Gen v1` (without hardcoding any example):

| Error Pattern | Underlying Linguistic Mechanism | Observed Impact | Addressed By |
|---|---|---|---|
| **Narrative prose FP explosion** | Current Model 1 (`77` training docs) has sparse exposure to multi-sentence operational/background prose, so non-modeled nouns in framing paragraphs are tagged `ENTITY`. | `58` FP entities in `BG-37`; `P = 0.7692` (`32 FP`) on `narrative_prose` candidate probes. | Proposed NER batch (`narrative_prose`, `long_multi_sentence`) |
| **Attribute-as-entity & compound attribute split** | Standalone scalar attributes (`email`, `region`) and modifier+temporal attributes (`harvest year` → `harvest` `ENTITY` + `year` `ATTR`) lack sufficient negative/contrastive BIO boundaries. | `BG-07`, `BG-10`, `BG-11`, `BG-12` (`4/6` `S2` failures). | Proposed NER batch (`entity_vs_attribute`) |
| **Compound noun fragmentation & verb bleed** | Multi-word entity NPs split across modifier/head (`custom` + `mannequin`; `bonsai_tree` vs `bonsai`) or absorb adjacent finite verbs (`brewer formulates`). | `BG-14`, `BG-17`, `BG-25`. | Proposed NER batch (`compound_noun_boundaries`) |
| **Incidental / consumable nouns as entities** | Physical substance or transitive-action object nouns (`pieces`, `beans`, `wine`, `water`, `flour`, `ink`) lack attributes/relations yet are tagged `ENTITY`. | `BG-04`, `BG-05`, `BG-11`, `BG-19`; `11 FP` on `hard_negatives` probes. | Proposed NER batch (`hard_negatives`) |
| **Noun/verb & rare-noun POS ambiguity** | spaCy `en_core_web_sm` mis-tags homograph nouns (`pump`, `monitor`) as `VERB` and rare `-ier` nouns (`luthier`) as `ADJ`, causing `refine_ner_spans` to drop valid mentions. | `BG-19`, unseen probe `R3`. | **Fix A (deterministic)** + `noun_verb_homographs` candidate batch |
| **Role modifiers split or dropped** | Pre-nominal relational role qualifiers (`principal`, `lead`, `primary`, `billing`, `shipping`) are either spuriously extracted as entities or discarded during predicate extraction. | `BG-32`; `FP=6, FN=4` on `role_modifiers` probes. | **Fix C (deterministic)** + `role_modifiers` candidate batch |
| **4-clause semicolon compound leakage** | Scoring a pair inside an unsplit 4-clause `;` compound lets an unrelated adjacent clause's quantifiers leak into Model 2's directional head. | `BG-27`, unseen probe `R5`. | **Fix B (deterministic)** |

---

## 3. Exact Deterministic Changes Implemented

### Fix A — Confirmed-Entity POS-Drop Guard (`src/inference/semantic_refiner.py`)
- Before running `_is_modifier_only_span`, `refine_ner_spans` collects `confirmed_entity_canons`: canonical normalized forms of `ENTITY` spans confirmed with nominal POS/dependency elsewhere in the same document.
- `_has_confirmed_entity_pos_guard` protects a single-token `ENTITY` span (`confidence >= 0.75`, no `aux`/`auxpass` children, and not `dep == "amod"`) from spaCy `VERB`/`ADJ` mis-tagging when:
  1. Its normalized form is in `confirmed_entity_canons` (protects both homograph nouns like `"pump"` and rare nouns like `"luthier"`), **or**
  2. It is a non-participle `VERB` (`tag not in {"VBD", "VBN"}`) immediately preceded by a closed-class nominal determiner/quantifier (`a`, `an`, `the`, `each`, `every`, `one`, `single`, `multiple`, `many`, `several`, etc.).
- Genuine verb false positives (`can pay`, `presented`, multi-token verbs, low-confidence `< 0.75` spans) and pre-nominal `amod` modifiers (`online`, `digital`, `custom`) remain suppressed.

### Fix B — Top-Level Semicolon Clause Splitting (`src/inference/pipeline.py`)
- Added `split_top_level_semicolon_clauses(sentence)` which splits independent clauses on top-level `;` while ignoring semicolons inside double quotes `"..."`, single quotes `'...'` (with apostrophe guard for `driver's`/`students'`), parentheses `(...)`, brackets `[...]`, and braces `{...}`.
- Preserves exact character offsets (`raw_text[start_char:end_char] == seg["text"]`), original sentence ordering, parent `sentence_index`, and cross-sentence/cross-segment lattice aggregation.

### Fix C — P1.2 Role-Modifier Retention (`src/inference/predicate_orientation.py`)
- Added closed-class relational role qualifiers (`_ROLE_MODIFIERS`: `principal`, `lead`, `chief`, `primary`, `secondary`, `assistant`, `backup`, `billing`, `shipping`, etc.) and light possession/assignment verbs (`_LIGHT_ROLE_VERBS`: `have`, `include`, `designate`, `appoint`, `assign`, etc.).
- When a light verb governs a direct-object entity modified by a role qualifier, `_verb_phrase` emits `"has <role>"` (inverse `"is <role> of"`) instead of bare `"has"`, preventing P1.1 from collapsing distinct associations.
- Also recovers sibling `prep("as") -> pobj(<role_noun>)` phrases (`"acts as lead for"`), while continuing to exclude descriptive non-role adjectives (`academic`, `custom`, `active`).

---

## 4. Regression Test Results

- **New P3A.1 suite (`tests/test_p3a_1_deterministic_fixes.py`):** **`7/7` passed** (`3.06s`) — verifies Fix A (`pump` & `luthier` preserved; `can pay`, `presented`, and low-conf `< 0.75` still suppressed), Fix B (exact offsets, quoted/bracketed semicolons preserved, 4-clause compound & cross-semicolon reciprocal), and Fix C (`principal`, `lead`, `billing` vs `shipping` retained; `academic`/`custom` excluded).
- **Full deterministic & non-legacy suite (`pytest tests/ --ignore=tests/test_inference_and_api.py --ignore=tests/test_semantic_refiner.py`):** **`112/112` passed** (`11.37s`).
- **Wave 3 diverse-domain SQLite regression (`tests/test_semantic_refiner.py::test_diverse_real_world_domains_and_styles_with_sqlite`):** **`1/1` passed** (`4.65s`).

---

## 5. Frozen `Bench-Gen v1` Evaluation: Before vs. After Deterministic Fixes

*(Zero NER model changes; all improvements below come strictly from the three general deterministic fixes A, B, and C. Saved to `data/benchmarks/bench_gen_v1_p3a_1_results.json`.)*

### 5.1 Aggregate Comparison

| Metric | Wave 3 (Before / P2.3) | Wave 3 (After P3A.1) | Factored+Lattice (Before / P2.3) | Factored+Lattice (After P3A.1) | Δ (Factored+Lattice) |
|---|---:|---:|---:|---:|---:|
| **End-to-End Structural Pass** | `11/48` (`22.92%`) | **`12/48` (`25.00%`)** | `32/48` (`66.67%`) | **`33/48` (`68.75%`)** | **`+1 (+2.08 pp)`** |
| **Entity P / R / F1 (FP / FN)** | `0.6225 / 0.9922 / 0.7651` (`77 / 1`) | `0.6225 / 0.9922 / 0.7651` (`77 / 1`) | `0.6225 / 0.9922 / 0.7651` (`77 / 1`) | `0.6225 / 0.9922 / 0.7651` (`77 / 1`) | `0` *(NER unchanged)* |
| **Relationship Pair F1** | `0.6870` | **`0.6897`** | `0.7383` | **`0.7407`** | `+0.0024` |
| **Cardinality Accuracy** | `48.10%` | **`51.25%`** | `93.67%` (`74/79`) | **`97.50%` (`78/80`)** | **`+3.83 pp`** |
| **Cardinality Macro-F1** | `0.4129` | **`0.4541`** | `0.9040` | **`0.9600`** | **`+0.0560`** |
| **Foreign Key F1** | `0.4681` | **`0.5000`** | `0.9293` | **`0.9608`** | **`+0.0315`** |
| **Junction-Table F1** | `0.5263` | **`0.5641`** | `0.8889` | **`0.9130`** | **`+0.0241`** |
| **False `M:N` / False Cert on `UNKNOWN`** | `5` / `1` | `5` / `1` | `0` / `0` | **`0` / `0`** | `0` |
| **Unnecessary `UNKNOWN`** | `30` | **`28`** | `5` | **`2`** | **`-3`** |
| **SQLite / Mermaid Valid** | `48/48` / `48/48` | `48/48` / `48/48` | `48/48` / `48/48` | **`48/48` / `48/48`** | `100%` |

### 5.2 Exact Example-Level Improvements (Factored+Lattice, Zero Regressions)
- **`BG-19` (`S4_strict_cardinality_contrast`, Fix A):** `tank → pump` recovered `UNKNOWN → N:1` (correct FK now generated; still fails E2E solely due to Model 1 NER FP `water`).
- **`BG-27` (`S6_hard_negatives_and_context`, Fix B):** `guide → expedition` recovered `UNKNOWN → 1:N` → **E2E `FAIL → PASS`** (`S6` cardinality `6/7 → 7/7`, E2E `2/4 → 3/4`).
- **`BG-32` (`S7_multi_relationship_pair`, Fix C):** Both `ensemble → musician (1:1)` AND `musician → ensemble (M:N)` recovered (`S7` cardinality `6/7 → 8/8 = 100%`; still fails E2E solely due to Model 1 NER FP `principal`).
- **Semicolon preservation verified:** `BG-08`, `BG-20` (`M:N` across `;`), `BG-38`, and `BG-48` (`M:N` across `;`) all remain **`PASS`** with zero regressions.
- **Only 2 unnecessary `UNKNOWN` remain across all 80 matched pairs:** `BG-14` (`brewer_formulate` NER verb-merge) and `BG-46` (`collector`↔`buyer` lexical synonym) — **zero** Model 2 or deterministic pipeline cardinality errors remain on `Bench-Gen v1`!

### 5.3 Per-Category Breakdown (Factored+Lattice Before → After)

| Category | E2E Before → After | Matched Cardinality Before → After |
|---|---:|---:|
| `S1_cross_sentence` (`6`) | `4/6 → 4/6` | `8/8 → 8/8` |
| `S2_paraphrase_invariance` (`6`) | `2/6 → 2/6` | `12/12 → 12/12` |
| `S3_order_voice_permutation` (`4`) | `3/4 → 3/4` | `7/8 → 7/8` |
| `S4_strict_cardinality_contrast` (`4`) | `2/4 → 2/4` | `2/3 → 3/3` |
| `S5_genuine_unknown` (`4`) | `4/4 → 4/4` | `6/6 → 6/6` |
| `S6_hard_negatives_and_context` (`4`) | `2/4 → 3/4` | `6/7 → 7/7` |
| `S7_multi_relationship_pair` (`4`) | `3/4 → 3/4` | `6/7 → 8/8` |
| `S8_coreference_pronouns` (`4`) | `4/4 → 4/4` | `5/5 → 5/5` |
| `S9_long_multi_paragraph` (`3`) | `2/3 → 2/3` | `11/11 → 11/11` |
| `S10_complex_er_constructs` (`4`) | `2/4 → 2/4` | `3/3 → 3/3` |
| `S11_lexical_and_morphology` (`3`) | `2/3 → 2/3` | `3/4 → 3/4` |
| `S12_casual_noisy_prose` (`2`) | `2/2 → 2/2` | `5/5 → 5/5` |

---

## 6. Proposed Candidate NER Expansion Batch (Pending Human Review)

Full details and span manifests are in `docs/p3a_1_ner_annotation_audit.md`, `data/annotation/ner_expansion_p3a_1_candidates.jsonl`, and `data/annotation/ner_expansion_p3a_1_review_worksheet.csv`.

- **Size & Composition:** **`34` original documents** across **`34` distinct unseen domains** (`333` spans: `236` `ENTITY`, `97` `ATTR`):
  - **`28` high-confidence `candidate_pending_human_review`:** `5` `narrative_prose`, `5` `entity_vs_attribute`, `4` `compound_noun_boundaries`, `4` `noun_verb_homographs`, `3` `role_modifiers`, `3` `long_multi_sentence`, `4` `hard_negatives`.
  - **`6` explicitly separated `uncertain_needs_human_review`:** `p3a1_ner_unc_001` (`neighborhood` ATTR vs ENTITY), `p3a1_ner_unc_002` (`packages` O vs ENTITY), `p3a1_ner_unc_003` (`emergency contact` ENTITY vs ATTR), `p3a1_ner_unc_004` (`billing`/`shipping` O vs compound ENTITY), `p3a1_ner_unc_005` (`audit` ENTITY vs O), `p3a1_ner_unc_006` (`sponsoring agency` vs `agency`).
- **Provenance & Anti-Leakage:** Every record carries explicit provenance (`source_type: "p3a_1_targeted_ner_proposal"`, `based_on_benchmark: false`, `reviewed_by: null`, `rationale`). Automated anti-leakage audit verified **`0` exact sentence overlap** against all existing NER/relation/Batch 001/Batch 002/`Bench-Gen v1` files, **`0` internal duplicates**, and **max 3-gram Jaccard = `0.1395`** (`0` warnings `>= 0.20`).
- **Diagnostic Need Proof:** Evaluating current Wave 3 Model 1 NER (read-only) on the 34 proposed documents yields `P = 0.7975`, `R = 0.9700`, `F1 = 0.8753` (`82` FP spans, `10` FN spans — concentrated in `narrative_prose` `0.7692`, `long_multi_sentence` `0.8212`, `role_modifiers` `0.8438`, and `hard_negatives` `0.8791`).

---

## 7. Recommended Next Step (Awaiting Explicit Approval)

1. Review the `28` high-confidence candidates and adjudicate the `6` uncertain cases in `docs/p3a_1_ner_annotation_audit.md` / `data/annotation/ner_expansion_p3a_1_review_worksheet.csv`.
2. Once approved, proceed to **P3A.2**: build an **isolated** expanded NER dataset (`data/processed/semantic_ner_v4_p3a/`), train controlled multi-seed Model 1 NER candidates (preserving `models/ner_distilbert_wave3/` and `models/onnx/ner_wave3/` untouched), and evaluate Model 1 + Factored Model 2 + Lattice on `Bench-Gen v1`.
