# Bench-Gen v1 — Generalization Benchmark & Wave 3 ONNX Baseline Report

**Date:** 2026-12-14  
**Git Branch:** `feature/frontend-redesign` (strictly local evaluation; no models, datasets, annotations, or app code modified; zero Vercel API calls or CPU consumed)  
**Evaluated Pipeline:** Local Wave 3 ONNX (`models/onnx/ner_wave3` + `models/onnx/relation_wave3`, Strategy E `use_multi_mention_relations=True`, threshold `0.55`)  
**Benchmark Artifact:** [bench_gen_v1.json](file:///Users/pratham/Desktop/Projects/text-to-erd/data/benchmarks/bench_gen_v1.json) (48 independently authored descriptions across 24+ unseen domains and 12 orthogonal generalization categories)  
**Reproducible Harness:** [evaluate_bench_gen_v1.py](file:///Users/pratham/Desktop/Projects/text-to-erd/scripts/evaluate_bench_gen_v1.py) → [bench_gen_v1_baseline_results.json](file:///Users/pratham/Desktop/Projects/text-to-erd/data/benchmarks/bench_gen_v1_baseline_results.json)

---

## 1. Anti-Leakage Verification

- **Exact sentence overlap vs all 11 existing dataset files (train/val/test/Batch 001/Batch 002):** `0`
- **Maximum 3-gram word Jaccard similarity:** `0.2632` (`BG-24` vs `test.jsonl` — well below the `0.35` near-duplicate threshold; zero overlap with any training example)
- **Training isolation:** Stored exclusively under `data/benchmarks/` and never imported by any training script.

---

## 2. Aggregate Baseline Metrics (Wave 3 ONNX — 48 Examples)

| Stage / Metric | Precision | Recall | F1 | Support / Counts |
|---|---:|---:|---:|---|
| **Entity Extraction (All 48)** | `0.6165` | `0.9922` | `0.7605` | TP=127, FP=79, FN=1 |
| *Entity Extraction (Excl. BG-37 prose outlier, n=47)* | `0.8531` | `0.9919` | `0.9173` | TP=122, FP=21, FN=1 |
| **Attribute Extraction (with correct owner)** | `0.8519` | `0.7419` | `0.7931` | TP=46, FP=8, FN=16 |
| **Relationship Pair Existence (All 48)** | `0.5203` | `0.9390` | `0.6696` | TP=77, FP=71, FN=5 |
| *Relationship Pair Existence (Excl. BG-37, n=47)* | `0.7300` | `0.9359` | `0.8202` | TP=73, FP=27, FN=5 |
| **Schema Tables (Entity + Junction)** | `0.6227` | `0.9073` | `0.7385` | TP=137, FP=83, FN=14 |
| **Foreign Keys (Direction + Uniqueness)** | `0.5366` | `0.4231` | `0.4731` | TP=22, FP=19, FN=30 |
| **Junction Tables (Pair + Attrs)** | `0.7143` | `0.4348` | `0.5405` | TP=10, FP=4, FN=13 |

- **SQLite DDL (`PRAGMA foreign_keys = ON`) Validity:** `48/48` (`100.0%`)
- **Mermaid `erDiagram` Syntax Validity:** `48/48` (`100.0%`)
- **End-to-End Structural Exact Match:** **`9 / 48` (`18.75%`)**

### 2.1 Cardinality Classification Breakdown (77 Matched Expected Pairs)

- **Accuracy:** `48.05%` | **5-Class Macro-F1:** **`0.4115`**
- **Unnecessary `UNKNOWN` Rate (asking users what input already answered):** **`29 / 70` (`41.43%`)**
- **False Certainty on Genuinely `UNKNOWN`:** `1 / 7` (`14.29%`)
- **False `M:N` Rate:** `5 / 56` (`8.93%`)
- **Direct `1:N` ↔ `N:1` Flips:** `0`

| Class | Support | Precision | Recall | F1 | Confusion (Predicted Counts) |
|---|---:|---:|---:|---:|---|
| `1:1` | 8 | `1.0000` | `0.2500` | `0.4000` | 1:1:2, 1:N:1, N:1:1, UNKNOWN:4 |
| `1:N` | 31 | `0.8261` | `0.6129` | `0.7037` | 1:N:19, M:N:3, UNKNOWN:9 |
| `N:1` | 10 | `0.3333` | `0.1000` | `0.1538` | M:N:2, N:1:1, UNKNOWN:7 |
| `M:N` | 21 | `0.6429` | `0.4286` | `0.5143` | 1:N:3, M:N:9, UNKNOWN:9 |
| `UNKNOWN` | 7 | `0.1714` | `0.8571` | `0.2857` | N:1:1, UNKNOWN:6 |

### 2.2 Paraphrase & Order/Voice Permutation Invariance

| Group | Type | Examples | Identical Canonical Schema? | All End-to-End Correct? |
|---|---|---|---|---|
| `O1_brewery` | Order + Voice Permutation | BG-13, BG-14 | False | False |
| `O2_regatta` | Order + Voice Permutation | BG-15, BG-16 | True | True |
| `P1_herbarium` | Paraphrase (3 rewrites) | BG-07, BG-08, BG-09 | False | False |
| `P2_vineyard` | Paraphrase (3 rewrites) | BG-10, BG-11, BG-12 | False | False |

---

## 3. Performance by Generalization Category (12 Slices)

| Category | Examples | E2E Structural Pass | Entity Exact | Rel-Pair Exact | Matched Cardinality Correct |
|---|---:|---:|---:|---:|---:|
| `S10_complex_er_constructs` | 4 | 0/4 | 3/4 | 3/4 | 0/3 |
| `S11_lexical_and_morphology` | 3 | 0/3 | 1/3 | 1/3 | 2/4 |
| `S12_casual_noisy_prose` | 2 | 0/2 | 2/2 | 2/2 | 1/5 |
| `S1_cross_sentence` | 6 | 1/6 | 4/6 | 4/6 | 2/8 |
| `S2_paraphrase_invariance` | 6 | 0/6 | 2/6 | 2/6 | 5/12 |
| `S3_order_voice_permutation` | 4 | 2/4 | 3/4 | 3/4 | 5/8 |
| `S4_strict_cardinality_contrast` | 4 | 0/4 | 2/4 | 2/4 | 0/3 |
| `S5_genuine_unknown` | 4 | 3/4 | 4/4 | 4/4 | 5/6 |
| `S6_hard_negatives_and_context` | 4 | 2/4 | 3/4 | 3/4 | 6/7 |
| `S7_multi_relationship_pair` | 4 | 0/4 | 3/4 | 1/4 | 1/5 |
| `S8_coreference_pronouns` | 4 | 0/4 | 3/4 | 3/4 | 1/5 |
| `S9_long_multi_paragraph` | 3 | 1/3 | 2/3 | 2/3 | 9/11 |

---

## 4. Root-Cause Grouped Failure Analysis

All 39 end-to-end structural failures (plus 1 attribute-only miss on `BG-02`) map cleanly into **10 architectural root-cause clusters**:

| Root Cause Cluster | Affected Examples (n) | Example IDs | Architectural Mechanism |
|---|---:|---|---|
| **`RC10_FALSE_CERTAINTY_OR_SPURIOUS_REL`**<br>Cascading spurious relationships & bare-plural over-certainty | 17 | BG-04, BG-05, BG-07, BG-10, BG-11, BG-12, BG-14, BG-17, BG-19, BG-21, BG-25, BG-32, BG-35, BG-37, BG-41, BG-44, BG-46 | Primarily cascades from FP entities (`BG-04`, `BG-05`, `BG-07`, `BG-10..12`, `BG-14`, `BG-17`, `BG-19`, `BG-25`, `BG-32`, `BG-35`, `BG-37`, `BG-41`, `BG-44`, `BG-46`), plus 1 false certainty on bare-plural `UNKNOWN` (`BG-21`: `sculpture → collector` predicted `N:1` at `0.96`). |
| **`RC6_NER_EXTRACTION_OR_REFINER_ERROR`**<br>NER false-positive entities, attribute-as-entity, and modifier/verb span bleed | 13 | BG-04, BG-05, BG-07, BG-10, BG-11, BG-12, BG-14, BG-17, BG-19, BG-25, BG-32, BG-37, BG-41 | Model 1 (trained on only 77 docs) over-extracts background prose nouns (`BG-37`: 58 FP nouns), promotes standalone attributes to entities (`BG-07` `email`, `BG-10/11/12` `region`/`harvest`), splits adjectival compounds (`BG-17` `custom` + `mannequin`), merges verbs (`BG-14` `brewer_formulate`), or misses `-ai+s` singularization (`BG-25` `bonsais`). |
| **`RC1_CROSS_SENTENCE_CARDINALITY_LOSS`**<br>Cross-sentence cardinality evidence lost (`UNKNOWN + UNKNOWN → UNKNOWN`) | 12 | BG-01, BG-04, BG-05, BG-06, BG-09, BG-10, BG-11, BG-12, BG-30, BG-31, BG-33, BG-34 | Model 2 classifies one sentence at a time into a collapsed 6-class label. When each sentence states one direction (`BG-01`, `BG-04`, `BG-05`, `BG-06`, `BG-09`, `BG-12`), both collapse to `UNKNOWN` and cross-sentence reconciliation cannot recover `M:N`, `1:N`, or `N:1`. |
| **`RC2_1TO1_MISCLASSIFICATION_OR_FALSE_MN`**<br>`1:1` collapse & false `M:N` synthesis | 11 | BG-03, BG-06, BG-08, BG-27, BG-29, BG-32, BG-35, BG-36, BG-37, BG-43, BG-45 | Model 2 has only 28 `1:1` training rows (`4.1%`) vs 114 `N:1`, causing `1:1` pairs (`BG-03`, `BG-06`, `BG-32`, `BG-35`, `BG-36`, `BG-37`) to collapse to `N:1`, `1:N`, or `UNKNOWN`. Separately, 5 non-`M:N` relationships (`BG-08`, `BG-27`, `BG-43`, `BG-45`, `BG-29`) were falsely classified as `M:N`. |
| **`RC3_TWO_CLAUSE_OR_PASSIVE_UNKNOWN`**<br>Within-sentence two-clause / passive / semicolon / numeric `UNKNOWN` collapse | 11 | BG-13, BG-14, BG-18, BG-19, BG-20, BG-39, BG-40, BG-42, BG-46, BG-47, BG-48 | Even when BOTH directions appear in a single sentence (`BG-13`, `BG-14`, `BG-18`, `BG-19`, `BG-20`, `BG-42`, `BG-47`, `BG-48`), Wave 3 over-predicts `UNKNOWN` (especially passive `N:1`: `1/10` recall) due to the 195 one-sided legacy `1:N`/`N:1` vs 170 `UNKNOWN` training conflict. |
| **`RC11_ATTRIBUTE_EXTRACTION_OR_OWNERSHIP_ERROR`**<br>Attribute extraction misses & cross-sentence ownership gaps | 9 | BG-02, BG-07, BG-09, BG-10, BG-11, BG-12, BG-36, BG-37, BG-39 | Model 1 missed 16/62 expected attributes (or misclassified them as entities, e.g. `email`, `region`, `harvest_year`, `exposure_duration`, `diameter`, `shutter_status`, `bed_code`), and possessive cross-sentence attributes (`BG-36` `Its diameter and shutter status`) fail attachment. |
| **`RC4_COREFERENCE_OR_SYNONYM_GAP`**<br>Missing coreference & cross-sentence synonym linking | 5 | BG-33, BG-34, BG-35, BG-36, BG-46 | Zero pronominal coreference (`BG-33` `each of them`, `BG-34` `each of them`, `BG-35` `each one`—even tagging `one` as an ENTITY—`BG-36` `its`) and zero synonym linking (`BG-46` `collector`/`buyer`) cause `0/5` pass rate on coreference/synonym cases. |
| **`RC5_MULTI_RELATIONSHIP_COLLAPSE`**<br>Multi-relationship same-pair silent deletion | 3 | BG-29, BG-30, BG-32 | `reconcile_entity_pair_relationships()` collapses all edges between `{A, B}` whenever cardinalities differ or include `UNKNOWN`, silently deleting `illustrator draws issue` (`BG-29`), merging `reviews` + `approves` (`BG-30`), and dropping `principal` (`BG-32`). |
| **`RC8_IR_SCHEMA_EXPRESSIVENESS_GAP`**<br>IR & schema structural limits (junction attributes & self-reference) | 2 | BG-40, BG-41 | `ExtractedFacts` cannot bind attributes (`final_rank`, `rating_delta`) to a relationship/junction (`BG-40`), and candidate generation skips `i == j` so unary hierarchies (`taxon → taxon`, `BG-41`) are impossible. |
| **`RC9_MORPHOLOGY_CANONICALIZATION_GAP`**<br>Irregular plural morphological split | 1 | BG-44 | The 25-word `_IRREGULAR_SINGULARS` dict misses `criteria → criterion` (`BG-44`), creating duplicate tables `criteria` and `criterion` (similarly splitting `bonsais`/`bonsai` in `BG-25` and `child_taxa`/`taxon` in `BG-41`). |

---

## 5. Complete Per-Example Comparison (All 48 Examples)

| ID | Category | E2E | Expected Entities vs Actual Δ | Expected Rels | Actual Rels | Root Causes |
|---|---|---|---|---|---|---|
| BG-01 | `S1_cross_sentence` | **FAIL** | 2 exact | watchmaker→timepiece(M:N) | watchmaker→timepiece(UNKNOWN) | `RC1` |
| BG-02 | `S1_cross_sentence` | **PASS** | 2 exact | telescope→observation(1:N) | telescope→observation(1:N) | `RC11` |
| BG-03 | `S1_cross_sentence` | **FAIL** | 2 exact | bullion_vault→master_key(1:1) | bullion_vault→master_key(N:1) | `RC2` |
| BG-04 | `S1_cross_sentence` | **FAIL** | +piece | potter→kiln(M:N) | potter→piece(UNKNOWN); potter→kiln(UNKNOWN); piece→kiln(UNKNOWN) | `RC1`, `RC10`, `RC6` |
| BG-05 | `S1_cross_sentence` | **FAIL** | +bean | origin_lot→roaster(N:1); roaster→cafe(M:N) | origin_lot→roaster(N:1); roaster→cafe(UNKNOWN); roaster→bean(1:N); cafe→bean(UNKNOWN) | `RC1`, `RC10`, `RC6` |
| BG-06 | `S1_cross_sentence` | **FAIL** | 4 exact | conductor→ceremonial_baton(1:1); musician→rehearsal(M:N) | conductor→ceremonial_baton(1:N); musician→rehearsal(UNKNOWN) | `RC2`, `RC1` |
| BG-07 | `S2_paraphrase_invariance` | **FAIL** | +email | herbarium→specimen(1:N); botanist→specimen(M:N) | herbarium→specimen(1:N); botanist→specimen(M:N); botanist→email(UNKNOWN) | `RC10`, `RC6`, `RC11` |
| BG-08 | `S2_paraphrase_invariance` | **FAIL** | 3 exact | specimen→herbarium(N:1); botanist→specimen(M:N) | specimen→herbarium(M:N); botanist→specimen(M:N) | `RC2` |
| BG-09 | `S2_paraphrase_invariance` | **FAIL** | 3 exact | botanist→specimen(M:N); herbarium→specimen(1:N) | botanist→specimen(UNKNOWN); herbarium→specimen(1:N) | `RC1`, `RC11` |
| BG-10 | `S2_paraphrase_invariance` | **FAIL** | +harvest,region | vineyard→vintage(1:N); vintage→barrel(1:N) | vineyard→region(UNKNOWN); vineyard→vintage(1:N); vintage→harvest(UNKNOWN); vintage→barrel(UNKNOWN) | `RC1`, `RC10`, `RC6`, `RC11` |
| BG-11 | `S2_paraphrase_invariance` | **FAIL** | +harvest,wine | barrel→vintage(N:1); vintage→vineyard(N:1) | barrel→wine(UNKNOWN); wine→vintage(N:1); vintage→barrel(UNKNOWN); vintage→harvest(UNKNOWN); vintage→vineyard(UNKNOWN) | `RC1`, `RC10`, `RC6`, `RC11` |
| BG-12 | `S2_paraphrase_invariance` | **FAIL** | +harvest,region | vineyard→vintage(1:N); vintage→barrel(1:N) | vineyard→region(UNKNOWN); vineyard→vintage(UNKNOWN); vintage→harvest(UNKNOWN); vintage→barrel(UNKNOWN) | `RC1`, `RC10`, `RC6`, `RC11` |
| BG-13 | `S3_order_voice_permutation` | **FAIL** | 3 exact | brewer→recipe(1:N); recipe→keg(1:N) | brewer→recipe(1:N); recipe→keg(UNKNOWN) | `RC3` |
| BG-14 | `S3_order_voice_permutation` | **FAIL** | +brewer_formulate | keg→recipe(N:1); recipe→brewer(N:1) | keg→recipe(UNKNOWN); recipe→brewer(UNKNOWN); recipe→brewer_formulate(N:1) | `RC3`, `RC10`, `RC6` |
| BG-15 | `S3_order_voice_permutation` | **PASS** | 3 exact | skipper→yacht(1:1); yacht→regatta(M:N) | skipper→yacht(1:1); yacht→regatta(M:N) | — |
| BG-16 | `S3_order_voice_permutation` | **PASS** | 3 exact | regatta→yacht(M:N); yacht→skipper(1:1) | regatta→yacht(M:N); yacht→skipper(1:1) | — |
| BG-17 | `S4_strict_cardinality_contrast` | **FAIL** | +custom,mannequin -custom_mannequin | patron→custom_mannequin(1:1) | patron→custom(UNKNOWN); patron→mannequin(1:1); custom→mannequin(UNKNOWN) | `RC10`, `RC6` |
| BG-18 | `S4_strict_cardinality_contrast` | **FAIL** | 2 exact | performance→stage(N:1) | performance→stage(UNKNOWN) | `RC3` |
| BG-19 | `S4_strict_cardinality_contrast` | **FAIL** | +water | tank→pump(N:1) | tank→pump(UNKNOWN); tank→water(1:N) | `RC3`, `RC10`, `RC6` |
| BG-20 | `S4_strict_cardinality_contrast` | **FAIL** | 2 exact | printmaker→gallery(M:N) | printmaker→gallery(UNKNOWN) | `RC3` |
| BG-21 | `S5_genuine_unknown` | **FAIL** | 3 exact | glassblower→sculpture(UNKNOWN); sculpture→collector(UNKNOWN) | glassblower→sculpture(UNKNOWN); sculpture→collector(N:1) | `RC10` |
| BG-22 | `S5_genuine_unknown` | **PASS** | 2 exact | beekeeper→hive(UNKNOWN) | beekeeper→hive(UNKNOWN) | — |
| BG-23 | `S5_genuine_unknown` | **PASS** | 2 exact | binder→manuscript(UNKNOWN) | binder→manuscript(UNKNOWN) | — |
| BG-24 | `S5_genuine_unknown` | **PASS** | 3 exact | philatelist→album(1:N); philatelist→stamp(UNKNOWN) | philatelist→album(1:N); philatelist→stamp(UNKNOWN) | — |
| BG-25 | `S6_hard_negatives_and_context` | **FAIL** | +bonsai_tree,bonsais | cultivator→bonsai(1:N); cultivator→pruning_session(UNKNOWN) | cultivator→bonsai_tree(UNKNOWN); cultivator→pruning_session(UNKNOWN); bonsai→cultivator(N:1); cultivator→bonsais(UNKNOWN) | `RC10`, `RC6` |
| BG-26 | `S6_hard_negatives_and_context` | **PASS** | 3 exact | enclosure→animal(1:N); enclosure→sensor(1:N) | enclosure→animal(1:N); enclosure→sensor(1:N) | — |
| BG-27 | `S6_hard_negatives_and_context` | **FAIL** | 4 exact | guide→expedition(1:N); ranger→permit(1:N) | guide→expedition(M:N); ranger→permit(1:N) | `RC2` |
| BG-28 | `S6_hard_negatives_and_context` | **PASS** | 2 exact | club→player(1:N) | club→player(1:N) | — |
| BG-29 | `S7_multi_relationship_pair` | **FAIL** | 2 exact | illustrator→issue(1:N); illustrator→issue(M:N) | illustrator→issue(M:N) | `RC5`, `RC2` |
| BG-30 | `S7_multi_relationship_pair` | **FAIL** | 2 exact | examiner→patent(1:N); examiner→patent(1:N) | examiner→patent(UNKNOWN) | `RC5`, `RC1` |
| BG-31 | `S7_multi_relationship_pair` | **FAIL** | 3 exact | salvage_vessel→diver(1:N); diver→wreck(M:N) | salvage_vessel→diver(UNKNOWN); diver→wreck(M:N) | `RC1` |
| BG-32 | `S7_multi_relationship_pair` | **FAIL** | +principal | ensemble→musician(1:1); musician→ensemble(M:N) | musician→ensemble(UNKNOWN); ensemble→principal(1:N); musician→principal(UNKNOWN) | `RC5`, `RC2`, `RC10`, `RC6` |
| BG-33 | `S8_coreference_pronouns` | **FAIL** | 2 exact | speleologist→cavern(1:N) | speleologist→cavern(UNKNOWN) | `RC4`, `RC1` |
| BG-34 | `S8_coreference_pronouns` | **FAIL** | 2 exact | roaster→blend(M:N) | roaster→blend(UNKNOWN) | `RC4`, `RC1` |
| BG-35 | `S8_coreference_pronouns` | **FAIL** | +one | garment→pattern(1:1) | garment→pattern(UNKNOWN); one→garment(UNKNOWN) | `RC4`, `RC2`, `RC10` |
| BG-36 | `S8_coreference_pronouns` | **FAIL** | 3 exact | astronomer→telescope(M:N); dome→telescope(1:1) | astronomer→telescope(M:N); dome→telescope(UNKNOWN) | `RC4`, `RC2`, `RC11` |
| BG-37 | `S9_long_multi_paragraph` | **FAIL** | 5 exp (+58 prose FPs) | salvage_company→rescue_ship(1:N); rescue_ship→submersible(1:N); submersible→shipwreck(M:N); salvage_contract→shipwreck(1:1) | salvage_company→rescue_ship(1:N); rescue_ship→submersible(1:N); submersible→shipwreck(M:N); salvage_contract→shipwreck(UNKNOWN) (+44 FP) | `RC2`, `RC10`, `RC6`, `RC11` |
| BG-38 | `S9_long_multi_paragraph` | **PASS** | 5 exact | conservatory→glasshouse(1:N); glasshouse→orchid(1:N); curator→glasshouse(M:N); curator→exhibition(UNKNOWN) | conservatory→glasshouse(1:N); glasshouse→orchid(1:N); curator→glasshouse(M:N); curator→exhibition(UNKNOWN) | — |
| BG-39 | `S9_long_multi_paragraph` | **FAIL** | 4 exact | aquaponics_farm→grow_bed(1:N); grower→grow_bed(M:N); grow_bed→crop(1:N) | aquaponics_farm→grow_bed(1:N); grower→grow_bed(1:N); grow_bed→crop(1:N) | `RC3`, `RC11` |
| BG-40 | `S10_complex_er_constructs` | **FAIL** | 2 exact | player→tournament(M:N) | player→tournament(1:N) | `RC8`, `RC3` |
| BG-41 | `S10_complex_er_constructs` | **FAIL** | +child_taxa | taxon→taxon(1:N) | taxon→child_taxa(UNKNOWN) | `RC8`, `RC10`, `RC6` |
| BG-42 | `S10_complex_er_constructs` | **FAIL** | 2 exact | crew→sailor(1:N) | crew→sailor(UNKNOWN) | `RC3` |
| BG-43 | `S10_complex_er_constructs` | **FAIL** | 2 exact | sculpture→gallery(N:1) | sculpture→gallery(M:N) | `RC2` |
| BG-44 | `S11_lexical_and_morphology` | **FAIL** | +criteria | jury→criterion(1:N) | jury→criteria(UNKNOWN); jury→criterion(1:N) | `RC9`, `RC10` |
| BG-45 | `S11_lexical_and_morphology` | **FAIL** | 3 exact | patron→tapestry(1:N); weaver→tapestry(M:N) | patron→tapestry(M:N); weaver→tapestry(M:N) | `RC2` |
| BG-46 | `S11_lexical_and_morphology` | **FAIL** | +bid,buyer | collector→manuscript(M:N) | collector→manuscript(UNKNOWN); manuscript→bid(UNKNOWN); manuscript→buyer(UNKNOWN); bid→buyer(UNKNOWN) | `RC4`, `RC3`, `RC10` |
| BG-47 | `S12_casual_noisy_prose` | **FAIL** | 3 exact | bakery→pastry(1:N); bakery→cafe(M:N) | bakery→pastry(UNKNOWN); bakery→cafe(UNKNOWN) | `RC3` |
| BG-48 | `S12_casual_noisy_prose` | **FAIL** | 4 exact | apiary→hive(1:N); beekeeper→hive(M:N); harvest→hive(N:1) | hive→apiary(N:1); beekeeper→hive(1:N); harvest→hive(UNKNOWN) | `RC3` |

---

## 6. Key Baseline Takeaways for Authorizing P1 / P2

1. **Schema DDL & Mermaid generation are rock-solid (`48/48` SQLite FK valid, `48/48` Mermaid valid),** confirming downstream serialization is not the bottleneck.
2. **Cardinality generalization (`48.05%` accuracy, `0.4115` macro-F1, `41.43%` unnecessary `UNKNOWN` rate) is the #1 blocker** — driven jointly by cross-sentence cardinality loss (`RC1`), `1:1`/false-`M:N` errors (`RC2`), and passive/two-clause `N:1` collapse (`RC3`, `10%` recall).
3. **Model 1 NER has `99.2%` entity recall on unseen domains, but low precision on prose/attributes (`61.7%` all-48, `85.3%` excl. `BG-37`),** leaking standalone attributes (`email`, `region`, `harvest`) and background operational nouns (`BG-37`) as spurious tables that cascade into spurious relationships (`RC6` → `RC10`).
4. **Zero-retrain structural fixes (P1)** directly address `RC9` (spaCy lemmatization), `RC5` (predicate-preserving multi-relationship reconciliation), `RC4` (cross-sentence pronoun coreference), `RC7` (chunked NER beyond 512 tokens), and reversed predicate labels.
5. **Factored Directional Model 2 + Cross-Sentence Lattice Aggregation (P2)** directly resolves `RC1`, `RC2`, and `RC3` — the largest failure block affecting **30+ of the 48 examples** — without hardcoding domain rules.
