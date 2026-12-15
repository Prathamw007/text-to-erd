# P2.4 — Final Experimental Evaluation, Error Attribution, and Production-Readiness Assessment

**Project:** Text-to-ERD (`feature/frontend-redesign`)  
**Scope:** Local read-only evaluation of the P2 Factored Relation Architecture (`P2.1` dataset + `P2.2` model + `P2.3` directional lattice & opt-in pipeline) against the production `Wave 3` baseline.  
**Constraints Respected:** No model retraining, no dataset/annotation edits, no benchmark ground-truth edits, no threshold tuning on `Bench-Gen v1`, no ONNX export, no production default changes, and no deployments or production API calls.

---

## Executive Verdict

**Is the P2 Factored Architecture genuinely ready to replace Wave 3 as Model 2?**  
**YES — conditionally, after a clean ONNX export + parity gate (P3/promotion step).**

1. **Relationship & cardinality generalization is decisively solved at the Model 2 layer:** On the untouched, frozen 48-example `Bench-Gen v1` benchmark (with thresholds frozen strictly on `P2.1` validation), `Factored + Lattice` improved cardinality accuracy from **`48.10% → 93.67%` (`+45.57 pp`)**, cardinality macro-F1 from **`0.4129 → 0.9040` (`+0.4911`)**, FK F1 from **`0.4681 → 0.9293`**, junction-table F1 from **`0.5263 → 0.8889`**, and end-to-end structural pass rate from **`11/48 (22.92%) → 32/48 (66.67%)`**, while reducing **false `M:N` to `0.00%` (`0/57`)** and **false certainty on true `UNKNOWN` to `0.00%` (`0/7`)**.
2. **Concrete precision is `100.0%` across every concrete class (`1:1`, `1:N`, `N:1`, `M:N`):** All 5 remaining cardinality misses out of 79 matched pairs failed safely to conservative `UNKNOWN` with zero direction flips and zero false `M:N`.
3. **Model 1 NER is now the primary system bottleneck:** A controlled **Oracle-NER diagnostic** (holding every downstream stage 100% fixed) lifts end-to-end structural pass from **`32/48 (66.67%)` to `42/48 (87.50%)`** — proving that **`10/16` (`62.5%`)** of remaining failures vanish with clean Model 1 entity extraction alone (and **`43/48 = 89.58%`** if the `BG-19` `refine_ner_spans` spaCy-POS verb-drop is also absent).
4. **Production blockers before promotion:** Only one technical blocker exists for Model 2 deployment — `DistilBertFactoredRelation` currently executes in PyTorch (`+281.6 MB` RSS vs ONNX) and has not yet been exported to ONNX with torch-free NumPy/ORT marker pooling. Its encoder + three linear heads have **smaller** parameter size (`253.96 MB` FP32) than `models/onnx/relation_wave3` (`256.23 MB`), so an ONNX export will drop cleanly into the existing Vercel Hobby Large Function + Fluid Active CPU architecture with full Wave 3 fallback intact.

---

## 1. Frozen Artifact Integrity (SHA-256 Hashes)

All evaluated P2.1–P2.3 artifacts and benchmark files were hashed and verified unmodified throughout P2.4:

| Group | Artifact Path | Bytes | SHA-256 |
|---|---|---:|---|
| P2.1 Dataset | `data/processed/relation_factored_v1/train.jsonl` | 1,184,054 | `67dba74274ff6e85279d340d4044e16df7fee662d068309d3b0d1dcd06645255` |
| P2.1 Dataset | `data/processed/relation_factored_v1/validation.jsonl` | 69,405 | `331f8adcf7dbf7f9dc3b8dd703d4a1dd4c84a51a3bd171b4c36f357011777db0` |
| P2.1 Dataset | `data/processed/relation_factored_v1/test.jsonl` | 38,289 | `1626a7cec1d8c9a45bfc927a1ccefccd9460b5d4d1233aec92642eae6023e791` |
| P2.1 Dataset | `data/processed/relation_factored_v1/contrastive_val_probe.jsonl` | 4,253 | `156136cb9e386efb66e6d01e87c528646b409f7488c2ab662517d01eabc99d19` |
| P2.1 Dataset | `data/processed/relation_factored_v1/dataset_manifest.json` | 6,678 | `ebe8396cafa164a1956d1df1b349e8b300de1fd70c4e87c0558df61d7f9b3c8e` |
| P2.2 Model | `models/exp_relation_factored_v1/best_model/factored_model.pt` | 265,578,811 | `bb79e059d5ad0c3deb7844140dab11320d6a7233fff83389c8bfcd25c614ee09` |
| P2.2 Config | `models/exp_relation_factored_v1/best_model/factored_config.json` | 342 | `b8a1431317c46164e135ed93c22054b1348dac370f93c4c5fce316396a019647` |
| P2.2 Config | `models/exp_relation_factored_v1/best_model/config.json` | 579 | `df67cd0576cfb669c2009209a4d3837266458bb5cd2b8b1b24239aa5a62a3365` |
| P2.2 Tokenizer | `models/exp_relation_factored_v1/best_model/tokenizer.json` | 712,216 | `52104695611134e45774af8862f090ec74b9d20ac497612d9c98c06e2cbcf5a6` |
| P2.2 Tokenizer | `models/exp_relation_factored_v1/best_model/tokenizer_config.json` | 431 | `7fa6881fcbe309ea5b06b4fb7f815627fd762535165cbb03c9095d77a9af35fb` |
| P2.2 Code | `src/ml/relation_transformer/factored_model.py` | 15,439 | `984a24546f05c3b598a9d9dee3d3bb4cd0804fe100fab5edc86011691eab8111` |
| P2.3 Lattice | `src/engine/directional_lattice.py` | 17,538 | `6a121d1baac5ed07612787b34044aae2b03a39c4b2251f100a38aeb6a01ad92e` |
| P2.3 Schema | `src/engine/schema_generator.py` | 42,073 | `6d3023f2d988b464ad33918789702809738951ae092365d4e3bc2937f6cad05d` |
| P2.3 Pipeline | `src/inference/pipeline.py` | 68,540 | `75db2346a98a731732ad7df9244996f98c2bb48a55015f05ceb0cfb7b7d2a9c0` |
| P2.3 Refiner | `src/inference/semantic_refiner.py` | 43,295 | `dab224d72d777fb40c6f8afb8c9b5079cc3283970769cd055915385bf8debe55` |
| Benchmark | `data/benchmarks/bench_gen_v1.json` | 50,919 | `a1910f1703d7d2e347c84536f22cbb1c9da030ea989e4731dccc17704e5d6fd1` |
| P2.3 Results | `data/benchmarks/bench_gen_v1_p2_3_results.json` | 925,452 | `3f1f218f977093634960aa33920e4447618969cb6f30c97f5200ca8a046e74eb` |

---

## 2. P2.3 `Bench-Gen v1` Benchmark Summary

Evaluated locally with identical Wave 3 ONNX NER (`models/onnx/ner_wave3`) and frozen validation thresholds (`exist_threshold = 0.50`, `dir_threshold = 0.55`):

| Metric | Wave 3 Baseline | Factored (No Lattice) | Factored (With Lattice) | Δ vs Wave 3 |
|---|---:|---:|---:|---:|
| **Cardinality Accuracy** (79 matched pairs) | `48.10%` | `67.09%` | **`93.67%`** | **`+45.57 pp`** |
| **Cardinality Macro-F1** | `0.4129` | `0.6618` | **`0.9040`** | **`+0.4911`** |
| **False `M:N` Rate** | `8.77%` (`5/57`) | `0.00%` (`0/57`) | **`0.00%` (`0/57`)** | **`-8.77 pp`** |
| **Unnecessary `UNKNOWN` Rate** | `41.67%` (`30/72`) | `36.11%` (`26/72`) | **`6.94%` (`5/72`)** | **`-34.72 pp`** |
| **False Certainty on True `UNKNOWN`** | `14.29%` (`1/7`) | `0.00%` (`0/7`) | **`0.00%` (`0/7`)** | **`-14.29 pp`** |
| **Direct `1:N ↔ N:1` Flips** | `0` | `0` | **`0`** | `0` |
| **Relationship Pair F1** | `0.6870` | `0.7383` | **`0.7383`** | **`+0.0513`** |
| **Foreign Key F1** | `0.4681` | `0.7381` | **`0.9293`** | **`+0.4612`** |
| **Junction-Table F1** | `0.5263` | `0.7179` | **`0.8889`** | **`+0.3626`** |
| **End-to-End Structural Pass** | `11/48` (`22.92%`) | `21/48` (`43.75%`) | **`32/48` (`66.67%`)** | **`+21 (+43.75 pp)`** |
| **SQLite / Mermaid Validity** | `48/48` / `48/48` | `48/48` / `48/48` | **`48/48` / `48/48`** | `100%` |

---

## 3. Detailed Error Attribution (All 16 Remaining E2E Failures)

Every one of the 16 remaining structural failures in `bench_gen_v1_p2_3_results.json` was traced end-to-end from raw Model 1 NER spans through `refine_ner_spans`, coreference, Model 2 factored heads, P1.2 predicate orientation, P1.1/P2.3 lattice reconciliation, and schema generation:

| # | ID | Category | Earliest Failing Stage | Primary Root Cause | Secondary / Cascading Effects | Disappears with Oracle-NER? |
|---:|---|---|---|---|---|---|
| 1 | `BG-04` | `S1_cross_sentence` | **Model 1 NER** | **Model 1 entity FP** (`piece` from *"fire pieces in multiple kilns"*) | Spurious `potter→piece`, `piece→kiln` rels; true `potter↔kiln (M:N)` & junction table were **100% correct**. | **Yes** |
| 2 | `BG-05` | `S1_cross_sentence` | **Model 1 NER** | **Model 1 entity FP** (`bean` from *"buys beans from many roasters"*) | Spurious `roaster→bean`, `cafe→bean` rels; true `origin_lot→roaster (N:1)` & `roaster↔cafe (M:N)` were **100% correct**. | **Yes** |
| 3 | `BG-07` | `S2_paraphrase_invariance` | **Model 1 NER** | **Model 1 entity FP** (`email` attribute tagged as `ENTITY`) | Spurious `botanist→email` rel; true `herbarium→specimen (1:N)` & `botanist↔specimen (M:N)` were **100% correct**. | **Yes** |
| 4 | `BG-10` | `S2_paraphrase_invariance` | **Model 1 NER** | **Model 1 entity FP** (`region` attr-as-entity; `harvest year` split into `harvest` `ENTITY` + `year` `ATTR`) | Spurious `vineyard→region`, `vintage→harvest` rels; both true `1:N` FKs were **100% correct**. | **Yes** |
| 5 | `BG-11` | `S2_paraphrase_invariance` | **Model 1 NER** | **Model 1 entity FP** (`wine` substance noun; `harvest` split from `harvest year`) | Spurious `barrel→wine`, `wine→vintage` rels; both true `N:1` FKs were **100% correct**. | **Yes** |
| 6 | `BG-12` | `S2_paraphrase_invariance` | **Model 1 NER** | **Model 1 entity FP** (`region` attr-as-entity; `harvest` split from `harvest year`) | Spurious `vineyard→region`, `vintage→harvest` rels; both true `1:N` FKs were **100% correct**. | **Yes** |
| 7 | `BG-14` | `S3_order_voice_permutation` | **Model 1 NER** | **Entity span merging** (`"brewer formulates"` merged verb into `ENTITY` span `brewer_formulate`) | Detached clause-2 bound `(UNKNOWN, MANY)` onto `recipe→brewer_formulate`, leaving `recipe→brewer` as `(ONE, UNKNOWN)` → missing FK. | **Yes** |
| 8 | `BG-17` | `S4_strict_cardinality_contrast` | **Model 1 NER** | **Entity span fragmentation + FN** (`"custom mannequin"` split into `custom` + `mannequin` in clause 1; `custom_mannequin` missed) | Model 2 still predicted exact `1:1` on `patron↔mannequin` and created unique FK, but table name mismatched (`mannequin` vs `custom_mannequin`) plus extra `custom` table. | **Yes** |
| 9 | `BG-19` | `S4_strict_cardinality_contrast` | **Model 1 NER** + **`refine_ner_spans`** | **Model 1 entity FP** (`water`) + **Other (`refine_ner_spans` / spaCy POS error)** | spaCy `en_core_web_sm` POS-tagged `"pump"` in *"and one pump circulates water"* as `VERB`, so `refine_ner_spans` dropped the clause-2 mention of `pump`. When that mention is retained, Factored Model 2 predicts exact `1:N` (`MANY 0.9989`, `ONE 0.7813`) → `tank→pump (N:1)`. | **No (raw NER only)** / **Yes (clean post-refiner spans)** |
| 10 | `BG-25` | `S6_hard_negatives_and_context` | **Model 1 NER** | **Entity span fragmentation / inconsistent compound** (`"bonsai trees"` vs `"bonsai"` / `"bonsais"` created extra `bonsai_tree` table) | Spurious `cultivator→bonsai_tree` rel; true `cultivator→bonsai (1:N)` and `cultivator→pruning_session (UNKNOWN)` were **100% correct**. | **Yes** |
| 11 | `BG-27` | `S6_hard_negatives_and_context` | **Model 2 directional head** (compounded by 4-clause full-sentence context) | **Model 2 directional cardinality error** on 4-clause semicolon sentence | For `guide↔expedition`, clause 0 predicted `(MANY 0.9994, ONE 0.9926)`, while clause 1 predicted `(ONE 0.9885, ONE 0.9996)`. Lattice safely detected `(CONFLICT, ONE) → UNKNOWN` instead of Wave 3's false `M:N`, causing 1 missing FK. | **No** |
| 12 | `BG-32` | `S7_multi_relationship_pair` | **Model 1 NER** + **Predicate extraction (P1.2)** | **Model 1 entity FP** (`principal`) **and** **Predicate extraction error** (`"principal"` role modifier omitted from S0's `ensemble→musician` predicate `"has"`) | Even under Oracle-NER, S0's predicate is generic `"has"` instead of `"principal"`, so P1.1 merges S0 (`1:1`) into S1 (`performs in`, `M:N`), producing `(CONFLICT, CONFLICT) → UNKNOWN` and dropping both edges. | **No** |
| 13 | `BG-37` | `S9_long_multi_paragraph` | **Model 1 NER** | **Model 1 entity FP (prose explosion)** — 58 background narrative/operational nouns extracted as `ENTITY` | 29 spurious rels + 1 spurious junction; all **4/4 true relationships (`1:N`, `1:N`, `M:N`, `1:1`)** and all **3/3 true FKs** were **100% correct**. | **Yes** |
| 14 | `BG-40` | `S10_complex_er_constructs` | **Schema generation / IR** | **Schema/IR expressiveness limitation** (no relationship-owned attributes) | Entities (`player`, `tournament`) and `M:N` junction (`player_tournament`) were **100% correct**, but `final_rank` and `rating_delta` cannot bind to a junction table in the current IR. | **No** |
| 15 | `BG-41` | `S10_complex_er_constructs` | **Model 1 NER** + **Pipeline/IR** | **Model 1 entity FP** (`child_taxon`, `parent_taxon`) + **IR/candidate limitation** (self-referencing `i == j` pairs never generated) | Even under Oracle-NER (`taxon` only), candidate loop `for j in range(i + 1, len(ordered))` cannot generate unary `taxon→taxon (1:N)`. | **No** |
| 16 | `BG-46` | `S11_lexical_and_morphology` | **Model 1 NER** + **Entity linking / synonymy** | **Model 1 entity FP** (`bid`, `buyer`) + **Other (lexical synonym gap: `collector` ↔ `buyer`)** | Without cross-sentence entity synonym linking (`buyer → collector`), S0 gives `collector→manuscript (MANY, UNKNOWN)` and S1 gives `manuscript→buyer (MANY, UNKNOWN)`, leaving `collector↔manuscript` as `UNKNOWN`. | **No** |

### Root-Cause Distribution Across the 16 Remaining Failures

| Root Cause Category (Earliest Stage) | Count | Examples |
|---|---:|---|
| Model 1 Entity False Positive (sole cause of failure) | **8** | `BG-04`, `BG-05`, `BG-07`, `BG-10`, `BG-11`, `BG-12`, `BG-25`, `BG-37` |
| Model 1 Entity Span Merging / Fragmentation (sole cause) | **2** | `BG-14`, `BG-17` |
| Model 1 Entity FP + `refine_ner_spans` spaCy POS verb-drop | **1** | `BG-19` |
| Model 1 Entity FP + P1.2 Predicate Extraction (`principal` modifier) | **1** | `BG-32` |
| Model 2 Directional Cardinality Error (4-clause semicolon context) | **1** | `BG-27` |
| Schema / IR Expressiveness Limitation (junction attrs / self-ref) | **2** | `BG-40`, `BG-41` *(also has NER FP `child_taxon`/`parent_taxon`)* |
| Cross-Sentence Lexical Synonym Gap (`collector` ↔ `buyer`) | **1** | `BG-46` *(also has NER FP `bid`/`buyer`)* |
| **Model 2 Existence Error** | **0** | *(none on `Bench-Gen v1`)* |
| **Coreference Error** | **0** | *(0/4 failures on `S8_coreference_pronouns`)* |
| **Lattice Aggregation Bug** | **0** | *(every conflict detected was a genuine upstream contradiction)* |

---

## 4. Model 1 NER Bottleneck Assessment & Controlled Oracle-NER Diagnostic

### 4.1 Model 1 NER Quantification on `Bench-Gen v1`

| Scope | Entity TP | Entity FP | Entity FN | Precision | Recall | F1 | Exact-Entity Examples |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All 48 examples** | 127 | 77 | 1 | `0.6225` | `0.9922` | `0.7651` | `34 / 48` (`70.8%`) |
| **47 examples (excl. `BG-37`)** | 122 | 19 | 1 | `0.8652` | `0.9919` | `0.9242` | `34 / 47` (`72.3%`) |

- **Span fragmentation / merging breakdown:**
  - **1 span merge (verb bleed):** `BG-14` (`"brewer formulates"` → `brewer_formulate`).
  - **2 span fragmentations:** `BG-17` (`"custom mannequin"` → `custom` + `mannequin`, the sole entity FN), `BG-10/11/12` (`"harvest year"` → `harvest` `ENTITY` + `year` `ATTR`, recurring across all 3 paraphrase rewrites).
  - **1 compound inconsistency:** `BG-25` (`"bonsai trees"` vs `"bonsai"`/`"bonsais"`).
  - **Attribute-as-entity FPs:** `email` (`BG-07`), `region` (`BG-10`, `BG-12`), `harvest` (`BG-10`, `BG-11`, `BG-12`).
  - **Background / incidental noun FPs:** `58` narrative nouns in `BG-37`, plus `piece` (`BG-04`), `bean` (`BG-05`), `wine` (`BG-11`), `water` (`BG-19`), `principal` (`BG-32`), `child_taxon`/`parent_taxon` (`BG-41`), `bid`/`buyer` (`BG-46`).
- **Most affected categories:** `S9_long_multi_paragraph` (`P = 0.1944`, `58 FP`), `S2_paraphrase_invariance` (`P = 0.7200`, `2/6` exact), `S4_strict_cardinality_contrast` (`P = 0.7000`, `2/4` exact), `S10_complex_er_constructs` & `S11_lexical_and_morphology` (`P = 0.7778`).

### 4.2 Controlled Oracle-NER Diagnostic (Measured, Not Estimated)

We subclassed `TextToERDPipeline` locally in memory to inject exact literal expected `ENTITY`/`ATTR` spans before `refine_ner_spans()`, holding **every downstream stage 100% fixed** (exact same spaCy parse, `refine_ner_spans`, P1.4/P1.4.1 coreference, Factored Model 2, P1.2 predicate orientation, `filter_and_augment_relationships`, P2.3 lattice reconciliation, and `generate_relational_schema`):

| Metric | P2.3 Actual (Wave 3 NER) | Controlled Oracle-NER (Downstream Fixed) | Gain from Perfect NER Alone |
|---|---:|---:|---:|
| **End-to-End Structural Pass** | `32/48` (`66.67%`) | **`42/48` (`87.50%`)** | **`+10 examples (+20.83 pp)`** |
| **Entity F1** | `0.7651` | `1.0000` | `+0.2349` |
| **Relationship Pair F1** | `0.7383` | **`0.9877`** (`80 TP, 0 FP, 2 FN`) | **`+0.2494`** |
| **Matched Cardinality Accuracy** | `93.67%` (`74/79`) | **`95.00%` (`76/80`)** | `+1.33 pp` |
| **Foreign Key F1** | `0.9293` | **`0.9600`** (`48 TP, 0 FP, 4 FN`) | `+0.0307` |
| **Junction-Table F1** | `0.8889` | **`0.9091`** (`20 TP, 1 FP, 3 FN`) | `+0.0202` |

- **Exact 10 failures eliminated immediately:** `BG-04`, `BG-05`, `BG-07`, `BG-10`, `BG-11`, `BG-12`, `BG-14`, `BG-17`, `BG-25`, `BG-37`.
- **Exact 6 failures remaining under literal Oracle-NER:** `BG-19` (`refine_ner_spans` spaCy-POS verb drop on `"pump"` — if bypassed, rises to **`43/48 = 89.58%`**), `BG-27` (Model 2 4-clause semicolon conflict), `BG-32` (P1.2 missing `"principal"` modifier), `BG-40` (IR junction attributes), `BG-41` (IR self-reference), `BG-46` (lexical synonym `collector`/`buyer`).

---

## 5. Factored Model 2 Stability, Calibration, and Symmetry

Evaluated strictly on non-`Bench-Gen` datasets at frozen thresholds (`exist_threshold = 0.50`, `dir_threshold = 0.55`):

### 5.1 Head-Level & 6-Class Metrics Across Datasets

| Dataset | `n` (`YES`) | 6-Class Acc | 6-Class Macro-F1 | Exist Macro-F1 (`NO` R / `YES` R) | `dir_12` Macro-F1 | `dir_21` Macro-F1 | False `M:N` | False Cert on `UNKNOWN` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **P2.1 Validation** | `76` (`56`) | `96.05%` | `0.9583` | `0.9464` (`0.850` / `1.000`) | `1.0000` | `0.9704` | `1` | `0` |
| **P2.1 Test** | `39` (`24`) | `97.44%` | `0.9546` | `1.0000` (`1.000` / `1.000`) | `1.0000` | `0.8672` | `0` | `1` |
| **P2.1 Contrastive Probe** | `4` (`4`) | `50.00%` | `0.5833` | `0.8571` (`—` / `0.750`) | `1.0000` | `0.7333` | `0` | `0` |
| **External Batch 001** (human-reviewed) | `30` (`28`) | `86.67%` | `0.8833` | `—` (`1.000` / `0.929`) | `—` | `—` | `0` | `0 / 12` |

**External `Batch 001` (`n = 30`) Per-Class F1:** `1:1 = 1.0000` (`3`), `N:1 = 1.0000` (`3`), `M:N = 1.0000` (`4`), `UNKNOWN = 0.8333` (`12`), `1:N = 0.8000` (`6`), `NO_RELATION = 0.6667` (`2` true + `2` `exist=NO` false negatives on `MRB001-06` and `MRB001-13`).

### 5.2 Calibration & Confidence Distributions

| Dataset | `exist` ECE / Brier | `dir_12` ECE / Brier | `dir_21` ECE / Brier | Mean Exist Conf (Correct vs Error) |
|---|---:|---:|---:|---|
| P2.1 Validation (`76`) | `0.0465` / `0.0852` | `0.0039` / `0.0012` | `0.0169` / `0.0231` | `0.9908` (`n=73`) vs `0.9990` (`n=3`) |
| P2.1 Test (`39`) | `0.0038` / `0.0006` | `0.0003` / `0.0000` | `0.0823` / `0.1663` | `0.9962` (`n=39`) vs `—` (`n=0`) |
| Contrastive Probe (`4`) | `0.2475` / `0.4929` | `0.0113` / `0.0008` | `0.1788` / `0.2510` | `0.9991` (`n=3`) vs `0.9929` (`n=1`) |

**Key Calibration Observation:** All three heads are strongly overconfident (sharp logits near `0.99+` even on the occasional error, such as `MRB001-06` `p_yes = 0.0018`, `MRB001-13` `p_yes = 0.0068`, and `W3C-13-UNK` `p_yes = 0.0071`). This makes threshold changes insensitive for hard misses, meaning future existence-head improvements should come from **training data diversity on rare verbs** rather than threshold lowering.

### 5.3 Threshold Sensitivity Around Frozen Settings (Non-`Bench-Gen` Only)

Sweeping `exist_threshold ∈ {0.40, 0.45, 0.50, 0.55, 0.60}` and `dir_threshold ∈ {0.45, 0.50, 0.55, 0.60, 0.65}`:
- **P2.1 Validation:** Flat optimal plateau at `exist_threshold ∈ [0.50, 0.60]` (`96.05%` acc, `0.9583` macro-F1); lowering to `0.40–0.45` adds 1 `NO_RELATION` false positive (`94.74%`). Completely invariant across `dir_threshold ∈ [0.45, 0.65]`.
- **P2.1 Test (`97.44%`), Contrastive Probe (`50.00%`), and Batch 001 (`86.67%`):** **100% invariant** across the entire sweep grid, confirming strong threshold stability at `(0.50, 0.55)`.

### 5.4 Entity-Order Reversal Consistency (`[E1] ↔ [E2]` Swap Test)

Swapping `[E1]` and `[E2]` markers on every row and verifying `exist(E1,E2) == exist(E2,E1)`, `dir_12(E1,E2) == dir_21(E2,E1)`, `dir_21(E1,E2) == dir_12(E2,E1)`, and `mapped(E2,E1) == flip(mapped(E1,E2))`:

| Dataset | `exist` Symmetry | Directional (`dir_12 ↔ dir_21`) Symmetry | 6-Class Flip Symmetry | Mean `|Δp_exist|` / `|Δp_dir|` |
|---|---:|---:|---:|---:|
| P2.1 Validation (`76`) | `75/76` (`98.7%`) | **`76/76` (`100.0%`)** | `75/76` (`98.7%`) | `0.0037` / `0.0035` |
| P2.1 Test (`39`) | **`39/39` (`100.0%`)** | **`39/39` (`100.0%`)** | **`39/39` (`100.0%`)** | `0.0004` / `0.0038` |
| Contrastive Probe (`4`) | **`4/4` (`100.0%`)** | **`4/4` (`100.0%`)** | **`4/4` (`100.0%`)** | `0.0010` / `0.0118` |
| External Batch 001 (`30`) | **`30/30` (`100.0%`)** | **`30/30` (`100.0%`)** | **`30/30` (`100.0%`)** | — |
| **Combined (`149` pairs)** | **`148/149` (`99.3%`)** | **`149/149` (`100.0%`)** | **`148/149` (`99.3%`)** | — |

---

## 6. Out-of-Distribution Generalization & Robustness Diagnostics

> **Note:** The 9 diagnostic probes below are brand-new unseen synthetic inputs completely separate from `Bench-Gen v1` and all training/validation datasets. They were NOT used for any tuning.

| Probe | Category Tested | Outcome | Observed Pipeline Behavior |
|---|---|---|---|
| `R1` | Long multi-sentence description (geothermal plant, 4 entities, 3 cardinalities + attrs) | **PASS** | Exact 4 tables + `1:N` (`geothermal_plant→turbine`), `M:N` (`technician↔turbine`), `1:1` (`turbine↔control_console`) + junction `technician_turbine`. |
| `R2` | Multiple relationships between same pair (`architect` / `bridge`: `designs 1:N` vs `inspects M:N`) | **PASS** | Both relationships preserved separately with exact FK + junction table. |
| `R3` | Unusual verbs (`luthier carves cellos`, `astronomer calibrates spectrographs`) | **PARTIAL** | `astronomer↔spectrograph (M:N)` **PASS**. For `luthier→cello`, Model 2 predicted exact `1:N` (`0.9991/0.9932`), but spaCy mis-tagged rare noun `"luthier"` in clause 1 and `refine_ner_spans` dropped that mention (same POS-drop mechanism as `BG-19`). |
| `R4` | Double passive voice in same entity order (`satellite` / `ground_station`) | **SAFE CONFLICT** | `"multiple satellites are monitored by a single ground station"` produced `lat=(ONE, CONFLICT) → UNKNOWN` (safely quarantined; no false `M:N` or wrong FK). |
| `R5` | 4-clause semicolon compound (`pilot/glider M:N; glider/hangar N:1`) | **PARTIAL (SAFE)** | `pilot↔glider (M:N)` **PASS**; `glider→hangar` hit `lat=(CONFLICT, MANY) → UNKNOWN` at `conf=0.5879` — confirms the exact 4-clause full-sentence leakage pattern seen in `BG-27`. |
| `R6` | Multi-sentence `1:N` (`botanical_garden` / `orchid`) | **PASS** | Cross-sentence lattice combined `(MANY, UNKNOWN)` + `(UNKNOWN, ONE)` → exact `N:1` (`orchid.botanical_garden_id`). |
| `R7` | Coreference (`Each one` 1:1 + `Each of them` chained `UNKNOWN`) | **PASS** | `bow↔violin (1:1)` resolved via `"Each one"`; `key→padlock` resolved via `"Each of them"` while preserving one-sided `UNKNOWN` on both `locksmith→key` and `key→padlock`. |
| `R8` | Genuine `UNKNOWN` (one-sided multiplicity + bare plurals) | **PASS** | `sommelier→vintage` `(MANY, UNKNOWN) → UNKNOWN`; `photographer→landscape` `(UNKNOWN, UNKNOWN) → UNKNOWN`. |
| `R9` | Contradictory evidence + ambiguous plural pronoun (`They`) | **PASS** | `ranger→trail` (`at most one` vs `multiple`) caught as `CONFLICT → UNKNOWN` (`diag_conflicts=1`); ambiguous `"They"` in `"Chefs train apprentices. They inspect kitchens."` stayed unresolved. |

---

## 7. Production-Readiness Assessment

### 7.1 ONNX Exportability & Torch-Free Runtime Feasibility

- **Exportable to ONNX? YES (straightforward wrapper required, NOT exported in P2.4).**
  - Inspecting `DistilBertFactoredRelation.forward()` (`src/ml/relation_transformer/factored_model.py`, lines 248–354): the entire encoder, `[CLS] ⊕ mean([E1]) ⊕ mean([E2])` pooling math (`==`, `&`, `argmax`, `arange`, `>`, `<`, `*`, `sum`, `/`), concatenation, and 3 linear heads are standard ONNX opset-17 operators.
  - The only non-traceable lines are the two Python `if bool(...any().item()): raise ValueError(...)` guards inside `_pool_entity_span()`. Moving marker validation into NumPy preprocessing (or passing precomputed `e1_mask` / `e2_mask` float tensors to an ONNX export wrapper) yields a single clean ONNX graph with outputs `["exist_logits", "dir_12_logits", "dir_21_logits"]`.
- **Can production run without PyTorch? YES.**
  - `src/engine/directional_lattice.py` has **zero `torch`/`transformers` imports**.
  - Verified today: simulating a torch-free container (`sys.modules['torch'] = None`) starts `TextToERDPipeline(inference_backend="onnx")` cleanly. Once `DistilBertFactoredRelation` is exported to ONNX, `ort.InferenceSession` + NumPy softmax + `directional_lattice.py` runs 100% PyTorch-free.

### 7.2 Measured Local Footprint & Estimated Production Impact

**Measured Local Artifact Sizes:**

| Model Directory | Size on Disk |
|---|---:|
| `models/onnx/ner_wave3` (production NER) | `253.96 MB` |
| `models/onnx/relation_wave3` (production Wave 3 Model 2) | `256.23 MB` |
| `models/exp_relation_factored_v1/best_model` (P2.2 PyTorch) | **`253.96 MB`** |
| *Estimated* FP32 ONNX export of P2.2 Factored Model 2 | **~`254–256 MB` *(estimate)*** *(3 linear heads = 18,440 params ≈ 0.07 MB, smaller than Wave 3's 768×768 pre-classifier)* |

**Measured Local Subprocess Benchmarks (macOS CPU, 3-sentence University input, 5 warm runs):**

| Runtime Configuration | Cold Load Wall | Cold Load CPU | Warm Wall Mean | Warm CPU Mean | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Production: Wave 3 ONNX NER + ONNX Rel (measured) | `1.564 s` | `1.549 s` | `35.1 ms` | `213.8 ms` | `1,063.2 MB` |
| Experimental P2.3: ONNX NER + PyTorch Factored (measured) | `2.796 s` | `2.836 s` | `61.1 ms` | `116.2 ms` | `1,344.8 MB` |
| *Projected* ONNX NER + ONNX Factored *(estimate)* | *~`1.55–1.65 s`* | *~`1.55–1.65 s`* | *~`35–40 ms`* | *~`215–225 ms`* | *~`1,065 MB`* |

*(Estimate rationale: identical DistilBERT-base 6-layer transformer FLOPs, identical sequence lengths, identical number of Model 2 calls per request; lattice aggregation adds `< 0.5 ms` pure Python CPU.)*

### 7.3 Vercel Hobby, BFF, API Protection & Rollback Compatibility

- **Vercel Hobby Bundle & Memory:** Replacing `models/onnx/relation_wave3` (`256.23 MB`) with an ONNX export of P2.2 (~`254 MB` estimate) keeps the total bundle size **unchanged or ~2 MB smaller**, remaining within the existing Vercel Large Functions / Fluid Compute footprint that is already live in production.
- **Vercel Hobby CPU Budget (`7 min/day` / `207 min/month`):** Because per-request ONNX CPU time is estimated to remain nearly identical (~`215–225 ms` local equivalent; proportional on Vercel Fluid CPU), the existing atomic Redis Lua daily/monthly CPU budget, `X-Backend-CPU-Ms` header instrumentation (`src/api/main.py`), and `_inference_lock` serialization require **zero structural changes**.
- **BFF & API Protection Compatibility:** Fully compatible. `frontend/api/generate-erd.js` and `frontend/api/rebuild-schema.js` forward the exact `ExtractedFacts` / `RelationalSchema` / `sql_ddl` / `mermaid_erd` contract. Extra diagnostic fields (`directional_lattice`, `factored_diagnostics`) are purely additive and can optionally be stripped or gated behind a debug flag if minimal payload size is desired.
- **Wave 3 Fallback / Rollback:** Fully supported out of the box via `TEXT_TO_ERD_REL_ARCH=six_class` (default) vs `TEXT_TO_ERD_REL_ARCH=factored` — zero destructive overwrite of Wave 3 required during staged rollout.

---

## 8. Remaining Risks

1. **Model 1 NER Precision on Prose & Attributes (Highest User-Facing Impact):** While Model 2 is now at `93.67%` cardinality accuracy (`100%` concrete precision), Model 1 NER still creates spurious tables on prose-heavy descriptions (`BG-37`: 58 FP nouns), leaks standalone attributes (`email`, `region`, `harvest`), and occasionally merges verbs (`brewer_formulate`) or splits compounds (`custom` + `mannequin`).
2. **`refine_ner_spans` spaCy-POS Verb Drops on Homographs / Rare Nouns:** Verified on both `BG-19` (`"pump"`) and unseen probe `R3` (`"luthier"`): when `en_core_web_sm` mis-tags a valid entity mention as `VERB`, `refine_ner_spans` silently discards that mention even when the same canonical entity appears as a noun elsewhere in the document.
3. **4-Clause Semicolon Compound Context Leakage (`BG-27`, `R5`):** Scoring two-clause entity pairs inside a 4-clause semicolon compound without splitting at `;` allows adjacent clauses' quantifiers to leak into the directional head, causing conservative `CONFLICT → UNKNOWN` drops.
4. **Sharp Existence-Head Confidence on Rare Verbs:** Occasional high-confidence `exist = NO` misses on unseen predicates (`MRB001-06`, `MRB001-13`, `W3C-13-UNK`) cannot be rescued by threshold tuning alone and will benefit from targeted rare-verb positive examples in future Model 2 data refreshes.
5. **IR Expressiveness Gaps (`BG-40`, `BG-41`, `BG-46`):** Junction-table attributes, unary self-referencing relationships, and cross-sentence lexical synonyms remain unsupported by the Stage 1 IR / candidate generator.

---

## 9. Recommended Next Development Stage

**Two clean, decoupled paths — recommended in this order:**

1. **P3A — High-ROI Structural & NER Hardening (Recommended Next Stage Before Production Deployment):**
   - **Targeted Model 1 NER dataset expansion & retraining** focused on the exact failure modes measured in Section 4: narrative/prose negative examples (fixing `BG-37`), standalone attribute vs entity contrasts (`email`, `region`, `harvest year`), compound noun boundary consistency (`custom mannequin`, `bonsai tree`), and verb-boundary hygiene (`brewer formulates`). Our Oracle-NER diagnostic proves this single investment has up to **`+20.8 pp` (`32/48 → 42/48`)** direct E2E headroom on `Bench-Gen v1`.
   - **Small, general deterministic fixes (zero hardcoding):**
     1. In `refine_ner_spans`, do not drop a homograph/rare-noun mention (`pump`, `luthier`) solely due to a local spaCy `VERB` tag when its normalized text already matches a confirmed `ENTITY` in the same document (`BG-19`, `R3`).
     2. Split independent `;`-delimited top-level clauses before scoring within-sentence entity pairs so 4-clause compounds (`BG-27`, `R5`) do not leak cross-clause quantifiers.
     3. Retain pre-nominal role modifiers (`principal`) in P1.2 predicate extraction when distinguishing same-pair relationships (`BG-32`).

2. **P3B — Factored Model 2 ONNX Export, Parity Validation & Controlled Promotion:**
   - Refactor ONNX-traceable export wrapper for `DistilBertFactoredRelation` (NumPy marker validation + static-graph pooling), export to `models/onnx_exp_factored_v1/`, validate `100%` PyTorch–ONNX logit/prediction parity on `Bench-Gen v1` + `Batch 001` + `P2.1` splits, verify torch-free Docker/local startup and RSS parity (~`1,065 MB`), and promote alongside the improved Model 1 NER while retaining `TEXT_TO_ERD_REL_ARCH=six_class` rollback.
