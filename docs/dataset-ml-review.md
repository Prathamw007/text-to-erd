# Dataset & ML Implementation Review (Read-Only)

This report reviews the ML implementations, feature engineering pipelines, annotation agreement data, and evaluation methodologies in both downloaded datasets (`data/raw/`), and provides a concrete architecture recommendation for **Text-to-ERD**.

**Investigation Constraints Observed:** No notebooks were executed, no models were trained, no datasets were modified, no dependencies were installed, and `vectors.pickle` was not deserialized. Where a detail could not be observed without executing code (such as runtime `feature_importances_` or missing classifier-training notebooks), that limitation is explicitly noted.

---

## Part 1 — Mendeley Dataset Review

**Directory:** `data/raw/Experimental Material - From User Stories to Domain Models Recommending Relationships between Entities/`

### 1.1 Feature Extraction (`Code/Generating Datasets.ipynb`)
The notebook `Generating Datasets.ipynb` converts raw Connextra-style user stories (`User Stories/*.txt`, read with `cp1252` encoding) and positive entity pairs (`Entities/*.csv`) into 40-column tabular feature files (`Datasets/*.csv`).

1. **Preprocessing (`usToWords()`):**
   - Lowercases text, strips HTML tags/punctuation, and parses each user story with `spaCy` (`en_core_web_lg`) and NLTK `PorterStemmer` (with special-case exceptions keeping `'estimator'` and `'publisher'` unstemmed).
   - Tracks story segments via a `verbos` state machine: `0` = Actor (before `'want to'`), `1` = Action (after `'want to'`), `2` = Benefit (after `'so that'`), populating `actors`, `actions`, and `benefits` sets.
   - Extracts syntactic dependency pairs (`nsubj`, `dobj`) into `subjects_objects`, `objects_subjects`, `object_object`, and `subjects_subjects`.
   - Detects `'and'`/`'or'` conjunctions between entity mentions (`or_and_exsistance`) and collects co-occurring `NN` nouns per class (`class_noun`).

2. **37 Engineered Features per Entity Pair `(name_a, name_b)`:**
   - **Co-occurrence & Positional Windows:** `appear_a`, `apepar_b` (note typo in original column name), `both`, `both_a`, `both_b`, `both_a_b`, `sum`, `window_3` (within 3 tokens), `window_5` (within 5 tokens, MinMax-scaled).
   - **Story Role & Syntax:** `actor_a/b`, `action_a/b`, `benefit_a/b`, `sub_obj`, `obj_sub`, `obj_obj`, `sub_sub`, `and_or_btw`, `common_firends` (intersection size of `class_noun[a]` and `class_noun[b]`).
   - **Local & Pretrained Embeddings:** `similarity_a` (cosine similarity from a `gensim.models.Word2Vec(size=300, window=5, min_count=1, sg=1)` model trained on the target project's user stories) and `similarity_b` (`spaCy` `en_core_web_lg` token similarity).
   - **External Knowledge Graph (`Code/edges.csv`, 119,552 entity pairs):** `calculate_most_similart()` compares `(name_a, name_b)` against all pairs in `edges.csv` using `vectors.pickle` (`spaCy` vectors) to extract the top-3 most similar external pairs (`most_similar_1..3`), their pair similarities (`similarity_prev_1..3`, `sim_avg_3_rel`), and individual component similarities (`sim_a_prev_1..3`, `sim_b_prev_1..3`).

### 1.2 Positive/Negative Pair Generation & `target` Definition
- **Positive pairs (`target = 1`):** Loaded from `Entities/*.csv` (`x`, `y`), stemmed, and deduplicated as undirected pairs `(a, b)` / `(b, a)`.
- **Negative pairs (`target = 0`):** Generated in Cell 21 by taking all pairs `(n_1, n_2)` from unique project entities `nodes` where `n_1 != n_2` and neither `(n_1, n_2)` nor `(n_2, n_1)` is in `existing_rel`.
- **Target relabelling in `Code/Training Model.ipynb`:** Although `Datasets/*.csv` stores binary `target` ∈ `{0, 1}`, `Training Model.ipynb` (Cells 4–6) overwrites `target` with the continuous `Target` column from `Taggings/*.csv` (mean of 3 human annotators `FD`, `AS`, `MB` on a 1–3 scale), buckets it via `round_up_data(df, th_1=1.2, th_2=2)` into `{1, 2, 3}`, and then maps `3 -> 0` (not essential) and `{1, 2} -> 1` (essential/linked).

### 1.3 Model, Parameters, Evaluation & Limitation
- **Algorithm & Parameters (`Code/Training Model.ipynb`, Cell 13):** Uses `sklearn.ensemble.RandomForestClassifier()` with **default hyperparameters** (`n_estimators=100`, `criterion='gini'`, etc.). `XGBClassifier` and `XGBRegressor` are imported in Cell 0 but never invoked.
- **Leave-One-Project-Out Evaluation (Cells 8, 20, 22):** Manually constructs 7 splits (`train_1..5, 9, 10` / `test_1..5, 9, 10`), each training on 6 projects and testing on the 1 held-out project. Inside `train_model(df)`, it also runs 5-fold `KFold(5, shuffle=True)` on the training split and returns the final fold's `clf` for held-out testing.
- **Metrics Reported:**
  - `Training Model.ipynb`: Accuracy, Precision, Recall, `AUC_PR` (`metrics.auc(recall, precision)`), `AUC_ROC`.
  - `Evaluation/Evaluation.ipynb` & `Evaluation/Table 3.xlsx`: Precision, Recall, F1, AUC-ROC, and statistical tests (Friedman chi-square + Nemenyi post-hoc, Wilcoxon signed-rank) comparing against a Naive co-occurrence baseline and Visual Narrator (`y_vn`). *(Note: `Evaluation.ipynb` line 54 computes `tp/(tp+tn)` and labels it `fpr`, which is a bug in their helper script.)*
  - `Table 3.xlsx` (`Table 1` summary across 7 projects): Proposed RF averages **Precision 0.618, Recall 0.571, F1 0.594**, vs. Naive (**P 0.408, R 0.923, F1 0.565**) and Visual Narrator (**P 0.245, R 0.292, F1 0.266**).
- **Observable Limitation:** Neither `Training Model.ipynb` nor `Evaluation.ipynb` logs `clf.feature_importances_` in code or saved outputs, so **feature importance rankings cannot be established without executing `Training Model.ipynb`**.

### 1.4 Reusable Parts for Text-to-ERD
- **Directly reusable:** Leave-one-project-out cross-domain evaluation methodology; undirected pair deduplication and negative-sampling logic.
- **Adaptable as baseline features:** Window co-occurrence (`window_3`, `window_5`) and dependency-role cues (`sub_obj`, `obj_sub`) for a fast tabular baseline.

---

## Part 2 — Dalpiaz (RE24) Dataset Review

**Directory:** `data/raw/Material-RE24-main/`

### 2.1 Class/Entity Extraction (`ML/Classes/class_feature_generator.ipynb`)
- **Approach:** Treats class extraction as **project-level binary classification over candidate noun phrases** (not sequence/token NER).
- **Candidate Generation:** Iterates over `spaCy` (`en_core_web_lg`) tokens in `User Stories/*.txt` (removing stopwords and 1-char tokens), collecting stemmed single nouns (`'NN' in pos`) and 2-word / 3-word compound nouns (`compound_check_pair`, `compound_check_triplet`).
- **Features Extracted (`10` numeric features, MinMax-scaled):**
  1. `count` (total occurrences in project)
  2. `noun`, `subject` (`nsubj`), `compound`, `gerund` (`VBG`) counts (`add_entity()`)
  3. `part_of_frequent_ngram` (binary: appears in a 4-gram with frequency > 1)
  4. `User Role`, `Action`, `Benefit` (frequency in each Connextra section via regex `As (?:an? )?(.+?), I want (.+?), so that (.+)`)
- **Target:** Binary `target` ∈ `{0, 1}` matched against stemmed `gold-standard_classes.csv`.
- **Observable Limitation:** **The classifier training notebook for Classes is not included in the repository** (only `class_feature_generator.ipynb` is present, while predictions appear in `Evaluation/ML - outputs/adjusted eval/classes.xlsx`). Therefore, the exact classifier family and hyperparameters for RE24's ML models cannot be confirmed from the notebooks alone without external paper reference, though `ML - outputs/adjusted eval/classes.xlsx` shows continuous `proba` scores evaluated at two operating points: `PRECISION THRESHOLD` (`ML-PRE`) and `RECALL THRESHOLD` (`ML-RECALL`).

### 2.2 Association/Relationship Extraction (`ML/Associations/associations_feature_generator.ipynb`)
- **Approach:** Virtually identical to Mendeley's `Generating Datasets.ipynb` (updated for `gensim` 4.x `vector_size=300` and `index_to_key`).
- **Notable Addition (Unused in Output):** Defines NetworkX graph link-prediction helpers (`find_friends_of_friends`, `common_friends`, `friends_measure`, `total_friends`, `get_features_dict` computing `jaccard_coefficient` and `adamic_adar_index`), but these are **never appended** to the `data` dictionary in Cell 17.
- **Two Evaluation Modes in `Evaluation/ML - outputs/`:**
  - `gold standard eval/associations.xlsx`: Evaluates association prediction given **gold-standard classes**.
  - `adjusted eval/associations.xlsx`: Evaluates end-to-end association prediction given **ML-predicted classes** (`ML-PRE` and `ML-RECALL` subsets).

### 2.3 Evaluation Results & Inter-Annotator Agreement
- **`Evaluation/Overall results.xlsx` (9 projects, comparing `HAP`, `VN`, `ML-PRE`, `ML-RECALL`, `ChatGPT`):**
  - **Classes (Mean):** Human Average Performance (`HAP`) achieves **P 0.721, R 0.806, F1 0.758**; `ML-PRE` achieves **P 0.720, R 0.500**; `ML-RECALL` achieves **P 0.398, R 0.710**; `ChatGPT` achieves **P 0.444, R 0.689**.
  - **Associations — Gold Standard (`TABLE V`):** `HAP` **P 0.851, R 0.852, F1 0.849**; `ML-PRE` **P 0.736, R 0.640, F1 0.674**; `ML-RECALL` **P 0.613, R 0.878, F1 0.714**; `ChatGPT` **P 0.598, R 0.697**.
  - **Associations — Adjusted End-to-End (`TABLE IV`):** Error propagation from class extraction causes `ML-PRE` to drop to **P 0.469, R 0.482** and `ML-RECALL` to **P 0.480, R 0.388** (while `ChatGPT` reaches **P 0.687, R 0.724**).
- **`Evaluation/DoMoBOT eval.xlsx`:** Compares DoMoBOT's PascalCase entity outputs against gold standard for `Planningpoker` and `School`, showing heavy over-generation (e.g., `InternetExplorer`, `MikeType`, `FirstOpinionType`).
- **`Agreement/Agreement - Classes.xlsx` & `Agreement - Associations.xlsx`:** Across 3 human taggers (`Tagger 1–3`), unanimous `1, 1, 1` agreement is common for core nouns (e.g., `order`, `customer`, `teacher`, `student`), while peripheral/attribute-like concepts (e.g., `behavior`, `performance`, `tip`, `order type`, `loyalty card`, `event types`) frequently split `1, 1, 0` or `1, 0, 0`. This explains why human performance (`HAP`) caps around F1 `0.76–0.85` and strongly validates our IR design (`ambiguities[]` and `unresolved_items[]` in [schema-contract.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/schema-contract.md)).

### 2.4 Strengths, Weaknesses & Feature Reuse
- **Strengths:** Clean Connextra-section features (`User Role`, `Action`, `Benefit`), multi-tagger agreement benchmarks, and realistic end-to-end (`adjusted`) vs. oracle (`gold standard`) evaluation.
- **Weaknesses:** Document-level aggregation loses sentence context and character offsets; Porter stemming corrupts readability (`'deliveri'`, `'facil'`, `'employe'`); no attributes, no entity-attribute links, and no cardinalities.

---

## Part 3 — Comparative Analysis

| Dimension | Mendeley Dataset | Dalpiaz (RE24) Dataset |
| :--- | :--- | :--- |
| **1. Entity Extraction** | Not implemented (entities are given in `Entities/*.csv`). | Binary classification over stemmed noun/compound-noun candidates (`class_feature_generator.ipynb`). |
| **2. Attribute Extraction** | **None.** | **None.** Attribute-like nouns (`status`, `price`, `address`) are either excluded or mixed with classes. |
| **3. Relationship Existence** | Binary Random Forest on 37 pair features (`Datasets/*.csv`), F1 `0.594` (7 projects). | Same feature pipeline (`associations_feature_generator.ipynb`), F1 `0.674–0.714` on gold classes, dropping to `~0.43–0.47` end-to-end. |
| **4. Cardinality Prediction** | **None.** | **None.** |
| **5. Labelled Training Data** | 7 projects, 730 pair rows, 405 user stories (`Entities/*.csv`, `Taggings/*.csv`). | 9 projects (3 overlap with Mendeley), 477 user stories, `Gold standard - Classes.xlsx` & `Associations.xlsx`. |
| **6. Feature Engineering** | Heavy: Word2Vec + `spaCy` `en_core_web_lg` + 119k-edge `edges.csv` lookup + dependency/window counts. | Same for Associations; lightweight 10-feature linguistic/Connextra counts for Classes. |
| **7. Model Architectures** | `RandomForestClassifier` (default params). | Tabular ML classifier (training script omitted; `proba` outputs provided) + `Visual Narrator` + `ChatGPT` baselines. |
| **8. Evaluation Methodology** | Leave-one-project-out across 7 projects + Friedman/Nemenyi & Wilcoxon tests. | 9 projects evaluated at Precision/Recall thresholds (`F0.5`, `F1`, `F2`), Cohen's *d*, and Gold vs. Adjusted end-to-end split. |
| **9. Key Limitations** | Stemmed names, no sentence spans, `edges.csv` brute-force similarity is slow, no attributes/cardinalities, user-story format only. | Same text-format & stemming limits; missing training notebook; severe precision/recall drop in end-to-end association linking. |

---

## Part 4 — Recommendation for Text-to-ERD

### 1. Baselines to Reproduce
- **Entity Baseline:** Reproduce Dalpiaz's lightweight noun/compound-noun + dependency (`nsubj`, `compound`, `count`) rule/tabular baseline as our Milestone 1 sanity check.
- **Relation Existence Baseline:** Reproduce a simplified Mendeley-style `RandomForestClassifier` using only fast local features (`window_3`, `window_5`, `sub_obj`, `both`)—**skipping** the 119k-row `edges.csv` brute-force scan and `en_core_web_lg` dependency.

### 2. Random Forest vs. Transformer Models (Per Task)
- **Model 1 (Entity & Attribute Extraction) → Fine-Tuned Lightweight Transformer (Token Classification)**
  - *Why not Random Forest:* Dalpiaz's RF classifies *project-level stemmed word types*, so it cannot distinguish `ENTITY` vs. `ATTRIBUTE` in context or output exact character-offset `evidence` spans required by `ExtractedFacts`.
  - *Recommended:* `distilbert-base-uncased` or `microsoft/deberta-v3-small` with BIO tags (`B-ENTITY`, `I-ENTITY`, `B-ATTR`, `I-ATTR`, `O`).
- **Model 2 (Relationship & Cardinality Extraction) → Fine-Tuned Lightweight Transformer (Pair/Sequence Classification)**
  - *Why not Random Forest:* Mendeley's RF relies on document-wide co-occurrence (`both`, `window_5`), which cannot distinguish `"A student enrolls in many courses"` (`M:N`) from `"A department offers many courses"` (`1:N`). Cardinality depends on local syntactic quantifiers and verb semantics.
  - *Recommended:* `distilbert-base-uncased` or `MiniLM-L6` classifying `(sentence, [E1]...[/E1], [E2]...[/E2])` into `{NO_RELATION, 1:1, 1:N, N:1, M:N}`.

### 3. Reuse vs. Adapt vs. Build From Scratch

| Category | Components |
| :--- | :--- |
| **Reuse Directly** | Leave-one-domain-out evaluation split strategy; undirected pair deduplication & negative-pair sampling logic; `User Stories/*.txt` + `Gold standard` files as domain seed material. |
| **Require Adaptation** | Co-occurrence/dependency cues (`nsubj`, `dobj`, `window_3/5`) adapted as fallback/tie-breaker signals or baseline features; Dalpiaz multi-annotator ambiguity insights adapted into our `ambiguities[]` / `unresolved_items[]` thresholds. |
| **Develop From Scratch** | 1. Descriptive-paragraph training dataset (~300–500 paragraphs) with span-level `ENTITY`/`ATTR` BIO tags, `(attr -> entity)` links, and `1:1`/`1:N`/`M:N` cardinality labels.<br>2. Transformer Model 1 (Token Classification) & Model 2 (Pair/Cardinality Classification).<br>3. Deterministic Schema-Generation Engine (`ExtractedFacts` → `RelationalSchema` → SQL/Mermaid). |

### 4. Additional Annotations Required
To bridge the gaps identified in [dataset-audit.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/dataset-audit.md), we need **token- and sentence-level annotations** on descriptive system paragraphs (not just Connextra user stories):
1. `B/I-ENTITY` and `B/I-ATTR` character/token spans.
2. Attribute-to-entity ownership links (plus explicit `null` for ambiguous cases).
3. Sentence-level entity-pair labels across `{NO_RELATION, 1:1, 1:N, N:1, M:N}`.

### 5. Practical Zero-Budget Training Strategy
1. **Training Compute:** Fine-tune `distilbert-base-uncased` / `MiniLM-L6` on **free Google Colab T4 GPUs** (each model trains in <15 minutes on 300–500 paragraphs).
2. **Inference Footprint (Free Hosting):** Export both fine-tuned models to **ONNX (INT8 quantized)** via `onnxruntime` so the FastAPI backend runs comfortably on CPU within **Hugging Face Spaces (16 GB RAM free tier)** with zero external LLM API calls.
3. **Incremental Validation:** Start with the `spaCy` + RF baseline (Milestone 1) to validate the deterministic schema engine and evaluation harness before fine-tuning Transformers (Milestone 3).
