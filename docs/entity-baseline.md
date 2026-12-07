# Entity / Conceptual Class Baseline (Dalpiaz RE24)

This document records the implementation, evaluation, and limitations of our **first ML baseline** for candidate entity/conceptual-class extraction using the Dalpiaz (RE24) dataset.

---

## 1. Scope & Important Distinctions

- **Not a reproduction of Dalpiaz's original classifier:** The original RE24 repository (`data/raw/Material-RE24-main/`) includes `class_feature_generator.ipynb` but omits the classifier-training notebook. The `RandomForestClassifier` implemented here is **our own reproducible baseline** built on their feature-engineering methodology.
- **Not our eventual NER model:**
  - This baseline predicts **project-level conceptual class membership** (whether a noun/compound noun aggregated across a project's user stories is a domain class).
  - It is **not** an `ENTITY` vs. `ATTRIBUTE` classifier.
  - It does **not** perform general-purpose paragraph-level sequence/span extraction (it relies on Connextra user-story structure `As a <role>, I want <action>, so that <benefit>`).

---

## 2. Data Sources & Candidate Extraction

- **User Stories:** 9 `.txt` files in `data/raw/Material-RE24-main/A Benchmark for Domain Model/User Stories/` (`Camperplus`, `Fish&Chips`, `Grocery`, `Planningpoker`, `Recycling`, `School`, `Sports`, `Supermarket`, `Ticket`).
- **Gold-Standard Labels:** `data/raw/Material-RE24-main/A Benchmark for Domain Model/Domain Models/Gold standard - Classes.xlsx` (read-only).
- **Candidate Generation (`src/ml/entity_baseline/candidate_extraction.py`):**
  - Uses `spaCy` (`en_core_web_sm`) for tokenization, POS tagging (`token.tag_`), and dependency parsing (`token.dep_`).
  - Filters out NLTK English stopwords, punctuation, and 1-character tokens.
  - Extracts single nouns (`'NN' in tag_`) and adjacent 2-word and 3-word compound nouns.
  - Groups candidates by **normalized readable phrase** (`normalized_phrase`) rather than Porter stem, preserving `original_word` (most frequent surface form), `source_file`, `first_story_index`, `first_start_char`, `first_end_char`, and `occurrences_json` (all grounded occurrences with story index, character offsets, and Connextra segment).
  - **Total extracted candidates:** **1,068** across 9 projects.

---

## 3. Feature Engineering (9 Raw Numeric Features)

Following our decision to omit `MinMaxScaler` (tree-based models do not require feature scaling), all 9 features are passed as **raw numeric counts/flags**:

| Feature | Description |
| :--- | :--- |
| `count` | Total occurrences of the candidate across the project's user stories. |
| `noun` | Number of occurrences tagged with a noun POS (`NN*`). |
| `subject` | Number of occurrences acting as nominal subject (`nsubj`). |
| `compound` | Number of occurrences with dependency label `compound`. |
| `gerund` | Number of occurrences tagged as gerund (`VBG`). |
| `part_of_frequent_ngram` | Binary (`0`/`1`): whether any stemmed token of the candidate appears in a 4-gram occurring ≥ 2 times across the project's stories. |
| `user_role_freq` | Occurrences inside the `As <role>` segment. |
| `action_freq` | Occurrences inside the `I want <action>` segment. |
| `benefit_freq` | Occurrences inside the `so that <benefit>` segment. |

*Resolutions over the original notebook:* Fixed `User Role` / `Action` / `Benefit` lookup so multi-word compound nouns receive segment counts (instead of `NaN`), normalized/stemmed tokens consistently for 4-gram membership, and avoided mutating `pos_1`/`dep_1` across compound spans.

---

## 4. Weak Label Generation & Stemming Audit

Labels are generated in [label_generation.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/ml/entity_baseline/label_generation.py) by matching each candidate against its project's column in `Gold standard - Classes.xlsx`:

- **Match breakdown (`data/processed/entity_candidates/label_audit.json`):**
  - `exact_normalized`: **88**
  - `stemmed_match` (Porter-stem fallback): **58**
  - `unmatched` (`target = 0`): **922**
  - **Total positives (`target = 1`):** **146 / 1,068 (13.67%)**
- **Stemming Collisions:** `gold_stem_collisions` is empty (`{}`), while `candidate_stem_collisions` records distinct candidates that share a Porter stem (e.g., `Camperplus`: `"manag"` → `["management", "manager"]`; `Grocery`: `"applic"` → `["applicant", "application"]`; `Fish&Chips`: `"order"` → `["order", "ordering", "orders"]`). Because we group by `normalized_phrase`, these are **not** silently merged.
- **Limitations of Weak Labels:** `target = 1` indicates conceptual class membership in a domain model, **not** relational database table vs. column (`ENTITY` vs. `ATTRIBUTE`). Plural and singular forms of a gold-standard concept (e.g., `camp worker` and `camp workers`) both match via `stemmed_match`.

---

## 5. Model & Evaluation Setup

- **Classifier:** `sklearn.ensemble.RandomForestClassifier` with:
  - `n_estimators=200`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `class_weight="balanced"`, `random_state=42`, `n_jobs=-1`.
- **Majority Baseline:** `sklearn.dummy.DummyClassifier(strategy="most_frequent", random_state=42)`.
- **Strict Separation:**
  - `evaluate.py` runs **9-fold Leave-One-Project-Out (LOPO)** evaluation (train on 8 projects, test on 1 held-out project; zero cross-project leakage).
  - `train.py` trains the final deployable/inspectable artifact (`models/entity_baseline/rf_entity_baseline.joblib`) on all 9 projects separately.

---

## 6. 9-Fold Leave-One-Project-Out Results

Saved in `models/entity_baseline/lopo_results.json` and `models/entity_baseline/lopo_per_project.csv`.

| Project | Total (`n`) | Pos (`1`) | Neg (`0`) | Pos Rate | RF Precision | RF Recall | RF F1 | Confusion Matrix (`[TN, FP, FN, TP]`) | Majority F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Camperplus` | 109 | 23 | 86 | 21.1% | 0.529 | 0.391 | 0.450 | `[78, 8, 14, 9]` | 0.000 |
| `Fish&Chips` | 107 | 8 | 99 | 7.5% | 0.172 | 0.625 | 0.270 | `[75, 24, 3, 5]` | 0.000 |
| `Grocery` | 102 | 16 | 86 | 15.7% | 0.381 | 0.500 | 0.432 | `[73, 13, 8, 8]` | 0.000 |
| `Planningpoker` | 132 | 12 | 120 | 9.1% | 0.524 | 0.917 | 0.667 | `[110, 10, 1, 11]` | 0.000 |
| `Recycling` | 184 | 11 | 173 | 6.0% | 0.143 | 0.273 | 0.188 | `[155, 18, 8, 3]` | 0.000 |
| `School` | 143 | 28 | 115 | 19.6% | 0.452 | 0.500 | 0.475 | `[98, 17, 14, 14]` | 0.000 |
| `Sports` | 78 | 20 | 58 | 25.6% | 0.529 | 0.450 | 0.486 | `[50, 8, 11, 9]` | 0.000 |
| `Supermarket` | 84 | 13 | 71 | 15.5% | 0.421 | 0.615 | 0.500 | `[60, 11, 5, 8]` | 0.000 |
| `Ticket` | 129 | 15 | 114 | 11.6% | 0.417 | 1.000 | 0.588 | `[93, 21, 0, 15]` | 0.000 |
| **Macro-Average** | **1,068** | **146** | **922** | **13.7%** | **0.3965** | **0.5857** | **0.4507** | — | **0.000** |

### Feature Importances (All-9-Project Model, `models/entity_baseline/model_metadata.json`)
`action_freq` (`0.2496`), `noun` (`0.1623`), `count` (`0.1592`), `compound` (`0.1374`), `part_of_frequent_ngram` (`0.1241`), `benefit_freq` (`0.0850`), `subject` (`0.0494`), `user_role_freq` (`0.0330`), `gerund` (`0.0000`).

### Performance Variation Discussion
- **Higher-performing projects (`Planningpoker` F1 `0.667`, `Ticket` F1 `0.588`, `Supermarket` F1 `0.500`):** Core domain entities appear repeatedly in `I want <action>` clauses (`action_freq` is the top feature), giving strong frequency separation from one-off nouns.
- **Lower-precision projects (`Recycling` F1 `0.188`, `Fish&Chips` F1 `0.270`):** Both have very low positive rates (`6.0%` and `7.5%`) and many repeated UI/workflow nouns (e.g., `overview`, `information`, `tab`, `list`) that mimic entity frequency distributions without semantic context—highlighting why a contextual Transformer NER model is needed for production.

---

## 7. Reproducibility Instructions

```bash
# 1. Run unit tests
.venv/bin/pytest -v

# 2. Build processed candidate dataset + train all-project RF model
.venv/bin/python -m src.ml.entity_baseline.train

# 3. Run 9-fold Leave-One-Project-Out evaluation
.venv/bin/python -m src.ml.entity_baseline.evaluate
```
