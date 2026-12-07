# Model 2: Relationship Existence Classification Baseline (Mendeley)

This document records the implementation, 7-fold Leave-One-Project-Out (LOPO) evaluation, and findings for our **second ML baseline** (**binary relationship existence** between entity pairs) built on the Mendeley dataset (`7` projects, `730` entity-pair examples).

> **Scope Boundary:** This model predicts **project-level binary relationship existence only** (`0` vs. `1`). It does **not** predict cardinalities (`1:1`, `1:N`, `M:N`) and is **not** a sentence-level Transformer model. Model 1 (`src/ml/entity_baseline/`) and all original datasets (`data/raw/`) remain untouched.

---

## 1. Ground-Truth Label Semantics & Audit

Our unified dataset ([all_pairs.csv](file:///Users/pratham/Desktop/Projects/text-to-erd/data/processed/relation_pairs/all_pairs.csv) and [label_audit.json](file:///Users/pratham/Desktop/Projects/text-to-erd/data/processed/relation_pairs/label_audit.json)) preserves all original label columns:

| Column | Source | Positives / 730 | Semantics |
| :--- | :--- | :---: | :--- |
| `csv_target` | `Datasets/*.csv['target']` | **125** (17.1%) | Pre-adjudication single-annotator (`Tag_MB == 1`) labels from `Entities/*.csv`. |
| `annotator_target_mean` | `Taggings/*.csv['Target']` | continuous `[1.0, 3.0]` | Mean of 3 reconciled human annotators (`New_FD`, `New_AS`, `New_MB`), where `1` = Essential, `2` = Optional, `3` = No link. |
| `target_reconciled_broad` *(Primary)* | `annotator_target_mean <= 2.0` | **135** (18.5%) | Matches `Training Model.ipynb`: both Essential (`1`) and Optional (`2`) relationships = `1`. |
| `target_reconciled_strict` *(Secondary)* | `annotator_target_mean < 1.2` | **43** (5.9%) | Stricter Essential-only threshold (matching `Evaluation/Table 3.xlsx`). |

- **Discrepancy Audit:** `csv_target` disagrees with `target_reconciled_broad` on **40 / 730** rows (`camperplus`: 13, `zooniverse`: 10, `frictionless`: 4, `planningpoker`: 4, `datahub`: 3, `recycling`: 3, `unibath`: 3).

---

## 2. Model & Feature Comparison Setup

- **Algorithm:** `sklearn.ensemble.RandomForestClassifier` (`n_estimators=200`, `class_weight="balanced"`, `random_state=42`, `n_jobs=-1`, raw numeric features with **no scaling**).
- **Majority Baseline:** `sklearn.dummy.DummyClassifier(strategy="most_frequent", random_state=42)`.
- **Feature Sets Compared Fairly (Identical 730 Rows & 7 LOPO Folds):**
  1. **`RF-Local` (`21` features):** Local co-occurrence & window (`appear_a`, `apepar_b`, `both`, `sum`, `both_a`, `both_b`, `both_a_b`, `window_3`, `window_5`) + story-role & syntactic dependency (`actor_a/b`, `action_a/b`, `benefit_a/b`, `sub_obj`, `obj_sub`, `obj_obj`, `sub_sub`, `and_or_btw`, `common_firends`). Requires **no** `edges.csv`, **no** `Word2Vec`, and **no** `en_core_web_lg` vectors.
  2. **`RF-Full` (`33` features):** `RF-Local` (`21`) + `similarity_a` (project Word2Vec) + `similarity_b` (`spaCy` vector similarity) + `10` external `edges.csv` similarity features (`similarity_prev_1..3`, `sim_a_prev_1..3`, `sim_b_prev_1..3`, `sim_avg_3_rel`).
- **Leakage Controls:**
  - All 7 LOPO folds train on 6 projects and test on 1 held-out project (`evaluate.py`), strictly separated from the all-7-project artifacts (`rf_relation_local.joblib`, `rf_relation_full.joblib` from `train.py`).
  - *Inherited CSV caveat:* In the upstream Mendeley `Datasets/*.csv`, `window_3`/`window_5` were MinMax-scaled per project and `similarity_a` was trained on each project's own user stories; these do not leak across projects in LOPO.

---

## 3. 7-Fold Leave-One-Project-Out Results

Saved in [lopo_results.json](file:///Users/pratham/Desktop/Projects/text-to-erd/models/relation_baseline/lopo_results.json), [lopo_per_project.csv](file:///Users/pratham/Desktop/Projects/text-to-erd/models/relation_baseline/lopo_per_project.csv), and [lopo_predictions.csv](file:///Users/pratham/Desktop/Projects/text-to-erd/models/relation_baseline/lopo_predictions.csv) (`1,460` fold-level predictions: `730` per regime).

### 3.1 Primary Target: Reconciled Broad (`Target <= 2.0`, 135 pos / 595 neg)

| Project | `n` (Pos, Rate) | `RF-Local` P / R / **F1** | `RF-Local` CM `[TN,FP,FN,TP]` | `RF-Full` P / R / **F1** | `RF-Full` CM `[TN,FP,FN,TP]` | Dummy F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `camperplus` | 171 (41, 24.0%) | 0.698 / 0.732 / **0.714** | `[117, 13, 11, 30]` | 0.722 / 0.634 / **0.675** | `[120, 10, 15, 26]` | 0.000 |
| `datahub` | 78 (17, 21.8%) | 0.591 / 0.765 / **0.667** | `[52, 9, 4, 13]` | 0.600 / 0.706 / **0.649** | `[53, 8, 5, 12]` | 0.000 |
| `frictionless` | 136 (18, 13.2%) | 0.460 / 0.944 / **0.618** | `[98, 20, 1, 17]` | 0.615 / 0.889 / **0.727** | `[108, 10, 2, 16]` | 0.000 |
| `planningpoker` | 28 (14, 50.0%) | 0.667 / 0.714 / **0.690** | `[9, 5, 4, 10]` | 0.714 / 0.714 / **0.714** | `[10, 4, 4, 10]` | 0.000 |
| `recycling` | 36 (8, 22.2%) | 0.500 / 0.625 / **0.556** | `[23, 5, 3, 5]` | 0.750 / 0.750 / **0.750** | `[26, 2, 2, 6]` | 0.000 |
| `unibath` | 91 (14, 15.4%) | 0.314 / 0.786 / **0.449** | `[53, 24, 3, 11]` | 0.786 / 0.786 / **0.786** | `[74, 3, 3, 11]` | 0.000 |
| `zooniverse` | 190 (23, 12.1%) | 0.381 / 0.696 / **0.492** | `[141, 26, 7, 16]` | 0.432 / 0.826 / **0.567** | `[142, 25, 4, 19]` | 0.000 |
| **Macro-Avg** | **730 (135, 18.5%)** | **0.5157 / 0.7516 / 0.5980** | — | **0.6599 / 0.7579 / 0.6955** | — | **0.0000** |

### 3.2 Stricter Experiment: Essential-Only (`Target < 1.2`, 43 pos / 687 neg)

| Project | `n` (Pos, Rate) | `RF-Local` P / R / **F1** | `RF-Local` CM `[TN,FP,FN,TP]` | `RF-Full` P / R / **F1** | `RF-Full` CM `[TN,FP,FN,TP]` | Dummy F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `camperplus` | 171 (17, 9.9%) | 0.727 / 0.471 / **0.571** | `[151, 3, 9, 8]` | 1.000 / 0.118 / **0.211** | `[154, 0, 15, 2]` | 0.000 |
| `datahub` | 78 (7, 9.0%) | 1.000 / 0.286 / **0.444** | `[71, 0, 5, 2]` | 0.667 / 0.286 / **0.400** | `[70, 1, 5, 2]` | 0.000 |
| `frictionless` | 136 (2, 1.5%) | 0.167 / 0.500 / **0.250** | `[129, 5, 1, 1]` | 0.100 / 0.500 / **0.167** | `[125, 9, 1, 1]` | 0.000 |
| `planningpoker` | 28 (6, 21.4%) | 0.571 / 0.667 / **0.615** | `[19, 3, 2, 4]` | 0.667 / 0.667 / **0.667** | `[20, 2, 2, 4]` | 0.000 |
| `recycling` | 36 (3, 8.3%) | 0.333 / 0.333 / **0.333** | `[31, 2, 2, 1]` | 0.500 / 0.667 / **0.571** | `[31, 2, 1, 2]` | 0.000 |
| `unibath` | 91 (2, 2.2%) | 0.000 / 0.000 / **0.000** | `[86, 3, 2, 0]` | 0.000 / 0.000 / **0.000** | `[87, 2, 2, 0]` | 0.000 |
| `zooniverse` | 190 (6, 3.2%) | 0.235 / 0.667 / **0.348** | `[171, 13, 2, 4]` | 0.429 / 0.500 / **0.462** | `[180, 4, 3, 3]` | 0.000 |
| **Macro-Avg** | **730 (43, 5.9%)** | **0.4334 / 0.4176 / 0.3660** | — | **0.4803 / 0.3910 / 0.3538** | — | **0.0000** |

---

## 4. Key Findings & Takeaways

1. **Co-occurrence Ratios Dominate Both Models (`models/relation_baseline/model_metadata.json`):**
   - Top `RF-Local` importances: `both_a_b` (`0.1530`), `both_a` (`0.1200`), `both` (`0.1080`), `both_b` (`0.1040`), `sum` (`0.1016`), `appear_a` (`0.0870`), `common_firends` (`0.0780`), `window_5` (`0.0697`).
   - Top `RF-Full` importances: `both_a_b` (`0.1076`), `both_b` (`0.1001`), `both_a` (`0.0961`), `both` (`0.0786`), `window_5` (`0.0692`).
   - Notably, `sub_obj` and `sub_sub` have **`0.0` importance** because the original `Generating Datasets.ipynb` never populated `subjects_objects` or `subjects_subjects` (all zeros in `Datasets/*.csv`).

2. **`RF-Local` vs. `RF-Full` Trade-off:**
   - Under the **primary target (`Target <= 2.0`)**, `RF-Full` improves Macro F1 by **+0.0975** (`0.6955` vs. `0.5980`), driven largely by precision gains (`0.6599` vs. `0.5157`) on technical/research domains (`unibath`: `0.786 vs 0.449`, `recycling`: `0.750 vs 0.556`, `frictionless`: `0.727 vs 0.618`) where `edges.csv` + pretrained vectors filter out accidental co-occurrences.
   - However, `RF-Local` still achieves **0.7516 Macro Recall** (`0.5980` Macro F1) without any external 119k-row graph or 560 MB vector model—and even outperforms `RF-Full` on `camperplus` (`0.714 vs 0.675`) and `datahub` (`0.667 vs 0.649`).

3. **Strict Essential-Only (`Target < 1.2`) Collapse:**
   - With only **43** positives (5.9% overall; `frictionless` and `unibath` have only 2 positives each), both models drop sharply (`RF-Local` Macro F1 `0.3660`, `RF-Full` `0.3538`, with `0.000` on `unibath`). Tabular co-occurrence features alone cannot reliably separate "Essential" (`1.0`) from "Optional" (`1.33–2.0`) relationships.

4. **Implications for Next Steps:**
   - Both baselines validate that local co-occurrence signals capture relationship existence reasonably well (`~0.60–0.70` F1), **but** they operate on project-level stemmed entity pairs and provide **zero cardinality information (`1:1`, `1:N`, `M:N`)**. Moving to sentence-level contextual classification on descriptive paragraphs remains essential for our production Model 2.

---

## 5. Reproducibility

```bash
# 1. Run all unit tests (Model 1 + Model 2)
.venv/bin/pytest -v

# 2. Build processed Mendeley relation dataset & train all-7-project RF models
.venv/bin/python -m src.ml.relation_baseline.train

# 3. Run 7-fold Leave-One-Project-Out evaluation (both broad & strict regimes)
.venv/bin/python -m src.ml.relation_baseline.evaluate
```
