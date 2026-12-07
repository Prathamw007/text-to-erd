# Model 2 Dataset & Lineage Audit (`docs/model2_dataset_audit.md`)

**Date:** 2026-12-07  
**Scope:** Pre-experiment dataset audit of Model 2 v2 (`data/processed/relation_transformer_v2/`), the unseen-domain evaluation split (`data/processed/relation_transformer_v2_unseen_domain/`), and the 31 human-reviewed error examples (`data/annotation/relation_human_review.csv`).

> [!IMPORTANT]
> **Audit Only:** No training data, splits, checkpoints, or inference code were modified. The 31 held-out unseen-domain examples were **not** added to any training set.

---

## 1. Dataset & Split Inventory

Source annotations live in `data/annotation/relations_50.jsonl` (`50` docs, `302` pairs) and `data/annotation/relations_expansion_001.jsonl` (`100` docs, `284` pairs), combined into `data/annotation/relations_150.jsonl` (**150 docs, 586 pairs**).

> [!NOTE]
> **Two Distinct Dataset Configurations:** `relation_transformer_v2` (a domain-mixed 70/15/15 document-level split used by `models/relation_distilbert_v2/`) and `relation_transformer_v2_unseen_domain` (a 6-domain holdout split used by `models/relation_distilbert_v2_unseen_eval/`) are separate configurations built from the same 150 source documents. Consequently, the same source examples can occupy different splits across configurations (for example, `19` of the `31` `unseen_domain.test` examples appear in `v2.train`). Performance of the standard `v2` checkpoint on examples that occurred in its training data must **never** be reported as an independent test result.

| Split Set | Split | Docs | Pairs | Domains | `NO_RELATION` | `1:1` | `1:N` | `N:1` | `M:N` | `UNKNOWN` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`relation_transformer_v2`** *(used by `models/relation_distilbert_v2/`)* | `train` | 105 | 434 | 38 | 117 | 22 | 106 | 109 | 72 | **8** |
| | `validation` | 22 | 72 | 18 | 11 | 19 | 17 | 8 | 8 | 9 |
| | `test` | 23 | 80 | 17 | 12 | 19 | 18 | 9 | 12 | 10 |
| **`relation_transformer_v2_unseen_domain`** *(used by `models/relation_distilbert_v2_unseen_eval/`)* | `train` | 109 | 419 | 32 | 102 | 38 | 103 | 93 | 67 | **16** |
| | `validation` | 19 | 78 | 16 | 22 | 11 | 16 | 15 | 10 | 4 |
| | `test` | 22 | 89 | 6 | 16 | 11 | 22 | 18 | 15 | 7 |

---

## 2. Lineage of All 31 Reviewed Examples

- **In `relation_transformer_v2_unseen_domain`:** **31 / 31 (`100%`)** are in `test` (`0` in `train`, `0` in `validation`). **None** of the 31 were used to train `models/relation_distilbert_v2_unseen_eval/`.
- **In `relation_transformer_v2`:** **19 / 31** are in `train`, **6 / 31** are in `validation`, and **6 / 31** are in `test`.
- **Source Files:** `Q01`–`Q08` (`8` pairs) come from `data/annotation/relations_50.jsonl` (`pilot_002`, `pilot_009`); `Q09`–`Q31` (`23` pairs) come from `data/annotation/relations_expansion_001.jsonl` (`rel_exp_001`–`rel_exp_019`).

| # | Pair ID | Source File | `doc_id` | `unseen_domain` Split | `v2` Split | Orig Label | Human Label | Orig OK? |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Q01 | `pilot_002_s0_ent_1_ent_3` | `relations_50.jsonl` | `pilot_002` | `test` | `train` | `NO_RELATION` | `NO_RELATION` | `YES` |
| Q02 | `pilot_002_s3_ent_4_ent_2` | `relations_50.jsonl` | `pilot_002` | `test` | `train` | `NO_RELATION` | `NO_RELATION` | `YES` |
| Q03 | `pilot_002_s3_ent_5_ent_2` | `relations_50.jsonl` | `pilot_002` | `test` | `train` | `N:1` | `UNKNOWN` | **`NO`** |
| Q04 | `pilot_009_s0_ent_1_ent_4` | `relations_50.jsonl` | `pilot_009` | `test` | `train` | `N:1` | `NO_RELATION` | **`NO`** |
| Q05 | `pilot_009_s0_ent_2_ent_3` | `relations_50.jsonl` | `pilot_009` | `test` | `train` | `N:1` | `UNKNOWN` | **`NO`** |
| Q06 | `pilot_009_s0_ent_2_ent_4` | `relations_50.jsonl` | `pilot_009` | `test` | `train` | `NO_RELATION` | `NO_RELATION` | `YES` |
| Q07 | `pilot_009_s0_ent_3_ent_4` | `relations_50.jsonl` | `pilot_009` | `test` | `train` | `NO_RELATION` | `NEEDS_ADJUDICATION` | `NEEDS_ADJUDICATION` |
| Q08 | `pilot_009_s2_ent_2_ent_5` | `relations_50.jsonl` | `pilot_009` | `test` | `train` | `M:N` | `1:N` | **`NO`** |
| Q09 | `rel_exp_001_s0_ent_1_ent_2` | `relations_expansion_001.jsonl` | `rel_exp_001` | `test` | `validation` | `1:1` | `1:1` | `YES` |
| Q10 | `rel_exp_001_s1_ent_3_ent_1` | `relations_expansion_001.jsonl` | `rel_exp_001` | `test` | `validation` | `NO_RELATION` | `NO_RELATION` | `YES` |
| Q11 | `rel_exp_002_s0_ent_1_ent_3` | `relations_expansion_001.jsonl` | `rel_exp_002` | `test` | `train` | `1:N` | `UNKNOWN` | **`NO`** |
| Q12 | `rel_exp_002_s0_ent_2_ent_3` | `relations_expansion_001.jsonl` | `rel_exp_002` | `test` | `train` | `1:N` | `UNKNOWN` | **`NO`** |
| Q13 | `rel_exp_002_s0_ent_3_ent_4` | `relations_expansion_001.jsonl` | `rel_exp_002` | `test` | `train` | `N:1` | `UNKNOWN` (`NEEDS_ADJUDICATION`) | `NEEDS_ADJUDICATION` |
| Q14 | `rel_exp_002_s1_ent_5_ent_1` | `relations_expansion_001.jsonl` | `rel_exp_002` | `test` | `train` | `1:N` | `1:N` (`NEEDS_ADJUDICATION`) | `NEEDS_ADJUDICATION` |
| Q15 | `rel_exp_002_s1_ent_5_ent_6` | `relations_expansion_001.jsonl` | `rel_exp_002` | `test` | `train` | `NO_RELATION` | `NO_RELATION` | `YES` |
| Q16 | `rel_exp_004_s0_ent_1_ent_2` | `relations_expansion_001.jsonl` | `rel_exp_004` | `test` | `train` | `N:1` | `N:1` | `YES` |
| Q17 | `rel_exp_004_s1_ent_3_ent_5` | `relations_expansion_001.jsonl` | `rel_exp_004` | `test` | `train` | `NO_RELATION` | `NO_RELATION` | `YES` |
| Q18 | `rel_exp_006_s2_ent_3_ent_5` | `relations_expansion_001.jsonl` | `rel_exp_006` | `test` | `validation` | `M:N` | `UNKNOWN` | **`NO`** |
| Q19 | `rel_exp_006_s2_ent_5_ent_6` | `relations_expansion_001.jsonl` | `rel_exp_006` | `test` | `validation` | `UNKNOWN` | `NEEDS_ADJUDICATION` | `NEEDS_ADJUDICATION` |
| Q20 | `rel_exp_007_s2_ent_5_ent_1` | `relations_expansion_001.jsonl` | `rel_exp_007` | `test` | `train` | `UNKNOWN` | `UNKNOWN` | `YES` |
| Q21 | `rel_exp_007_s2_ent_5_ent_6` | `relations_expansion_001.jsonl` | `rel_exp_007` | `test` | `train` | `NO_RELATION` | `NO_RELATION` | `YES` |
| Q22 | `rel_exp_008_s0_ent_1_ent_2` | `relations_expansion_001.jsonl` | `rel_exp_008` | `test` | `train` | `NO_RELATION` | `UNKNOWN` | **`NO`** |
| Q23 | `rel_exp_009_s2_ent_4_ent_5` | `relations_expansion_001.jsonl` | `rel_exp_009` | `test` | `validation` | `1:N` | `1:N` | `YES` |
| Q24 | `rel_exp_012_s0_ent_1_ent_2` | `relations_expansion_001.jsonl` | `rel_exp_012` | `test` | `train` | `M:N` | `M:N` | `YES` |
| Q25 | `rel_exp_014_s2_ent_4_ent_1` | `relations_expansion_001.jsonl` | `rel_exp_014` | `test` | `test` | `M:N` | `UNKNOWN` | **`NO`** |
| Q26 | `rel_exp_014_s2_ent_4_ent_5` | `relations_expansion_001.jsonl` | `rel_exp_014` | `test` | `test` | `1:N` | `NO_RELATION` | **`NO`** |
| Q27 | `rel_exp_014_s2_ent_1_ent_5` | `relations_expansion_001.jsonl` | `rel_exp_014` | `test` | `test` | `N:1` | `NEEDS_ADJUDICATION` | `NEEDS_ADJUDICATION` |
| Q28 | `rel_exp_018_s1_ent_3_ent_4` | `relations_expansion_001.jsonl` | `rel_exp_018` | `test` | `test` | `1:N` | `1:N` | `YES` |
| Q29 | `rel_exp_018_s2_ent_1_ent_5` | `relations_expansion_001.jsonl` | `rel_exp_018` | `test` | `test` | `UNKNOWN` | `UNKNOWN` | `YES` |
| Q30 | `rel_exp_018_s2_ent_3_ent_5` | `relations_expansion_001.jsonl` | `rel_exp_018` | `test` | `test` | `UNKNOWN` | `UNKNOWN` | `YES` |
| Q31 | `rel_exp_019_s1_ent_3_ent_4` | `relations_expansion_001.jsonl` | `rel_exp_019` | `test` | `validation` | `1:N` | `UNKNOWN` | **`NO`** |

---

## 3. The 11 Human-Review Disagreements Pending Annotation-Policy Adjudication

The `11` records below represent **human-review disagreements pending annotation-policy adjudication** (rather than automatically established annotation errors). In several cases, conventional domain modeling assumptions may justify the original cardinalities (for example, `prescription -> medication` as `M:N` or `appointment -> doctor` as `N:1`) even when the paragraph does not explicitly state both sides; final resolution depends on whether the project adopts strict text-groundedness vs. conventional domain-assumption rules.

All 11 records are in `unseen_domain.test` (`0` used to train `relation_distilbert_v2_unseen_eval`); **7** were used to train `relation_distilbert_v2` (`v2.train`), `2` were in `v2.validation`, and `2` were in `v2.test`.

| # | Pair ID | Original | Human | Source File (`doc_id`) | `unseen_domain` Split | `v2` Split (Trained `v2`?) |
| :---: | :--- | :---: | :---: | :--- | :---: | :---: |
| Q03 | `pilot_002_s3_ent_5_ent_2` | `N:1` | `UNKNOWN` | `relations_50.jsonl` (`pilot_002`) | `test` | `train` (**Yes**) |
| Q04 | `pilot_009_s0_ent_1_ent_4` | `N:1` | `NO_RELATION` | `relations_50.jsonl` (`pilot_009`) | `test` | `train` (**Yes**) |
| Q05 | `pilot_009_s0_ent_2_ent_3` | `N:1` | `UNKNOWN` | `relations_50.jsonl` (`pilot_009`) | `test` | `train` (**Yes**) |
| Q08 | `pilot_009_s2_ent_2_ent_5` | `M:N` | `1:N` | `relations_50.jsonl` (`pilot_009`) | `test` | `train` (**Yes**) |
| Q11 | `rel_exp_002_s0_ent_1_ent_3` | `1:N` | `UNKNOWN` | `relations_expansion_001.jsonl` (`rel_exp_002`) | `test` | `train` (**Yes**) |
| Q12 | `rel_exp_002_s0_ent_2_ent_3` | `1:N` | `UNKNOWN` | `relations_expansion_001.jsonl` (`rel_exp_002`) | `test` | `train` (**Yes**) |
| Q18 | `rel_exp_006_s2_ent_3_ent_5` | `M:N` | `UNKNOWN` | `relations_expansion_001.jsonl` (`rel_exp_006`) | `test` | `validation` (No) |
| Q22 | `rel_exp_008_s0_ent_1_ent_2` | `NO_RELATION` | `UNKNOWN` | `relations_expansion_001.jsonl` (`rel_exp_008`) | `test` | `train` (**Yes**) |
| Q25 | `rel_exp_014_s2_ent_4_ent_1` | `M:N` | `UNKNOWN` | `relations_expansion_001.jsonl` (`rel_exp_014`) | `test` | `test` (No) |
| Q26 | `rel_exp_014_s2_ent_4_ent_5` | `1:N` | `NO_RELATION` | `relations_expansion_001.jsonl` (`rel_exp_014`) | `test` | `test` (No) |
| Q31 | `rel_exp_019_s1_ent_3_ent_4` | `1:N` | `UNKNOWN` | `relations_expansion_001.jsonl` (`rel_exp_019`) | `test` | `validation` (No) |

---

## 4. Duplicate, Leakage & Class-Quality Findings

1. **Zero Document or Domain Leakage:**
   - Both `v2` and `unseen_domain` have **`0` overlapping `doc_id`s** across `train`, `validation`, and `test`.
   - `unseen_domain` has **`0` domain overlap** between `test` (`6` held-out domains) and `train`/`validation` (`32` seen domains).
2. **Zero Near-Duplicate Cross-Split Leakage:**
   - Max pairwise Jaccard token similarity across splits is **`0.4444`** in `v2` (`train:rel_exp_063` vs `validation:rel_exp_071`) and **`0.3750`** in `unseen_domain` (`train:rel_exp_066` vs `validation:rel_exp_065`).
3. **`UNKNOWN` & `NO_RELATION` Training-Set Quality (Open Data-Quality Concern):**
   - `UNKNOWN` is severely underrepresented in training (`8/434 = 1.8%` in `v2.train`; `16/419 = 3.8%` in `unseen_domain.train`).
   - Worse, **`15 / 16` (`93.8%`)** of `UNKNOWN` examples in `unseen_domain.train` occur in simple **2-entity sentences**, and only **`1 / 16`** occurs in a 3-entity sentence — directly correlating with `UNKNOWN` collapse in multi-entity sentences (`Q19, Q20, Q29, Q30`).
   - This `UNKNOWN` class imbalance and sentence-complexity skew is a **data-quality concern requiring further investigation and policy clarification**, rather than something that a two-stage model architecture can be assumed to solve automatically.
4. **Diagnostic Benchmark Status (`unseen_domain.test`):**
   - Although the `31` reviewed examples were **not** used to train `models/relation_distilbert_v2_unseen_eval/` and `unseen_domain.test` (`22` docs, `89` pairs across `6` held-out domains) has zero document, domain, or near-duplicate overlap with `unseen_domain.train`/`validation`, these `31` examples **have now been inspected and used to guide development decisions**.
   - Therefore, the existing 89-pair `unseen_domain.test` set should be treated as a **diagnostic benchmark** (useful for measuring progress on known failure modes after label adjudication), **not** as a completely untouched final benchmark. An independent, uninspected evaluation set will still be required for final validation.

---

## 5. Recommended Corrections & Next Experiment Plan

### Separated Corrections
- **Diagnostic Benchmark Corrections (`unseen_domain.test` only — never add to training):**
  1. Adjudicate the `11` human-review disagreements pending annotation-policy adjudication (`Q03, Q04, Q05, Q08, Q11, Q12, Q18, Q22, Q25, Q26, Q31`) and the `5` `NEEDS_ADJUDICATION` pairs (`Q07, Q13, Q14, Q19, Q27`) under a single documented policy, applying resulting fixes only to a diagnostic evaluation copy of `unseen_domain.test`.
- **Training-Data Investigation (`unseen_domain.train` & `validation` — 128 seen-domain docs):**
  1. Audit `unseen_domain.train` (`419` pairs) and `validation` (`78` pairs) under the finalized annotation policy (clarifying when `UNKNOWN` vs. conventional domain assumptions apply, and standardizing `through <medium>` and long-distance `NO_RELATION` pairs).
  2. Investigate and address `UNKNOWN` scarcity and its 2-entity sentence skew (`15/16` in `unseen_domain.train`) before retraining.
  3. Optionally evaluate adding the `53` `STRONG_EVIDENCE` Mendeley `NO_RELATION` pairs (reviewed in `mendeley_negatives_candidates_review.csv`) exclusively to a binary existence stage.

### Proposed Experiment: Two-Stage Architecture
- **Status:** **Proposed experiment only** (not yet an established improvement over single-stage v2).
- **Hypothesis to Test:** Decoupling **Stage 2A (Binary Existence: `RELATION` vs `NO_RELATION`)** from **Stage 2B (5-Class Cardinality: `1:1`, `1:N`, `N:1`, `M:N`, `UNKNOWN`)** may reduce intermediary `NO_RELATION` false positives and let Stage 2A leverage Mendeley binary data, while **data-quality investigation of `UNKNOWN` and annotation-policy adjudication** must happen first so Stage 2B is not evaluated on inconsistent labels.
- **Prerequisites Before Running:**
  1. Finalize annotation policy for the `11` disagreements and `5` `NEEDS_ADJUDICATION` rules (`through <medium>`, `"at a <location>"`, strict text vs. domain-assumption cardinalities).
  2. Freeze the adjudicated `unseen_domain.test` diagnostic benchmark (`89` pairs, `22` held-out docs).
  3. Audit `unseen_domain.train`/`validation` (`UNKNOWN` distribution & `NO_RELATION` consistency) so the comparison against single-stage v2 is controlled and reproducible.
