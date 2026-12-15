# Reduced Human Review Report

## 1. Workload Reduction Summary

By separating deterministic mechanical validation (Level 1), batchable policy violations (Level 2), and genuine semantic ambiguity (Level 3), human annotation workload was reduced from **119 individual records** across three worksheets to **10 structured decisions** in one consolidated worksheet — a **91.6% reduction in review items** with zero silent semantic relabeling.

- **Consolidated Reduced Worksheet:** [reduced_human_review_worksheet.csv](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/reduced_human_review_worksheet.csv)
- **Full Traceability Manifest:** [semantic_curation_manifest.json](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/semantic_curation_manifest.json)
- **Original Worksheets (Preserved Unmodified):**
  - [semantic_relation_review_worksheet.csv](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/semantic_relation_review_worksheet.csv) (92 rows)
  - [semantic_ner_review_worksheet.csv](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/semantic_ner_review_worksheet.csv) (18 rows)
  - [semantic_leakage_review_worksheet.csv](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/semantic_leakage_review_worksheet.csv) (9 rows)

---

## 2. Classification of All 119 Original Worksheet Records

| Classification | Decision Level | Original Records Covered | Human Decisions Required | Resolution |
|---|---|---:|---:|---|
| **A. Deterministic mechanical bug** (`SNR-001` `sem3_tr_09`) | Level 1 (Auto) | 1 | **0** | Auto-fixed in curated copy + verified (`0` remaining offset/ref errors) |
| **D. Exact/near-duplicate within train** (`SLK-002` / `SNR-013` `sem3_tr_12_rel_1`) | Level 1 (Auto) | 2 (1 rel + 1 NER cross-ref) | **0** | `sem3_tr_12_rel_1` dropped from curated train copy; logged in manifest |
| **Policy-compliant controls** (`8` `retain_existing` relation rows + `2` Batch 002 contrasts `SLK-008/009`) | Verified Clean | 10 | **0** | Verified compliant with Batch 001 precedents & Hospital demo invariant |
| **B. High-confidence cardinality policy violations** (Rules P1–P5 + `sem3_tr_10` contradiction) | Level 2 (Batch) | 84 | **4** (`DEC-01`..`DEC-04`) | Grouped by rule so 1 decision resolves each batch |
| **B. High-confidence NER modifier convention** (`SNR-005` `sem_fin_01`) | Level 2 (Proposal) | 1 | **1** (`DEC-05`) | Single approve/keep decision |
| **D. Test-set leakage & template-similarity governance** (`SLK-001`, `SLK-003..007`, `SNR-012`, `SNR-014..018`) | Level 2 (Governance) | 12 (6 leakage + 6 NER cross-refs) | **1** (`DEC-06`) | `sem_test_02` already quarantined in curated copy; 1 choice on freezing vs paraphrasing 5 template-similar test docs |
| **C. Genuine semantic NER ambiguity** (orphan UI attrs, compound alias, action-prose `O` vs `ATTR`/`ENTITY`) | Level 3 (Human) | 9 | **4** (`DEC-07`..`DEC-10`) | Grouped by semantic pattern |
| **Total** | | **119** | **10** | **100% of 119 records accounted for** |

---

## 3. Exact 10 Human Decisions Required

### Level 2 — Batchable High-Confidence Policy Approvals (6 decisions)

| Decision ID | Records | Policy / Issue | Specific Decision Required |
|---|---:|---|---|
| **`DEC-01`** | 21 | One-sided `N:1` (`Each/Every A -> one B`, omits `B -> A`; mirrors `MRB001-17`/`MRB002-03`/`MRB002-21 = UNKNOWN`) | `APPROVE_BATCH_UNKNOWN` / `REJECT` / `PARTIAL` |
| **`DEC-02`** | 13 | Bare plurals (`5`), `maintain <plural> for multiple <plural>` (`6`), bare-plural `1:N` (`1`), conditional single-event (`1`) | `APPROVE_BATCH_UNKNOWN` / `REJECT` / `PARTIAL` |
| **`DEC-03`** | 22 | One-sided `1:N` where inverse is unbounded, plausibly M:N, cross-sentence, or contradictory (`sem3_tr_10` recital↔musician) | `APPROVE_BATCH_UNKNOWN` / `REJECT` / `PARTIAL` |
| **`DEC-04`** | 28 | One-sided `1:N` with drafted explicit two-sided rewrites (25 train, 2 val, 1 test) | `CHOOSE_OPTION_A_REWRITE_1N` / `CHOOSE_OPTION_B_RELABEL_UNKNOWN` / `HYBRID` |
| **`DEC-05`** | 1 | `sem_fin_01`: strip leading adjective `financial` from `financial platforms` to match all other docs | `APPROVE_STRIP_MODIFIER` / `KEEP_EXISTING` |
| **`DEC-06`** | 6 docs | Confirm `sem_test_02` quarantine + decide whether to freeze or paraphrase 5 template-similar test docs (`sem_test_04`, `sem3_test_09`, `sem_test_01`, `sem2_test_07`, `sem3_test_10`) | `OPTION_A_KEEP_QUARANTINE_AND_FREEZE_5_TEST` / `OPTION_B_QUARANTINE_AND_PARAPHRASE_5_TEST` |

### Level 3 — Genuine Semantic Judgment Decisions (4 decisions)

| Decision ID | Records | Semantic Uncertainty | Specific Decision Required |
|---|---:|---|---|
| **`DEC-07`** | 3 | Orphan software-displayed `ATTR`s (`sem_fit_03`, `sem_med_01`, `sem_val_03`: `workout duration`, `calorie target`, `video resolution`, `bitrate`, `daily output`) | `OPTION_A_TAG_ORPHAN_ATTRS_AS_O` / `OPTION_B_REWRITE_WITH_OWNING_ENTITY` |
| **`DEC-08`** | 1 | `sem2_tr_09`: `campaign listings` tagged `ENTITY` alongside `campaigns` | `OPTION_A_KEEP_COMPOUND_ENTITY` / `OPTION_B_TAG_CAMPAIGN_ONLY` |
| **`DEC-09`** | 3 | Action-prose `O` vs `ATTR`: `delivery status` (`sem_log_01`), `product pricing` (`sem_ret_01`), `availability` (`sem_res_01`) | `OPTION_A_KEEP_AS_O` / `OPTION_B_TAG_AS_ATTR` / `PARTIAL` |
| **`DEC-10`** | 2 | Action-prose `O` vs `ENTITY`: `class schedules` (`sem_fit_01`), `case notes` (`sem_ins_01`) | `OPTION_A_KEEP_AS_O` / `OPTION_B_TAG_AS_ENTITY` / `PARTIAL` |

---

## 4. Final Resolution & Approved Annotation Principle

All **10 decisions (`DEC-01` through `DEC-10`)** have been approved and applied to the curated dataset copies (`data/processed/semantic_ner_v3_curated/` and `data/processed/semantic_relation_v3_curated/`) via [apply_approved_curation_decisions.py](file:///Users/pratham/Desktop/Projects/text-to-erd/scripts/apply_approved_curation_decisions.py), with full per-record audit trail in [semantic_curation_manifest.json](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/semantic_curation_manifest.json).

- **`DEC-01`..`DEC-04`:** `81` active curated relation rows relabeled to `UNKNOWN` without rewriting original text (`3` additional rows from `sem_test_02` remain quarantined per `DEC-06`).
- **`DEC-05`, `DEC-08`, `DEC-09`, `DEC-10`:** `7` curated NER docs updated; `2` corresponding relation marker boundaries (`sem_fin_01_rel_1` → `[E2]platforms[/E2]`, `sem2_tr_09_rel_5` → `[E2]campaign[/E2]`) aligned and re-tokenized.
- **`DEC-06`:** `sem_test_02` remains quarantined (`quarantined_test_leakage.jsonl`); the 5 template-similar test docs remain frozen verbatim with a documented template-similarity caveat.
- **`DEC-07` (Approved Option C — Retain all 5 `ATTR` spans unchanged in `sem_fit_03`, `sem_med_01`, `sem_val_03`):**
  > *"NER ATTR classification identifies genuine domain properties independently of syntactic ownership. Attribute-to-entity ownership is handled downstream by the inference pipeline."*

