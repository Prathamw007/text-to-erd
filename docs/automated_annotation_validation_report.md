# Automated Annotation Validation Report

## 1. Overview

This report documents the automated, risk-based validation and Level 1 mechanical curation of the Text-to-ERD semantic datasets (`semantic_ner_v3` and `semantic_relation_v3`), auditing both the complete datasets and all `119` previously exported human-review worksheet records.

- **Reusable Validator:** [validate_semantic_annotations.py](file:///Users/pratham/Desktop/Projects/text-to-erd/scripts/validate_semantic_annotations.py)
- **Risk-Based Curator:** [curate_semantic_datasets.py](file:///Users/pratham/Desktop/Projects/text-to-erd/scripts/curate_semantic_datasets.py)
- **Curation & Exclusion Manifest:** [semantic_curation_manifest.json](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/semantic_curation_manifest.json)
- **Annotation Policy Source of Truth:** [manual_review_guidelines.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/manual_review_guidelines.md)

---

## 2. Dataset Scope & Totals

| Dataset | Split | Original Records | Curated Copy Records | Change |
|---|---|---:|---:|---|
| `semantic_ner_v3` | `train` | 77 | 77 | 1 mechanical offset fix (`sem3_tr_09`) |
| `semantic_ner_v3` | `validation` | 15 | 15 | Unchanged |
| `semantic_ner_v3` | `test` | 10 | 9 | 1 leaked doc quarantined (`sem_test_02`) |
| **NER Total** | | **102** | **101** (+1 quarantined) | Original untouched |
| `semantic_relation_v3` | `train` | 656 | 655 | 1 near-duplicate dropped (`sem3_tr_12_rel_1`) |
| `semantic_relation_v3` | `validation` | 98 | 98 | Unchanged |
| `semantic_relation_v3` | `test` | 43 | 39 | 4 pairs from `sem_test_02` quarantined |
| **Relation Total** | | **797** | **792** (+4 quarantined) | Original untouched |
| **Combined Total** | | **899** | **893** (+5 quarantined, 1 dropped) | Original datasets preserved verbatim |

---

## 3. Automated Validation Checks Executed (All 899 Records)

Every record across `semantic_ner_v3` (`102` docs) and `semantic_relation_v3` (`797` pairs) was validated against ten deterministic checks:

| # | Validation Check | Scope | Pre-Curation Findings | Post-Curation Findings | Decision Level |
|---|---|---|---:|---:|---|
| 1 | Array length & format consistency (`input_ids`, `offsets`, `bio_tags`, `labels`) | 102 NER docs | 0 | 0 | Level 1 |
| 2 | Invalid BIO tags / orphan `I-*` transitions / mid-word or overlapping spans | 102 NER docs | 0 | 0 | Level 1 |
| 3 | Software-context span-offset collision (`ner_software_context_offset_bug`) | 102 NER docs | **1** (`sem3_tr_09`) | **0** | Level 1 (Auto-fixed) |
| 4 | Missing/malformed `[E1]`/`[E2]` markers & invalid label ID↔string mapping | 797 Rel pairs | 0 | 0 | Level 1 |
| 5 | Positive relation endpoint missing from source NER `ENTITY` spans | 797 Rel pairs | **1** (`sem3_tr_09_rel_4`) | **0** | Level 1 (Auto-resolved by #3) |
| 6 | Contradictory bidirectional `1:N` within same document | 797 Rel pairs | **1** (`sem3_tr_10`) | 1 (held for sign-off) | Level 2 (Proposal) |
| 7 | Cardinality policy violations (Rules P1–P5 on `candidate_pending_human_review`) | 797 Rel pairs | **84** | 84 (held for sign-off) | Level 2 (Batch proposal) |
| 8 | NER leading-adjective modifier boundary inconsistency | 102 NER docs | **1** (`sem_fin_01`) | 1 (held for sign-off) | Level 2 (Proposal) |
| 9 | Orphan software-displayed `ATTR` spans without owning `ENTITY` | 102 NER docs | **3** (`sem_fit_03`, `sem_med_01`, `sem_val_03`) | 3 (held for review) | Level 3 (Human review) |
| 10 | Duplicate, near-duplicate & cross-split leakage (sentence + full-doc + Batch 001) | 899 records | **10** (see Section 5) | **6** (4 val-train template + 2 intentional Batch 002) | Level 1 / Level 2 |

- **Zero-leakage check against held-out `Batch 001` (`manual_review_batch_001.csv`):** **0 hits** (confirmed clean).
- **Validator accuracy against the `92`-row relation worksheet:** Flagged **84 / 84** policy-violating records with **0 false positives** and **0 false negatives**; the remaining `8 / 92` records are the `retain_existing` rows (`3` Batch 001-compliant plural-subject `M:N` + `5` Hospital-invariant mediated `NO_RELATION`).

---

## 4. Evidence for Every Level 1 Automatic Correction & Quarantine

Only provably deterministic mechanical defects and documented leakage were applied to the curated dataset copies (`data/processed/semantic_ner_v3_curated/` and `data/processed/semantic_relation_v3_curated/`). Original datasets were **not modified**.

### 4.1 Mechanical NER Span-Offset Fix (`sem3_tr_09`, train)
- **Root Cause:** In `sem3_tr_09` (*"A tech firm wants an internal task tracker. Teams contain multiple milestones and many tasks. Each task has a summary, priority, severity, and status, and is opened by one engineer..."*), the span locator matched `occ=1` of `"task"` inside `"internal task tracker"` (`char 30..34`, token index `7`) as `B-ENTITY`, leaving `"Each task"` (`char 99..103`, token index `20`) untagged as `O`.
- **Cross-Dataset Proof:** `sem3_tr_09_rel_4` (`Each [E1]task[/E1] ... is opened by one [E2]engineer[/E2]`) failed `rel_missing_ner_entity_ref` because `"task"` was not tagged `ENTITY` in that sentence.
- **Deterministic Diff Applied to Curated Copy:**
  - Token `7` (`char 30..34`, `"task"`): `B-ENTITY` (label `1`) → `O` (label `0`)
  - Token `20` (`char 99..103`, `"task"`): `O` (label `0`) → `B-ENTITY` (label `1`)
- **Post-Curation Verification:** Re-running `validate_semantic_annotations.py` on the curated copy reduced `ner_software_context_offset_bug` from `1 → 0` and `rel_missing_ner_entity_ref` from `1 → 0`.

### 4.2 Within-Train Near-Duplicate Removal (`sem3_tr_12_rel_1`, train)
- **Evidence:** `sem3_tr_12_rel_1` (*"Each [E1]commuter[/E1] holds exactly one [E2]NFC card[/E2], and each NFC card belongs to one commuter."*) is an unintentional near-duplicate (token Jaccard `0.643`–`0.714`) of legacy train record `rel_exp_063_s0_ent_1_ent_2` (*"Every [E1]commuter[/E1] holds one [E2]transit card[/E2], and each transit card belongs to one commuter."*).
- **Action Applied to Curated Copy:** Removed `sem3_tr_12_rel_1` from `semantic_relation_v3_curated/train.jsonl` and logged in `semantic_curation_manifest.json`. (The two intentional human-verified Batch 002 minimal contrastive pairs `MRB002-01/02` and `MRB002-15/16` were explicitly preserved.)

### 4.3 Held-Out Test Leakage Quarantine (`sem_test_02`, test)
- **Evidence:** `sem_test_02` (*"Each law firm employs many attorneys, and each attorney can handle multiple cases."*) directly overlaps legacy train `rel_exp_037_s0_ent_1_ent_2` (*"A law firm employs many attorneys, and each attorney practices at one law firm."*) in domain (`legal`), entities (`law firm` / `attorney`), and predicate clause (Jaccard `0.5833`).
- **Action Applied to Curated Copy:** Quarantined `sem_test_02` (1 NER doc + 4 relation pairs `sem_test_02_rel_1..4`) out of `test.jsonl` into `quarantined_test_leakage.jsonl` in both curated directories. All other 9 test docs (39 relation pairs) remain untouched in `test.jsonl`.

---

## 5. Duplicate & Leakage Audit Findings (Sentence & Full-Document Levels)

| Finding Type | Records Involved | Similarity | Status in Curated Copy |
|---|---|---:|---|
| **Test ↔ Train domain+clause leakage** | `sem_test_02` (`rel_3`, `rel_4`) vs legacy `rel_exp_037` | J = 0.5833 | **Quarantined** (`quarantined_test_leakage.jsonl`) |
| **Within-train near-duplicate** | `sem3_tr_12_rel_1` vs legacy `rel_exp_063` | J = 0.643–0.714 | **Dropped** from curated train copy |
| **Test ↔ Train template similarity** | `sem_test_04`, `sem3_test_09`, `sem_test_01`, `sem2_test_07`, `sem3_test_10` | J = 0.526–0.643 | **Preserved untouched** pending `DEC-06` governance choice |
| **Validation ↔ Train template similarity** | `rel_exp_071` vs `rel_exp_063` (`0.667`), `rel_exp_006` vs `sem3_tr_06_rel_5` (`0.692`), `rel_exp_065` vs `rel_exp_037` (`0.539`), `sem3_val_01_rel_3` vs `sem3_tr_06_rel_4` (`0.529`) | J = 0.529–0.692 | Documented (legacy/synthetic template reuse; not modified) |
| **Full-document NER overlap (test/val vs train)** | Checked all complete `raw_text` descriptions (`threshold >= 0.35`) | 0 hits ≥ 0.35 | Clean at full-document level |
| **Held-out Batch 001 overlap** | Checked all 797 relation pairs vs 30 Batch 001 descriptions | 0 hits ≥ 0.50 | Clean (zero leakage) |
| **Intentional Batch 002 contrasts** | `MRB002-01/02` (`0.750`), `MRB002-15/16` (`0.786`) | J = 0.750–0.786 | **Explicitly preserved** |

---

## 6. Safeguards Verified

- Original datasets (`semantic_ner_v3/`, `semantic_relation_v3/`) and existing annotation CSVs: **Unmodified**.
- Level 2 semantic policy violations (`84` relation + `1` NER) and Level 3 ambiguous items (`9` NER): **Not silently relabeled**.
- Unreviewed synthetic labels: **Never promoted to gold truth** (`candidate_pending_human_review` status preserved).
- Checkpoints, ONNX artifacts, production code, and tests: **Unmodified**.
- Model training, deployment, commits, and pushes: **Not performed**.
