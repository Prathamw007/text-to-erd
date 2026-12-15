# P2.1 — Factored Relation Dataset Audit Report (`relation_factored_v1`)

**Source Dataset (read-only):** `data/processed/semantic_relation_wave3_contrastive`  
**Targets:** `exist` (`NO`, `YES`), `dir_12` (`ONE`, `MANY`, `UNKNOWN`), `dir_21` (`ONE`, `MANY`, `UNKNOWN`), with directional loss masked (`-100`) whenever `exist == NO`.

## 1. Original vs. Retained vs. Excluded Row Counts

| Split | Original | Retained | Excluded | Retention Rate |
|---|---:|---:|---:|---:|
| `train` | 679 | 455 | 224 | 67.0% |
| `validation` | 98 | 76 | 22 | 77.6% |
| `test` | 39 | 39 | 0 | 100.0% |
| `contrastive_val_probe` | 4 | 4 | 0 | 100.0% |

## 2. Target Class Distributions

| Split | Count | `exist` (NO / YES) | `dir_12` on YES (ONE / MANY / UNK) | `dir_21` on YES (ONE / MANY / UNK) |
|---|---:|---|---|---|
| `train_base` | 455 | 190 / 265 | 44 / 111 / 110 | 42 / 66 / 157 |
| `train_augmented_full` | 1264 | 380 / 884 | 149 / 291 / 444 | 149 / 291 / 444 |
| `validation` | 76 | 20 / 56 | 17 / 22 / 17 | 26 / 7 / 23 |
| `test` | 39 | 15 / 24 | 5 / 9 / 10 | 3 / 2 / 19 |
| `contrastive_val_probe` | 4 | 0 / 4 | 0 / 3 / 1 | 0 / 3 / 1 |

## 3. Provenance Distribution (Retained Base Splits)

- `train_base`: `{'human_approved_contrastive_wave3': 24, 'human_verified': 30, 'synthetic_contrastive_semantic': 190, 'synthetic_draft': 211}`
- `validation`: `{'synthetic_contrastive_semantic': 26, 'synthetic_draft': 50}`
- `test`: `{'synthetic_contrastive_semantic': 39}`
- `contrastive_val_probe`: `{'human_approved_contrastive_wave3': 4}`

## 4. Exclusion Categories & Reasons (Zero Silent Relabeling)

| Split :: Exclusion Reason | Count |
|---|---:|
| `train::bare_plural_or_unquantified_overclaim_as_1:1` | 4 |
| `train::bare_plural_or_unquantified_overclaim_as_1:N` | 72 |
| `train::bare_plural_or_unquantified_overclaim_as_M:N` | 10 |
| `train::bare_plural_or_unquantified_overclaim_as_N:1` | 82 |
| `train::one_sided_evidence_overclaim_as_1:1` | 2 |
| `train::one_sided_evidence_overclaim_as_1:N` | 24 |
| `train::one_sided_evidence_overclaim_as_M:N` | 5 |
| `train::one_sided_evidence_overclaim_as_N:1` | 25 |
| `validation::bare_plural_or_unquantified_overclaim_as_1:1` | 3 |
| `validation::bare_plural_or_unquantified_overclaim_as_1:N` | 6 |
| `validation::bare_plural_or_unquantified_overclaim_as_M:N` | 2 |
| `validation::bare_plural_or_unquantified_overclaim_as_N:1` | 5 |
| `validation::one_sided_evidence_overclaim_as_1:N` | 2 |
| `validation::one_sided_evidence_overclaim_as_M:N` | 1 |
| `validation::one_sided_evidence_overclaim_as_N:1` | 3 |

## 5. Train-Only Augmentation Summary

- Base retained train rows: **455**
- Conservative reciprocal clause-split rows: **+177**
- `E1 ↔ E2` marker swaps on base rows: **+455**
- `E1 ↔ E2` marker swaps on clause-split rows: **+177**
- Exact duplicate `marked_text` (identical target) deduplicated: **-0**
- **Final augmented `train.jsonl` total: 1264** (`validation`, `test`, `contrastive_val_probe` strictly unaugmented).

## 6. Leakage & Consistency Audit

- `all_checks_passed`: **True**
- Document overlap (`train∩val`, `train∩test`, `train∩probe`, `val∩test`): `{'train_val': 0, 'train_test': 0, 'train_probe': 0, 'val_test': 0}`
- Exact sentence overlap (`val`, `test`, `probe`, `Batch 001`, `Bench-Gen v1`): `{'train_val': 0, 'train_test': 0, 'train_probe': 0, 'train_batch001': 0, 'train_bench_gen_v1': 0}`
- Max 3-gram Jaccard vs. `Bench-Gen v1`: `0.2143` (`BG-32`)
- Eval split augmented rows: `0`
- Train duplicate `marked_text` label conflicts: `0`

## 7. Representative Transformed Examples

| Pair ID | Original | Factored `(exist, dir_12, dir_21)` | Rule / Aug | Marked Text |
|---|---|---|---|---|
| `rel_exp_034_s1_ent_3_ent_4` | `UNKNOWN` | `(YES, UNKNOWN, UNKNOWN)` | `unknown_bare_or_unquantified` | [E1]Analysts[/E1] investigate [E2]incidents[/E2] across endpoints. |
| `rel_exp_034_s1_ent_3_ent_5` | `NO_RELATION` | `(NO, UNKNOWN, UNKNOWN)` | `no_relation_direct` | [E1]Analysts[/E1] investigate incidents across [E2]endpoints[/E2]. |
| `rel_exp_087_s0_ent_1_ent_2` | `1:1` | `(YES, ONE, ONE)` | `reciprocal_evidence_verified` | Every [E1]athlete[/E1] wears one [E2]registered jersey[/E2], and each registered jersey belongs to one athlete. |
| `MRB002-01` | `UNKNOWN` | `(YES, UNKNOWN, MANY)` | `human_verified_unknown_adjudicated` | [E1]Mentors[/E1] advise [E2]apprentices[/E2], and each apprentice can work with multiple mentors. |
| `MRB002-02` | `M:N` | `(YES, MANY, MANY)` | `human_verified_reciprocal_exact` | Each [E1]mentor[/E1] advises multiple [E2]apprentices[/E2], and each apprentice can work with multiple mentors. |
| `sem_log_02_rel_1` | `UNKNOWN` | `(YES, MANY, UNKNOWN)` | `unknown_one_sided_quantified` | A [E1]shipping firm[/E1] operates multiple [E2]warehouses[/E2]. |
| `rel_exp_087_s0_ent_1_ent_2__clause0` | `1:1` | `(YES, ONE, UNKNOWN)` | `clause_split` | Every [E1]athlete[/E1] wears one [E2]registered jersey[/E2]. |
| `rel_exp_034_s1_ent_3_ent_4__swap` | `UNKNOWN` | `(YES, UNKNOWN, UNKNOWN)` | `entity_marker_swap` | [E2]Analysts[/E2] investigate [E1]incidents[/E1] across endpoints. |
| `rel_exp_087_s0_ent_1_ent_2__clause0__swap` | `1:1` | `(YES, UNKNOWN, ONE)` | `clause_split+entity_marker_swap` | Every [E2]athlete[/E2] wears one [E1]registered jersey[/E1]. |
