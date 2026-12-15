# Semantic Dataset Audit (Model 1 & Model 2)

**Date:** 2026-12-12  
**Branch:** `feature/frontend-redesign`

---

## 1. Audited Artifacts

1. **Model 1 NER dataset:** `data/processed/ner/` (`train.jsonl`, `validation.jsonl`, `test.jsonl`)
2. **Model 2 Relation v2 dataset:** `data/processed/relation_transformer_v2/` (`train.jsonl`, `validation.jsonl`, `test.jsonl`)
3. **Model 2 Relation v3 clean dataset:** `data/processed/relation_transformer_v3_clean/` (`train.jsonl`, `validation.jsonl`, `test.jsonl`)
4. **Existing checkpoints:**
   - `models/ner_distilbert_smoke/best_model`
   - `models/relation_distilbert_v2/best_model`
   - `models/relation_distilbert_v3_cand_c/best_model`

---

## 2. Dataset Sizes, Splits, and Leakage Checks

### 2.1 Model 1 (`data/processed/ner/`)
| Split | Document Count |
|---|---:|
| `train` | 35 |
| `validation` | 8 |
| `test` | 7 |
| **Total** | **50** |

- **Exact text overlap across splits:** `0` documents.
- **Provenance & Validation Gap:** `models/ner_distilbert_smoke/best_model` is explicitly a smoke-test checkpoint trained on only 35 synthetic documents. There is no human-reviewed held-out benchmark for Model 1 comparable to Model 2's Batch 001.

### 2.2 Model 2 (`relation_transformer_v2` & `relation_transformer_v3_clean`)
Label ID mapping: `0=NO_RELATION`, `1=1:1`, `2=1:N`, `3=N:1`, `4=M:N`, `5=UNKNOWN`.

| Split | `v2` Count | `v2` Label Distribution (`0..5`) | `v3_clean` Count | `v3_clean` Label Distribution (`0..5`) |
|---|---:|---|---:|---|
| `train` | 434 | `0:117, 1:22, 2:106, 3:109, 4:72, 5:8` | 464 | `0:120, 1:25, 2:111, 3:113, 4:41, 5:54` |
| `validation` | 72 | `0:11, 1:19, 2:17, 3:8, 4:8, 5:9` | 72 | `0:11, 1:19, 2:17, 3:8, 4:8, 5:9` |
| `test` | 80 | `0:12, 1:19, 2:18, 3:9, 4:12, 5:10` | 80 | `0:12, 1:19, 2:18, 3:9, 4:12, 5:10` |

- **Exact text overlap across `v2` splits:** `0` pairs.

---

## 3. Semantic Coverage Audit (Why Existing Models Fail on Requirement Prose)

### 3.1 Model 1 Token-Tag Coverage in `data/processed/ner/` (All 50 Docs)
Inspection of context words, software/system nouns, modifiers, and transactional nouns across all 50 documents showed:
- **Completely absent (`0` occurrences):** `system`, `platform`, `website`, `portal`, `software`, `bookstore`, `inventory`, `history`.
- **Observed tags for key words:**
  - `online`: `B-ENTITY` (3), `O` (1) -> biased toward tagging `online` as an entity!
  - `digital`: `B-ENTITY` (4) -> biased toward tagging adjectival modifier `digital` as `ENTITY`!
  - `company`: `B-ENTITY` (1), `I-ENTITY` (1) -> zero negative (`O`) examples where a company is merely requesting software.
  - `application`: `I-ENTITY` (1) -> zero `O` examples as software container.
  - `hospital`: `B-ENTITY` (1) -> zero `O` examples as contextual setting.
  - `order` / `orders`: `B-ENTITY` (6), `I-ENTITY` (6), `B-ATTR` (2), `O` (1).
  - `payment`: `B-ENTITY` (1), `B-ATTR` (1).

**Key Finding:** Model 1 has literally never seen `system`, `platform`, `website`, `portal`, or `software` in training, and whenever it saw `online` or `digital` they were mostly tagged `B-ENTITY`. Consequently, Model 1 treats system-requirements prose nouns and adjectives as database tables.

### 3.2 Model 2 Coverage in `data/processed/relation_transformer_v2/train.jsonl`
- **Zero training pairs (`0` occurrences)** containing `system`, `platform`, `application`, `bookstore`, `wants to`, or `should allow`.
- Because Model 2 was trained solely on canonical entity-entity sentences without negative (`NO_RELATION`) pairs bridging a contextual requester (`company`/`system`/`platform`) to a domain entity (`user`/`book`/`author`), it assigns directional cardinalities like `1:N` to `"company wants to develop an bookstore"` and `"system should also allow authors"`.

---

## 4. Requirements for Targeted Semantic Dataset Construction

To train genuinely stronger semantic candidate models (`ner_distilbert_semantic_v1` and `relation_distilbert_semantic_v1`), a new dataset must provide **contrastive positive and negative examples** across seven semantic boundaries:
1. **Entity vs. Contextual Actor:** requester (`A firm wants to build...`) vs. managed table (`Each client company tracks...`).
2. **Entity vs. Application Context:** container (`The platform enables...`) vs. tracked domain table (`An administrator monitors multiple hosted platforms...`).
3. **Entity vs. Modifier:** modifier (`online clinic`, `digital catalog`) vs. head entity (`Clinic`, `Catalog`).
4. **Entity vs. Action/Process/Transactional Object:** verb/activity (`browsing products`) vs. stored entity (`place bookings`, `process invoices`, `submit claims`).
5. **Entity vs. Attribute:** scalar/composite attribute (`tax code`, `unit cost`) vs. independent domain entity.
6. **Meta-Requirement Relations (`NO_RELATION`):** pairs where one span is a contextual software/requester phrase (`wants to launch`, `allows subscribers to`) -> `NO_RELATION`, contrasted against genuine domain relations.
7. **Held-out Discipline:** Keep the motivating bookstore paragraph and Tests A–D completely excluded from training/validation, split strictly by scenario group, and tag generated rows with provenance `"candidate_pending_human_review"`.
