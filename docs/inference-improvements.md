# Inference Improvements & Model 2 Diagnosis (`docs/inference-improvements.md`)

**Date:** 2026-12-05  
**Scope:** Task 1 (NER subword reconstruction), Task 2 (Model 2 diagnosis on validation split), Task 3 (dependency-based attribute ownership), Task 4 (regression testing), and before/after comparison across the 6 end-to-end cases.

---

## 1. Fixes Implemented in Inference (No Retraining Required)

### 1.1 NER WordPiece Subword Reconstruction (`_predict_ner_spans` in `src/inference/pipeline.py`)
- **Root Cause:** `_predict_ner_spans` previously iterated over raw token offsets without grouping by `enc.word_ids(batch_index=0)`. In DistilBERT NER training, only the first subword of a word carries a supervised BIO label (`##` continuation subwords are masked with `-100`). When Model 1 predicted `B-ENTITY` on both `sub` and `##scriber` in `"subscriber"`, `_predict_ner_spans` flushed at `B-` and emitted two separate entities (`sub` and `scriber`), which in turn caused Model 2 to invent a spurious `scriber.sub_id` FK.
- **Fix Implemented:** `_predict_ner_spans` now groups tokens by `word_id` first, taking the first subword's predicted BIO label and probability for each word and extending `end_char` across all subwords of that `word_id`. Continuation subwords can no longer start separate entity or attribute spans, and exact character offsets are preserved.
- **Result:** In Case 4 (Podcast Publishing), `"subscriber"` now reconstructs cleanly as a single entity `subscriber`, eliminating `sub`, `scriber`, and the spurious `scriber.sub_id` FK.

### 1.2 Dependency-Based Attribute Ownership (`_attach_attribute_by_dependency` in `src/inference/pipeline.py`)
- **Root Cause:** `_attach_attribute` previously relied solely on a 35-character proximity guard (`nearest_pos - pos < 35` without a comma), leaving attributes unattached in `"A X verb a Y with attr1, attr2"` and coordinated-predicate sentences (`"Each ride is assigned to one driver and records a pickup location, dropoff location, and fare"`).
- **Fix Implemented:** Added `_attach_attribute_by_dependency` using `spaCy` (`en_core_web_sm`) before falling back to the clause-level guard:
  1. **Noun-phrase PP attachment:** Walks noun coordination (`conj`, `appos`, `nmod`, `compound`, stopping before `VERB`/`AUX`) to `pobj` of `prep` (`with`, `of`, `for`, `having`). When the preposition's head is a `NOUN`/`PROPN` inside a single entity span (e.g., `"payment with an amount and payment method"`, `"readings with a timestamp, temperature, and humidity"`), attaches to that entity.
  2. **Coordinated verb subject resolution:** When an attribute's head is `dobj`/`attr`/`oprd`/`conj` of a verb, walks `conj` up the verb chain until a verb with an unambiguous `nsubj`/`nsubjpass` entity is found (e.g., `"ride"` for `"is assigned ... and records a pickup location, dropoff location, and fare"`).
  3. **Preserving genuine ambiguity:** Verb-attached `with`-PPs where both `nsubj` and `dobj` are entities (e.g., `"A driver registers a vehicle with a unique license plate, model, and year"` and `"A member joins a gym with a unique membership number and email"`) have identical syntactic trees and remain flagged as `AMBIGUOUS_ATTRIBUTE_OWNER` rather than being guessed by proximity.

---

## 2. Model 2 Diagnosis (Requires Data & Retraining)

Evaluated `models/relation_distilbert_smoke/best_model` directly on `data/processed/relation_transformer/validation.jsonl` (`46` pairs; `train.jsonl` has `216` pairs, `test.jsonl` has `40` pairs):

### 2.1 Verified Non-Issues (Not Broken)
- **Label Mapping:** `config.json` `id2label` (`{'0': 'NO_RELATION', '1': '1:1', '2': '1:N', '3': 'N:1', '4': 'M:N'}`) matches `REL_ID2LABEL` in `src/ml/relation_transformer/data_preparation.py` identically.
- **Entity Ordering:** `src/inference/pipeline.py` sorts within-sentence mentions by `start_char` (`[E1]` before `[E2]`), matching `format_marked_sentence` used during training.
- **Deterministic Schema Engine:** Correctly materializes `ExtractedFacts` without inventing FKs for `UNKNOWN` relationships.

### 2.2 Root Causes of Observed Model 2 Failures
1. **Small Dataset & Class Imbalance (`216` train pairs):**
   - Train counts: `NO_RELATION: 77`, `1:N: 61`, `N:1: 40`, `M:N: 31`, `1:1: 7`.
   - `M:N` has only `31` training pairs (`6` val, `2` test); `1:1` has `7` training pairs (`1` val, `2` test).
2. **Class Weighting Penalizing `NO_RELATION`:**
   - `training_summary.json` shows `capped_class_weights = [0.561, 5.0, 0.7082, 1.08, 1.3935]`, giving `NO_RELATION` the lowest weight (`0.561`).
   - Result on validation: `27/46` predictions are `1:N` (vs `17/46` ground truth), while only `4/13` `NO_RELATION` pairs are caught. Indirect pairs across associative entities (e.g., `Members ... book copies through loans` in val; `patient ... appointments with doctors` in Hospital; `listener ... playlists ... tracks` in Music Streaming) are misclassified as `1:N`.
3. **Flat Softmax Calibration (Why Lowering Thresholds Is Unsafe):**
   - Validation accuracy at best epoch (`5`) is `26/46 = 0.5652` (`val_loss = 1.241`), with average max probability `0.4027` on correct predictions and `0.3768` on wrong predictions.
   - Validation threshold sweep (`confidence >= T`):
     - `T=0.35`: `35/46` kept, `21` correct, `14` wrong (`precision = 0.600`)
     - `T=0.40`: `20/46` kept, `12` correct, `8` wrong (`precision = 0.600`)
     - `T=0.45`: `9/46` kept, `6` correct, `3` wrong (`precision = 0.667`)
     - `T=0.50`: `3/46` kept, `3` correct, `0` wrong (`precision = 1.000`)
   - Lowering `rel_confidence_threshold` below `0.45` would flood schemas with ~40% incorrect relationships. Keeping `0.45` preserves safety until Model 2 is retrained.
4. **Direction Inversion (`N:1` → `1:N`):**
   - Validation errors show `N:1` pairs (e.g., `[E1]Researchers[/E1] in a [E2]research group[/E2]`, `[E1]Buy orders[/E1] ... through [E2]brokers[/E2]`) predicted as `1:N`, matching the `member joins a gym` (`1:N` instead of `N:1`) inversion in Case 5.

### 2.3 Separation of Inference Fixes vs. Retraining Fixes

| Issue | Fixable in Inference? | Required Action |
| :--- | :--- | :--- |
| `"subscriber"` split into `sub` + `scriber` | **Yes (Implemented)** | Group WordPiece subwords by `word_id` in `_predict_ner_spans`. |
| Unattached attributes in coordinated / NP-PP clauses | **Yes (Implemented)** | Dependency-based attachment in `_attach_attribute_by_dependency` (preserving genuine verb-PP ambiguity). |
| `doctor.patient_id`, `track.listener_id` (`NO_RELATION` FPs) | **Retraining** | Expand human-verified dataset with associative-entity `NO_RELATION` negatives; do not under-weight `NO_RELATION`. |
| `0/3` `M:N` junction tables (`card_conf < 0.45`) | **Retraining** | Add balanced `M:N` training examples + calibrate probabilities (temperature scaling on validation). |
| `member -> gym` direction inversion (`1:N` vs `N:1`) | **Retraining** | Add diverse `N:1` passive/active patterns (`X belongs to Y`, `X joins Y`). |

---

## 3. Before / After Verification Summary

- **Pytest Suite:** `.venv/bin/pytest -v` → **30 passed, 0 skipped** (including 4 new regression tests in `tests/test_inference_and_api.py`).
- **6 End-to-End Cases + SQLite (`PRAGMA foreign_keys = ON;`):** **6/6 SQLite PASS**

| Case | Attributes Attached (Before → After) | Notable Change |
| :--- | :--- | :--- |
| **Hospital (Sample)** | `5/5 → 5/5` | Unchanged (`doctor.patient_id` remains a Model 2 `NO_RELATION` FP requiring retraining). |
| **1. Ride-Sharing** | `0/8 → 5/8` | `pickup location`, `dropoff location`, `fare` → `rides`; `amount`, `payment method` → `payment`; verb-PP (`vehicle` vs `driver`) safely unresolved. |
| **2. Music Streaming** | `4/5 → 5/5` | `playlist name` now attached to `playlists`. |
| **3. Smart Greenhouse** | `4/7 → 7/7` | `timestamp`, `temperature`, `humidity` now attached to `readings`. |
| **4. Podcast Publishing** | `6/6 → 6/6` | Eliminated `sub`/`scriber` split and bogus `scriber.sub_id` FK; `publish date` attached to `episodes`. |
| **5. Fitness Gym** | `4/6 → 4/6` | Genuine verb-PP ambiguity (`membership number`, `email`) safely preserved. |
