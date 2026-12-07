# Model 2 Human Review & Error Analysis (`docs/model2_human_review_analysis.md`)

**Date:** 2026-12-07  
**Scope:** Consolidated human review (Q1–Q31) of all `31` misclassified pairs from `models/relation_distilbert_v2_unseen_eval/best_model` on the 6 held-out domains (`hospital`, `ride_sharing`, `music_streaming`, `smart_agriculture`, `podcast_publishing`, `fitness_gym`).  
**Updated Artifacts:** [`data/annotation/relation_human_review.csv`](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/relation_human_review.csv) and [`docs/relation-human-review.md`](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/relation-human-review.md).

> [!IMPORTANT]
> No models were retrained, no checkpoints or inference code were modified, and no original training JSONL files were overwritten.

---

## 1. Executive Summary

- **Total Reviewed:** `31` (`VERIFIED`: **26**, `NEEDS_ADJUDICATION`: **5**, `NOT_REVIEWED`: **0**)
- **Original Annotation Correctness:** `YES`: **15** (`48.4%`), `NO`: **11** (`35.5%`), `NEEDS_ADJUDICATION`: **5** (`16.1%`)
- **Model Prediction Correctness (against Human Decision):** `YES`: **3** (`Q4`, `Q8`, `Q26` — where the model was right and the original annotation was wrong), `NO`: **23**, `NEEDS_ADJUDICATION`: **5**
- **Key Finding:** **42.3% (`11/26`)** of the verified cases had **unsupported or incorrect original ground-truth labels** (primarily over-guessed cardinalities instead of `UNKNOWN`, plus 2 unsupported direct links and 1 world-knowledge assumption). The remaining genuine model failures concentrate in intermediary-entity `NO_RELATION` false positives, two-clause `1:N`/`M:N` confusion, and `UNKNOWN` collapse in multi-entity sentences.

---

## 2. All 31 Review Outcomes (`E1 -> E2` Direction Preserved)

| # | Pair ID | Entity Pair (`E1 -> E2`) | Original Label | Human Decision (`Rel`, `Card`) | Status | Model Pred | Orig OK? | Model OK? |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Q1 | `pilot_002_s0_ent_1_ent_3` | `hospital -> medical department` | `NO_RELATION` | NO, `NO_RELATION` | `VERIFIED` | `1:N` | `YES` | `NO` |
| Q2 | `pilot_002_s3_ent_4_ent_2` | `patient -> doctor` | `NO_RELATION` | NO, `NO_RELATION` | `VERIFIED` | `1:N` | `YES` | `NO` |
| Q3 | `pilot_002_s3_ent_5_ent_2` | `appointment -> doctor` | `N:1` | YES, `UNKNOWN` | `VERIFIED` | `1:N` | `NO` | `NO` |
| Q4 | `pilot_009_s0_ent_1_ent_4` | `pharmacist -> clinic` | `N:1` | NO, `NO_RELATION` | `VERIFIED` | `NO_RELATION` | `NO` | `YES` |
| Q5 | `pilot_009_s0_ent_2_ent_3` | `prescription -> patient` | `N:1` | YES, `UNKNOWN` | `VERIFIED` | `1:N` | `NO` | `NO` |
| Q6 | `pilot_009_s0_ent_2_ent_4` | `prescription -> clinic` | `NO_RELATION` | NO, `NO_RELATION` | `VERIFIED` | `N:1` | `YES` | `NO` |
| Q7 | `pilot_009_s0_ent_3_ent_4` | `patient -> clinic` | `NO_RELATION` | NEEDS_ADJUDICATION, `NEEDS_ADJUDICATION` | `NEEDS_ADJUDICATION` | `N:1` | `NEEDS_ADJUDICATION` | `NEEDS_ADJUDICATION` |
| Q8 | `pilot_009_s2_ent_2_ent_5` | `prescription -> medication` | `M:N` | YES, `1:N` | `VERIFIED` | `1:N` | `NO` | `YES` |
| Q9 | `rel_exp_001_s0_ent_1_ent_2` | `driver -> vehicle` | `1:1` | YES, `1:1` | `VERIFIED` | `1:N` | `YES` | `NO` |
| Q10 | `rel_exp_001_s1_ent_3_ent_1` | `passenger -> driver` | `NO_RELATION` | NO, `NO_RELATION` | `VERIFIED` | `1:N` | `YES` | `NO` |
| Q11 | `rel_exp_002_s0_ent_1_ent_3` | `driver -> support_ticket` | `1:N` | YES, `UNKNOWN` | `VERIFIED` | `NO_RELATION` | `NO` | `NO` |
| Q12 | `rel_exp_002_s0_ent_2_ent_3` | `passenger -> support_ticket` | `1:N` | YES, `UNKNOWN` | `VERIFIED` | `M:N` | `NO` | `NO` |
| Q13 | `rel_exp_002_s0_ent_3_ent_4` | `support_ticket -> dispatcher` | `N:1` | YES, `UNKNOWN` | `NEEDS_ADJUDICATION` | `NO_RELATION` | `NEEDS_ADJUDICATION` | `NEEDS_ADJUDICATION` |
| Q14 | `rel_exp_002_s1_ent_5_ent_1` | `fleet_manager -> driver` | `1:N` | YES, `1:N` | `NEEDS_ADJUDICATION` | `M:N` | `NEEDS_ADJUDICATION` | `NEEDS_ADJUDICATION` |
| Q15 | `rel_exp_002_s1_ent_5_ent_6` | `fleet_manager -> fleet_zone` | `NO_RELATION` | NO, `NO_RELATION` | `VERIFIED` | `N:1` | `YES` | `NO` |
| Q16 | `rel_exp_004_s0_ent_1_ent_2` | `trip -> promo_code` | `N:1` | YES, `N:1` | `VERIFIED` | `1:1` | `YES` | `NO` |
| Q17 | `rel_exp_004_s1_ent_3_ent_5` | `city_hub -> scooter` | `NO_RELATION` | NO, `NO_RELATION` | `VERIFIED` | `1:N` | `YES` | `NO` |
| Q18 | `rel_exp_006_s2_ent_3_ent_5` | `listener -> track` | `M:N` | YES, `UNKNOWN` | `VERIFIED` | `1:N` | `NO` | `NO` |
| Q19 | `rel_exp_006_s2_ent_5_ent_6` | `track -> smart_speaker` | `UNKNOWN` | NEEDS_ADJUDICATION, `NEEDS_ADJUDICATION` | `NEEDS_ADJUDICATION` | `M:N` | `NEEDS_ADJUDICATION` | `NEEDS_ADJUDICATION` |
| Q20 | `rel_exp_007_s2_ent_5_ent_1` | `curator -> track` | `UNKNOWN` | YES, `UNKNOWN` | `VERIFIED` | `1:N` | `YES` | `NO` |
| Q21 | `rel_exp_007_s2_ent_5_ent_6` | `curator -> mood` | `NO_RELATION` | NO, `NO_RELATION` | `VERIFIED` | `M:N` | `YES` | `NO` |
| Q22 | `rel_exp_008_s0_ent_1_ent_2` | `producer -> sound_engineer` | `NO_RELATION` | YES, `UNKNOWN` | `VERIFIED` | `M:N` | `NO` | `NO` |
| Q23 | `rel_exp_009_s2_ent_4_ent_5` | `sensor -> telemetry_reading` | `1:N` | YES, `1:N` | `VERIFIED` | `M:N` | `YES` | `NO` |
| Q24 | `rel_exp_012_s0_ent_1_ent_2` | `greenhouse -> crop_variety` | `M:N` | YES, `M:N` | `VERIFIED` | `1:N` | `YES` | `NO` |
| Q25 | `rel_exp_014_s2_ent_4_ent_1` | `sponsor -> episode` | `M:N` | YES, `UNKNOWN` | `VERIFIED` | `1:N` | `NO` | `NO` |
| Q26 | `rel_exp_014_s2_ent_4_ent_5` | `sponsor -> ad_campaign` | `1:N` | NO, `NO_RELATION` | `VERIFIED` | `NO_RELATION` | `NO` | `YES` |
| Q27 | `rel_exp_014_s2_ent_1_ent_5` | `episode -> ad_campaign` | `N:1` | NEEDS_ADJUDICATION, `NEEDS_ADJUDICATION` | `NEEDS_ADJUDICATION` | `M:N` | `NEEDS_ADJUDICATION` | `NEEDS_ADJUDICATION` |
| Q28 | `rel_exp_018_s1_ent_3_ent_4` | `trainer -> workout_session` | `1:N` | YES, `1:N` | `VERIFIED` | `M:N` | `YES` | `NO` |
| Q29 | `rel_exp_018_s2_ent_1_ent_5` | `member -> cardio_machine` | `UNKNOWN` | YES, `UNKNOWN` | `VERIFIED` | `M:N` | `YES` | `NO` |
| Q30 | `rel_exp_018_s2_ent_3_ent_5` | `trainer -> cardio_machine` | `UNKNOWN` | YES, `UNKNOWN` | `VERIFIED` | `M:N` | `YES` | `NO` |
| Q31 | `rel_exp_019_s1_ent_3_ent_4` | `nutritionist -> meal_plan` | `1:N` | YES, `UNKNOWN` | `VERIFIED` | `M:N` | `NO` | `NO` |

---

## 3. Unresolved Cases (`NEEDS_ADJUDICATION`: 5)

| # | Pair ID | Entity Pair | Original | Model Pred | Why Adjudication Is Needed |
| :---: | :--- | :--- | :---: | :---: | :--- |
| Q7 | `pilot_009_s0_ent_3_ent_4` | `patient -> clinic` | `NO_RELATION` | `N:1` | Ambiguous whether *"patients at a clinic"* asserts a direct schema link or merely location context. |
| Q13 | `rel_exp_002_s0_ent_3_ent_4` | `support_ticket -> dispatcher` | `N:1` | `NO_RELATION` | Relationship exists (`YES, UNKNOWN`), but *"through dispatchers"* requires a guideline rule on medium vs. direct entity. |
| Q14 | `rel_exp_002_s1_ent_5_ent_1` | `fleet_manager -> driver` | `1:N` | `M:N` | Reviewer proposed `1:N`, but text (*"Fleet managers oversee many drivers"*) does not explicitly state one manager per driver. |
| Q19 | `rel_exp_006_s2_ent_5_ent_6` | `track -> smart_speaker` | `UNKNOWN` | `M:N` | Medium ambiguity: *"stream tracks through smart speakers"* — `YES, UNKNOWN` vs. strict `NO_RELATION` (medium). |
| Q27 | `rel_exp_014_s2_ent_1_ent_5` | `episode -> ad_campaign` | `N:1` | `M:N` | Means/intermediary ambiguity: *"Sponsors fund episodes through ad campaigns"* — `YES, UNKNOWN` vs. strict `NO_RELATION`. |

---

## 4. Error Category Breakdown (All 31 Examples)

*(Note: Some examples exhibit multiple interacting factors; each is listed in all applicable categories with its primary origin.)*

### 1. Intermediary / Associative Entity Confusion (`6` examples: `Q1, Q2, Q10, Q15, Q17, Q21`)
- **What the model misunderstood:** In 3-entity sentences (`A verb B, and B verb C`), the model predicted a direct `1:N`, `N:1`, or `M:N` link between `A` and `C` across mediating entity `B` (`doctor`, `appointment`, `ride`, `driver`, `charging station`, `track`).
- **Primary Origin:** **Model architecture + Inference logic** (pairwise token attention without syntactic path / mediating-entity awareness).
- **Concrete Improvement:** Add syntactic/intervening-entity features or a post-inference transitive-suppression check when `A -> B` and `B -> C` are both present.

### 2. Instrument or Medium Mistaken for a Direct Relationship (`4` examples: `Q13, Q19, Q26, Q27`)
- **What the model misunderstood:** Prepositional *"through X"* phrases (`through dispatchers`, `through smart speakers`, `through ad campaigns`) blur whether `X` is a domain entity with a direct FK or an operational medium/means.
- **Primary Origin:** **Training-data quality** (inconsistent annotation guidelines for `through` phrases).
- **Concrete Improvement:** Establish an explicit annotation rule in `docs/relation-annotation-guidelines.md` distinguishing true associative intermediaries from passive instruments/media.

### 3. Failure to Understand Both Clauses of a Sentence (`4` examples: `Q16, Q23, Q24, Q28`)
- **What the model misunderstood:** In two-clause sentences, the model attended to only one clause (`Every trip uses one promo code at most` → `1:1`, ignoring `while a promo code can apply to many trips` in `Q16`; `greenhouse grows multiple crop varieties` → `1:N`, ignoring `grown in many greenhouses` in `Q24`) or misread `each Y ... one X` as `M:N` (`Q23`, `Q28`).
- **Primary Origin:** **Model architecture / Training-data diversity** (DistilBERT `[E1]`/`[E2]` pooling struggles to compose inverse quantifiers across comma-joined clauses).
- **Concrete Improvement:** Balance two-clause `1:N`, `N:1`, and `M:N` training pairs with contrastive pairs differing only in `one` vs. `many` in the second clause.

### 4. Incorrect Cardinality Direction (`2` examples: `Q9, Q16`)
- **What the model misunderstood:** `Q9` (`driver -> vehicle` `1:1` predicted as `1:N`) and `Q16` (`trip -> promo_code` `N:1` predicted as `1:1`).
- **Primary Origin:** **Model limitation** (weak sensitivity to asymmetric `[E1]`/`[E2]` ordering and `1:1` scarcity in training).
- **Concrete Improvement:** Add directional swap augmentation (`E1 <-> E2` with `1:N <-> N:1` label inversion) during training.

### 5. Plural Nouns Incorrectly Interpreted as `M:N` (`5` examples: `Q12, Q14, Q23, Q28, Q31`)
- **What the model misunderstood:** Bare plural entities (`passengers submit support tickets`, `Fleet managers oversee many drivers`, `Sensors record many telemetry readings`, `Trainers lead many workout sessions`, `Nutritionists design meal plans`) pushed the model toward `M:N` (`0.44–0.69` prob) even when cardinality was `1:N` or `UNKNOWN`.
- **Primary Origin:** **Training-data quality + Model bias** (`M:N` training examples frequently used plural nouns on both sides).
- **Concrete Improvement:** Include `1:N` and `UNKNOWN` training examples with plural subjects (`Sensors record readings, and each reading belongs to one sensor`).

### 6. Missing Explicit Quantifiers (`11` verified `UNKNOWN`: `Q3, Q5, Q11, Q12, Q18, Q20, Q22, Q25, Q29, Q30, Q31`)
- **What the model misunderstood:** Sentences without explicit `one`/`many` quantifiers on both sides were forced into `1:N` or `M:N` instead of `UNKNOWN`.
- **Primary Origin:** **Training-data quality (`8/11` had guessed original labels) + Model limitation**.
- **Concrete Improvement:** Relabel unquantified training pairs to `UNKNOWN` so the model learns to abstain rather than guess.

### 7. Relationship Existence Confused with Cardinality (`4` examples: `Q19, Q20, Q29, Q30`)
- **What the model misunderstood:** Model correctly recognized that a relationship exists (low `NO_RELATION` prob `0.08–0.32`), but collapsed `UNKNOWN` (`0.01–0.03` prob) into `M:N`/`1:N` whenever the pair appeared in a 3+ entity sentence.
- **Primary Origin:** **Model architecture & training distribution** (all `UNKNOWN` training pairs were short 2-entity sentences, and joint 6-class softmax couples existence with cardinality).
- **Concrete Improvement:** Decouple relationship existence from cardinality prediction.

### 8. Ambiguous or Unsupported Original Annotations (`11` verified `ann_ok=NO`: `Q3, Q4, Q5, Q8, Q11, Q12, Q18, Q22, Q25, Q26, Q31`, plus `5` `NEEDS_ADJUDICATION`)
- **`8` guessed cardinalities (`UNKNOWN` in human review):** `Q3` (`N:1`), `Q5` (`N:1`), `Q11` (`1:N`), `Q12` (`1:N`), `Q18` (`M:N`), `Q22` (`NO_RELATION` on `Producers and sound engineers collaborate`), `Q25` (`M:N`), `Q31` (`1:N`).
- **`3` cases where the model was right and ground truth was wrong:** `Q4` (`pharmacist -> clinic` = `NO_RELATION`), `Q8` (`prescription -> medication` = `1:N` per text, not `M:N` world knowledge), `Q26` (`sponsor -> ad_campaign` = `NO_RELATION`).

---

## 5. Recommended Next ML Step & Architecture Evaluation

1. **Is separate NER + pairwise relation classification sufficient?**  
   Separate NER (Model 1) is working well, but **naive all-pairs sentence classification (Model 2)** is insufficient on its own for 3+ entity sentences unless augmented with syntactic-path / intermediary awareness and cleaner `UNKNOWN` labels.
2. **Paragraph-level multi-task model?**  
   **Not recommended yet.** With ~150 paragraphs, a joint paragraph-to-graph multi-task Transformer will overfit and lose explainability/calibratability.
3. **Separate Relation Existence vs. Cardinality?**  
   **Strongly recommended.** Splitting Model 2 into two decoupled stages/heads:
   - **Stage 2A (Existence):** Binary `RELATION` vs. `NO_RELATION` — directly unlocks the **730 Mendeley binary pairs** (`53` verified `NO_RELATION` + `135` `RELATION`) without corrupting directional cardinalities.
   - **Stage 2B (Cardinality):** 5-class `1:1`, `1:N`, `N:1`, `M:N`, `UNKNOWN` trained only on true `RELATION` pairs, preventing `NO_RELATION` errors from distorting cardinality calibration and letting `UNKNOWN` act cleanly as the default when quantifiers are missing.
4. **Intermediary Entities & Multi-Clause Sentences:**  
   Add syntactic shortest-dependency-path / intervening-entity count indicators (or mark intervening entities in the input) plus directional swap augmentation (`E1 <-> E2`).
5. **Post-Inference Structured Validation:**  
   Add a deterministic graph-consistency filter after Model 2 inference (before `generate_relational_schema`) that flags/suppresses transitive `A -> C` links when `A -> B` and `B -> C` are already predicted in the same sentence and `B` is an associative/event entity.

### Proposed Small, Measurable Experiment
- **Dataset:** Clean the `11` mislabeled items in `relations_150.jsonl` (fixing `Q3, Q4, Q5, Q8, Q11, Q12, Q18, Q22, Q25, Q26, Q31` and equivalent `UNKNOWN` cases) + add the human-approved Mendeley `NO_RELATION` pairs to Stage 2A.
- **Comparison:** Evaluate **2-Stage Model 2 (Existence + 5-Class Cardinality)** vs. **Single-Stage 6-Class Model 2 v2** on the **exact same 6-domain unseen-domain holdout split** (`89` pairs).
- **Success Metrics:** Target `+0.10` Macro-F1 overall (from `0.6603` → `>= 0.76`), `NO_RELATION` F1 `>= 0.70` (from `0.5185`), and `UNKNOWN` recall `>= 0.75` in multi-entity sentences (from `0.00`).
