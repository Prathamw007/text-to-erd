# Model 2 Checkpoint Comparison: `relation_distilbert_smoke` (v1) vs. `relation_distilbert_v2` (v2) (`docs/model2_checkpoint_comparison.md`)

**Date:** 2026-12-07  
**Scope:** Read-only comparison of the currently wired Model 2 checkpoint (`models/relation_distilbert_smoke/best_model`) against `models/relation_distilbert_v2/best_model` on the 3 built-in demo prompts (`University`, `E-Commerce`, `Hospital`), holding Model 1 (`models/ner_distilbert_smoke/best_model`) outputs identical.

> [!NOTE]
> No models were retrained, and no code, config, checkpoints, or datasets were modified.

---

## 1. Why the Application Currently Loads `relation_distilbert_smoke`

- In `src/inference/pipeline.py:25`, `DEFAULT_REL_MODEL_DIR` is hardcoded to `Path("models/relation_distilbert_smoke/best_model")`, which is passed as the default argument to `TextToERDPipeline.__init__`.
- `src/api/main.py:40-41` calls `TextToERDPipeline()` with default arguments inside `get_pipeline()`.
- `relation_distilbert_smoke` was wired during Milestone 5 before `models/relation_distilbert_v2` was trained.

---

## 2. Compatibility Check (`relation_distilbert_v2/best_model`)

| Component | `v1` (`relation_distilbert_smoke`) | `v2` (`relation_distilbert_v2`) | Compatible with `pipeline.py`? |
| :--- | :--- | :--- | :--- |
| **Architecture** | `DistilBertForSequenceClassification` | `DistilBertForSequenceClassification` | **Yes** |
| **Tokenizer & Vocab** | `vocab_size = 30526`, `[E1] [/E1] [E2] [/E2]` | `vocab_size = 30526`, `[E1] [/E1] [E2] [/E2]` | **Yes** |
| **Label Mapping (`id2label`)** | `0..4` (`NO_RELATION, 1:1, 1:N, N:1, M:N`) | `0..5` (adds `5: "UNKNOWN"`) | **Requires 2-line fix in `pipeline.py:346`** — `pipeline.py` imports 5-class `REL_ID2LABEL` instead of reading `self.rel_model.config.id2label`; a `5` (`UNKNOWN`) prediction would currently raise `KeyError: 5`. |
| **Confidence Threshold** | `0.45` (v1 val precision `0.667` on `9/46` kept) | `0.45` or validation-tuned `0.55` (v2 val precision `0.7429` on `70/72` kept) | **Yes** (same `rel_confidence_threshold` parameter; `T=0.45` and `T=0.55` produced identical outputs on all 3 demo prompts). |

---

## 3. Side-by-Side Comparison on Built-In Demo Prompts (Identical Model 1 Outputs)

*(Methodological caveat: All 3 built-in demo prompts correspond to early `relations_50.jsonl` scenarios that were present in `v2.train`, so their high confidence reflects in-distribution fit rather than unseen-domain generalization; for held-out generalization, see `docs/relation-model-v2.md` where v2 achieved `macro_f1 = 0.7227` vs. v1's `0.4603`.)*

### 3.1 University (`SAMPLE_PROMPTS[0]`)
- **Model 1 Entities (Identical):** `university`, `department`, `course`, `student`
- **Attribute Unresolved (Identical):** `course_code`, `title`, `credits` (`AMBIGUOUS_ATTRIBUTE_OWNER`, Model 1/attachment issue)

| Metric | `v1_smoke` (`T=0.45`) | `v2` (`T=0.45` & `T=0.55`) |
| :--- | :--- | :--- |
| **Predicted Relationships** | `university->department` (`1:N`, `0.5511`), `department->course` (`1:N`, `0.5007`), `department->student` (`1:N`, `0.5447`), `student->course` (`UNKNOWN`, raw `M:N` `0.3473`) | `university->department` (`1:N`, `0.9320`), `department->course` (`1:N`, `0.9289`), `department->student` (`1:N`, `0.9266`), **`student->course` (`M:N`, `0.9411`)** |
| **Missing Relationships** | **Missed `student <-> course` `M:N`** | **None** |
| **Invented Relationships** | None | None |
| **Junction Tables** | **`[]` (missing `student_course`)** | **`['student_course']`** |
| **Unresolved Items** | `4` (3 attrs + 1 `UNKNOWN_CARDINALITY`) | `3` (3 attrs only) |

### 3.2 E-Commerce (`SAMPLE_PROMPTS[1]`)
- **Model 1 Entities (Identical):** `customer`, `account`, `order`, `order_item`, `product`

| Metric | `v1_smoke` (`T=0.45`) | `v2` (`T=0.45` & `T=0.55`) |
| :--- | :--- | :--- |
| **Predicted Relationships** | `customer->account` (`1:N`, `0.4918`), `customer->order` (`1:N`, `0.5226`), `order->order_item` (`1:N`, `0.5180`), **`order->product` (`1:N`, `0.4873`)**, `order_item->product` (`UNKNOWN`, raw `N:1` `0.4122`) | `customer->account` (`1:N`, `0.9313`), `customer->order` (`1:N`, `0.9365`), `order->order_item` (`1:N`, `0.8925`), **`order_item->product` (`N:1`, `0.9169`)** |
| **Missing Relationships** | **Missed `order_item -> product` `N:1`** | **None** |
| **Invented Relationships** | **Spurious `order -> product` (`1:N` → `product.order_id` FK)** | **None** |
| **Unresolved Items** | `1` (`order_item -> product` `UNKNOWN`) | **`0`** |

### 3.3 Hospital (`SAMPLE_PROMPTS[2]`)
- **Model 1 Entities (Identical):** `hospital`, `doctor`, `medical_department`, `patient`, `appointment`

| Metric | `v1_smoke` (`T=0.45`) | `v2` (`T=0.45` & `T=0.55`) |
| :--- | :--- | :--- |
| **Predicted Relationships** | `hospital->doctor` (`1:N`), **`hospital->medical_department` (`1:N`)**, `doctor->medical_department` (`N:1`), `patient->appointment` (`1:N`), **`patient->doctor` (`1:N`)**, `appointment->doctor` (`N:1`) | `hospital->doctor` (`1:N`, `0.9275`), `doctor->medical_department` (`N:1`, `0.9431`), `patient->appointment` (`1:N`, `0.9134`), `appointment->doctor` (`N:1`, `0.9516`) |
| **Missing Relationships** | None | None |
| **Invented Relationships** | **Spurious `patient -> doctor` (`doctor.patient_id` FK)** & transitive `hospital -> medical_department` | **None** |
| **Unresolved Items** | `0` | `0` |

---

## 4. Recommendation

**Switch the application from `models/relation_distilbert_smoke/best_model` (v1) to `models/relation_distilbert_v2/best_model` (v2)** — while updating `src/inference/pipeline.py` to read `self.rel_model.config.id2label` (handling the 6th `"UNKNOWN"` class safely) and setting `rel_confidence_threshold = 0.55` (validation-tuned).

- **Why:** `v2` fixes every relationship error on all 3 demo prompts (restores `student_course` M:N junction, restores `order_item -> product` N:1, eliminates spurious `product.order_id` and `doctor.patient_id` FKs) and improves held-out test Macro-F1 from `0.4603` to `0.7227`.
- **Caveat:** `v2` is still an `experimental_draft_smoke_test` model (`draft_unverified`) and should later be replaced/retrained after the human-reviewed dataset cleanup and two-stage experiment are completed.
