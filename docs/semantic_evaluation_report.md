# Semantic Model Evaluation & Ablation Report

**Date:** 2026-12-12  
**Evaluation Script:** [`scripts/evaluate_semantic_models.py`](file:///Users/pratham/Desktop/Projects/text-to-erd/scripts/evaluate_semantic_models.py)

---

## 1. Model 1 Benchmark Comparison (`smoke` vs. `semantic_v1` vs. `semantic_v2`)

False-positive rates measure the fraction of gold `O` tokens erroneously predicted as `ENTITY` (`O->ENT FP`) or `ATTR` (`O->ATTR FP`). `ENT FN Rate` measures missed gold `ENTITY` spans.

### 1.1 Original Held-Out NER Test (`data/processed/ner/test.jsonl`, 7 docs)
| Checkpoint | Overall F1 | `ENTITY` F1 | `ATTR` F1 | `O->ENT` FP | `O->ATTR` FP | `ENT` FN Rate |
|---|---:|---:|---:|---:|---:|---:|
| `ner_distilbert_smoke` (prod) | `0.8990` | `0.8624` | `0.9438` | `0.0123` | `0.0000` | `0.1296` |
| `ner_distilbert_semantic_v1` | **`0.9184`** | **`0.8991`** | `0.9425` | **`0.0000`** | `0.0000` | **`0.0926`** |
| `ner_distilbert_semantic_v2` | `0.9137` | `0.8909` | `0.9425` | **`0.0000`** | `0.0000` | **`0.0926`** |

### 1.2 Unseen-Domain Semantic Contrast Test (`data/processed/semantic_ner_v2/test.jsonl`, 8 docs, `candidate_pending_human_review`)
| Checkpoint | Overall F1 | `ENTITY` F1 | `ATTR` F1 | `O->ENT` FP | `O->ATTR` FP | `ENT` FN Rate |
|---|---:|---:|---:|---:|---:|---:|
| `ner_distilbert_smoke` (prod) | `0.7200` | `0.7586` | `0.5882` | `0.1525` | `0.0673` | `0.1373` |
| `ner_distilbert_semantic_v1` | `0.9365` | **`0.9608`** | `0.8333` | `0.0090` | `0.0224` | `0.0392` |
| **`ner_distilbert_semantic_v2`** | **`0.9593`** | `0.9515` | **`1.0000`** | **`0.0090`** | **`0.0000`** | **`0.0392`** |

---

## 2. Model 2 Benchmark Comparison (`0.55` Threshold)

| Checkpoint | `v2_test_80` Acc / Macro-F1 / `NO_REL` F1 / False M:N | `sem_v2_test_32` Acc / Macro-F1 / `UNK` F1 / `NO_REL` F1 | **Human-Verified `Batch 001` (30 pairs, Strategy E)** Acc / Macro-F1 / `UNK` F1 / False M:N |
|---|---|---|---|
| `relation_distilbert_v2` (prod) | **`0.7500 / 0.7338`** / `0.5000` / `3` | `0.5625 / 0.6444` / `0.0000` / `0.6000` | `0.5333 / 0.5734` / `0.0000` / `6` |
| `relation_distilbert_v3_cand_c` | `0.7375 / 0.7235` / **`0.6087`** / `1` | `0.5000 / 0.5412` / `0.0000` / `0.5806` | `0.7000 / 0.7521` / `0.5556` / `5` |
| `relation_distilbert_semantic_v1` | `0.7250 / 0.7046` / `0.4762` / `1` | `0.5625 / 0.5922` / `0.4545` / `0.5714` | `0.6000 / 0.6710` / `0.2500` / `6` |
| **`relation_distilbert_semantic_v2`** | `0.7375 / 0.7295` / `0.5600` / `1` | **`0.8438 / 0.8369` / `0.8750` / `0.8800`** | **`0.7667 / 0.7689` / `0.7000` / `2`** |

**Measured Model 2 findings:**
- Restoring `batch002_weight=2.5` + adding intra-sentence `NO_RELATION` hard negatives lifted `relation_distilbert_semantic_v2` above **both** `v2` and `v3_cand_c` on human-verified `Batch 001` (`0.7667` accuracy, `0.7689` macro-F1, `0.7000` `UNKNOWN` F1, and cutting false M:N predictions from `6` → `2`), while preserving `v2_test_80` Macro-F1 (`0.7295` vs. `v2`'s `0.7338`).

---

## 3. End-to-End Pipeline Ablation Across All 8 Held-Out Scenarios

| Scenario | `old_raw` (`smoke` + `v2`, no refiner) | `old_refined` (current production default) | `v2_raw` (`semantic_v2` + `semantic_v2`, **no refiner**) | `v2_refined` (`semantic_v2` + `semantic_v2` + refiner) |
|---|---|---|---|---|
| **Bookstore** | 9 tables (`company`, `online`, `bookstore`, `system`, `book_listing`), 5 wrong attrs, false `company->online` & `system->author` | **Exact 6 tables** (`user`, `book`, `order`, `payment`, `author`, `publisher`), `0` wrong attrs, 5 `UNKNOWN` links | 7 tables (`user`, `book`, `order`, `payment`, `author`, `publisher`, `book_listing`), **`0` contextual tables**, `0` wrong attrs, 4 clean links | **Exact 6 tables**, `0` wrong attrs, **5 high-conf `UNKNOWN` links** (`0.868–0.965`) |
| **Test A (HR Platform)** | Spurious `company`, `employee_management_platform`, `application` + 6 bad attrs | 4 tables (`employee`, `manager`, `leave_request`, `department`), `profiles->employee`, `schedules` ambig | 6 clean tables (`employee`, `manager`, `profile`, `leave_request`, `schedule`, `department`), **`0` contextual tables**, `0` bad attrs; 1 residual `employee->manager (UNKNOWN)` edge | Same 6 clean tables + recovered `employee/manager -> schedule (UNKNOWN)`; residual `employee->manager (UNKNOWN)` edge remains |
| **Test B (Hospital Appt)** | Spurious `hospital`, `appointment_management_system` + 2 bad attrs | 3 tables (`patient`, `appointment`, `doctor`), `notifications->patient`, `appointment->doctor (N:1)`, `patient->appointment (UNKNOWN)` | **4 clean tables** (`patient`, `appointment`, `doctor`, `notification`), **`0` contextual tables**, exact 3 edges (`patient->appointment`, `patient->notification`, `appointment->doctor N:1`), **`0` false edges** | Identical to `v2_raw` |
| **Test C (Legit Company)** | Spurious `application` table & `application->profile` FK | **Exact 3 tables** (`profile`, `company`, `employee`), 3 `company` attrs, exact 2 edges | **Exact 3 tables** (`profile`, `company`, `employee`), 3 `company` attrs, exact 2 edges (`0.977/0.980`) | Identical to `v2_raw` |
| **Test D (Legit Bookstore)** | 4 tables (`online_marketplace`, `bookstore`, `customer`, `book`), 3 `bookstore` attrs, 3 edges | Exact 4 tables, 3 `bookstore` attrs (`opening hours` preserved), 3 edges | Exact 4 tables, 3 `bookstore` attrs (`opening hours` preserved), 3 edges (`0.931–0.983`) | Identical to `v2_raw` |
| **University** | Exact 5 tables (`student_course` M:N) | Identical | Identical (`student_course` M:N `0.9792`) | Identical |
| **Library** | `library->book (1:N)`, `member->book (UNKNOWN 0.5473)` | Identical (preserves UNKNOWN clarification test) | `library->book (1:N 0.9829)`, **`member->book (M:N 0.9715)` + `member_book` junction** | Identical to `v2_raw` |
| **Hospital** | Exact 5 tables (`Hospital` preserved), 4 edges | Identical | Identical (4 edges `0.974–0.980`) | Identical |

---

## 4. Remaining Regressions & Limitations Investigated

1. **Test A coordinated-subject pair (`employee -> manager`):** Both `v2_raw` and `v2_refined` emit `('employee', 'manager', 'UNKNOWN', 0.7751)` from `"employees and managers to update profiles"` because coordinated subject nouns inside the same clause (`A and B to <verb>`) were not yet included as explicit `NO_RELATION` hard negatives in `semantic_relation_v2`.
2. **Synthetic provenance gate:** While `Batch 001` (`30` human-verified pairs) and the 8 held-out end-to-end prompts are completely independent, the 30 NER docs / 127 Relation pairs added in `semantic_v2` are tagged `candidate_pending_human_review`.
3. **Library demo test contract:** Production tests (`test_unknown_cardinality_clarification_overrides_and_reset_end_to_end`) currently assert that `relation_distilbert_v2` predicts `member -> book` as `UNKNOWN` on the Library prompt; promoting `semantic_v2` (which correctly predicts `M:N` at `0.9715`) would require updating that test to use a genuinely unquantified `UNKNOWN` prompt.

---

## 5. Promotion Recommendation

- **Production right now:** Keep `ner_distilbert_smoke` + `relation_distilbert_v2` + `semantic_refiner` as the default production configuration (`0.55` threshold, Strategy E, ONNX parity verified).
- **Strong candidate for promotion after human review:** `ner_distilbert_semantic_v2` and `relation_distilbert_semantic_v2` show decisive, independently verified ML improvements—eliminating contextual noise even without deterministic refinement (`v2_raw`) and setting a new best on human-verified `Batch 001` (`0.7667` acc, `2` false M:N). Before promoting them to default and re-exporting ONNX:
  1. Complete human review of the `candidate_pending_human_review` contrastive set.
  2. Add a small set of coordinated-subject `NO_RELATION` negatives (`"A and B <verb> C"` → `(A, B) = NO_RELATION`) to eliminate the residual `employee -> manager` edge.
  3. Export and validate PyTorch/ONNX parity for the promoted checkpoints.
