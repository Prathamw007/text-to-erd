# Semantic Model Comparison & Promotion Gate Summary

**Date:** 2026-12-12  
**Branch:** `feature/frontend-redesign`

## 1. Side-by-Side Model Summary

| Dimension | Production Default (`smoke` + `v2` + `semantic_refiner`) | Experimental `v3_cand_c` (Model 2 only) | Experimental `semantic_v1` | Experimental `semantic_v2` | Experimental `semantic_v3` (`w=4.0`) |
|---|---|---|---|---|---|
| **Model 1 Orig Test (7 docs) F1** | `0.8990` | — | `0.9184` | `0.9137` | **`0.9333`** (`0.0000` `O->ENT` / `O->ATTR` FP) |
| **Model 1 Unseen Semantic Test (8 / 10 docs) F1** | `0.7200` (raw) | — | `0.9365` (raw) | `0.9593` (raw) | **`1.0000`** (`61/61` on v2 test, `84/84` on v3 test) |
| **Model 2 `v2_test_80` Acc / Macro-F1 / False M:N** | `0.7500 / 0.7338` / `3` | `0.7375 / 0.7235` / `1` | `0.7250 / 0.7046` / `1` | `0.7375 / 0.7295` / `1` | **`0.7625 / 0.7529` / `0`** |
| **Model 2 Unseen Semantic Test Acc / Macro-F1** | `0.5625 / 0.6444` (32p) | `0.5000 / 0.5412` (32p) | `0.5625 / 0.5922` (32p) | `0.8438 / 0.8369` (32p) | **`0.9302 / 0.8799`** (43p, `UNK` F1 `1.0000`) |
| **Model 2 Human `Batch 001` (30p, Strategy E) Acc / Macro-F1 / False M:N** | `0.5333 / 0.5734` / `6` | `0.7000 / 0.7521` / `5` | `0.6000 / 0.6710` / `6` | **`0.7667 / 0.7689` / `2`** | `0.6333 / 0.6691` / `5` |
| **Diverse 20-Prompt Stress Suite (Hospital, Clinic/Pharmacy, Social Media, Food Delivery, Ride Sharing, Banking, Bug Tracker, Streaming, Airline, Conference, Real Estate, Univ Short, Inventory, Gym, Online Course, Bookstore, Tests A–D)** | Clean schemas after refiner fixes; misses some reverse-clause & passive cardinalities | — | — | Strong entity cleanup; misses reverse `medicine->pharmacist` & `flight->airport` | **Best end-to-end across all 20 prompts**: 7/7 Hospital, 5/5 Clinic/Pharmacy, 6/6 Airline, clean Ride Sharing, Bug Tracker, Conference, Online Course, Bookstore, Tests A–D |
| **ONNX Exported & Deployed** | Yes (`models/onnx/`) | No | No | No | No |
| **Human-Verified Training Data** | Draft + v2 | Draft + Batch 002 + 36 audit | Draft + Batch 002 + pending v1 | Draft + Batch 002 (`2.5x`) + pending v2 | Draft + Batch 002 (`4.0x`) + pending v3 |

## 2. Pipeline-Level Fixes Applied Across All Models
1. **Syntactic sibling & disjoint-VP guards (`are_syntactically_unrelated_pair`):** Blocks bogus relationships between coordinated sibling nouns (`many doctors and many departments`, `many pharmacists and many patients`, `many assignments and many students`, `employees and managers`) and disjoint coordinated-VP complements (`accepted by a single driver and uses one vehicle`, `uses one aircraft and departs from an airport`).
2. **Non-entity span guards (`_is_modifier_only_span`):** Filters single-character fragments (`e` in `e-learning`), verbal `ENTITY` misclassifications (`presented`), verb+modifier `ATTR`s (`pay online`), temporal adverbials (`every day`), and idiomatic phrases (`for sale`), while keeping bare nominalized attributes (`fare`) and entities (`token`).
3. **Modified-entity alias unification:** Collapses `food_order` → `order`, `delivery_driver` → `driver`, `customer_account` → `account`, `group_class` → `class`, and `enrolled_student` → `student` when the bare entity co-occurs without competing subtypes.
4. **Appositive attribute attachment (`", each with <attrs>"`):** Attaches `warehouse code` and `location` in `"maintains multiple warehouses, each with a warehouse code and location"` cleanly to `warehouse`.
5. **Reconciliation contradiction & synonym guard:** Prevents contradictory same-direction cardinalities (`1:N` + `N:1`) and trivial verb-synonym duplicates (`purchase` vs. `buy`) from emitting duplicate FKs.

## 3. Promotion Recommendation
- **Currently active in production:** `ner_distilbert_smoke` + `relation_distilbert_v2` + `semantic_refiner` (default preserved; ONNX parity verified).
- **Strongest ML candidates:** `models/ner_distilbert_semantic_v3/best_model` (Model 1) paired with either `models/relation_distilbert_semantic_v3/best_model` (best overall across `v2_test_80` and 20 diverse prompts) or `models/relation_distilbert_semantic_v2/best_model` (best `Batch 001` `UNKNOWN` calibration at `0.7667` acc / `2` false M:N). Once the `candidate_pending_human_review` records are human-reviewed, promote the chosen pair and re-export ONNX.
