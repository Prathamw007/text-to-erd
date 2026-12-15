# Model 2 v3 Candidate C — Confidence Threshold Sensitivity Analysis

Evaluated `models/relation_distilbert_v3_cand_c/best_model` at thresholds `0.45`, `0.48`, `0.50`, `0.52`, `0.55`, and `0.58` without retraining, changing checkpoints, or altering datasets or production inference code.

> **Diagnostic Comparison Notice:** All three datasets (`v2_val`, `v2_test`, `Batch 001`) were inspected during prior development; metrics below are diagnostic comparisons rather than a pristine independent benchmark.

---

## 1. Benchmark Metrics Across Thresholds

### 1.1 `v2` Validation Split (`72` examples)

| Threshold | Accuracy | Macro F1 | `UNKNOWN` (P / R / F1) | False `M:N` | Wrong Dir (`1:N`/`N:1`) | Converted to `UNKNOWN` |
|---:|---:|---:|---|---:|---:|---:|
| `0.45` | **0.7500** | **0.7495** | 0.727 / 0.889 / **0.800** | 1 | 9 | 0 |
| `0.48` | **0.7500** | 0.7465 | 0.667 / 0.889 / 0.762 | 1 | 8 | 1 |
| `0.50` | 0.7361 | 0.7342 | 0.615 / 0.889 / 0.727 | 1 | 8 | 2 |
| `0.52` | 0.7361 | 0.7324 | 0.571 / 0.889 / 0.696 | 1 | **7** | 3 |
| **`0.55`** | 0.7361 | 0.7324 | 0.571 / 0.889 / 0.696 | 1 | **7** | 3 |
| `0.58` | 0.7361 | 0.7324 | 0.571 / 0.889 / 0.696 | 1 | **7** | 3 |

### 1.2 `v2` Test Split (`80` examples, diagnostic)

| Threshold | Accuracy | Macro F1 | `UNKNOWN` (P / R / F1) | False `M:N` | Wrong Dir (`1:N`/`N:1`) | Converted to `UNKNOWN` |
|---:|---:|---:|---|---:|---:|---:|
| `0.45` | **0.7625** | **0.7476** | 0.526 / 1.000 / **0.690** | 1 | 5 | 3 |
| `0.48` | 0.7500 | 0.7404 | 0.476 / 1.000 / 0.645 | 1 | **4** | 5 |
| `0.50` | 0.7500 | 0.7404 | 0.476 / 1.000 / 0.645 | 1 | **4** | 5 |
| `0.52` | 0.7375 | 0.7235 | 0.455 / 1.000 / 0.625 | 1 | **4** | 6 |
| **`0.55`** | 0.7375 | 0.7235 | 0.455 / 1.000 / 0.625 | 1 | **4** | 6 |
| `0.58` | 0.7375 | 0.7235 | 0.455 / 1.000 / 0.625 | 1 | **4** | 6 |

### 1.3 Batch 001 Human-Reviewed Set (`30` examples, diagnostic)

| Threshold | Accuracy | Macro F1 | `UNKNOWN` (P / R / F1) | False `M:N` | Wrong Dir (`1:N`/`N:1`) | Converted to `UNKNOWN` |
|---:|---:|---:|---|---:|---:|---:|
| `0.45` | 0.6333 | 0.7061 | 0.750 / 0.250 / 0.375 | 6 | 3 | 1 |
| `0.48` | 0.6667 | 0.7315 | 0.800 / 0.333 / 0.471 | 6 | **2** | 2 |
| `0.50` | 0.6667 | 0.7284 | 0.800 / 0.333 / 0.471 | 5 | 3 | 2 |
| `0.52` | 0.6667 | 0.7284 | 0.800 / 0.333 / 0.471 | 5 | 3 | 2 |
| **`0.55`** | 0.7000 | 0.7521 | 0.833 / 0.417 / 0.556 | 5 | **2** | 3 |
| `0.58` | **0.7333** | **0.7724** | **0.857 / 0.500 / 0.632** | **4** | **2** | 4 |

---

## 2. End-to-End Strategy E Demo Behavior Across Thresholds

All thresholds kept `Library` (`member -> book = M:N 0.7248`), `Inventory` (`supplier -> item = M:N 0.8160`), `E-Commerce`, `Hospital`, and `Teacher–Student` `100%` unchanged and intact. The sensitive edges were:

| Demo Pair | `0.45` | `0.48` | `0.50` | `0.52` | `0.55` | `0.58` |
|---|---|---|---|---|---|---|
| **University** (`department -> student`, `0.5211`) | **`1:N`** | **`1:N`** | **`1:N`** | **`1:N`** | `UNKNOWN` | `UNKNOWN` |
| **Airline** (`passenger -> flight`, Clause 0 `1:N 0.5144`, Clause 1 `M:N 0.4743`) | **`M:N` (`0.4743`)** | **`1:N` (`0.5144`)** *(wrong!)* | **`1:N` (`0.5144`)** *(wrong!)* | `UNKNOWN` | `UNKNOWN` | `UNKNOWN` |
| **Book–Page–Line** (`line -> word`, `0.5601`) | **`1:N`** | **`1:N`** | **`1:N`** | **`1:N`** | **`1:N`** | `UNKNOWN` *(regression!)* |
| **Book–Page–Line** (`word -> token`, `0.3135`) | `UNKNOWN` | `UNKNOWN` | `UNKNOWN` | `UNKNOWN` | `UNKNOWN` | `UNKNOWN` |

**Notable finding on `Airline`:** Lowering the threshold to `0.48` or `0.50` drops Clause 1 (`M:N` at `0.4743`) while keeping Clause 0 (`1:N` at `0.5144`), producing a **confidently wrong `1:N` FK** instead of safely preserving `UNKNOWN` (as `0.55` does). At `0.45`, Clause 1 survives (`M:N 0.4743`), but `0.45` degrades `Batch 001` (`0.7000 → 0.6333` acc, `0.417 → 0.250` `UNKNOWN` recall, `false_MN 5 → 6`) and increases `wrong_dir` on `v2_val` (`7 → 9`) and `v2_test` (`4 → 5`). Meanwhile, `0.58` breaks `Book–Page–Line` (`line -> word` `0.5601` → `UNKNOWN`).

---

## 3. Recommendation

**Retain the `0.55` confidence threshold.**

- **Why not `0.48` / `0.50` / `0.52`:** They emit a wrong `1:N` cardinality on `Airline` (`0.5144`) and lower `Batch 001` accuracy (`0.6667` vs. `0.7000`) and `UNKNOWN` F1 (`0.471` vs. `0.556`).
- **Why not `0.45`:** Although `0.45` recovers `University` and `Airline` (`M:N` `0.4743`) and lifts `v2_val`/`v2_test` slightly, it severely hurts `Batch 001` (`-6.7%` accuracy, `6` false `M:N`) and admits more wrong directional predictions on `v2_val` (`7 → 9`) and `v2_test` (`4 → 5`).
- **Why not `0.58`:** It degrades `Book–Page–Line` (`line -> word` `0.5601` becomes `UNKNOWN`) with zero gain on `v2_val` or `v2_test`.
- **Conclusion:** `0.55` provides the safest precision/ambiguity balance. The `0.5144` / `0.5211` borderline confidence on `Airline` and `University` in Candidate C should be addressed by auditing the remaining `1:N` / `N:1` synthetic drafts in `v2/train.jsonl` and adding targeted human-verified examples rather than lowering the safety threshold.
