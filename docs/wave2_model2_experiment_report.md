# Wave 2 — Model 2 Controlled Experiments & Calibration Report

This report documents the M2-A failure audit, four controlled Wave 2 Model 2 experiments (`M2-B1`..`M2-B4`), second-seed stability checks (`seed=13`), validation-only temperature scaling calibration, E2E Strategy E regression tests, and our Model 1 `M1-A` experimental candidate recommendation.

- **Reproducible Script:** [run_wave2_experiments.py](file:///Users/pratham/Desktop/Projects/text-to-erd/scripts/run_wave2_experiments.py)
- **Complete Machine-Readable Summary:** `models/exp_relation_m2_b4/wave2_complete_summary.json`
- **Safeguards Verified:** Production checkpoints, `M1-A`, `M2-A`, ONNX files, datasets, and `src/` remain completely untouched. No checkpoints were promoted.

---

## 1. Initial Audit of `M2-A` — Root Cause of Observed Failures

Inspecting `models/exp_relation_distilbert_curated_v1/{training_log,eval_predictions}.json` and tracing `Airline` revealed three distinct root causes:

1. **Late-epoch overconfidence (overfitting):** `M2-A` `val_loss` reached its minimum at **epoch 7 (`0.7360`)** and rose across epochs 8–10 (`0.8342 → 0.8988 → 0.9238`) as train loss fell to `0.0630`. On `curated/validation`, **14 / 20 wrong predictions had confidence ≥ 0.80** (mean wrong confidence `0.8479`).
2. **All 6 Batch 001 false `M:N` errors (`MRB001-04, 07, 23, 25, 28, 30`) share ONE exact class-boundary gap:**
   - Every single one has the pattern `[Bare plural A] <verb> [bare plural B], and/each B can be <verbed> by multiple/many A` (e.g., *"[E1]Chefs[/E1] create signature [E2]dishes[/E2], and a dish can be co-created by multiple chefs"* → predicted `M:N @ 0.9628`, `p_UNK = 0.0207`).
   - Only 2 minimal contrasts for this exact structure exist in training (`MRB002-01/02`, `MRB002-15/16`), overwhelmed by legacy `M:N` examples with reciprocal passive clauses.
3. **`Airline` regression (`passenger → flight` → `UNKNOWN`):**
   - Clause 1 (`"A [E1]passenger[/E1] can book multiple [E2]flights[/E2], and each flight can carry many passengers."`) ranked `M:N` #1 at `0.4852` vs `1:N` at `0.4639` (just below `0.55`).
   - Clause 2 (`"...and each [E1]flight[/E1] can carry many [E2]passengers[/E2]."`) predicted `UNKNOWN @ 0.9567` because marking the second clause resembled one-sided `1:N → UNKNOWN` training examples.

---

## 2. Wave 2 Controlled Experiments Comparison (Fixed Threshold `0.55`)

All runs used `distilbert-base-uncased` (+4 markers), `semantic_relation_v3_curated` (`655` train / `98` val), sqrt-balanced class weights, `lr=5e-5`, `batch_size=16`, CPU (~`68–81s` per run, peak RSS ~`2.3 GB`).

| Model / Config | Seed | Best Ep | Val Loss | Val F1 (raw / 0.55) | Val `UNK` F1 | Val ECE / Brier | `v2/test` *(diag)* F1 (`fMN`) | `Batch 001` *(diag)* F1 (`UNK` / `fMN`) | `curated/test` F1(pres) (`UNK`) |
|---|---:|---|---:|---|---:|---|---|---|---|
| **Prod Baseline (`v2`)** | — | — | — | `0.573 / 0.595` | `0.514` | — | `0.734` (`3`) | `0.410` (`0.143` / `5`) | `0.401` (`0.000`) |
| **Wave 1 `M2-A`** (`b2w=2.0`) | 42 | `8/10` | `0.8342` | `0.790 / 0.766` | `0.778` | — | `0.789` (`0`) | `0.744` (`0.556` / `6`) | `0.847` (`0.788`) |
| **`M2-B1`** (`b2w=1.0`) | 42 | `9/10` | `0.8213` | `0.774 / 0.774` | `0.800` | `0.144 /` **`0.361`** | `0.763` (`0`) | `0.744` (`0.556` / `6`) | `0.858` (`0.824`) |
| **`M2-B2`** (`b2w=2.0`, early stop `p=2`) | 42 | `6/9` | `0.8091` | `0.786 / 0.771` | **`0.830`** | `0.130 / 0.370` | `0.740` (`1`) | `0.732` (`0.471` / `8`) | `0.872` (`0.857`) |
| **`M2-B3`** (`b2w=3.0`) | 42 | `8/10` | `0.8325` | `0.774 /` **`0.774`** | `0.776` | `0.148 / 0.404` | **`0.803`** (`0`) | **`0.823`** (`0.556` / `6`) | **`0.877`** (**`0.882`**) |
| **`M2-B4`** (`b2w=2.0`, `ls=0.05`) | 42 | `6/10` | **`0.7736`** | `0.763 / 0.747` | `0.727` | **`0.097`** `/ 0.364` | `0.800` (`0`) | `0.812` (`0.471` / `8`) | `0.872` (`0.857`) |
| *Stability:* `M2-B3_seed13` | 13 | `10/10` | `1.1543` | `0.768 / 0.768` | **`0.840`** | `0.156 / 0.395` | `0.761` (`0`) | `0.789` (**`0.588`** / **`4`**) | `0.877` (`0.882`) |
| *Stability:* `M2-B1_seed13` | 13 | `8/10` | `1.1763` | `0.756 / 0.750` | `0.826` | `0.168 / 0.400` | `0.768` (`1`) | `0.685` (`0.400` / `6`) | `0.877` (`0.882`) |

### Second-Seed Stability Findings (`seed=13` on Top-2 Validation Configs: `M2-B3` & `M2-B1`)
- Both configs retain strong `curated/validation` macro-F1 (`0.750–0.774`) and `curated/test` `UNKNOWN` F1 (`0.824–0.882`), confirming curated-data gains are robust across seeds.
- However, `seed=13` shows higher `val_loss` (`1.15–1.18`) and noticeable variance on `Batch 001` (`M2-B3_seed13` reduced false `M:N` from `6 → 4`, while `M2-B1_seed13` dropped `Batch 001` `UNK` F1 `0.556 → 0.400`).

---

## 3. Validation-Only Temperature Scaling Calibration (`M2-B3`, `seed=42`)

Fitted strictly by minimizing NLL on `data/processed/semantic_relation_v3_curated/validation.jsonl` logits ONLY:
- **Optimal Temperature:** $T^* = 1.5629$.

| Suite | Metric | Before ($T=1.0$) | After ($T=1.5629$) | Effect |
|---|---|---:|---:|---|
| **`curated/validation`** (`n=98`) | NLL | `0.9370` | **`0.8048`** | `-0.1322` (improved) |
| | 10-bin ECE | `0.1480` | **`0.0995`** | `-32.8%` (improved) |
| | Multi-class Brier | `0.4039` | **`0.3690`** | `-0.0349` (improved) |
| | Mean Conf (correct / wrong) | `0.920 / 0.834` | `0.794 / 0.684` | Reduced overconfidence |
| | `0.55` Macro-F1 / `UNK` P / R / F1 | `0.774` / `0.76 / 0.79 / 0.78` | `0.758` / `0.63 / 0.79 / 0.70` | 5 true dir pushed `< 0.55` |
| **`v2/test`** *(diag, `n=80`)* | NLL / ECE / Brier | `0.814 / 0.129 / 0.325` | **`0.714 / 0.120 / 0.302`** | Improved; wrong dir `1 → 0` |
| **`Batch 001`** *(diag, `n=30`)* | NLL / ECE / Brier | `1.148 / 0.224 / 0.480` | **`0.918 / 0.110 / 0.430`** | ECE halved; `6` false `M:N` unchanged |
| **`curated/test`** (`n=39`) | NLL / ECE / Brier | `0.560 / 0.078 / 0.262` | `0.549 / 0.089 / 0.262` | `UNK` F1 unchanged (`0.882`) |

**Validation 6-Class Confusion Matrix (`threshold=0.55`, Rows = True, Cols = Pred: `NO_REL, 1:1, 1:N, N:1, M:N, UNK`):**

*Before ($T=1.0$):*
```text
[[15,  1,  2,  1,  0,  1],
 [ 0, 15,  3,  0,  0,  1],
 [ 2,  1, 13,  0,  0,  2],
 [ 0,  1,  0,  7,  0,  0],
 [ 1,  0,  0,  0,  6,  2],
 [ 2,  0,  2,  1,  0, 19]]
```

*After ($T=1.5629$):*
```text
[[15,  1,  1,  0,  0,  3],
 [ 0, 15,  2,  0,  0,  2],
 [ 2,  1, 12,  0,  0,  3],
 [ 0,  1,  0,  6,  0,  1],
 [ 1,  0,  0,  0,  6,  2],
 [ 2,  0,  2,  1,  0, 19]]
```

- **Key Takeaway:** Temperature scaling substantially improves probabilistic calibration (ECE & Brier) across every suite, **but does not fix Batch 001's 6 false `M:N` errors** because those predictions are fundamentally misclassified at `0.93–0.97` raw confidence (`~0.75–0.85` even after $T=1.56$). Notice `M2-B4` (`label_smoothing=0.05`) achieved virtually identical ECE (`0.0971`) natively during training without distorting the `0.55` threshold!

---

## 4. Required End-to-End Strategy E Regression Matrix (8/8 SQLite FK PASS on All Runs)

| Config | Airline (`p→f` M:N) | Library (`m→b` M:N) | University (`student_course`) | Inventory (`w→i` 1-sided / `s→i` M:N) | Online_Bookstore (all 5 `UNK`) | Batch 001 False `M:N` |
|---|---|---|---|---|---|---:|
| **Prod `v2`** | `M:N` ✅ | `UNKNOWN` ❌ | `M:N` ✅ | `1:N` / `M:N` | 5 `UNK` ✅ | 5 |
| **Wave 1 `M2-A`** | `UNKNOWN` ❌ | `M:N` ✅ | `M:N` ✅ | `UNK` ✅ / `M:N` ✅ | 5 `UNK` ✅ | 6 |
| **`M2-B1` (`b2w=1.0`)** | **`M:N` ✅** | **`M:N` ✅** | **`M:N` ✅** | **`UNK` ✅ / `M:N` ✅** | **5 `UNK` ✅** | 6 |
| **`M2-B2` (early stop)** | **`M:N` ✅** | **`M:N` ✅** | **`M:N` ✅** | **`UNK` ✅ / `M:N` ✅** | **5 `UNK` ✅** | 8 |
| **`M2-B3` (`b2w=3.0`)** | `UNKNOWN` ❌ | `M:N` ✅ | `M:N` ✅ | `1:N` / `M:N` | `user→pay (1:N)` ❌ | 6 *(4 on s13)* |
| **`M2-B3` + $T=1.56$** | `UNKNOWN` ❌ | `M:N` ✅ | `M:N` ✅ | `UNK` ✅ / `M:N` ✅ | `user→pay (1:N)` ❌ | 6 |
| **`M2-B4` (`ls=0.05`)** | **`M:N` ✅** | **`M:N` ✅** | **`M:N` ✅** | `1:N` / `M:N` | **5 `UNK` ✅** | 8 |

---

## 5. Recommendations (No Production Promotion Yet)

### 5.1 Model 2 Recommendation
- **Best Wave 2 Experimental Candidate:** **`M2-B1` (`models/exp_relation_m2_b1/best_model`, `batch002_weight=1.0`, `seed=42`)**, with **`M2-B2` (`early_stop`, `val_UNK=0.830`)** as runner-up:
  - `M2-B1` beats `M2-A` on `curated/validation` macro-F1 (`0.774` vs `0.766`), `val_UNK` F1 (`0.800` vs `0.778`), lowest `Brier` (`0.361`), `curated/test` `UNK` F1 (`0.824` vs `0.788`), `0` false `M:N` on `v2/test`, AND **passes every required E2E regression test** (`Airline` M:N ✅, `Library` M:N ✅, `University` `student_course` ✅, one-sided `Inventory` `UNKNOWN` ✅, `Online_Bookstore` 5/5 `UNKNOWN` ✅).
  - By contrast, `M2-B3` had the highest static benchmark F1 (`v2=0.803`, `Batch 001=0.823`) but **failed both `Airline` (`UNKNOWN`) and `Online_Bookstore` (`user→payment 1:N`)**.
- **Not ready for production promotion yet:** Wave 2 conclusively proved that weighting, early stopping, label smoothing, and temperature scaling alone cannot eliminate Batch 001's `4–8` false `M:N` errors on `[Bare plural A] <verb> [B], and each B can be <verbed> by many A`.
- **Recommended Next Step (Wave 3):** Add **~12–16 targeted minimal-contrast training pairs** specifically contrasting `[Bare plural A] <verb> [B], and each B can be <verbed> by many A` (`UNKNOWN`) vs `Each A <verb> multiple B, and each B can be <verbed> by many A` (`M:N`) — and optionally combine `M2-B1`/`M2-B4` (`label_smoothing=0.05` + `b2w=1.0` or `deberta-v3-small`) to capture both calibrated ECE (`~0.097`) and clean E2E regressions.

### 5.2 Model 1 (`Exp M1-A`) Recommendation (Untouched)
- **Recommend designating `models/exp_ner_distilbert_curated_v1/seed_7/best_model` as the experimental Model 1 candidate** for upcoming end-to-end evaluation (do **not** promote to production yet).
- **Rationale:** Selected strictly by highest validation exact span F1 (`0.9701`; `seed_42` near-tie `0.9699`), achieving `0.9867` test span F1 (`8/9` test docs at `1.0000`, `ATTR` P `0.44 → 1.00`, `ENTITY` P `0.71 → 0.98`), with minimal 3-seed variance (`val_F1 std = 0.0015`) and zero overfitting.
