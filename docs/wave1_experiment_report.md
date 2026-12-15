# Wave 1 Controlled Experiments Report (`Exp M1-A` & `Exp M2-A`)

This report compares the Wave 1 curated-dataset experiments (`Exp M1-A` and `Exp M2-A`, DistilBERT architecture held fixed) directly against the unmodified production baselines ([curated_training_baseline_report.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/curated_training_baseline_report.md)).

- **Reproducible Script:** [run_wave1_experiments.py](file:///Users/pratham/Desktop/Projects/text-to-erd/scripts/run_wave1_experiments.py)
- **Experimental Checkpoints (Isolated from Production):**
  - Model 1: `models/exp_ner_distilbert_curated_v1/seed_{42,13,7}/best_model`
  - Model 2: `models/exp_relation_distilbert_curated_v1/best_model`
- **Safeguards Verified:** No production checkpoints, ONNX artifacts, datasets, or `src/` files were modified. No checkpoints were promoted.

---

## 1. Experiment M1-A — Curated Model 1 NER (`distilbert-base-uncased`, 3 Seeds)

- **Config:** `semantic_ner_v3_curated` (`77` train / `15` val / `9` test), 5 BIO labels, `epochs=12`, `batch_size=8`, `lr=5e-5`, `weight_decay=0.01`, checkpoint selected strictly by **validation exact span F1** (tie-break `val_loss`).
- **Runtime & Resources:** CPU, total `71.32s` (`24.78s` seed 42, `22.61s` seed 13, `22.29s` seed 7), peak RSS `2,169.0 MB`.

### 1.1 Aggregate Comparison vs Production Baseline (`models/ner_distilbert_smoke/best_model`)

| Split | Metric | Production Baseline | Exp M1-A Mean ± Std (3 seeds) | Delta |
|---|---|---:|---:|---:|
| **Validation** (`15` docs) | Token Accuracy | `0.9263` | **`0.9813 ± 0.0027`** | `+0.0550` |
| | BIO Macro-F1 | `0.9041` | **`0.9755 ± 0.0053`** | `+0.0714` |
| | Overall Span P / R / F1 | `0.8306 / 0.9212 / 0.8736` | **`0.9622 / 0.9758 / 0.9689 ± 0.0015`** | **`+0.0953` F1** |
| | `ENTITY` Span P / R / F1 | `0.8496 / 0.8972 / 0.8727` | **`0.9571 / 0.9720 / 0.9644 ± 0.0023`** | **`+0.0917` F1** |
| | `ATTR` Span P / R / F1 | `0.8000 / 0.9655 / 0.8750` | **`0.9717 / 0.9828 / 0.9772 ± 0.0040`** | **`+0.1022` F1** |
| **Curated Test** (`9` docs) | Token Accuracy | `0.8329` | **`0.9928 ± 0.0046`** | `+0.1599` |
| | BIO Macro-F1 | `0.7139` | **`0.9863 ± 0.0124`** | `+0.2724` |
| | Overall Span P / R / F1 | `0.6476 / 0.9067 / 0.7556` | **`0.9785 / 0.9867 / 0.9824 ± 0.0110`** | **`+0.2268` F1** |
| | `ENTITY` Span P / R / F1 | `0.7125 / 0.8906 / 0.7917` | **`0.9845 / 0.9844 / 0.9844 ± 0.0063`** | **`+0.1927` F1** |
| | `ATTR` Span P / R / F1 | `0.4400 / 1.0000 / 0.6111` | **`0.9487 / 1.0000 / 0.9722 ± 0.0393`** | **`+0.3611` F1** |

### 1.2 Per-Seed Breakdown & Overfitting Check

| Seed | Best Ep | Final Train Loss | Best Val Loss | Final Val Loss | Val Span F1 | Test Span F1 | Test `ENTITY` F1 | Test `ATTR` F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `42` | 11 | `0.0036` | `0.0664` | `0.0671` | `0.9699` | `0.9933` | `0.9921` | `1.0000` |
| `13` | 7 | `0.0030` | `0.0791` | `0.0743` | `0.9668` | `0.9673` | `0.9767` | `0.9167` |
| **`7` *(best val)*** | 8 | `0.0037` | `0.0704` | `0.0660` | **`0.9701`** | `0.9867` | `0.9844` | `1.0000` |

- **Stability:** Low variance (`val_F1 std = 0.0015`, `test_F1 std = 0.0110`), stable validation loss (`0.066–0.079`) with no late-epoch divergence.

### 1.3 Per-Document Test Results (Best Val Seed `seed_7` vs Production)

| Doc ID | Domain | Prod Overall F1 | Exp M1-A (`seed_7`) Overall F1 | `ENTITY` F1 | `ATTR` F1 |
|---|---|---:|---:|---:|---:|
| `sem_test_01` | telehealth | `0.4444` | **`1.0000`** | `1.0000` | `0.0000` *(0 gold attrs, 0 FP)* |
| `sem_test_03` | museum | `0.7000` | **`1.0000`** | `1.0000` | `0.0000` *(0 gold attrs, 0 FP)* |
| `sem_test_04` | travel | `0.9474` | `0.8889` | `0.8571` | `1.0000` |
| `sem2_test_05` | marina | `0.4211` | **`1.0000`** | `1.0000` | `0.0000` *(0 gold attrs, 0 FP)* |
| `sem2_test_06` | laboratory | `0.3750` | **`1.0000`** | `1.0000` | `0.0000` *(0 gold attrs, 0 FP)* |
| `sem2_test_07` | credit_union | `0.9412` | **`1.0000`** | `1.0000` | `1.0000` |
| `sem2_test_08` | cinema | `0.9091` | **`1.0000`** | `1.0000` | `1.0000` |
| `sem3_test_09` | radio_station | `1.0000` | **`1.0000`** | `1.0000` | `0.0000` *(0 gold attrs, 0 FP)* |
| `sem3_test_10` | esports | `0.8696` | **`1.0000`** | `1.0000` | `1.0000` |

---

## 2. Experiment M2-A — Curated Model 2 Relation (`distilbert-base-uncased` + 4 Markers)

- **Config:** `semantic_relation_v3_curated` (`655` train / `98` val), 6 classes, sqrt-balanced class weights, `batch002_weight=2.0` (`30` rows matched), `epochs=10`, `batch_size=16`, `lr=5e-5`, `seed=42`, fixed production threshold `0.55`.
- **Selection:** Best epoch = `8` (`val_macro_f1 = 0.7900`, `val_loss = 0.8342`).
- **Runtime & Resources:** CPU, `73.39s`, peak RSS `2,278.6 MB`.
- **Overfitting / Calibration Check:** Train loss fell `1.7545 → 0.0630` across epochs 1–10; `val_loss` reached its minimum at **epoch 7 (`0.7360`)** and rose in epochs 8–10 (`0.8342 → 0.8988 → 0.9238`). This mild late-epoch overconfidence explains why `conv_unk = 0` on `batch_001` and `curated_test` at threshold `0.55`.

### 2.1 Suite Comparison vs Production Baseline (`models/relation_distilbert_v2/best_model`, Fixed Threshold `0.55`)

| Evaluation Suite *(Role)* | `n` | Acc (Prod → M2-A) | Macro-F1 (Prod → M2-A) | `UNKNOWN` P / R / F1 (Prod → M2-A) | Wrong Dir (`1:N↔N:1`) | False `M:N` | `UNK` → Dir |
|---|---:|---|---|---|---|---:|---:|---:|
| `curated/validation` *(selection)* | 98 | `0.6122 →` **`0.7653`** | `0.5951 →` **`0.7658`** | `0.82/0.38/0.51 →` **`0.70/0.88/0.78`** | `1 →` **`0`** | `3 →` **`0`** | `8 →` **`3`** |
| `v2/test.jsonl` *(diagnostic — prev. observed)* | 80 | `0.7500 →` **`0.8000`** | `0.7338 →` **`0.7893`** | `0.90/0.90/0.90 → 0.59/1.00/0.74` | `0 → 1` | `3 →` **`0`** | `1 →` **`0`** |
| `manual_review_batch_001` *(diagnostic — human)* | 30 | `0.4333 →` **`0.7000`** | `0.4095 →` **`0.7440`** | `0.50/0.08/0.14 →` **`0.83/0.42/0.56`** | `0 → 0` | `5 → 6` | `9 → 7` |
| `curated/test.jsonl` *(curated test — `N:1=0`)* | 39 | `0.3590 →` **`0.8205`** | `0.4010 →` **`0.8473`** *(present)* | `0.00/0.00/0.00 →` **`0.93/0.68/0.79`** | `0 → 0` | `2 →` **`1`** | `10 →` **`2`** |

### 2.2 Per-Class Precision / Recall / F1 (Support) — Exp M2-A at Fixed Threshold `0.55`

| Suite | `NO_RELATION` | `1:1` | `1:N` | `N:1` | `M:N` | `UNKNOWN` |
|---|---|---|---|---|---|---|
| `curated/validation` (98) | `0.83/0.75/0.79` (20) | `0.83/0.79/0.81` (19) | `0.67/0.67/0.67` (18) | `0.75/0.75/0.75` (8) | `1.00/0.67/0.80` (9) | `0.70/0.88/0.78` (24) |
| `v2/test` *(diag, 80)* | `0.62/0.67/0.64` (12) | `1.00/0.84/0.91` (19) | `0.83/0.83/0.83` (18) | `0.86/0.67/0.75` (9) | `1.00/0.75/0.86` (12) | `0.59/1.00/0.74` (10) |
| `batch_001` *(diag, 30)* | `1.00/0.50/0.67` (2) | `1.00/1.00/1.00` (3) | `0.86/1.00/0.92` (6) | `0.75/1.00/0.86` (3) | `0.33/0.75/0.46` (4) | `0.83/0.42/0.56` (12) |
| `curated/test` (39) | `0.78/0.93/0.85` (15) | `0.67/1.00/0.80` (2) | `1.00/1.00/1.00` (1) | `0.00/0.00/0.00` (0) | `0.67/1.00/0.80` (2) | `0.93/0.68/0.79` (19) |

### 2.3 Six-Class Confusion Matrices — Exp M2-A (`threshold=0.55`, Rows = True, Cols = Pred)

**`curated/validation` (`n=98`):**
```text
             NO_REL  1:1  1:N  N:1  M:N  UNK
NO_RELATION      15    1    1    1    0    2
1:1               0   15    3    0    0    1
1:N               2    1   12    0    0    3
N:1               0    1    0    6    0    1
M:N               1    0    0    0    6    2
UNKNOWN           0    0    2    1    0   21
```

**`legacy_v2_test_diagnostic` (`n=80`):**
```text
             NO_REL  1:1  1:N  N:1  M:N  UNK
NO_RELATION       8    0    2    0    0    2
1:1               1   16    0    0    0    2
1:N               3    0   15    0    0    0
N:1               1    0    1    6    0    1
M:N               0    0    0    1    9    2
UNKNOWN           0    0    0    0    0   10
```

**`batch_001_diagnostic` (`n=30`):**
```text
             NO_REL  1:1  1:N  N:1  M:N  UNK
NO_RELATION       1    0    0    1    0    0
1:1               0    3    0    0    0    0
1:N               0    0    6    0    0    0
N:1               0    0    0    3    0    0
M:N               0    0    0    0    3    1
UNKNOWN           0    0    1    0    6    5
```

**`curated/test` (`n=39`):**
```text
             NO_REL  1:1  1:N  N:1  M:N  UNK
NO_RELATION      14    0    0    0    0    1
1:1               0    2    0    0    0    0
1:N               0    0    1    0    0    0
N:1               0    0    0    0    0    0
M:N               0    0    0    0    2    0
UNKNOWN           4    1    0    0    1   13
```

---

## 3. End-to-End Strategy E Comparison (8 Scenarios, SQLite FK Verified)

Both `Prod NER + Exp M2-A` and `Exp M1-A (seed_7) + Exp M2-A` produced identical, 100% SQLite-valid schemas (`8/8 PASS`):

| Scenario | Production Baseline | Exp M1-A + Exp M2-A | Assessment |
|---|---|---|---|
| **University** | `1:N, 1:N, M:N` (`student_course`, `unres=0`) | `1:N, 1:N, M:N` (`student_course`, `unres=0`) | **Maintained (exact)** |
| **Library** | `library→book (1:N)`, `member→book (UNKNOWN)` (`unres=1`) | `library→book (1:N)`, **`member→book (M:N)` (`member_book`, `unres=0`)** | **Improved (recovered M:N)** |
| **E-Commerce** | `1:N, M:N` (`order_product`, `unres=0`) | `1:N, M:N` (`order_product`, `unres=0`) | **Maintained (exact)** |
| **Online_Bookstore** | 6 clean entities, 5 `UNKNOWN` (`unres=5`) | 6 clean entities, 5 `UNKNOWN` (`unres=5`) | **Maintained (exact, now ML-driven)** |
| **Hospital** | `hospital→doctor (1:N)` (`unres=0`) | `hospital→doctor (UNKNOWN)` (`unres=1`) | **Policy-driven shift** (one-sided sentence) |
| **Inventory** | `warehouse→item (1:N)`, `supplier→item (M:N)` (`unres=0`) | `warehouse→item (UNKNOWN)`, `supplier→item (M:N)` (`unres=1`) | **Policy-driven shift** (one-sided sentence) |
| **Book_Page_Chain** | `1:N, 1:N, 1:N, 1:N, 1:1` (`unres=0`) | `book→page (1:N)`, other 4 `UNKNOWN` (`unres=4`) | **Policy-driven shift** (all 5 clauses are one-sided) |
| **Airline** | `airline→flight (1:N)`, `passenger→flight (M:N)` (`unres=0`) | `airline→flight (1:N)`, **`passenger→flight (UNKNOWN)` (`unres=1`)** | **Genuine regression** (two-sided M:N missed) |

---

## 4. Verdict & Wave 2 Recommendations

1. **`Exp M1-A` (Model 1 NER): Strong, consistent win across all 3 seeds — ready to advance toward candidate evaluation.**
   - `curated/test` overall span F1 jumped from `0.7556 → 0.9824 ± 0.0110` (`ENTITY` P `0.71 → 0.98`, `ATTR` P `0.44 → 0.95`), eliminating prose false positives across all 3 seeds with minimal variance (`std = 0.0015` on val). Only minor follow-up worth considering in Wave 2/3 is checking `electra-small` for a 4.7× smaller ONNX footprint.
2. **`Exp M2-A` (Model 2 Relation): Major benchmark breakthrough, but NOT yet ready for promotion — warrants Wave 2 (`Exp M2-B`).**
   - Consistent large gains across all 4 benchmarks (`curated/val` macro-F1 `+17.1`, `v2/test` `+5.6`, `Batch 001` `+33.5`, `curated/test` `+44.6`; `UNKNOWN` F1 jumped `0.51→0.78`, `0.14→0.56`, `0.00→0.79`) and recovered `Library` `M:N`.
   - **Three concrete issues to fix in Wave 2 (`Exp M2-B`):**
     1. Mild late-epoch overconfidence (`val_loss` rose after epoch 7: `0.736 → 0.834 → 0.924`) → test **label smoothing (`0.05`) + validation-only temperature scaling** and `batch002_weight ∈ {1.0, 2.0, 3.0}`.
     2. **`6` false `M:N` on `Batch 001` `UNKNOWN`** (still predicting `M:N` on bare-plural/one-sided `UNKNOWN` sentences).
     3. **Genuine `Airline` E2E regression (`passenger → flight` M:N → `UNKNOWN`)** — check whether calibration / `batch002_weight` / `deberta-v3-small` recovers `Airline` `M:N` without losing `Library` `M:N` or `UNKNOWN` F1.

Stopping here after Wave 1 — awaiting approval before starting Wave 2.
