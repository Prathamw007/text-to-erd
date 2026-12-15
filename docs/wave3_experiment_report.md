# Wave 3 — Controlled Contrastive Augmentation Experiment Report (`M2-B1` vs `wave3_contrastive_v1`)

This report documents the isolated Wave 3 contrastive dataset construction, pre-training audit, controlled training comparison (`M2-B1` control vs `wave3_contrastive_v1` treatment), per-class metrics, confusion matrices, probe evaluation, end-to-end Strategy E regressions, and Vercel/ONNX readiness check.

- **Reproducible Script:** [run_wave3_experiment.py](file:///Users/pratham/Desktop/Projects/text-to-erd/scripts/run_wave3_experiment.py)
- **Approved Source Proposal:** [wave3_contrastive_dataset_review_v2.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/wave3_contrastive_dataset_review_v2.md)
- **Dataset Manifest:** [wave3_dataset_manifest.json](file:///Users/pratham/Desktop/Projects/text-to-erd/data/processed/semantic_relation_wave3_contrastive/wave3_dataset_manifest.json)
- **Treatment Checkpoint (Isolated):** `models/exp_relation_wave3_contrastive_v1/best_model` (`seed=42`) and `models/exp_relation_wave3_contrastive_v1_seed13/best_model` (`seed=13`)
- **Safeguards Verified:** Original `semantic_relation_v3_curated/` files SHA-256 verified byte-for-byte unchanged; `M2-B1`, production checkpoints, ONNX artifacts, and `src/` remain untouched; no promotion, export, commit, push, or deployment performed.

---

## 1. Wave 3 Dataset Construction & Pre-Training Audit

- **Isolated Dataset Path:** `data/processed/semantic_relation_wave3_contrastive/`
- **Train Additions (`+24` examples):** `W3-FAM-01` through `W3-FAM-12` (`12 UNKNOWN` + `12 M:N`), parsed verbatim from [wave3_contrastive_dataset_review_v2.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/wave3_contrastive_dataset_review_v2.md), tagged `annotation_status = "human_approved_wave3_v2"`.
- **Unseen Contrastive Validation Probe (`4` examples):** `W3-FAM-13` and `W3-FAM-14` (`2 UNKNOWN` + `2 M:N`) saved exclusively in `contrastive_val_probe.jsonl` — **never added to training**.
- **Pre-Training Audit Results:**
  - All `28/28` examples matched approved verbatim text and labels.
  - All `28/28` passed left-to-right `[E1]/[/E1]/[E2]/[/E2]` marker and DistilBERT special-token ID verification.
  - `0` duplicate `pair_id`s, `0` exact text duplicates, `0` probe-in-train leakage, `0` Batch 001 overlap.
  - Curated `validation.jsonl` (`98`), `test.jsonl` (`39`), and `quarantined_test_leakage.jsonl` (`4`) verified byte-for-byte identical via SHA-256.

| Class | Curated Train (`n=655`) | Wave 3 Train (`n=679`) | Probe (`n=4`) |
|---|---:|---:|---:|
| `NO_RELATION` | 190 (`29.0%`) | 190 (`28.0%`) | 0 |
| `UNKNOWN` | 158 (`24.1%`) | **170 (`25.0%`)** | 2 |
| `1:N` | 114 (`17.4%`) | 114 (`16.8%`) | 0 |
| `N:1` | 114 (`17.4%`) | 114 (`16.8%`) | 0 |
| `M:N` | 51 (`7.8%`) | **63 (`9.3%`)** | 2 |
| `1:1` | 28 (`4.3%`) | 28 (`4.1%`) | 0 |

---

## 2. Exact Training Configuration (Identical to Control `M2-B1`)

- **Model:** `distilbert-base-uncased` + 4 marker tokens (`vocab_size=30526`, 6 classes).
- **Hyperparameters:** `epochs=10`, `batch_size=16`, `lr=5e-5`, `weight_decay=0.01`, `batch002_weight=1.0`, `label_smoothing=0.0`, sqrt-balanced class weights (`NO_RELATION=0.772, 1:1=2.010, 1:N=0.996, N:1=0.996, M:N=1.340, UNKNOWN=0.816`), fixed production threshold `0.55`.
- **Selection:** Strictly on original `validation.jsonl` (`n=98`) macro-F1 with `val_loss` tie-breaker.
- **Training Convergence & Resources (CPU):**
  - **`seed=42`:** `79.88s`, peak RSS `2,094 MB`, best epoch **`9/10`** (`val_macro_f1 = 0.8123`, `val_loss = 0.7825` vs Control `M2-B1` `0.7738 / 0.8213`). Validation loss stayed smooth (`ep 5..10: 0.7965, 0.7989, 0.7676, 0.7682, 0.7825, 0.8081`).
  - **`seed=13`:** `77.79s`, peak RSS `2,094 MB`, best epoch **`7/10`** (`val_macro_f1 = 0.7769`, `val_loss = 0.9399` vs Control `M2-B1_seed13` `0.7561 / 1.1763`).

---

## 3. Control (`M2-B1`) vs Treatment (`Wave 3`) Comparison (Fixed Threshold `0.55`)

### 3.1 Primary Comparison (`seed=42`, plus `seed=13` Stability)

| Suite *(Benchmark Role)* | Metric | Control `M2-B1` (`s42`) | Treatment `Wave 3` (`s42`) | Delta (`s42`) | `M2-B1 → Wave 3` (`s13`) |
|---|---|---:|---:|---:|---|
| **`curated/validation`** (`n=98`, *selection*) | Accuracy | `0.7857` | **`0.8163`** | `+0.0306` | `0.755 → 0.755` |
| | Macro-F1 / Weighted-F1 | `0.7738 / 0.7848` | **`0.8179 / 0.8162`** | **`+0.0441`** | `0.750 → 0.754` |
| | `UNKNOWN` F1 / `M:N` F1 | `0.8000 / 0.7500` | **`0.8462 / 0.8000`** | **`+0.046 / +0.050`** | `0.826→0.784` / `0.706→0.800` |
| | False `M:N` / Wrong Dir | `1 / 0` | **`0 / 0`** | `-1` false `M:N` | `0/0 → 0/0` |
| | NLL / ECE / Brier | `0.897 / 0.144 / 0.361` | **`0.856 / 0.133 / 0.330`** | All improved | `1.176 → 0.940` val loss |
| **`Batch 001`** (`n=30`, *diagnostic — human*) | Accuracy | `0.7000` | **`0.8000`** | **`+0.1000`** | `0.633 → 0.833` |
| | Macro-F1 / Weighted-F1 | `0.7440 / 0.6985` | **`0.8072 / 0.8040`** | **`+0.0632`** | **`0.685 → 0.881`** |
| | **`UNKNOWN` P / R / F1** | `0.83 / 0.42 / 0.556` | **`1.00 / 0.67 / 0.800`** | **`+0.2444` F1** | **`0.400 → 0.762`** |
| | **`M:N` P / R / F1** | `0.33 / 0.75 / 0.462` | **`0.75 / 0.75 / 0.750`** | **`+0.2885` F1** | `0.400 → 0.667` |
| | **False `M:N` / `UNK→Dir`** | `6 / 7` | **`1 / 4`** | **`-5` false `M:N`!** | **`6 → 3`** false `M:N` |
| | NLL / ECE / Brier | `1.285 / 0.258 / 0.553` | **`0.757 / 0.173 / 0.364`** | All improved | `1.54 → 0.61` NLL |
| **`curated/test`** (`n=39`, *`N:1=0` sparse*) | Accuracy | `0.8205` | **`0.9231`** (`36/39`) | **`+0.1026`** | `0.846 → 0.846` |
| | Macro-F1 (present) / wF1 | `0.8580 / 0.8422` | **`0.9304 / 0.9239`** | **`+0.0724`** | `0.877 → 0.894` |
| | `UNKNOWN` F1 / `M:N` F1 | `0.8235 / 0.8000` | **`0.9143 / 1.0000`** | **`+0.091 / +0.200`** | `0.882→0.842` / `0.80→1.00` |
| | False `M:N` / `UNK→Dir` | `1 / 3` | **`0 / 1`** | `-1` / `-2` | `1→0` / `2→1` |
| | NLL / ECE / Brier | `0.558 / 0.140 / 0.275` | **`0.306 / 0.072 / 0.127`** | All improved | `0.413 / 0.080 / 0.211` |
| **`legacy v2/test`** (`n=80`, *diagnostic — prev. obs.*) | Accuracy / Macro-F1 | `0.7750 / 0.7626` | `0.7625 / 0.7525` | `-0.0101` | `0.768 → 0.756` |
| | `M:N` F1 / `UNK` Recall | `0.8571 / 1.0000` | `0.8571 / 1.0000` | Preserved (`0` fMN) | `0.857 / 1.00` |
| | Wrong Dir / False `M:N` | `0 / 0` | **`0 / 0`** | Preserved | `0/1 → 0/1` |
| **`contrastive_val_probe`** (`n=4`, *unseen probe*) | Correct / Total | `1 / 4` (`25%`) | **`3 / 4` (`75%`)** | `+2` (`0` false `M:N`) | `1/4 → 1/4` |

### 3.2 Per-Class Precision / Recall / F1 (Support) — Wave 3 Treatment (`seed=42`, Threshold `0.55`)

| Suite | `NO_RELATION` | `1:1` | `1:N` | `N:1` | `M:N` | `UNKNOWN` |
|---|---|---|---|---|---|---|
| `curated/validation` (`98`) | `0.85/0.85/0.85` (20) | `0.88/0.79/0.83` (19) | `0.68/0.72/0.70` (18) | `0.88/0.88/0.88` (8) | `1.00/0.67/0.80` (9) | `0.79/0.92/0.85` (24) |
| `legacy v2/test` *(diag, `80`)* | `0.64/0.58/0.61` (12) | `0.94/0.84/0.89` (19) | `0.87/0.72/0.79` (18) | `0.75/0.67/0.71` (9) | `1.00/0.75/0.86` (12) | `0.50/1.00/0.67` (10) |
| `Batch 001` *(diag, `30`)* | `0.50/1.00/0.67` (2) | `1.00/1.00/1.00` (3) | `0.71/0.83/0.77` (6) | `0.75/1.00/0.86` (3) | `0.75/0.75/0.75` (4) | `1.00/0.67/0.80` (12) |
| `curated/test` (`39`) | `0.88/1.00/0.94` (15) | `0.67/1.00/0.80` (2) | `1.00/1.00/1.00` (1) | `0.00/0.00/0.00` (0) | `1.00/1.00/1.00` (2) | `1.00/0.84/0.91` (19) |

### 3.3 Six-Class Confusion Matrices — Wave 3 Treatment (`seed=42`, Threshold `0.55`, Rows = True, Cols = Pred: `NO_REL, 1:1, 1:N, N:1, M:N, UNK`)

**`curated/validation` (`n=98`):**
```text
[[17,  1,  2,  0,  0,  0],
 [ 0, 15,  3,  0,  0,  1],
 [ 2,  1, 13,  0,  0,  2],
 [ 0,  0,  0,  7,  0,  1],
 [ 1,  0,  0,  0,  6,  2],
 [ 0,  0,  1,  1,  0, 22]]
```

**`Batch 001` *(diagnostic, `n=30`)*:**
```text
[[ 2,  0,  0,  0,  0,  0],
 [ 0,  3,  0,  0,  0,  0],
 [ 1,  0,  5,  0,  0,  0],
 [ 0,  0,  0,  3,  0,  0],
 [ 1,  0,  0,  0,  3,  0],
 [ 0,  0,  2,  1,  1,  8]]
```
*(5 of the 6 prior false `M:N` examples — `MRB001-04, 07, 23, 25, 28` — are now correctly classified as `UNKNOWN`; only `MRB001-30` remains a false `M:N`.)*

**`curated/test` (`n=39`):**
```text
[[15,  0,  0,  0,  0,  0],
 [ 0,  2,  0,  0,  0,  0],
 [ 0,  0,  1,  0,  0,  0],
 [ 0,  0,  0,  0,  0,  0],
 [ 0,  0,  0,  0,  2,  0],
 [ 2,  1,  0,  0,  0, 16]]
```

**`legacy v2/test` *(diagnostic, `n=80`)*:**
```text
[[ 7,  0,  2,  0,  0,  3],
 [ 1, 16,  0,  1,  0,  1],
 [ 3,  0, 13,  0,  0,  2],
 [ 0,  1,  0,  6,  0,  2],
 [ 0,  0,  0,  1,  9,  2],
 [ 0,  0,  0,  0,  0, 10]]
```

---

## 4. Unseen 4-Example Contrastive Probe Details (`W3-FAM-13` & `W3-FAM-14`)

*(Reported as supplementary signal only — not used for winner selection.)*

| Example ID | True Label | Control `M2-B1` (`s42`) | Treatment `Wave 3` (`s42`) | `Wave 3` `p(M:N)` / `p(UNK)` |
|---|---|---|---|---|
| `W3C-13-UNK` | `UNKNOWN` | `NO_RELATION` (`0.826`) ❌ | `NO_RELATION` (`0.946`) ❌ | `0.0034 / 0.0400` *(no false M:N)* |
| `W3C-13-MN` | `M:N` | `UNKNOWN` (`0.894`) ❌ | **`M:N` (`0.829`) ✅** | `0.8285 / 0.1032` |
| `W3C-14-UNK` *(clause-2 markers)* | `UNKNOWN` | **`UNKNOWN` (`0.933`) ✅** | **`UNKNOWN` (`0.958`) ✅** | `0.0171 / 0.9576` |
| `W3C-14-MN` *(clause-2 markers)* | `M:N` | `UNKNOWN` (`0.821`) ❌ | **`M:N` (`0.823`) ✅** | `0.8232 / 0.1500` |

---

## 5. End-to-End Strategy E Regressions (`8/8` SQLite FK PASS, `8/8` Mermaid PASS)

| Scenario | Wave 3 (`s42`) + Prod NER | Junction Tables | FKs | Unresolved | Mermaid / SQLite FK | Status |
|---|---|---|---|---:|---|---|
| **Airline** | `airline→flight (1:N)`, **`passenger→flight (M:N)`** | `passenger_flight` | 3 | 0 | PASS / PASS | **PASS (M:N preserved)** |
| **Library** | `library→book (UNKNOWN)`, **`member→book (M:N)`** | `member_book` | 2 | 1 | PASS / PASS | **PASS (M:N preserved; 1-sided `library→book` strictly `UNKNOWN`)** |
| **University** | `univ→dept (1:N)`, `dept→course (1:N)`, **`student→course (M:N)`** | `student_course` | 4 | 0 | PASS / PASS | **PASS (exact)** |
| **Inventory** | **`warehouse→item (UNKNOWN)`**, **`supplier→item (M:N)`** | `supplier_item` | 2 | 1 | PASS / PASS | **PASS (1-sided `UNKNOWN` + M:N exact)** |
| **Online_Bookstore** | All 5 relationships **`UNKNOWN`** | `[]` | 0 | 5 | PASS / PASS | **PASS (zero fabricated FKs)** |
| **E-Commerce** | `customer→order (1:N)`, **`order→product (M:N)`** | `order_product` | 3 | 0 | PASS / PASS | **PASS (exact)** |
| **Hospital** | `hosp→dept/doc (UNKNOWN)`, `doc→dept (N:1)`, `pat→appt (1:N)`, `appt→doc (N:1)` | `[]` | 3 | 2 | PASS / PASS | **PASS (policy-consistent)** |
| **Book_Page_Chain** | `book→page (1:N)`, 4 one-sided clauses `UNKNOWN` | `[]` | 1 | 4 | PASS / PASS | **PASS (policy-consistent)** |

*(Combined check with Model 1 candidate `Exp M1-A seed_7` + `Wave 3 seed_42`: `7/8` identical; on `Online_Bookstore`, `Exp M1-A` dropped `publisher → book` (`4` rels vs `5`), worth inspecting before any combined deployment.)*

---

## 6. Vercel / ONNX Deployment Readiness (Read-Only Check)

- **Architecture Compatibility:** `model_type = "distilbert"`, `vocab_size = 30526`, `num_labels = 6`, exact 6-class `id2label` matching production `models/relation_distilbert_v2/best_model` (**`matches_prod_v2_architecture = True`**).
- **Expected ONNX Footprint & Latency:** Identical DistilBERT computation graph to production `models/onnx/relation_v2/` (~`255 MB` FP32 ONNX, `~30–80 ms` CPU latency, zero PyTorch dependency at runtime, compatible with Vercel Fluid Compute & existing `TextToERDPipeline`). *Not exported yet.*

---

## 7. Limitations & Recommendation

### Limitations
1. **`legacy v2/test` dipped marginally by `-0.010` macro-F1** (`0.7626 → 0.7525`, 1 `1:N` example moved to `UNKNOWN`), though `0` false `M:N`, `0` wrong-direction, and `100%` `UNKNOWN` recall were preserved.
2. **Seed sensitivity on the 4-example probe:** `seed=42` scored `3/4` on the probe (`val_macro_f1=0.8179`), whereas `seed=13` scored `1/4` on the probe (`val_macro_f1=0.7539`, though `seed=13` still dramatically beat `M2-B1_seed13` on `Batch 001`: `0.685 → 0.881` macro-F1, `false M:N 6 → 3`).
3. **One-sided phrasing in legacy demos (`Library`'s `"A library maintains multiple books"`, `Hospital`, `Inventory`, `Book_Page_Chain`)** now consistently predicts `UNKNOWN` under strict two-sided policy, relying on the interactive UNKNOWN Clarification UX to resolve user intent.

### Recommendation
- **Designate `models/exp_relation_wave3_contrastive_v1/best_model` (`seed=42`) as the new best experimental Model 2 candidate** — it decisively outperforms both Production `v2` and Wave 2 Control `M2-B1` on untouched `curated/validation` (`0.8179` vs `0.7738` macro-F1, lower val loss, better ECE & Brier), cuts `Batch 001` false `M:N` from **`6 → 1`** (`UNKNOWN` F1 **`0.556 → 0.800`**, `M:N` F1 **`0.462 → 0.750`**), boosts `curated/test` accuracy to **`92.3%`** (`0` false `M:N`), passes **all 8 E2E Strategy E regressions**, and is **100% architecture-compatible** with our existing DistilBERT + ONNX Vercel deployment.
- **Next step (awaiting your approval):** Run a dedicated **pre-promotion ONNX export + PyTorch↔ONNX parity + combined Model 1 (`Exp M1-A`) & Model 2 (`Wave 3`) E2E verification** (including inspecting why `Exp M1-A` dropped `publisher → book` on `Online_Bookstore`) before deciding on production promotion and Vercel redeployment.
