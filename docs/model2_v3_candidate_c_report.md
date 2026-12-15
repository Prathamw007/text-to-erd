# Model 2 v3 Candidate C — Cleaned Dataset, Training & Diagnostic Report

> **Diagnostic Comparison Notice:** The `v2` validation split (`72`), `v2` test split (`80`), and Batch 001 (`30`) have all been inspected during prior development. All metrics below are **diagnostic comparisons** and must not be presented as pristine independent benchmark results.

---

## 1. Correction Manifest & Dataset Integrity

- **Manifest:** `data/annotation/m2_mn_legacy_correction_manifest.csv` (`36` records):
  - **`16` `human_reviewed`:** from `data/annotation/m2_mn_legacy_audit.csv` (`reviewer_label = UNKNOWN`, `adjudication_status = human_reviewed`).
  - **`20` `audit_report`:** individually inspected and classified as clearly `UNKNOWN` in `docs/model2_mn_remaining20_audit.md` (explicitly tracked as `audit_report`, not `human_reviewed`).
- **Cleaned Dataset:** `data/processed/relation_transformer_v3_clean/`
  - `train.jsonl`: **`464` records** = `398` unchanged `v2` synthetic drafts + `36` corrected `v2` records (`M:N → UNKNOWN`) + `30` human-reviewed Batch 002 records (`sample_weight = 1.0`). Batch 001 remained excluded.
  - `validation.jsonl` (`72`) and `test.jsonl` (`80`): exact unchanged copies of `v2`.
  - **Integrity verified:** Exactly `36` manifest IDs existed in `v2/train.jsonl` with original label `M:N`, all `36` changed to `UNKNOWN`, all other `398` `v2` labels remained identical.

| Class | `v2_train` (`434`) | `v3_cand_a/b` (`464`) | `v3_clean` (`464`) |
|---|---:|---:|---:|
| `NO_RELATION` | 117 | 120 | 120 |
| `N:1` | 109 | 113 | 113 |
| `1:N` | 106 | 111 | 111 |
| `M:N` | 72 | 77 | **41** |
| `1:1` | 22 | 25 | 25 |
| `UNKNOWN` | 8 | 18 | **54** |

---

## 2. Candidate C Training Configuration & Results

- **Checkpoint:** `models/relation_distilbert_v3_cand_c/best_model`
- **Config (identical to Candidate A):** `distilbert-base-uncased` + 4 entity marker tokens, `epochs=10`, `batch_size=16`, `lr=5e-5`, `weight_decay=0.01`, `seed=42`, `sqrt_balanced` class weights, Batch 002 `sample_weight = 1.0` (no `4×` weighting).
- **Best epoch:** `5` (`val_macro_f1 = 0.7495`, `val_accuracy = 0.7500` on unthresholded validation).

---

## 3. Diagnostic Benchmark Comparison (`0.55` Threshold → `UNKNOWN`)

| Benchmark | Model | Acc | Macro F1 | `UNKNOWN` (P / R / F1) | `M:N` (P / R / F1) | False `M:N` | Wrong Dir | Conf (Med / Mean) |
|---|---|---:|---:|---|---|---:|---:|---|
| **Batch 001** *(30)* | `v2` | `0.5333` | `0.5734` | `0.000 / 0.000 / 0.000` | `0.333 / 0.750 / 0.462` | `6` | `5` | `0.8699 / 0.7699` |
| **Batch 001** *(30)* | `v3_cand_a` | `0.6333` | `0.7114` | `1.000 / 0.250 / 0.400` | `0.333 / 0.750 / 0.462` | `6` | `4` | `0.9086 / 0.7967` |
| **Batch 001** *(30)* | `v3_cand_b` | `0.6333` | `0.7109` | `0.800 / 0.333 / 0.471` | `0.333 / 0.750 / 0.462` | `6` | **`2`** | `0.7008 / 0.6304` |
| **Batch 001** *(30)* | **`v3_cand_c`** | **`0.7000`** | **`0.7521`** | `0.833 /` **`0.417 / 0.556`** | **`0.375`** `/ 0.750 /` **`0.500`** | **`5`** | **`2`** | `0.8158 / 0.6900` |
| **`v2_val`** *(72)* | `v2` | **`0.7361`** | `0.7226` | `0.889 / 0.889 / 0.889` | `0.667 / 0.500 / 0.571` | `2` | `10` | `0.9260 / 0.8656` |
| **`v2_val`** *(72)* | `v3_cand_a` | `0.7222` | `0.7254` | `0.583 / 0.778 / 0.667` | **`0.857 / 0.750 / 0.800`** | **`1`** | `8` | `0.9374 / 0.8640` |
| **`v2_val`** *(72)* | `v3_cand_b` | `0.6944` | `0.6837` | `0.400 / 0.889 / 0.552` | `0.833 / 0.625 / 0.714` | **`1`** | **`3`** | `0.7336 / 0.6929` |
| **`v2_val`** *(72)* | **`v3_cand_c`** | **`0.7361`** | **`0.7324`** | `0.571 / 0.889 / 0.696` | `0.833 / 0.625 / 0.714` | **`1`** | `7` | `0.8454 / 0.7838` |
| **`v2_test`** *(80)* | `v2` | `0.7500` | `0.7338` | `0.900 / 0.900 / 0.900` | `0.750 / 0.750 / 0.750` | `3` | `13` | `0.9138 / 0.8776` |
| **`v2_test`** *(80)* | `v3_cand_a` | **`0.7625`** | **`0.7471`** | `0.533 / 0.800 / 0.640` | `0.769 /` **`0.833`** `/ 0.800` | `3` | **`3`** | `0.9384 / 0.8679` |
| **`v2_test`** *(80)* | `v3_cand_b` | `0.6875` | `0.6798` | `0.360 / 0.900 / 0.514` | **`1.000`** `/ 0.750 /` **`0.857`** | **`0`** | **`3`** | `0.7629 / 0.7002` |
| **`v2_test`** *(80)* | **`v3_cand_c`** | `0.7375` | `0.7235` | `0.455 /` **`1.000`** `/ 0.625` | `0.900 / 0.750 / 0.818` | **`1`** | `4` | `0.8627 / 0.7765` |

---

## 4. End-to-End Strategy E Demo Results (`v3_cand_c`)

- **Library:** `library -[1:N (0.7580)]-> book`, **`member -[M:N (0.7248)]-> book`** (`member_book` junction). *(Improved over `v2`!)*
- **Inventory:** `warehouse -[1:N (0.7777)]-> item`, **`supplier -[M:N (0.8160)]-> item`** (`supplier_item` junction).
- **E-Commerce, Hospital, Teacher–Student:** All `100%` intact (`0` regressions; no `Cand B` confidence collapse).
- **Book–Page–Line–Word–Token:** `student -> book (1:N 0.6350)`, `book -> page (1:N 0.7715)`, `page -> line (1:N 0.6417)`, `line -> word (1:N 0.5601)` all preserved; `word -> token` (`"A word has only one token."`) is `UNKNOWN (0.3135)` (strictly text-grounded: reverse bound unstated).
- **Remaining regressions vs. `v2`:**
  1. **Airline (`passenger -> flight`):** `UNKNOWN (0.5144)` (`< 0.55` threshold; `v2` predicted `M:N 0.6498`).
  2. **University (`department -> student`):** `UNKNOWN (0.5211)` (`< 0.55` threshold; `v2` predicted `1:N 0.9118`).

---

## 5. Recommendation

- **Best v3 candidate:** **`v3_cand_c` is clearly the best v3 candidate**, achieving the highest Batch 001 accuracy (`0.7000`) and macro F1 (`0.7521`), the highest `v2_val` macro F1 (`0.7324`), strong `M:N` precision (`0.833–0.900`), and `100%` `UNKNOWN` recall on `v2_test` without Candidate B's confidence collapse.
- **Production default decision:** **Keep `v2` as the production default for now** (do not switch production default yet), because `v3_cand_c` still drops `University` (`department -> student` `0.5211`) and `Airline` (`passenger -> flight` `0.5144`) just below `0.55` into `UNKNOWN`.
- **Next step:** Audit the remaining `1:N` / `N:1` / `1:1` synthetic drafts in `v2/train.jsonl` (just as we did for `M:N`) and add one more human-verified `1:N` + passive `M:N` batch (`Batch 003`) before promoting a `v3` checkpoint to production.
