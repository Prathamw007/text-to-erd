# Phase 1 — Training Pipeline Audit & Production Baseline Report

This report establishes the **unmodified production baseline** before running any controlled training experiments on the approved curated datasets (`data/processed/semantic_ner_v3_curated/` and `data/processed/semantic_relation_v3_curated/`).

No models were trained, no checkpoints or ONNX artifacts were modified, no datasets were altered, and no thresholds were tuned.

---

## 1. Current Production Checkpoints & SHA-256 Hashes

| Role | Checkpoint Path | Model / Vocab | `model.safetensors` Size | `model.safetensors` SHA-256 (prefix) | `config.json` SHA-256 (prefix) |
|---|---|---|---:|---|---|
| **Model 1 (NER)** | `models/ner_distilbert_smoke/best_model` | `distilbert`, vocab `30522`, 5 labels (`O, B-ENTITY, I-ENTITY, B-ATTR, I-ATTR`) | 265,479,244 B | `e5f10772c920a4da` | `2e16fa9e4ab48a03` |
| **Model 2 (Relation)** | `models/relation_distilbert_v2/best_model` | `distilbert`, vocab `30526` (+4 markers), 6 labels (`NO_RELATION, 1:1, 1:N, N:1, M:N, UNKNOWN`) | 267,857,160 B | `63283ef393f7c1f7` | `38c69a922960ae31` |

- **Inference configuration (`src/inference/pipeline.py`):** PyTorch default backend, Strategy E multi-mention relation inference (`use_multi_mention_relations=True`), production confidence threshold `0.55` (downgrades non-`NO_RELATION`/non-`UNKNOWN` predictions with confidence `< 0.55` to `UNKNOWN`).

---

## 2. Training Pipeline Audit

| Component | Model 1 (`src/ml/ner/train.py`) | Model 2 (`scripts/train_relation_v3_experiment.py`) |
|---|---|---|
| Base backbone | `distilbert-base-uncased` | `distilbert-base-uncased` + `resize_token_embeddings(30526)` for `[E1]`, `[/E1]`, `[E2]`, `[/E2]` |
| Data loader & collator | `_BIODataset` + `DataCollatorForTokenClassification` (`input_ids`, `attention_mask`, `labels`) | `_WeightedDataset` + `DataCollatorWithPadding` (`input_ids`, `attention_mask`, `labels`, `sample_weights`) |
| Loss & weighting | Unweighted HuggingFace token `CrossEntropyLoss` (ignores `-100`) | Sqrt-balanced class weights `min(w^0.5, 5.0)` × per-sample `batch002_weight` (`manual_review_batch_002` provenance check) |
| Optimizer & schedule | `AdamW` (`lr=5e-5`, `wd=0.01`) + linear warmup (`10%`) | `AdamW` (`lr=5e-5`, `wd=0.01`) + linear warmup (`10%`) |
| Checkpoint selection | Best validation F1 (`best_val_f1`) — **test split never used for selection** | Best validation macro-F1 (tie-broken by `val_loss`) — **test split never used for selection** |
| Offline compatibility | Requires `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` (local cache) | Same |

---

## 3. Dataset Provenance & Evaluation Suite Overlap Audit

All three Model 2 evaluation suites were audited against `data/processed/semantic_relation_v3_curated/{train,validation}.jsonl` and project history:

| Evaluation Suite | Size | Class Support (`NO_REL / 1:1 / 1:N / N:1 / M:N / UNK`) | Exact Overlap w/ Curated Train/Val | Near-Dup (`J >= 0.55`) w/ Curated Train | Historical Usage & Contamination Status |
|---|---:|---|---:|---:|---|
| `data/processed/relation_transformer_v2/test.jsonl` | 80 | `12 / 19 / 18 / 9 / 12 / 10` | `0 / 0` | `0` | **Never trained on or used for checkpoint selection.** Previously inspected in v2 and Candidate A/B/C reports (`docs/model2_v3_candidate_c_threshold_analysis.md`). Treat as **previously observed balanced held-out test set**. |
| `data/annotation/manual_review_batch_001.csv` | 30 | `2 / 3 / 6 / 3 / 4 / 12` | `0 / 0` | `0` | **Never trained on or used for checkpoint selection.** Previously used as a **human-verified diagnostic benchmark** across v2 and Candidate A/B/C comparisons. Treat as **diagnostic benchmark**, not blind test. |
| `data/processed/semantic_relation_v3_curated/test.jsonl` | 39 | `15 / 2 / 1 / 0 / 2 / 19` | `0 / 0` | `0` | **Never trained on, selected on, or threshold-tuned.** `sem_test_02` quarantined. **Sparse directional support (`N:1=0`, `1:N=1`)** and `5` frozen template-similar docs (`DEC-06` caveat). Interpret per-class (primarily `NO_RELATION`/`UNKNOWN`). |
| `data/processed/semantic_relation_v3_curated/validation.jsonl` | 98 | `20 / 19 / 18 / 8 / 9 / 24` | — | — | **Balanced 6-class validation split** used for checkpoint selection during controlled training. |

---

## 4. Model 1 Baseline — Current Production NER (`models/ner_distilbert_smoke/best_model`)

### 4.1 Aggregate Token-Level & Exact Span-Level Metrics

| Split | Docs | Non-Special Tokens | Token Acc | BIO Macro-F1 | BIO Weighted-F1 | Overall Span P / R / F1 | `ENTITY` Span P / R / F1 (sup) | `ATTR` Span P / R / F1 (sup) |
|---|---:|---:|---:|---:|---:|---|---|---|
| `curated/validation` | 15 | 624 | `0.9263` | `0.9041` | `0.9280` | `0.8306 / 0.9212 / 0.8736` | `0.8496 / 0.8972 / 0.8727` (`107`) | `0.8000 / 0.9655 / 0.8750` (`58`) |
| `curated/test` | 9 | 371 | `0.8329` | `0.7139` | `0.8474` | `0.6476 / 0.9067 / 0.7556` | `0.7125 / 0.8906 / 0.7917` (`64`) | `0.4400 / 1.0000 / 0.6111` (`11`) |

- **Token-level per-type on `curated/test`:**
  - `O`: P=`0.9908`, R=`0.8090`, F1=`0.8907` (`support=267`)
  - `ENTITY`: P=`0.6727`, R=`0.8810`, F1=`0.7629` (`support=84`)
  - `ATTR`: P=`0.4651`, R=`1.0000`, F1=`0.6349` (`support=20`)

### 4.2 Per-Document Breakdown on `semantic_ner_v3_curated/test.jsonl` (9 docs)

| Doc ID | Domain | Overall Span F1 | `ENTITY` Span F1 (`TP/FP/FN`) | `ATTR` Span F1 (`TP/FP/FN`) |
|---|---|---:|---|---|
| `sem_test_01` | telehealth | `0.4444` | `0.5714` (`4 / 4 / 2`) | `0.0000` (`0 / 4 / 0`) |
| `sem_test_03` | museum | `0.7000` | `0.7368` (`7 / 3 / 2`) | `0.0000` (`0 / 1 / 0`) |
| `sem_test_04` | travel | `0.9474` | `0.9333` (`7 / 1 / 0`) | `1.0000` (`2 / 0 / 0`) |
| `sem2_test_05` | marina | `0.4211` | `0.5714` (`4 / 4 / 2`) | `0.0000` (`0 / 5 / 0`) |
| `sem2_test_06` | laboratory | `0.3750` | `0.5000` (`3 / 5 / 1`) | `0.0000` (`0 / 4 / 0`) |
| `sem2_test_07` | credit_union | `0.9412` | `0.9091` (`5 / 1 / 0`) | `1.0000` (`3 / 0 / 0`) |
| `sem2_test_08` | cinema | `0.9091` | `0.8750` (`7 / 2 / 0`) | `1.0000` (`3 / 0 / 0`) |
| `sem3_test_09` | radio_station | `1.0000` | `1.0000` (`13 / 0 / 0`) | `0.0000` (`0 / 0 / 0`, no attrs) |
| `sem3_test_10` | esports | `0.8696` | `0.8235` (`7 / 3 / 0`) | `1.0000` (`3 / 0 / 0`) |

- **Primary Model 1 weakness:** Severe over-extraction (`23` `ENTITY` FPs, `14` `ATTR` FPs) on prose-style requester/software descriptions (`sem_test_01`, `sem2_test_05`, `sem2_test_06`), where `ATTR` precision drops to `0.44` and `ENTITY` precision drops to `0.71`.

---

## 5. Model 2 Baseline — Current Production Relation (`models/relation_distilbert_v2/best_model`)

Evaluated at **both** raw argmax and production threshold `0.55` (no threshold tuning).

### 5.1 Suite-Level Summary (Production Threshold `0.55`)

| Suite | `n` | Acc (raw → 0.55) | Macro-F1 6-cl (present) | Weighted-F1 | `UNKNOWN` P / R / F1 (sup) | Wrong Dir (`1:N↔N:1`) | False `M:N` | `UNK` → Dir | Conv→`UNK` |
|---|---:|---|---:|---:|---|---:|---:|---:|---:|
| `curated/validation` | 98 | `0.5918 → 0.6122` | `0.5951` (`0.5951`) | `0.6088` | `0.818 / 0.375 / 0.514` (`24`) | 1 | 3 | 8 | 4 |
| `v2/test.jsonl` | 80 | `0.7375 → 0.7500` | `0.7338` (`0.7338`) | `0.7577` | `0.900 / 0.900 / 0.900` (`10`) | 0 | 3 | 1 | 2 |
| `manual_review_batch_001` | 30 | `0.4333 → 0.4333` | `0.4095` (`0.4095`) | `0.3767` | `0.500 / 0.083 / 0.143` (`12`) | 0 | 5 | 9 | 2 |
| `curated/test.jsonl` | 39 | `0.3846 → 0.3590` | `0.3342` (`0.4010`) | `0.2925` | `0.000 / 0.000 / 0.000` (`19`) | 0 | 2 | 10 | 2 |

### 5.2 Per-Class Precision / Recall / F1 (Support) at Threshold `0.55`

| Suite | `NO_RELATION` | `1:1` | `1:N` | `N:1` | `M:N` | `UNKNOWN` |
|---|---|---|---|---|---|---|
| `curated/validation` (98) | `0.57/0.65/0.60` (20) | `0.83/0.79/0.81` (19) | `0.54/0.72/0.62` (18) | `0.40/0.75/0.52` (8) | `0.57/0.44/0.50` (9) | `0.82/0.38/0.51` (24) |
| `v2/test.jsonl` (80) | `0.63/0.42/0.50` (12) | `1.00/0.84/0.91` (19) | `0.82/0.78/0.80` (18) | `0.41/0.78/0.54` (9) | `0.75/0.75/0.75` (12) | `0.90/0.90/0.90` (10) |
| `batch_001` (30) | `0.00/0.00/0.00` (2) | `1.00/0.33/0.50` (3) | `0.63/0.83/0.71` (6) | `0.43/1.00/0.60` (3) | `0.38/0.75/0.50` (4) | `0.50/0.08/0.14` (12) |
| `curated/test.jsonl` (39) | `0.53/0.67/0.59` (15) | `0.50/0.50/0.50` (2) | `0.14/1.00/0.25` (1) | `0.00/0.00/0.00` (0) | `0.50/1.00/0.67` (2) | `0.00/0.00/0.00` (19) |

### 5.3 Six-Class Confusion Matrices (Threshold `0.55`, Rows = True, Cols = Pred: `NO_REL, 1:1, 1:N, N:1, M:N, UNK`)

**`relation_transformer_v2/test.jsonl` (`n=80`):**
```text
             NO_REL  1:1  1:N  N:1  M:N  UNK
NO_RELATION       5    0    2    5    0    0
1:1               0   16    0    3    0    0
1:N               3    0   14    0    1    0
N:1               0    0    0    7    1    1
M:N               0    0    1    2    9    0
UNKNOWN           0    0    0    0    1    9
```

**`manual_review_batch_001.csv` (`n=30`):**
```text
             NO_REL  1:1  1:N  N:1  M:N  UNK
NO_RELATION       0    0    0    2    0    0
1:1               0    1    0    1    0    1
1:N               1    0    5    0    0    0
N:1               0    0    0    3    0    0
M:N               1    0    0    0    3    0
UNKNOWN           2    0    3    1    5    1
```

**`semantic_relation_v3_curated/test.jsonl` (`n=39`):**
```text
             NO_REL  1:1  1:N  N:1  M:N  UNK
NO_RELATION      10    0    2    1    1    1
1:1               0    1    0    0    0    1
1:N               0    0    1    0    0    0
N:1               0    0    0    0    0    0
M:N               0    0    0    0    2    0
UNKNOWN           9    1    4    4    1    0
```

**`semantic_relation_v3_curated/validation.jsonl` (`n=98`):**
```text
             NO_REL  1:1  1:N  N:1  M:N  UNK
NO_RELATION      13    1    3    1    1    1
1:1               0   15    3    0    0    1
1:N               2    1   13    1    1    0
N:1               0    1    0    6    1    0
M:N               1    0    2    2    4    0
UNKNOWN           7    0    3    5    0    9
```

---

## 6. End-to-End Pipeline Baseline (Production PyTorch + Strategy E + Threshold `0.55`)

| Scenario | Extracted Entities | Predicted Relationships | Junction Tables | Unresolved | SQLite FK Exec |
|---|---|---|---|---:|---|
| **University** | `university, department, course, student` | `university→department (1:N)`, `department→course (1:N)`, `student→course (M:N)` | `student_course` | 0 | PASS |
| **Library** | `library, book, member` | `library→book (1:N)`, `member→book (UNKNOWN)` | `[]` (borderline `0.5473 < 0.55`) | 1 | PASS |
| **Hospital** | `hospital, department, doctor, patient, appointment` | `hospital→department (1:N)`, `hospital→doctor (1:N)`, `doctor→department (N:1)`, `patient→appointment (1:N)`, `appointment→doctor (N:1)` | `[]` | 0 | PASS |
| **E-Commerce** | `customer, order, product` | `customer→order (1:N)`, `order→product (M:N)` | `order_product` | 0 | PASS |
| **Inventory** | `warehouse, item, supplier` | `warehouse→item (1:N)`, `supplier→item (M:N)` | `supplier_item` | 0 | PASS |
| **Airline** | `airline, flight, passenger` | `airline→flight (1:N)`, `passenger→flight (M:N)` | `passenger_flight` | 0 | PASS |
| **Online_Bookstore** | `user, book, order, payment, author, publisher` | `user→book/order/payment (UNKNOWN)`, `author→book (UNKNOWN)`, `publisher→book (UNKNOWN)` | `[]` *(cleaned by `semantic_refiner`)* | 5 | PASS |
| **Book_Page_Chain** | `student, book, page, line, word, token` | `student→book (1:N)`, `book→page (1:N)`, `page→line (1:N)`, `line→word (1:N)`, `word→token (1:1)` | `[]` | 0 | PASS |

---

## 7. Known Weaknesses Targeting Controlled Training

1. **Model 1 (`ner_distilbert_smoke`) over-extracts non-entities & non-attributes on prose inputs:** Exact-span precision is only `0.7125` (`ENTITY`) and `0.4400` (`ATTR`) on `semantic_ner_v3_curated/test.jsonl`, forcing `semantic_refiner` to carry all filtering weight in production.
2. **Model 2 (`relation_distilbert_v2`) fails to recognize text-grounded `UNKNOWN` outside legacy v2 patterns:** `UNKNOWN` F1 is `0.1429` (`1/12`) on `Batch 001` and `0.0000` (`0/19`) on `semantic_relation_v3_curated/test.jsonl`, with `19` `UNKNOWN` examples across those two suites mispredicted as directional cardinalities (`5` false `M:N` on `Batch 001` alone).
3. **Model 2 `NO_RELATION` recall on `Batch 001` (`0/2`) and `v2/test` (`5/12`):** Unrelated-clause pairs are frequently misclassified as `N:1` or `1:N`.
4. **End-to-end Library `M:N` recall:** `member → book` sits just below `0.55` (`0.5473`) and degrades to `UNKNOWN`.

---

## 8. Reproducible Evaluation Command

```bash
.venv/bin/python scripts/evaluate_curated_baseline.py --out-json /tmp/curated_baseline.json
```
