# Model 2 v2 Evaluation Report (`docs/relation-model-v2.md`)

**Date:** 2026-12-05  
**Experiment Status:** **EXPERIMENTAL DRAFT SMOKE-TEST** (`experimental_draft_smoke_test: true`, all 150 paragraphs are `synthetic_draft` / `draft_unverified`). Do **not** report these metrics as production-quality performance.

---

## 1. Dataset & Split Summary

Combined `data/annotation/relations_50.jsonl` (50 docs, 302 pairs) and `data/annotation/relations_expansion_001.jsonl` (100 docs, 284 pairs) into `data/annotation/relations_150.jsonl` (**150 documents, 586 pairs**), preserving all 6 classes (`NO_RELATION`, `1:1`, `1:N`, `N:1`, `M:N`, `UNKNOWN`) and validating every pair with `format_marked_sentence`.

### 1.1 Document-Level Stratified Split (`data/processed/relation_transformer_v2/`)
Split strictly by `doc_id` (zero pair leakage across splits):
- **Train:** `105` docs, `434` pairs (`NO_RELATION: 117`, `N:1: 109`, `1:N: 106`, `M:N: 72`, `1:1: 22`, `UNKNOWN: 8`)
- **Validation:** `22` docs, `72` pairs (`1:1: 19`, `1:N: 17`, `NO_RELATION: 11`, `UNKNOWN: 9`, `N:1: 8`, `M:N: 8`)
- **Test:** `23` docs, `80` pairs (`1:1: 19`, `1:N: 18`, `NO_RELATION: 12`, `M:N: 12`, `UNKNOWN: 10`, `N:1: 9`)

### 1.2 Unseen-Domain Holdout Split (`data/processed/relation_transformer_v2_unseen_domain/`)
Entire domains held out from training (`hospital`, `ride_sharing`, `music_streaming`, `smart_agriculture`, `podcast_publishing`, `fitness_gym`):
- **Train:** `109` docs, `419` pairs (32 seen domains)
- **Validation:** `19` docs, `78` pairs (16 seen domains)
- **Test (Unseen Domains):** `22` docs, `89` pairs across the 6 held-out domains (`1:N: 22`, `N:1: 18`, `NO_RELATION: 16`, `M:N: 15`, `1:1: 11`, `UNKNOWN: 7`)

---

## 2. Training Configuration

- **Base Checkpoint:** `distilbert-base-uncased` (with `[E1]`, `[/E1]`, `[E2]`, `[/E2]` special tokens)
- **Checkpoints Saved Separately:**
  - `models/relation_distilbert_v2/best_model` (v1 `models/relation_distilbert_smoke/` preserved untouched)
  - `models/relation_distilbert_v2_unseen_eval/best_model` (unseen-domain holdout evaluation)
- **Hyperparameters:** `epochs=10`, `batch_size=16`, `learning_rate=5e-5`, `weight_decay=0.01`, `seed=42`
- **Class Imbalance Handling:** Square-root dampened balanced weights (`class_weight_mode="sqrt_balanced"`, `w_c = min((N / (K * n_c))^0.5, 5.0)`) so rare classes (`1:1`, `UNKNOWN`, `M:N`) receive a boost without crushing `NO_RELATION` below `0.78`.
  - Document-split weights: `[0.7863, 1.8133, 0.8261, 0.8147, 1.0023, 3.0069]`

---

## 3. Results: v2 vs. v1 Comparison

| Metric | Model 2 v1 (5-class, 50 docs) | Model 2 v2 (6-class, 150 docs) | v2 Unseen-Domain Holdout (6 held-out domains) |
| :--- | :---: | :---: | :---: |
| **Best Epoch** | 5 | 8 | 4 |
| **Validation Loss** | `1.2410` | **`0.8338`** | `0.6777` |
| **Validation Accuracy** | `0.5652` | **`0.7222`** | `0.8077` |
| **Validation Macro-F1** | `0.5451` | **`0.7106`** | `0.8194` |
| **Test Loss** | `1.3762` | **`0.7775`** | `1.0598` |
| **Test Accuracy** | `0.4750` | **`0.7375`** | **`0.6517`** |
| **Test Macro-F1** | `0.4603` | **`0.7227`** | **`0.6603`** |

### Per-Class Test Metrics (`models/relation_distilbert_v2`)

| Class | v1 Test F1 | v2 Test Precision | v2 Test Recall | v2 Test F1 | v2 Test Support | v2 Unseen-Domain F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NO_RELATION`** | `0.2500` | `0.6250` | `0.4167` | **`0.5000`** | 12 | `0.5185` |
| **`1:1`** | `0.6667` | `0.9412` | `0.8421` | **`0.8889`** | 19 | `0.9091` |
| **`1:N`** | `0.5625` | `0.8235` | `0.7778` | **`0.8000`** | 18 | `0.6122` |
| **`N:1`** | `0.6000` | `0.4118` | `0.7778` | **`0.5385`** | 9 | `0.7273` |
| **`M:N`** | `0.2222` | `0.6923` | `0.7500` | **`0.7200`** | 12 | `0.5946` |
| **`UNKNOWN`** | N/A | `1.0000` | `0.8000` | **`0.8889`** | 10 | `0.6000` |

### Test Confusion Matrix (`models/relation_distilbert_v2`, rows=true, cols=pred in order `NO_RELATION, 1:1, 1:N, N:1, M:N, UNKNOWN`)
```text
[[ 5,  0,  2,  5,  0,  0],
 [ 0, 16,  0,  3,  0,  0],
 [ 3,  0, 14,  0,  1,  0],
 [ 0,  1,  0,  7,  1,  0],
 [ 0,  0,  1,  2,  9,  0],
 [ 0,  0,  0,  0,  2,  8]]
```

---

## 4. Validation-Only Confidence Threshold Tuning

Swept `confidence >= T` on `models/relation_distilbert_v2` validation set (`72` pairs):

| Threshold `T` | Kept / Total | Coverage | Precision on Kept |
| :---: | :---: | :---: | :---: |
| `0.25` | `72 / 72` | `1.0000` | `0.7222` |
| `0.30` | `71 / 72` | `0.9861` | `0.7324` |
| `0.35` | `71 / 72` | `0.9861` | `0.7324` |
| `0.40` | `71 / 72` | `0.9861` | `0.7324` |
| `0.45` | `71 / 72` | `0.9861` | `0.7324` |
| `0.50` | `71 / 72` | `0.9861` | `0.7324` |
| **`0.55`** | `70 / 72` | `0.9722` | `0.7429` |
| **`0.60`** | `69 / 72` | `0.9583` | `0.7536` |

**Recommendation:** With v2's much sharper probability calibration (`95.8%` of validation predictions exceed `0.60` vs. only `6.5%` exceeding `0.50` in v1), a validation-tuned threshold of **`0.55`–`0.60`** is recommended if v2 is wired into `TextToERDPipeline` after human review.

---

## 5. Remaining Limitations
- All 150 documents are `draft_unverified` synthetic drafts; human annotation review is still required before claiming production-grade accuracy.
- `NO_RELATION` recall on unseen/test splits (`0.4167` test, `0.4375` unseen-domain) remains the primary remaining error source (occasional `N:1` / `1:N` false positives on 3-entity sentences).
