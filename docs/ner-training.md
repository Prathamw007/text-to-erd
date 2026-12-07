# Model 1 Transformer Training Pipeline (DistilBERT BIO NER)

This document describes the DistilBERT fine-tuning and evaluation pipeline for **Model 1 (Entity & Attribute Extraction)**.

> **Experimental Smoke-Test Notice:** All 50 examples in `data/processed/ner/` (`35` train, `8` validation, `7` test) are currently `synthetic_draft` / `draft_unverified`. Training requires `--allow-draft-smoke-test` (`allow_draft_smoke_test=True`) and must **not** be reported as production-quality performance.

---

## 1. Pipeline Files

- **[train.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/ml/ner/train.py):**
  - Base model: `distilbert-base-uncased` via `AutoModelForTokenClassification` with 5 labels (`O`, `B-ENTITY`, `I-ENTITY`, `B-ATTR`, `I-ATTR`).
  - Uses `DataCollatorForTokenClassification` for dynamic batch padding (automatically pads labels with `-100`).
  - Uses `AdamW` (`lr=5e-5`, `weight_decay=0.01`) with linear warmup scheduler and gradient clipping (`max_norm=1.0`).
  - Tracks `train_loss`, `val_loss`, and validation span-level P/R/F1 every epoch, saving the best checkpoint (`best_model/`) and `training_summary.json`.
  - Evaluates the best checkpoint on both `validation` and `test` splits.
- **[evaluate.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/ml/ner/evaluate.py):**
  - Ignores `-100` special/padding tokens.
  - Decodes predicted BIO sequences into `(start, end, type)` spans and reports **span-level Precision, Recall, and F1** (overall, `ENTITY`, and `ATTR`) alongside non-ignored token accuracy.
- **[ner_smoke_test.ipynb](file:///Users/pratham/Desktop/Projects/text-to-erd/notebooks/ner_smoke_test.ipynb):**
  - Ready-to-run Google Colab notebook for GPU smoke-test training and model export.

---

## 2. How to Run the Smoke Test on Google Colab

1. Upload or sync the `text-to-erd/` repository (specifically `src/ml/ner/`, `data/processed/ner/`, and `notebooks/ner_smoke_test.ipynb`) to Google Drive or `/content/text-to-erd`.
2. Open [ner_smoke_test.ipynb](file:///Users/pratham/Desktop/Projects/text-to-erd/notebooks/ner_smoke_test.ipynb) in Google Colab and set **Runtime → Change runtime type → T4 GPU**.
3. Run the cells in order:
   - Install `transformers`, `torch`, `numpy`.
   - Verify CUDA GPU availability.
   - Confirm `data/processed/ner/dataset_metadata.json` loads (`35 train / 8 validation / 7 test`).
   - Run `train_ner_model(..., allow_draft_smoke_test=True)` for 8 epochs.
   - Review `best_validation_metrics` and `test_metrics` (overall, `ENTITY`, and `ATTR` span-level P/R/F1).
   - Download `models/ner_distilbert_smoke_best.zip` for export/inspection.

---

## 3. CLI Equivalent (Once `torch` Is Available)

```bash
python -m src.ml.ner.train --allow-draft-smoke-test --epochs 8 --batch-size 8
python -m src.ml.ner.evaluate --model-dir models/ner_distilbert_smoke/best_model --split-path data/processed/ner/test.jsonl --allow-draft-smoke-test
```

---

## 4. Experimental Colab T4 Smoke-Test Run (Draft Data Only)

> **Caveat:** Evaluated on `8` validation and `7` test `synthetic_draft` / `draft_unverified` paragraphs (`35` train). These results verify pipeline correctness only and are **not** production-quality accuracy.

- **Best Epoch:** `7` (of `8`)
- **Validation Split (`8` docs):**
  - Overall span-level: Precision `0.9211`, Recall `0.9375`, **F1 `0.9292`** (`TP=105, FP=9, FN=7`, `loss=0.1376`, `token_accuracy=0.9714`)
  - `ENTITY`: Precision `0.9375`, Recall `0.9231`, **F1 `0.9302`** (`TP=60, FP=4, FN=5`)
  - `ATTR`: Precision `0.9000`, Recall `0.9574`, **F1 `0.9278`** (`TP=45, FP=5, FN=2`)
- **Test Split (`7` docs):**
  - Overall span-level: Precision `0.8812`, Recall `0.9175`, **F1 `0.8990`** (`TP=89, FP=12, FN=8`, `loss=0.1609`, `token_accuracy=0.9493`)
  - `ENTITY`: Precision `0.8545`, Recall `0.8704`, **F1 `0.8624`** (`TP=47, FP=8, FN=7`)
  - `ATTR`: Precision `0.9130`, Recall `0.9767`, **F1 `0.9438`** (`TP=42, FP=4, FN=1`)
