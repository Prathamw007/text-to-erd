# Model 2 Transformer Training Pipeline (Relation & Cardinality Classification)

This document describes the **DistilBERT 5-class relation & cardinality** pipeline (`NO_RELATION`, `1:1`, `1:N`, `N:1`, `M:N`) for **Model 2**.

> **Experimental Draft Notice:** All **302** entity-pair examples (`216` train / `46` validation / `40` test across `50` paragraphs) are `synthetic_draft` / `draft_unverified`. Training requires `--allow-draft-smoke-test` and must **not** be reported as production-quality accuracy.

---

## 1. Files & Architecture

- **Annotation Guidelines:** [relation-annotation-guidelines.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/relation-annotation-guidelines.md)
- **Annotations:** [relations_50.jsonl](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/relations_50.jsonl) (`302` pairs: `104 NO_RELATION`, `88 1:N`, `61 N:1`, `39 M:N`, `10 1:1`)
- **[data_preparation.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/ml/relation_transformer/data_preparation.py):**
  - Inserts `[E1]...[/E1]` and `[E2]...[/E2]` special marker tokens around the two entity mentions in each sentence.
  - Reuses the exact `train` (35) / `validation` (8) / `test` (7) `doc_ids` from Model 1 so both models share identical document-level splits.
- **[train.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/ml/relation_transformer/train.py):**
  - Fine-tunes `distilbert-base-uncased` via `AutoModelForSequenceClassification` (`num_labels=5`), resizing embeddings for the 4 entity-marker tokens and using capped inverse-frequency class weights in `CrossEntropyLoss`.
- **[evaluate.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/ml/relation_transformer/evaluate.py):**
  - Reports Macro-F1, accuracy, per-class Precision/Recall/F1, and the `5×5` confusion matrix.
- **Colab Notebook:** [relation_smoke_test.ipynb](file:///Users/pratham/Desktop/Projects/text-to-erd/notebooks/relation_smoke_test.ipynb) + upload bundle [colab_relation_bundle.zip](file:///Users/pratham/Desktop/Projects/text-to-erd/colab_relation_bundle.zip).

---

## 2. Running the Smoke Test on Google Colab

1. Open [relation_smoke_test.ipynb](file:///Users/pratham/Desktop/Projects/text-to-erd/notebooks/relation_smoke_test.ipynb) in Google Colab with **T4 GPU**.
2. Upload [colab_relation_bundle.zip](file:///Users/pratham/Desktop/Projects/text-to-erd/colab_relation_bundle.zip) (or let Cell 4 prompt you to upload it).
3. Run all cells and share the `Best epoch`, `Validation metrics`, and `Test metrics` output.

---

## 3. Experimental Colab T4 Smoke-Test Run (Draft Data Only)

> **Caveat:** Evaluated on `46` validation and `40` test pairs from `draft_unverified` synthetic paragraphs (`216` train pairs). These results verify pipeline correctness only and are **not** production-quality accuracy.

- **Best Epoch:** `5` (of `10`)
- **Validation (`46` pairs):** Accuracy `0.5652`, **Macro-F1 `0.5451`** (`loss=1.2410`)
  - `1:1`: F1 `0.6667` (`support=1`) | `1:N`: F1 `0.6364` (`support=17`) | `N:1`: F1 `0.5882` (`support=9`) | `NO_RELATION`: F1 `0.4706` (`support=13`) | `M:N`: F1 `0.3636` (`support=6`)
- **Test (`40` pairs):** Accuracy `0.4750`, **Macro-F1 `0.4603`** (`loss=1.3762`)
  - `1:1`: F1 `0.6667` (`support=2`) | `N:1`: F1 `0.6000` (`support=12`) | `1:N`: F1 `0.5625` (`support=10`) | `NO_RELATION`: F1 `0.2500` (`support=14`, recall `0.1429`) | `M:N`: F1 `0.2222` (`support=2`)
- **Diagnostic Note:** Most errors are `NO_RELATION` pairs predicted as `1:N` (`8/14` in test), because `216` training pairs is small for 4 newly-initialized `[E1]`/`[E2]` special tokens and `1:N` is the most frequent positive class.
