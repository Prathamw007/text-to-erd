# Model 1 BIO Data Preparation Pipeline

This document describes the BIO token-classification data preparation pipeline for **Model 1 (Entity & Attribute Extraction)** using a fast Hugging Face `distilbert-base-uncased` tokenizer.

> **Experimental Draft Notice:** All **50** input examples (`pilot.jsonl` + `expansion_batch_001.jsonl`) are currently marked `source_type: "synthetic_draft"` and `annotation_status: "draft_unverified"`. Running the pipeline requires the explicit `--allow-draft-smoke-test` flag and stamps every output record with `experimental_draft_smoke_test: true`. Do **not** report metrics on these splits as human-verified production accuracy.

---

## 1. Architecture & Files

- **[label_alignment.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/ml/ner/label_alignment.py):**
  - Defines `LABEL_LIST = ["O", "B-ENTITY", "I-ENTITY", "B-ATTR", "I-ATTR"]` and `IGNORE_INDEX = -100`.
  - `extract_char_spans(doc)`: Extracts sorted, non-overlapping character spans from `entities[].evidence[]` and `attributes[].evidence` (including ambiguous `entity_id: null` attributes as `ATTR` mentions, since ownership resolution is handled downstream).
  - `align_spans_to_subwords(raw_text, spans, tokenizer)`: Projects character spans onto `distilbert-base-uncased` subword tokens via `return_offsets_mapping=True`, assigning `-100` to special tokens (`[CLS]`, `[SEP]`), `B-*` to the first subword overlapping a span, `I-*` to continuation subwords and subsequent tokens of multiword spans, and `O` elsewhere.
- **[data_preparation.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/ml/ner/data_preparation.py):**
  - Enforces the `draft_unverified` guard unless `--allow-draft-smoke-test` is passed.
  - Clusters near-duplicate documents (`word Jaccard >= 0.80`) before splitting so duplicate or near-duplicate paragraphs never cross splits.
  - Splits strictly at the **document/paragraph level** (`train`: 35, `validation`: 8, `test`: 7; `seed=42`).
  - Preserves `doc_id`, `domain`, `scenario_id`, `provenance`, `input_ids`, `attention_mask`, `offset_mapping`, `labels`, and `bio_tags`.
- **[test_ner_data_preparation.py](file:///Users/pratham/Desktop/Projects/text-to-erd/tests/test_ner_data_preparation.py):**
  - Automated tests for special tokens (`-100`), multiword spans, subword splitting, repeated entity mentions, ambiguous attribute BIO tagging, near-duplicate split isolation, and the draft-provenance guard.

---

## 2. Generated Split Statistics (`data/processed/ner/`)

Generated with:
```bash
.venv/bin/python -m src.ml.ner.data_preparation --allow-draft-smoke-test
```

| Split | Docs | `B-ENTITY` | `I-ENTITY` | `B-ATTR` | `I-ATTR` | `O` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train.jsonl` | 35 | 275 | 204 | 185 | 192 | 767 |
| `validation.jsonl` | 8 | 65 | 37 | 47 | 47 | 188 |
| `test.jsonl` | 7 | 54 | 36 | 43 | 40 | 162 |
| **Total** | **50** | **394** | **277** | **275** | **279** | **1,117** |

Every `B-ENTITY` count sums to **394** (matching all 394 entity mentions) and every `B-ATTR` count sums to **275** (matching all 275 attributes).

---

## 3. Reproducibility

```bash
# Run all unit tests (Model 1 baseline, Model 2 baseline, and NER data prep)
.venv/bin/pytest -v

# Regenerate experimental draft BIO splits
.venv/bin/python -m src.ml.ner.data_preparation --allow-draft-smoke-test
```
