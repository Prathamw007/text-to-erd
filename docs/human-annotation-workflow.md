# Human Annotation & Verification Workflow (`docs/human-annotation-workflow.md`)

**Date:** 2026-12-05  
**Scope:** End-to-end guide for reviewing prepopulated external candidates (`115 STRONG_EVIDENCE`, `44 NEEDS_HUMAN_REVIEW`; `71 UNSUPPORTED` excluded), adding missing ER annotations at the paragraph level, validating, and exporting genuinely human-verified datasets.

---

## 1. Workflow Files

| Artifact | Purpose |
| :--- | :--- |
| [`docs/paragraph-annotation-worksheet.md`](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/paragraph-annotation-worksheet.md) | Paragraph-level worksheet for all `12` unique ER2Text descriptions (editable Entities, Attributes, Relationships & Cardinalities, Primary Keys tables + `NEEDS_HUMAN_REVIEW` notes + review status) and Part B Mendeley `53` `NO_RELATION` list. |
| [`data/annotation/external_review/er2text_model2_candidates_review.csv`](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/external_review/er2text_model2_candidates_review.csv) | Candidate-level review for `28` ER2Text Model 2 relationships (`11 STRONG_EVIDENCE`, `17 NEEDS_HUMAN_REVIEW`). Decisions: `ACCEPT`, `REJECT`, `CHANGE_CARDINALITY`, `CHANGE_DIRECTION`, `UNCERTAIN`. |
| [`data/annotation/external_review/er2text_model1_candidates_review.csv`](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/external_review/er2text_model1_candidates_review.csv) | Candidate-level review for `78` ER2Text Model 1 ungrounded entities/attributes (`51 STRONG_EVIDENCE`, `27 NEEDS_HUMAN_REVIEW`). Decisions: `ACCEPT`, `REJECT`, `CORRECT_SPAN`, `CHANGE_LABEL`, `UNCERTAIN`. |
| [`data/annotation/external_review/mendeley_negatives_candidates_review.csv`](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/external_review/mendeley_negatives_candidates_review.csv) | Candidate-level review for `53` unanimous Mendeley `NO_RELATION` pairs. Decisions: `ACCEPT_NO_RELATION`, `REJECT`, `UNCERTAIN`. |
| [`src/ml/annotation/export_verified_external.py`](file:///Users/pratham/Desktop/Projects/text-to-erd/src/ml/annotation/export_verified_external.py) | Validation and verified JSONL export script. |

---

## 2. How to Annotate & Review

1. **Paragraph-Level Review (`docs/paragraph-annotation-worksheet.md`):**
   - For each `### Document` block:
     - Verify every `MODEL_PROPOSED` row in **Entities**, **Attributes**, **Relationships and Cardinalities**, and **Primary Keys** (delete or correct wrong rows; keep exact substring text from the paragraph in `Evidence / Exact Text`).
     - Add any missed items in the blank `HUMAN_ADDED` rows (valid cardinalities: `1:1`, `1:N`, `N:1`, `M:N`, `UNKNOWN`, `NO_RELATION`).
     - Resolve or skip items listed under **`NEEDS_HUMAN_REVIEW` Candidates**.
     - Update the **Paragraph-Level Review Status** block: set `Fully reviewed: YES` and `Annotation complete: YES` only when the paragraph is completely verified.
2. **Candidate-Level Review (`data/annotation/external_review/*_candidates_review.csv`):**
   - Fill the `decision` column using only the allowed decision values for each CSV (`ACCEPT_NO_RELATION` for Mendeley negatives).
   - Leave uncertain items as `UNCERTAIN` or blank — they will be automatically excluded during export.

---

## 3. How to Validate & Export Verified Datasets

1. **Validate Only (Dry Run):**
   ```zsh
   .venv/bin/python -m src.ml.annotation.export_verified_external --validate-only
   ```
   Checks exact character offsets, entity references, valid cardinalities, valid CSV decisions, and duplicate IDs without writing output files.

2. **Export Verified JSONLs:**
   ```zsh
   .venv/bin/python -m src.ml.annotation.export_verified_external
   ```
   Writes only explicitly approved/completed items (`Fully reviewed: YES`, `Annotation complete: YES`, and `ACCEPT*`/`CHANGE*`/`CORRECT_SPAN` decisions) to `data/annotation/verified/`:
   - `external_model1_verified.jsonl` (`ExtractedFacts`-compatible format with `annotation_origin` preserving `MODEL_PROPOSED_ACCEPTED` vs `HUMAN_ADDED`)
   - `external_model2_verified.jsonl` (6-class `[E1]`/`[E2]` format)
   - `mendeley_binary_verified.jsonl` (separate Mendeley binary `NO_RELATION` dataset)

> [!IMPORTANT]
> Prepopulated `MODEL_PROPOSED` entries are **never** exported while `Fully reviewed: NO` or `Annotation complete: NO`, and no existing datasets, splits, checkpoints, or inference files are modified by this workflow.
