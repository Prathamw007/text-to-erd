# Annotation Batch 001 Review (`expansion_batch_001.jsonl`)

This report summarizes the **40 new draft system-description examples** in [expansion_batch_001.jsonl](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/expansion_batch_001.jsonl) and the combined **50-example draft corpus** ([pilot.jsonl](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/pilot.jsonl) + [expansion_batch_001.jsonl](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/expansion_batch_001.jsonl)).

> **Status:** Every record in both files is marked `source_type: "synthetic_draft"` and `annotation_status: "draft_unverified"`. This is a **draft corpus ready for human review**, not yet a human-verified training/evaluation set.

---

## 1. Corpus & Batch Statistics

| Metric | `pilot.jsonl` (10) | `expansion_batch_001.jsonl` (40) | **Combined Corpus (50)** |
| :--- | :---: | :---: | :---: |
| **Paragraphs** | 10 | 40 | **50** |
| **Unique Entities** | 51 | 201 | **252** |
| **Entity Mentions** | 104 | 290 | **394** |
| **Attributes** | 85 | 190 | **275** |
| **Ambiguities (`UNATTACHED_ATTRIBUTE`)** | 2 | 9 | **11** |
| **Near-Duplicates (Jaccard ≥ 0.80)** | 0 | 0 | **0** |

### Domain Distribution (Combined 50 Examples)
- `booking`: 6 (`pilot`: 2, `batch_001`: 4)
- `e-commerce`: 5 (`pilot`: 2, `batch_001`: 3)
- `university`: 5 (`pilot`: 2, `batch_001`: 3)
- `banking`: 4 (`pilot`: 1, `batch_001`: 3)
- `healthcare`: 4 (`batch_001`: 4) + `hospital`: 2 (`pilot`: 2)
- `insurance`: 4 (`batch_001`: 4)
- `library`: 4 (`pilot`: 1, `batch_001`: 3)
- `logistics`: 4 (`batch_001`: 4)
- `employee_management`: 3 (`batch_001`: 3)
- `event_management`: 3 (`batch_001`: 3)
- `inventory`: 3 (`batch_001`: 3)
- `restaurant`: 3 (`batch_001`: 3)

---

## 2. Automated Validation Results

Validated with [validate_annotations.py](file:///Users/pratham/Desktop/Projects/text-to-erd/scripts/validate_annotations.py):

```bash
.venv/bin/python scripts/validate_annotations.py data/annotation/pilot.jsonl data/annotation/expansion_batch_001.jsonl
```

All checks **PASSED** across all 50 records:
1. Unique `doc_id`s across both files.
2. Exact character offsets (`raw_text[start_char:end_char] == text`) for all sentences, 394 entity mentions, 275 attributes, and 11 ambiguities.
3. Sentence index containment for every span.
4. Referential integrity for every `entity_id`, `candidate_entity_ids[]`, and `target_ir_id`.
5. Exact bijection between `entity_id: null` attributes (`11`) and `UNATTACHED_ATTRIBUTE` entries (`11`).
6. Zero overlapping spans and zero `spaCy` (`en_core_web_sm`) BIO token collisions.
7. Zero near-duplicate paragraphs (word Jaccard similarity `< 0.80` for all pairs).
8. Provenance preserved (`synthetic_draft`, `draft_unverified`).

---

## 3. Ambiguities Flagged in Batch 001 (`9` total)

| `doc_id` | Domain / Scenario | Ambiguous Attribute(s) | Candidate Owners | Reason |
| :--- | :--- | :--- | :--- | :--- |
| `exp_006` | `healthcare` / `health_dental_clinic` | `procedure code`, `fee` | `dental procedure` vs. `visit` | Unclear whether `procedure code` / `fee` are stored on the catalog `DentalProcedure` or the `Visit` record. |
| `exp_013` | `banking` / `bank_investment_portfolio` | `share count`, `execution price`, `commission` | `buy order` / `sell order` (/ `broker`) | Shared passive clause across two order types; `commission` may belong to order or broker. |
| `exp_022` | `inventory` / `inv_retail_restock` | `reorder threshold`, `unit cost` | `product` vs. `purchase order` | Unclear whether `reorder threshold` and `unit cost` are catalog properties on `Product` or line-level on `PurchaseOrder`. |
| `exp_026` | `logistics` / `log_fleet_maintenance` | `inspection date`, `cost` | `inspection` vs. `service record` | Unclear whether `inspection date` and `cost` attach to `Inspection` or the enclosing `ServiceRecord`. |

---

## 4. Remaining Annotation-Quality Concerns for Human Review

1. **Domain Naming Consistency (`hospital` vs. `healthcare`):** `pilot.jsonl` uses `"hospital"` (`pilot_002`, `pilot_009`) while `expansion_batch_001.jsonl` uses `"healthcare"` (`exp_004`–`exp_007`). Consider normalizing `"hospital"` → `"healthcare"` during the human-review pass if unified domain stratification is desired.
2. **Compound vs. Head-Noun Entity Consistency:** Some paragraphs use multi-word modifiers (e.g., `"online course"`, `"dental clinic"`, `"bank account"` in `exp_001`/`exp_006`/`pilot_004`) where a later sentence might shorten to `"account"`. Human reviewers should verify that shortened coreferences are consistently grouped under the same `ent_*` ID.
3. **Sentence Count Distribution:** Several `expansion_batch_001.jsonl` paragraphs are 3 sentences long (within the 3–8 sentence target); future batches (`batch_002+`) should include more 5–7 sentence paragraphs with longer cross-sentence coreference chains.
4. **Ambiguity Coverage:** Currently 11 / 275 attributes (4.0%) are flagged as ambiguous; human reviewers should verify no subtle PP-attachment ambiguities were missed in the remaining examples.
