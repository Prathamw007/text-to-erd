# Relation & Cardinality Annotation Guidelines (`docs/relation-annotation-guidelines.md`)

**Schema Version:** `1.0.0`  
**Target Files:** `data/annotation/relations_50.jsonl`, `data/annotation/relations_expansion_001.jsonl`

---

## 1. Label Definitions & Semantics

All directional labels are defined **strictly from `source_entity` (`[E1]`) to `target_entity` (`[E2]`)**, where `E1` appears before `E2` in the sentence (`0 <= s1 < e1 <= s2 < e2 <= len(sentence_text)`).

| Label | Meaning (`E1 -> E2`) | Typical Linguistic Expressions |
| :--- | :--- | :--- |
| **`1:1`** | One `E1` associates with at most one `E2`, and one `E2` associates with at most one `E1`. | *"each X has exactly one unique Y"*, *"one-to-one with"*, *"assigned a single exclusive Y"*, *"paired with one Y that belongs only to that X"*, *"holds a single Y, and each Y belongs to one X"* |
| **`1:N`** | One `E1` can associate with many `E2`s, while each `E2` belongs to one `E1`. | *"X has/contains/manages/employs/publishes/issues many/multiple/several Ys"*, *"one X owns many Ys"*, *"each X can have multiple Ys"* |
| **`N:1`** | Many `E1`s associate with one `E2` (one `E2` owns/contains many `E1`s). | *"each X belongs to one Y"*, *"X is assigned to a single Y"*, *"multiple Xs are hosted by one Y"*, *"X reports to one Y"*, *"X is part of a single Y"* |
| **`M:N`** | Many `E1`s associate with many `E2`s. | *"Xs can enroll in many Ys, and each Y can have many Xs"*, *"multiple Xs collaborate with multiple Ys"*, *"Xs are linked to several Ys, and Ys apply to multiple Xs"* |
| **`NO_RELATION`** | Both `E1` and `E2` appear in the same sentence, but **no direct schema relationship** exists between them (e.g., an associative entity sits between them, or they are merely co-mentioned). | *"A patient books appointments with doctors"* → `(patient, doctors)` is `NO_RELATION` (mediated by `appointment`); *"Buy orders and sell orders are executed through brokers"* → `(buy orders, sell orders)` is `NO_RELATION` |
| **`UNKNOWN`** | A relationship clearly exists in text, **but cardinality cannot be determined** without guessing. | *"A user accesses files"* (singular/plural ambiguity without quantifiers), *"Vendors supply components"* (unclear if `1:N` or `M:N`) |

### `NO_RELATION` vs. `UNKNOWN`
- **`NO_RELATION`** means the sentence **does not assert a direct relationship** between `E1` and `E2` (negative training example). Do **not** invent `NO_RELATION` for entities in separate sentences, and do **not** label an indirect associative pair as `1:N`/`M:N`.
- **`UNKNOWN`** means a relationship **is** asserted, but its multiplicity is omitted or ambiguous. Per the `ExtractedFacts` contract, `UNKNOWN` relationships must never be silently guessed as `1:N` or `M:N`.

---

## 2. Entity Ordering & Exact Evidence Spans

1. **Sentence-Level Pairing:** Pairs are formed from entities appearing in the same sentence (`sentence_index`), ordered left-to-right (`e1_span.start_char < e2_span.start_char`).
2. **Offset Invariants:** Every pair must satisfy `format_marked_sentence` (`src/ml/relation_transformer/data_preparation.py`):
   - `s1 = e1_span.start_char - sentence_start_char`
   - `e1 = e1_span.end_char - sentence_start_char`
   - `s2 = e2_span.start_char - sentence_start_char`
   - `e2 = e2_span.end_char - sentence_start_char`
   - `0 <= s1 < e1 <= s2 < e2 <= len(sentence_text)`
   - `sentence_text[s1:e1] == e1_span.text` and `sentence_text[s2:e2] == e2_span.text`
3. **`predicate_text`:** Exact surface cue connecting `E1` and `E2` in the sentence (e.g., `"employs many"`, `"belongs to one"`, `"with"`).
4. **ExtractedFacts Compatibility:** Every `source_entity_id`, `target_entity_id`, `predicate_text`, `label`, and `evidence` span maps 1:1 to `ExtractedFacts.relationships[]`.

---

## 3. Provenance & Quality Rules

- **Draft Provenance:** Newly authored or generated paragraphs must carry:
  ```json
  "provenance": {
    "source_type": "synthetic_draft",
    "annotation_status": "draft_unverified",
    "annotator": null,
    "reviewed_by": null
  }
  ```
  Never mark synthetic draft examples as `"human_verified"`.
- **Deduplication:** Paragraphs must cover diverse domains and avoid exact or near-duplicate phrasing (check Jaccard 5-gram / token similarity against `relations_50.jsonl` and within `relations_expansion_001.jsonl`).
