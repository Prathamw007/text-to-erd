# Text-to-ERD Annotation Guidelines (Model 1: Entity & Attribute Extraction)

This document defines the annotation format, labeling rules, and quality-control standards for preparing Model 1 training data from ordinary natural-language system descriptions.

---

## 1. JSONL Schema & `ExtractedFacts` Compatibility

Each line in `data/annotation/*.jsonl` is a self-contained JSON object aligned with [schema-contract.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/schema-contract.md):

```json
{
  "doc_id": "pilot_001",
  "domain": "university",
  "schema_version": "1.0.0",
  "provenance": {
    "source_type": "synthetic_draft",
    "annotation_status": "draft_unverified",
    "annotator": null,
    "reviewed_by": null
  },
  "input": {
    "raw_text": "...",
    "sentences": [
      { "sentence_index": 0, "text": "...", "start_char": 0, "end_char": 75 }
    ]
  },
  "entities": [
    {
      "id": "ent_1",
      "raw_name": "Student",
      "canonical_hint": "student",
      "evidence": [
        { "text": "students", "start_char": 18, "end_char": 26, "sentence_index": 0 }
      ]
    }
  ],
  "attributes": [
    {
      "id": "attr_1",
      "raw_name": "email",
      "entity_id": "ent_1",
      "candidate_entity_ids": [],
      "is_identifier_hint": true,
      "evidence": { "text": "email", "start_char": 45, "end_char": 50, "sentence_index": 0 }
    }
  ],
  "ambiguities": [
    {
      "id": "amb_1",
      "type": "UNATTACHED_ATTRIBUTE",
      "target_ir_id": "attr_2",
      "message": "Unclear whether 'phone number' belongs to Student or Department.",
      "evidence": { "text": "records a phone number", "start_char": 110, "end_char": 132, "sentence_index": 1 }
    }
  ],
  "difficult_cases": ["repeated_entity_mentions", "plural_nouns", "ambiguous_attribute"]
}
```

### Draft Synthetic vs. Human-Verified Provenance
Every record **must** declare its status in `provenance`:
- **Draft Synthetic (`annotation_status: "draft_unverified"`):** Initial drafted examples (`source_type: "synthetic_draft"`). Must **not** be treated as gold-standard test data until reviewed.
- **Human-Verified (`annotation_status: "human_verified"`):** Inspected and approved by a human annotator (`annotator` and `reviewed_by` populated). Only `human_verified` data may be used for final validation/test splits.

### Training Annotations vs. Inference-Time `ExtractedFacts`
Training annotation records (`data/annotation/*.jsonl`) and inference-time `ExtractedFacts` (`docs/schema-contract.md`) serve distinct roles:
- **Training annotations are ground-truth labels**, not model predictions. They include training-only metadata (`doc_id`, `domain`, `provenance`, `difficult_cases`) and **intentionally omit `confidence` scores**—never invent or fabricate confidence values for annotated ground truth.
- **Converting an annotated example to `ExtractedFacts`** (e.g., for testing the deterministic schema-generation engine or running oracle evaluations):
  1. Copy `schema_version`, `input` (`raw_text`, `sentences`), `entities`, `attributes`, and `ambiguities`.
  2. Drop training-only metadata (`doc_id`, `domain`, `provenance`, `difficult_cases`).
  3. Set `relationships: []` when converting Model 1-only annotations (until relationship/cardinality annotations are added).
  4. Leave `confidence` omitted or `null` (when using a ground-truth passthrough mode) rather than inventing probabilistic scores.

---

## 2. BIO Token Classification Compatibility

The character-offset format projects directly to BIO tags for Transformer token classification (`B-ENTITY`, `I-ENTITY`, `B-ATTR`, `I-ATTR`, `O`):
1. Every mention in `entities[].evidence[]` maps tokens overlapping `[start_char, end_char)` to `B-ENTITY` (first token) and `I-ENTITY` (subsequent tokens).
2. Every span in `attributes[].evidence` maps tokens overlapping `[start_char, end_char)` to `B-ATTR` (first token) and `I-ATTR` (subsequent tokens).
3. All remaining tokens receive `O`.
4. **Non-Overlap Invariant:** Entity and attribute spans in the same `raw_text` must **never** overlap.

---

## 3. Annotation Rules

### 3.1 `ENTITY` Rules
- **What to tag:** Core domain concepts that represent distinct real-world objects, roles, events, or records worthy of their own relational table (e.g., `university`, `student`, `course`, `order`, `order item`, `book copy`, `loan`).
- **Span boundaries:** Tag the minimal noun phrase without leading articles (`a`, `an`, `the`) or quantifiers (`many`, `each`, `multiple`, `several`).
  - *Example:* In `"each department offers multiple courses"`, tag `"department"` and `"courses"` (not `"each department"`).
- **Repeated & Plural Mentions:** Tag **every** explicit occurrence of an entity in `raw_text` under the same `ent_*` entry's `evidence[]` list (grouping singular and plural surface forms like `"student"` and `"students"` into one `ent_*` with `canonical_hint` singularized).
- **Similar Entity Names:** Keep distinct concepts separate even when they share a head noun (e.g., `Book` vs. `BookCopy`, `Room` vs. `RoomType`, `Order` vs. `OrderItem`, `Account` vs. `AccountHolder`).
- **What NOT to tag:**
  - Generic meta-words like `"the system"`, `"the platform"`, `"the database"`, `"the application"`.
  - Pronouns (`"it"`, `"they"`, `"them"`).

### 3.2 `ATTRIBUTE` Rules
- **What to tag:** Scalar properties, measurements, codes, timestamps, flags, or descriptive fields belonging to an entity (e.g., `"full name"`, `"email"`, `"course code"`, `"total price"`, `"check-in date"`, `"balance"`).
- **Span boundaries:** Tag the minimal attribute noun phrase without articles or prepositions (`"date of birth"` is one span; `"a unique email"` → tag `"email"`).
- **`is_identifier_hint`:** Set `true` only when the text explicitly indicates uniqueness or an identifier (e.g., `"unique email"`, `"ISBN"`, `"account number"`, `"booking reference"`, `"license number"`).
- **Repeated attribute mentions:** If an attribute is only mentioned once, record its single `evidence` span.

### 3.3 Attribute-to-Entity Ownership Rules
- **Clear Ownership (`entity_id: "ent_k"`, `candidate_entity_ids: []`):** Assign `entity_id` only when the text unambiguously states or implies which entity owns the attribute (e.g., `"each student has a full name and email"` → `Student`).
- **Do Not Invent Ownership:** Never guess ownership using external world knowledge if the sentence itself is syntactically ambiguous.

### 3.4 Ambiguous Mentions Rules
- When an attribute could plausibly belong to two or more entities in the sentence/clause (e.g., dangling clauses like `"A clinic schedules appointments for patients and records a phone number"` or `"with a status"`):
  1. Set `entity_id: null`.
  2. List all plausible owners in `candidate_entity_ids` (e.g., `["ent_1", "ent_2"]`).
  3. Add an entry to `ambiguities[]` with `type: "UNATTACHED_ATTRIBUTE"`, `target_ir_id`, a clear `message`, and the `evidence` span.

---

## 4. Validation Checklist for Every Annotated Record

1. `input.raw_text[start_char:end_char] == evidence.text` for every sentence, entity mention, attribute, and ambiguity.
2. `sentence_index` matches the sentence in `input.sentences` containing `[start_char, end_char)`.
3. No overlapping spans between any entity mention and any attribute.
4. Every non-null `entity_id` and `candidate_entity_ids[]` element exists in `entities[].id`.
5. Every `entity_id: null` attribute has a corresponding `"UNATTACHED_ATTRIBUTE"` entry in `ambiguities[]`.
