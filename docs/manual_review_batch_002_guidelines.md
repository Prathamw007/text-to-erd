# Manual Relationship Annotation Guidelines (Batch 002)

This guide defines the strict text-grounded annotation policy for [manual_review_batch_002.csv](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/manual_review_batch_002.csv).

## 1. Core Principle: Strict Text-Groundedness

Assign cardinality **only** from what `description` explicitly states or entails. Do **not** rely on real-world domain assumptions when multiplicity on either side is omitted.

## 2. Six Labels (Interpreted as `entity_a` → `entity_b`)

| Label | Meaning (`entity_a` → `entity_b`) |
|---|---|
| `1:1` | One `entity_a` relates to at most one `entity_b`, **and** one `entity_b` relates to at most one `entity_a`. |
| `1:N` | One `entity_a` can relate to **many** `entity_b`; each `entity_b` relates to **at most one** `entity_a`. |
| `N:1` | **Many** `entity_a` can relate to **one** `entity_b`. |
| `M:N` | **Many** `entity_a` can relate to **many** `entity_b` (explicit multiplicity in **both** directions). |
| `UNKNOWN` | A relationship between `entity_a` and `entity_b` is established, **but** cardinality cannot be determined from the text alone. |
| `NO_RELATION` | The text does **not** establish a direct relationship between `entity_a` and `entity_b`. |

## 3. Critical Rules for Contrastive Examples

Batch 002 contains **contrastive pairs** where a small wording difference changes the correct label. Read every sentence carefully:

1. **Plural nouns alone do NOT establish `1:N` or `M:N`:**
   - *"Mentors advise apprentices..."* does not establish that each individual mentor advises multiple apprentices; contrast with *"Each mentor advises multiple apprentices..."*.
2. **A singular article (`"a"` / `"an"`) does NOT establish a global `1:1` constraint:**
   - *"A technician calibrates a turbine..."* describes an event/instance, not a schema-wide `at most one` rule. Require explicit exclusivity cues in both directions for `1:1`.
3. **Check multiplicity in BOTH directions:**
   - *"Each satellite transmits telemetry to a single ground station"* specifies `satellite -> ground station` (`at most one`), but does **not** state whether one ground station receives from one or many satellites → `UNKNOWN`.
4. **Distinguish relationship existence from cardinality:**
   - Unquantified verbs (`"inspects"`, `"catalogs"`, `"guides"`) establish a relationship (`UNKNOWN`), not `NO_RELATION`.
5. **Unrelated clauses:**
   - Two entities in separate, unlinked clauses (`while`, `;`, `, and`) with no relationship between them → `NO_RELATION`.

## 4. Lessons from Batch 002 Human Review

1. **Multiplicity must be considered in both directions:** Confirm upper bounds for both `entity_a → entity_b` and `entity_b → entity_a` before assigning `1:1`, `1:N`, `N:1`, or `M:N`.
2. **A singular article does not establish global `1:1`:** Phrases like *"A technician calibrates a turbine"* (`MRB002-05`) or *"A customs broker inspects an import manifest"* (`MRB002-12`) describe an instance, not a schema-wide `at most one` rule (`UNKNOWN`).
3. **Generic plural wording does not automatically establish `1:N` or `M:N`:** Bare plurals (*"Mentors advise apprentices"* in `MRB002-01`, *"Opticians fit prescription frames"* in `MRB002-15`) remain `UNKNOWN` unless per-instance multiplicity is explicitly stated (contrast with `MRB002-02` and `MRB002-16`).
4. **A one-sided constraint does not determine the reverse cardinality:** Statements like *"Each satellite transmits telemetry to a single ground station"* (`MRB002-03`) or *"Each laboratory sample is processed by one centrifuge"* (`MRB002-21`) remain `UNKNOWN` without the reverse side's multiplicity.
5. **Distinguish `UNKNOWN` from `NO_RELATION`:** `UNKNOWN` means a relationship exists in the text without complete multiplicity (`MRB002-24`, `MRB002-29`); `NO_RELATION` means no direct link is established (`MRB002-09`, `MRB002-18`, `MRB002-26`).
6. **Apply entity orientation consistently:** Always interpret `1:N` vs. `N:1` relative to `(entity_a, entity_b)` (e.g., `MRB002-04` `ground station → satellite` is `1:N`, while `MRB002-11` `ambulance → central hub` is `N:1`).

## 5. Filling Out the CSV

- **`human_label`**: One of `1:1`, `1:N`, `N:1`, `M:N`, `UNKNOWN`, `NO_RELATION`.
- **`reviewer_notes`**: Concise justification, especially for `UNKNOWN` or `NO_RELATION`.
- **`reviewer_confidence`**: Optional (`high`, `medium`, `low`), or leave blank.
- **`adjudication_status`**: `human_reviewed` once reviewed.
