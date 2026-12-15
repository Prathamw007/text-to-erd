# Manual Relationship Annotation Guidelines (Batch 001)

This guide defines the annotation policy for [manual_review_batch_001.csv](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/manual_review_batch_001.csv).

## 1. Core Principle: Strict Text-Groundedness

Assign cardinality **only** from what the `description` explicitly states or entails. Do **not** rely on real-world domain assumptions when the text omits multiplicity on either side.

## 2. Label Definitions (Relative to `entity_a` -> `entity_b`)

Always interpret the label in the exact direction **`entity_a` → `entity_b`**:

| Label | Meaning (`entity_a` → `entity_b`) | Example Pattern |
|---|---|---|
| `1:1` | One `entity_a` relates to at most one `entity_b`, **and** one `entity_b` relates to at most one `entity_a`. | *"Each A has exactly one B, and each B belongs to a single A."* |
| `1:N` | One `entity_a` can relate to **many** `entity_b`; each `entity_b` relates to **at most one** `entity_a`. | *"An A produces multiple B; each B belongs to one A."* |
| `N:1` | **Many** `entity_a` can relate to **one** `entity_b` (one `entity_b` relates to many `entity_a`). | *"Several A are assigned to a single B."* |
| `M:N` | **Many** `entity_a` can relate to **many** `entity_b` (both directions allow multiplicity). | *"A drafts multiple B, and each B can be co-authored by many A."* |
| `UNKNOWN` | A relationship between `entity_a` and `entity_b` is clearly established, **but** cardinality cannot be determined from the text alone. | *"A collaborates with B."* / *"A references a B."* (missing multiplicity on one or both sides) |
| `NO_RELATION` | The text does **not** establish a direct relationship between `entity_a` and `entity_b`. | *"X inspects A, while Y schedules B."* |

## 3. Orientation Rules

- Check `entity_a` and `entity_b` columns before labeling every row.
- If the text says *"Several A are assigned to one B"*, that is **`N:1`** (`entity_a` = `A`, `entity_b` = `B`).
- If the text says *"One A manages many B, and each B belongs to one A"*, that is **`1:N`**.
- Swapping `entity_a` and `entity_b` flips `1:N` ↔ `N:1`; `1:1`, `M:N`, `UNKNOWN`, and `NO_RELATION` are symmetric.

## 4. Strict Text-Groundedness Principles (Batch 001 Adjudication Rules)

Apply these six principles consistently when reviewing relationship examples:

1. **Plural nouns alone do not automatically establish `1:N` or `M:N`.**
   - Generic plural subjects and objects (e.g., *"Chefs create signature dishes"* in `MRB001-04`) describe a class-level fact, not how many `dishes` a single `chef` creates. Without an explicit per-instance quantifier (`"each chef ... multiple dishes"`), do not assume `M:N`.
2. **A singular article such as `"a"` or `"an"` does not automatically establish a global `1:1` constraint.**
   - Phrases like *"An architect collaborates with a structural engineer"* describe a single instance or scenario, not a schema-wide `at most one` constraint in both directions. Require explicit exclusivity cues (`"exactly one"`, `"at most one"`, `"only one"`) for `1:1`.
3. **Examine multiplicity in both directions.**
   - Knowing `A -> B` is `1` (or `many`) does not determine `B -> A`. For example, in `MRB001-17` (*"Each solar inverter feeds power into a single microgrid"*), each inverter connects to one microgrid, but the text does not state whether a microgrid receives power from one or many inverters → **`UNKNOWN`**.
   - Similarly, in `MRB001-21` (*"Travelers reserve boutique villas, and each villa can host multiple travelers over the season"*), one villa can host many travelers, but the bare plural *"Travelers reserve boutique villas"* does not state whether one traveler can reserve multiple villas or only one → **`UNKNOWN`**.
4. **Distinguish an established relationship from an established cardinality.**
   - First decide whether the text connects `entity_a` and `entity_b` at all; only then decide whether both directions' multiplicities are specified.
5. **`UNKNOWN` is appropriate when a relationship exists but its cardinality is insufficiently specified.**
   - Use `UNKNOWN` whenever a relationship is established (`MRB001-04`, `MRB001-17`, `MRB001-21`), rather than guessing from real-world domain expectations.
6. **`NO_RELATION` is appropriate when no relationship is established.**
   - If `entity_a` and `entity_b` appear in separate unrelated clauses (e.g., separated by `while`, `and`, or `;` with different subjects/predicates and no link between them), label **`NO_RELATION`**.

## 5. Batch 001 Adjudication Decisions

The two policy disagreements from Batch 001 were adjudicated under strict text-groundedness as **`UNKNOWN`**:

- **`MRB001-06` (`architect` → `structural engineer`):** *"An architect collaborates with a structural engineer during municipal reviews."* → **`UNKNOWN`**. An indefinite article (`"a"` / `"an"`) identifies one participant in an example scenario, not a global `1:1` maximum cardinality constraint.
- **`MRB001-13` (`film studio` → `actor`):** *"Film studios cast actors for upcoming productions, while actors may appear in films from multiple studios."* → **`UNKNOWN`**. Generic plural nouns (`"film studios cast actors"`) do not establish that each individual studio casts multiple actors; cardinality must be supported by evidence in both directions.

## 6. Filling Out the CSV

For each row in `data/annotation/manual_review_batch_001.csv`:
- **`human_label`**: Enter one of `1:1`, `1:N`, `N:1`, `M:N`, `UNKNOWN`, `NO_RELATION`.
- **`reviewer_notes`**: Optional short justification (especially for `UNKNOWN`, `NO_RELATION`, or policy disagreements).
- **`reviewer_confidence`**: Optional (`high`, `medium`, `low`), or leave blank if not supplied.
- **`adjudication_status`**: `human_reviewed` once reviewed, or `pending_adjudication` if a policy disagreement remains open.
