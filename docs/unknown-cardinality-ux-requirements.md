# Product Requirement: `UNKNOWN` Cardinality Explanations & Interactive Clarification

> **Status:** Documented future product requirement (not yet implemented in the frontend).

## 1. Principle

Text-to-ERD must **never** display `UNKNOWN` as an unexplained model failure or silent dead end. When a relationship between two entities is established in text without sufficient multiplicity information, preserving `UNKNOWN` is the **correct** behavior—and the UI must guide the user through resolving it transparently. **`UNKNOWN` is not the same as `NO_RELATION`**: a relationship is known to exist, and only one or both multiplicity bounds are missing.

## 2. Required Behavior for Every `UNKNOWN` Relationship

For each relationship marked `UNKNOWN` (whether predicted directly as `UNKNOWN` or downgraded below the `0.55` confidence threshold), the application must:

1. **Explain what is already established:** State which relationship and which side's multiplicity (if any) is already clear from the input text.
2. **Identify the missing multiplicity and its direction:** Pinpoint the exact direction (`entity_a → entity_b` or `entity_b → entity_a`) whose upper bound (`one` vs. `many`) is unstated.
3. **Ask one clear clarification question at a time:** Present a concise, plain-English yes/no question targeting that missing direction.
4. **Explain how each answer affects cardinality (where determinable):** Show the resulting cardinality (`1:1`, `1:N`, `N:1`, or `M:N`) and schema effect (FK vs. junction table) for each choice.
5. **Allow the user to leave the relationship unresolved:** Keep `UNKNOWN` in `unresolved_items` without forcing a guess.
6. **Never silently invent a cardinality:** Until the user explicitly answers the clarification question, the schema engine must not synthesize a foreign key or junction table.

## 3. Concrete Examples

### Batch 001 Example — `Traveler → Villa` (`MRB001-21`)
- **Input:** `"Travelers reserve boutique villas, and each villa can host multiple travelers."`
- **Explanation:** *"We know that one villa can accommodate multiple travelers. However, your description does not tell us whether one traveler can reserve multiple villas or only one villa."*
- **Question:** *"Could one traveler reserve multiple villas?"*
- **Outcome:** **Yes** → `M:N` (`traveler_villa` junction table); **No** → `N:1` (`villa_id` FK on `traveler`); **Leave unresolved** → stays `UNKNOWN`.

### Batch 002 Examples

- **`MRB002-03`: `Satellite → Ground station`**
  - **Input:** `"Each satellite transmits telemetry to a single ground station."`
  - **Explanation:** *"We know that each satellite connects to one ground station. We do not know whether multiple satellites can transmit to the same ground station."*
  - **Question:** *"Can multiple satellites transmit to one ground station?"*
  - **Outcome:** **Yes** → `N:1` (`ground_station_id` FK on `satellite`); **No** → `1:1` (unique FK); **Leave unresolved** → stays `UNKNOWN`.

- **`MRB002-15`: `Optician → Prescription frame`**
  - **Input:** `"Opticians fit prescription frames, and each prescription frame can be adjusted by multiple opticians."`
  - **Explanation:** *"Multiple opticians can adjust one frame, but we do not know whether one optician can adjust multiple frames."*
  - **Question:** *"Can one optician adjust multiple prescription frames?"*
  - **Outcome:** **Yes** → `M:N` (`optician_prescription_frame` junction table); **No** → `N:1`; **Leave unresolved** → stays `UNKNOWN`.

- **`MRB002-21`: `Laboratory sample → Centrifuge`**
  - **Input:** `"Each laboratory sample is processed by one centrifuge."`
  - **Explanation:** *"Each sample is processed by one centrifuge, but we do not know whether one centrifuge can process multiple samples."*
  - **Question:** *"Can a centrifuge process multiple laboratory samples?"*
  - **Outcome:** **Yes** → `N:1` (`centrifuge_id` FK on `laboratory_sample`); **No** → `1:1` (unique FK); **Leave unresolved** → stays `UNKNOWN`.

- **`MRB002-28`: `Surgical suite → Operation`**
  - **Input:** `"Each surgical suite schedules operations, and an operation can use several surgical suites over time."`
  - **Explanation:** *"One operation can use several surgical suites over time, but we do not know whether one suite can schedule multiple operations."*
  - **Question:** *"Can one surgical suite schedule multiple operations?"*
  - **Outcome:** **Yes** → `M:N` (`surgical_suite_operation` junction table); **No** → `N:1`; **Leave unresolved** → stays `UNKNOWN`.
