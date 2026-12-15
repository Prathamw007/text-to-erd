# Model 2 v2 Evaluation on Human Annotation Batch 001

> **Preliminary Diagnostic Benchmark Notice:** Batch 001 (`data/annotation/manual_review_batch_001.csv`) contains only **30** examples with an uneven class distribution (`UNKNOWN: 12`, `1:N: 6`, `M:N: 4`, `1:1: 3`, `N:1: 3`, `NO_RELATION: 2`). These metrics are **preliminary diagnostic indicators** and must **not** be presented as production performance. Batch 001 remains strictly separate from training, validation, and existing test splits.

---

## 1. Summary Metrics (Controlled Entity-Pair Evaluation, Strategy E, Threshold `0.55`)

- **Overall Accuracy:** **`16 / 30` (`53.3%`)**
- **`UNKNOWN` Recognition:** **`0 / 12`** (`Precision = 0.000`, `Recall = 0.000`, `F1 = 0.000`)
- **`M:N` Recognition:** **`3 / 4`** (`Precision = 0.333`, `Recall = 0.750`, `F1 = 0.462`)
- **False `M:N` Predictions:** **`6`** (`MRB001-04`, `MRB001-21`, `MRB001-22`, `MRB001-23`, `MRB001-25`, `MRB001-30`)
- **Confidently Incorrect Directional (`1:N` / `N:1`) Predictions (`>= 0.55`):** **`5`** (`MRB001-07`, `MRB001-13`, `MRB001-17`, `MRB001-27`, `MRB001-28`)
- **End-to-End Pipeline (Model 1 NER + Pairing) Differences:** **`8 / 30`** records differed when using Model 1's extracted entities instead of gold `(entity_a, entity_b)` spans.

### Confusion Matrix (Rows = `human_label`, Columns = `Model 2 v2 + Strategy E`)

| Human \ Predicted | `NO_RELATION` | `1:1` | `1:N` | `N:1` | `M:N` | `UNKNOWN` | Support |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`NO_RELATION`** | **2** | 0 | 0 | 0 | 0 | 0 | 2 |
| **`1:1`** | 0 | **2** | 0 | 0 | 1 | 0 | 3 |
| **`1:N`** | 0 | 0 | **6** | 0 | 0 | 0 | 6 |
| **`N:1`** | 0 | 0 | 0 | **3** | 0 | 0 | 3 |
| **`M:N`** | 1 | 0 | 0 | 0 | **3** | 0 | 4 |
| **`UNKNOWN`** | 2 | 0 | 4 | 1 | 5 | **0** | 12 |

### Per-Class Metrics

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| `NO_RELATION` | 2 | 0.400 | 1.000 | 0.571 |
| `1:1` | 3 | 1.000 | 0.667 | 0.800 |
| `1:N` | 6 | 0.600 | 1.000 | 0.750 |
| `N:1` | 3 | 0.750 | 1.000 | 0.857 |
| `M:N` | 4 | 0.333 | 0.750 | 0.462 |
| `UNKNOWN` | 12 | 0.000 | 0.000 | 0.000 |

---

## 2. Disagreement Analysis (All 14 Controlled Disagreements)

### Category A — Policy-Misalignment / Over-Confident `M:N` & Directional Predictions on `UNKNOWN` (10 cases)
Model 2 v2 was trained on synthetic draft data (`relation_transformer_v2`) where bare plurals and single-direction `"Each A ... a single B"` sentences were labeled `M:N`, `1:N`, or `N:1` rather than `UNKNOWN`:

1. **`MRB001-04`** (`chef`, `dish`) — Human: `UNKNOWN` | Model: `M:N` (`0.9430`)
   - Input: `"[E1]Chefs[/E1] create signature [E2]dishes[/E2], and a dish can be co-created by multiple chefs."`
   - Cause: Policy mismatch / bare-plural over-prediction (`0.9430`).
2. **`MRB001-21`** (`traveler`, `villa`) — Human: `UNKNOWN` | Model: `M:N` (`0.9266`)
   - Input: `"[E1]Travelers[/E1] reserve boutique [E2]villas[/E2], and each villa can host multiple travelers over the season."`
   - Cause: Bare-plural subject `"Travelers"` treated as `M:N` (`0.9266`).
3. **`MRB001-23`** (`pharmacist`, `medication`) — Human: `UNKNOWN` | Model: `M:N` (`0.7094`)
   - Input: `"[E1]Pharmacists[/E1] dispense prescribed [E2]medications[/E2], and a medication can be dispensed by several pharmacists."`
   - Cause: Bare-plural `"Pharmacists"` treated as `M:N` (`0.7094`).
4. **`MRB001-25`** (`volunteer`, `shelter`) — Human: `UNKNOWN` | Model: `M:N` (`0.9372`)
   - Input: `"[E1]Volunteers[/E1] support community [E2]shelters[/E2], and each shelter can be supported by many volunteers."`
   - Cause: Bare-plural `"Volunteers"` treated as `M:N` (`0.9372`).
5. **`MRB001-30`** (`freelance translator`, `localization project`) — Human: `UNKNOWN` | Model: `M:N` (`0.8778`)
   - Input: `"[E1]Freelance translators[/E1] work on [E2]localization projects[/E2], and each localization project can be translated by several freelance translators."`
   - Cause: Bare-plural `"Freelance translators"` treated as `M:N` (`0.8778`).
6. **`MRB001-07`** (`curator`, `exhibition`) — Human: `UNKNOWN` | Model: `1:N` (`0.6691`)
   - Input: `"Museum [E1]curators[/E1] organize rotating [E2]exhibitions[/E2]; each exhibition can be curated by multiple curators."`
   - Cause: Semicolon-separated bare-plural sentence misclassified as `1:N` (`0.6691`).
7. **`MRB001-13`** (`film studio`, `actor`) — Human: `UNKNOWN` | Model: `1:N` (`0.8676`)
   - Input: `"[E1]Film studios[/E1] cast [E2]actors[/E2] for upcoming productions"` (isolated clause)
   - Cause: Bare plural `"Film studios cast actors"` predicted `1:N` (`0.8676`).
8. **`MRB001-27`** (`data analyst`, `warehouse table`) — Human: `UNKNOWN` | Model: `1:N` (`0.9108`)
   - Input: `"A [E1]data analyst[/E1] queries [E2]warehouse tables[/E2] during quarterly reporting."`
   - Cause: Plural object `"warehouse tables"` predicted `1:N` (`0.9108`) without explicit `"many"`/`"multiple"` or reverse-side constraint.
9. **`MRB001-28`** (`event organizer`, `live band`) — Human: `UNKNOWN` | Model: `1:N` (`0.6423`)
   - Input: `"[E1]Event organizers[/E1] book [E2]live bands[/E2]"` (isolated clause)
   - Cause: Bare plural predicted `1:N` (`0.6423`).
10. **`MRB001-17`** (`solar inverter`, `microgrid`) — Human: `UNKNOWN` | Model: `N:1` (`0.8330`)
    - Input: `"Each [E1]solar inverter[/E1] feeds power into a single [E2]microgrid[/E2]."`
    - Cause: Model assumes `"Each A ... a single B"` implies `N:1` (`0.8330`) without knowing whether a microgrid has one or many inverters.

### Category B — Genuine Model 2 Errors & `NO_RELATION` Over-Prediction (3 cases)

11. **`MRB001-06`** (`architect`, `structural engineer`) — Human: `UNKNOWN` | Model: `NO_RELATION` (`0.8707`)
    - Input: `"An [E1]architect[/E1] collaborates with a [E2]structural engineer[/E2] during municipal reviews."`
    - Cause: Genuine model error — Model 2 predicts `NO_RELATION` (`0.8707`) on unquantified collaborative verbs (`"collaborates with"`).
12. **`MRB001-19`** (`legal case`, `evidentiary exhibit`) — Human: `UNKNOWN` | Model: `NO_RELATION` (`0.3960`)
    - Input: `"A [E1]legal case[/E1] references an [E2]evidentiary exhibit[/E2]."`
    - Cause: Genuine model error — `NO_RELATION` (`0.3960`) beats `1:N` (`0.2247`), `N:1` (`0.2197`), `UNKNOWN` (`0.0368`).
13. **`MRB001-15`** (`songwriter`, `vocalist`) — Human: `M:N` | Model: `NO_RELATION` (`0.8849`)
    - Input (forward): `"A [E1]songwriter[/E1] composes tracks that are performed by multiple [E2]vocalists[/E2], and each vocalist records songs from many songwriters."` → `NO_RELATION: 0.4804`, `1:N: 0.4522`.
    - Input (reverse): `"...and each [E1]vocalist[/E1] records songs from many [E2]songwriters[/E2]."` → `NO_RELATION: 0.8849`.
    - Cause: Genuine model error — intermediate nouns (`tracks`, `songs`) between `[E1]` and `[E2]` cause Model 2 to predict `NO_RELATION` instead of `M:N`.

### Category C — Strategy E + Model 2 Orientation Interaction Error (1 case)

14. **`MRB001-22`** (`vehicle registration`, `license plate`) — Human: `1:1` | Model: `M:N` (`0.5795`)
    - Input (forward): `"Each [E1]vehicle registration[/E1] is tied to one unique [E2]license plate[/E2], and each license plate belongs exclusively to one vehicle registration."` → **`N:1` (`0.5795`)** (`1:1` was `0.3355`).
    - Input (reverse): `"...and each [E1]license plate[/E1] belongs exclusively to one [E2]vehicle registration[/E2]."` → **`N:1` (`0.8688`)**, which Strategy E flipped to **`1:N`**.
    - Cause: Because Clause 0 mispredicted `N:1` (`0.5795` instead of `1:1`) and Clause 1 flipped `N:1` to `1:N` (`0.8688`), Strategy E reconciled `N:1` + `1:N` into a **false `M:N`**.

---

## 3. End-to-End Pipeline Entity-Extraction & Pairing Failures (8 Cases)

When running full descriptions through `pipe.run(desc)` (Model 1 NER + Strategy E):
- **Missing entity spans (3 cases):**
  - `MRB001-14`: `senior adjuster` split into `['senior', 'adjuster']` (missed `insurance_claim -> senior_adjuster`).
  - `MRB001-16`: `safety incident` and `timesheet` missed (`['warehouse_supervisor', 'safety', 'payroll_clerk']`).
  - `MRB001-27`: `data analyst` and `warehouse table` extracted as `['data_analyst_query', 'table', 'quarterly_reporting']`.
- **Adjective/noun-phrase modifier splitting (5 cases):**
  - `MRB001-02` (`investigative_article` vs `article`), `MRB001-10` (`software_developer` vs `developer`), `MRB001-11` (`active_badge` vs `badge`), `MRB001-21` (`boutique_villa` vs `villa`), `MRB001-25` (`community_shelter` vs `shelter`) — Model 1 splits the modified first mention (`investigative article`) and bare second mention (`article`) into two separate entities, preventing Strategy E from pairing both clauses for the same entity.

---

## 4. Recommendations for Human Annotation Batch 002

1. **True `UNKNOWN` under strict text-groundedness (Highest Priority):**
   - Bare plural pairs without per-instance quantifiers (`"Chefs create signature dishes"`, `"Travelers reserve boutique villas"`).
   - Single-sided multiplicity (`"Each A feeds into a single B"` without reverse-side multiplicity).
   - Unquantified transitive/prepositional relations (`"collaborates with"`, `"references"`, `"queries"`), which currently trigger `NO_RELATION` or `1:N`.
2. **Explicit `1:1` with multi-clause reciprocal phrasing:**
   - Include `"Each A ... one unique B, and each B belongs exclusively to one A"` so Model 2 learns `1:1` rather than predicting `N:1` on each clause (which causes Strategy E to reconcile into false `M:N`, as in `MRB001-22`).
3. **Indirect / mediated `M:N` and passive reciprocal `M:N`:**
   - Multi-hop / intermediate-noun `M:N` (`"A composes tracks performed by multiple B, and each B records songs from many A"`, `MRB001-15`) and semicolon-separated `M:N`.
4. **Relative and subordinate clauses:**
   - Parenthetical `, which ...,` and `, after being ...,` clauses separating `[E1]` and `[E2]`.
