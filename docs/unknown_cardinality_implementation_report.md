# UNKNOWN Cardinality Clarification UX Implementation Report

## 1. Summary

Implemented an interactive clarification workflow for `UNKNOWN` relationships in Text-to-ERD, following [docs/unknown-cardinality-ux-requirements.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/unknown-cardinality-ux-requirements.md):

- **Evidence-grounded clarification cards:** Every `UNKNOWN` relationship shows Entity A — Entity B, predicate text, what is known from the input, what is missing, and one targeted question without inventing facts about unstated directions.
- **Plain-language choices without preselection:** Four options (`1:1`, `1:N`, `N:1`, `M:N`) using actual entity names, plus `Keep unresolved` / `Reset to UNKNOWN`.
- **Real deterministic schema updates:** Selecting or revising a cardinality calls `POST /api/rebuild-schema` on the original `ExtractedFacts` with stable relationship-ID overrides, regenerating tables, foreign keys, junction tables, Mermaid ER diagram, and SQL DDL consistently without rerunning Model 1 or Model 2.
- **Model vs. user provenance preserved:** Original model output (`Model output: UNKNOWN`) remains distinguishable from user-confirmed cardinalities (`Confirmed: <card>`, `decision_source: "user_clarified"`).

---

## 2. Architecture & Files Modified / Added

### Backend
| File | Change |
|---|---|
| [src/engine/schema_generator.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/engine/schema_generator.py) | Added `apply_cardinality_overrides(facts, cardinality_overrides)` which deep-copies `ExtractedFacts`, matches overrides by `rel["id"]` (or canonical `min_ent::max_ent` pair key), preserves `original_cardinality`, sets `decision_source="user_clarified"`, and supports resetting to `"UNKNOWN"`. |
| [src/api/main.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/api/main.py) | Added `RebuildSchemaRequest` and `POST /api/rebuild-schema`, returning the exact same response contract (`extracted_facts`, `relational_schema`, `sql_ddl`, `mermaid_erd`, `unresolved_items`, `diagnostics`). |

### Frontend
| File | Change |
|---|---|
| [frontend/src/api/erdApi.js](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/api/erdApi.js) | Shared `postJson` helper and added `rebuildSchema(extractedFacts, cardinalityOverrides)`. |
| [frontend/src/utils/unknownClarification.js](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/utils/unknownClarification.js) | Added `pluralizeEntity`, `buildClarificationPrompt` (conservative quantifier detection + neutral fallback), and `buildCardinalityOptions`. |
| [frontend/src/components/UnknownClarificationPanel.jsx](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/components/UnknownClarificationPanel.jsx) | Light-first clarification cards showing Known / Missing / Question, `Model output: UNKNOWN` vs `Confirmed` badges, 4 cardinality choices with no preselection, and `Keep unresolved` / `Reset to UNKNOWN`. |
| [frontend/src/App.jsx](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/App.jsx) | Tracked `originalFacts`, `cardinalityOverrides`, and `clarifying` state; rendered `UnknownClarificationPanel` alongside non-cardinality `unresolved_items` and added `"Confirmed (was UNKNOWN)"` badge in the Relationships & Facts tab. |

### Tests & Documentation
| File | Change |
|---|---|
| [tests/test_inference_and_api.py](file:///Users/pratham/Desktop/Projects/text-to-erd/tests/test_inference_and_api.py) | Added `test_unknown_cardinality_clarification_overrides_and_reset_end_to_end`. |
| [frontend/src/utils/unknownClarification.test.mjs](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/utils/unknownClarification.test.mjs) | Added 4 unit tests for `buildClarificationPrompt` and `buildCardinalityOptions`. |
| [docs/unknown_cardinality_implementation_report.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/unknown_cardinality_implementation_report.md) | This report. |

---

## 3. Override Behavior

1. `POST /api/generate-erd` stores `originalFacts` in frontend state and clears `cardinalityOverrides`.
2. Selecting a cardinality updates `cardinalityOverrides[relId]` and posts `{ extracted_facts: originalFacts, cardinality_overrides }` to `POST /api/rebuild-schema`.
3. `apply_cardinality_overrides` applies all active overrides simultaneously so resolving one relationship never overwrites another, revising an earlier decision replaces only that override, and clicking `Reset to UNKNOWN` removes that override and restores `original_cardinality: "UNKNOWN"`.
4. `generate_relational_schema`, `to_sql_ddl`, and `to_mermaid_erd` rebuild the full physical schema, SQLite-compatible DDL, and Mermaid diagram from the updated facts.

---

## 4. Verification Results

- **Backend pytest suite (`.venv/bin/pytest -v`):** **`51 passed, 1 warning in 11.26s`** (`0` failed, `0` skipped).
  - Covers `UNKNOWN` preservation, all 4 overrides (`1:1` unique FK, `1:N` `fk_on_target`, `N:1` `fk_on_source`, `M:N` junction table + composite PK), SQLite `PRAGMA foreign_keys = ON` execution, Mermaid/SQL consistency, multi-`UNKNOWN` partial resolution, revision, and reset to `UNKNOWN`.
- **Frontend unit tests (`node --test frontend/src/utils/unknownClarification.test.mjs`):** **`4 passed, 0 failed`**.
- **Frontend production build (`npm --prefix frontend run build`):** **`vite build` succeeded in `2.62s`**.
- **Live Chrome browser E2E verification (`http://localhost:5173/`):**
  - Prompt: `"A library has multiple books. A member can borrow multiple books, and each book can be borrowed by many members."`
  - Initial state: `RELATIONSHIP CLARIFICATIONS (1 UNRESOLVED / 1 TOTAL)` rendered `member — book` with `Model output: UNKNOWN` and `Unresolved`, 4 unselected choices, disabled `Keep unresolved`, and `3` tables (`library`, `book`, `member`).
  - Selected `M:N`: `POST /api/rebuild-schema` (`200`) → card updated to `Confirmed: M:N`, `TABLES (4)` added `member_book` (`JUNCTION`), Mermaid rendered `MEMBER_BOOK`, and **SQL DDL** rendered `CREATE TABLE member_book` with `PRIMARY KEY (member_id, book_id)` and both FKs.
  - Revised to `1:N`: `POST /api/rebuild-schema` (`200`) → `member_book` removed (`TABLES (3)`), `book` gained `member_id` FK referencing `member.member_id`.
  - Clicked `Reset to UNKNOWN`: `POST /api/rebuild-schema` (`200`) → card returned to `Unresolved` (`1 unresolved`), removing both `member_book` and `book.member_id`.
  - Console: `0` errors, `0` warnings; Network: `0` failed requests.
