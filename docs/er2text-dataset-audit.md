# ER2Text Dataset Audit & Benchmark Proposal (`docs/er2text-dataset-audit.md`)

**Date:** 2026-12-05  
**Source Repository:** [AndreaAvignone/ER2Text](https://github.com/AndreaAvignone/ER2Text) (cloned unmodified into `data/raw/ER2Text/`)  
**License:** **Apache-2.0** (`data/raw/ER2Text/LICENSE`) — requires preserving the Apache-2.0 license notice, attributing the original repository/authors, and marking any derivative works if redistributed. `README.md` also includes an academic/non-production disclaimer.

---

## 1. Executive Verdict

- **Suitability for Training:** **Not directly suitable without manual span annotation.** `ER_model.txt` lacks character offsets, uses abstract/reified names (`UCode`, `TIME1`, `WITH_CABIN`) that do not match `description.txt` surface spans, and contains advanced ER constructs outside `docs/schema-contract.md`.
- **Suitability for Evaluation:** **Suitable as an external, out-of-distribution evaluation benchmark** (on **12 unique domains**, noting that `test5` and `test6` are exact duplicates), provided evaluation separates **supported binary/flat constructs** from **unsupported advanced ER constructs**.

---

## 2. Inventory of All 13 Test Cases (`test1`–`test13`)

*(Note: `test5` and `test6` have identical `ER_model.txt` and `description.txt` files for server cluster management; `supplementary/` also exists in `test_cases/`.)*

| Case | Domain | Entities | Rels (Ternary / Rel Attrs) | Generalizations | Multi-Valued | Optional | External IDs | Composite | `schema-contract.md` Compatibility |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`test1`** | Multimedia platform | 7 | 2 (0 / 1) | 2 (`USER`, `MULTIMEDIA_CONTENT`) | 1 | 1 | 2 | 0 | Partial (generalizations, `TIME`, rel attr, multi) |
| **`test2`** | Museum book consultation | 5 | 3 (0 / 0) | 1 (`BOOK <= {SERIES_BOOK}`) | 1 | 2 | 2 | 0 | Partial (generalization, multi, external ID) |
| **`test3`** | Sports club boat rental | 5 | 3 (0 / 0) | 1 (`BOAT <= {WITH_CABIN}`) | 1 | 1 | 2 | 0 | Partial (generalization, multi, external ID) |
| **`test4`** | Radiological exams | 9 | 5 (1 / 2) | 1 (`STAFF <= {RADIOLOGIST, ...}`) | 1 | 1 | 3 | 0 | Partial (ternary, rel attrs, generalization, multi) |
| **`test5`** | Server cluster management | 8 | 4 (1 / 2) | 1 (`SERVER <= {CPU, GPU}`) | 1 | 1 | 2 | 0 | Partial (ternary, overlapping gen, rel attrs, multi) |
| **`test6`** | Server cluster (duplicate of `test5`) | 8 | 4 (1 / 2) | 1 (`SERVER <= {CPU, GPU}`) | 1 | 1 | 2 | 0 | Duplicate of `test5` (exclude from unique counts) |
| **`test7`** | Police territory control | 4 | 2 (1 / 1) | 0 | 1 | 2 | 2 | 1 | Partial (ternary `DO_CONTROL`, composite `BoundingBox`) |
| **`test8`** | Online newspaper publisher | 7 | 4 (1 / 1) | 1 (`ARTICLE <= {FREE, PAID}`) | 1 | 1 | 3 | 0 | Partial (ternary, rel attr, generalization, multi) |
| **`test9`** | Kitchen appliance stores | 8 | 5 (0 / 0) | 1 (`APPLIANCE <= {REFRIG, COOKTOP}`) | 0 | 1 | 2 | 1 | High (only 1 generalization + 1 composite `Address`) |
| **`test10`** | Museum restoration | 8 | 4 (1 / 3) | 1 (`RESTORATION_OP <= ...`) | 1 | 3 | 0 | 0 | Partial (ternary, 3 rel attrs, `TIME1`/`TIME2`, gen) |
| **`test11`** | Free-floating e-scooter sharing | 5 | 3 (1 / 1) | 0 | 1 | 0 | 0 | 1 | Partial (ternary `DO RENTED`, `TIME1`/`TIME2`, composite) |
| **`test12`** | Online services & subscriptions | 5 | 2 (1 / 1) | 1 (`USER <= {BUSINESS}`) | 0 | 0 | 2 | 0 | Partial (ternary `SUBSCRIPTION`, rel attr, gen) |
| **`test13`** | Airline company management | 7 | 5 (0 / 0) | 1 (`STAFF <= {GROUND, CABIN}`) | 1 | 0 | 4 | 1 | High (all 5 rels binary; 1 gen, 1 multi, 1 composite) |

---

## 3. Schema-Contract Mapping (`docs/schema-contract.md`)

| ER2Text Construct | Frequency | Mapping to `ExtractedFacts` / `RelationalSchema` | Gap / Action Needed |
| :--- | :---: | :--- | :--- |
| **Regular Entities & Identifiers `(id)`** | 13/13 | Maps directly to `entities[]` and `attributes[]` (`is_identifier_hint: true`). | None (surrogate PKs synthesized by schema engine). |
| **Binary Relationships (`min..max`)** | 13/13 | Maps to `relationships[]` (`1:1`, `1:N`, `N:1`, `M:N`) by collapsing `(0..1, 1..1)` → `1` and `(0..N, 1..N)` → `N`. | Participation optionality (`0..` vs `1..`) is not modeled in `ExtractedFacts`. |
| **Optional Attributes `(optional)`** | 9/13 | `RelationalSchema.columns[]` has `nullable`, but `ExtractedFacts.attributes[]` has no `is_optional` hint. | Safe to treat as standard attributes during extraction. |
| **External / Weak Identifiers `(external id)`** | 11/13 | Engine synthesizes surrogate PK + FK (`decision_source: "rule_synthesized"`). | Composite weak-entity PKs not supported. |
| **Generalizations (`<= { ... }`)** | 11/13 | **Unsupported** in `ExtractedFacts` v1.0.0 and `RelationalSchema`. | Report separately; do not penalize Model 1/2 for ISA hierarchies. |
| **Ternary Relationships (3-way)** | 8/13 | **Unsupported** (`ExtractedFacts.relationships[]` is strictly binary). | Report separately (or evaluate only binary projections if manually decomposed). |
| **Relationship Attributes (`REL { attr }`)** | 9/13 | **Unsupported** on `relationships[]` (only supported if reified as an entity). | Report separately. |
| **Multi-valued `(multi)` & Composite `{ ... }`** | 11/13 & 4/13 | **Unsupported** (no `is_multivalued` or nested attribute schema in `ExtractedFacts`). | Report separately (composite subfields flatten to scalar attributes). |

---

## 4. Reverse Mapping Feasibility (`description.txt` → `ExtractedFacts` → `RelationalSchema`)

Automated reverse conversion from `(description.txt, ER_model.txt)` into training data for Model 1 and Model 2 is **blocked** by four information gaps:
1. **No Character Offset Grounding:** `ER_model.txt` uses schema-level identifiers (`UCode`, `CodB`, `Num_card`, `MFCode`) whereas `description.txt` writes *"a unique numerical code"* or *"number of the membership card"*. Without manual span alignment, `train.jsonl` BIO tags and `[E1]`/`[E2]` markers cannot be constructed.
2. **Reified `TIME` Entities & Abstract Subtypes:** `ER_model.txt` introduces `TIME`, `TIME1`, `TIME2` (`test1`, `test5`, `test7`, `test8`, `test10`, `test11`, `test12`) and `WITH_CABIN` (`test3`) that do not appear as literal entity names in `description.txt`.
3. **Cross-Sentence & Implicit Cardinalities:** Many `ER_model.txt` relationships span multiple sentences or require combining constraints across paragraphs (e.g., `test2` consultation uniqueness across 3 sentences), and `ER_model.txt` provides **no `NO_RELATION` negative pairs**.
4. **Inconsistent Coverage:** In `test12`, `description.txt` mentions *"telephone number"* for users while `ER_model.txt` lists `Email` on `USER`; in `test10`, `description.txt` mentions *"start date and end date"* for cost intervals while `ER_model.txt` models `TIME1 { DataI }` + `ODate`.

**Conclusion:** Do **not** auto-generate training labels from `ER_model.txt`. Any reuse for training would require full manual BIO + entity-pair annotation following `docs/relation-annotation-guidelines.md`.

---

## 5. Proposed Evaluation Benchmark Pipeline

To use the **12 unique ER2Text cases** (`test1`–`test5`, `test7`–`test13`) as a standardized external benchmark without modifying Model 1, Model 2, or the schema engine:

1. **Input Ingestion:** Feed each `description.txt` into `TextToERDPipeline.run(text)` to obtain `ExtractedFacts` and `RelationalSchema`.
2. **Reference Normalization:** Parse each `ER_model.txt` into a canonical reference JSON separating:
   - `supported_entities` (excluding reified `TIME*` unless explicitly named as an entity)
   - `supported_attributes` (scalar + flattened composite leaf names)
   - `supported_binary_relationships` (with `1:1`, `1:N`, `N:1`, `M:N`)
   - `unsupported_constructs` (generalizations, ternary relationships, relationship attributes, multi-valued attributes)
3. **Entity Evaluation (P / R / F1):** Match predicted `entities[].canonical_hint` against `supported_entities` using singular `snake_case` + a fixed per-case synonym map (e.g., `pictures` ↔ `picture`, `audio` ↔ `audio`).
4. **Attribute Evaluation (P / R / F1):** Match predicted `attributes[].raw_name` against `supported_attributes` (reporting both extraction F1 and owner-attachment accuracy).
5. **Relationship & Cardinality Accuracy:** On `supported_binary_relationships` whose endpoints were both extracted, compute:
   - Relationship existence precision/recall
   - Exact cardinality accuracy (`1:1`, `1:N`, `N:1`, `M:N`)
   - Safe abstention rate (`UNKNOWN`)
6. **Unsupported Construct Reporting:** Output a separate per-case table of unsupported constructs (`generalizations`, `ternary_rels`, `rel_attrs`, `multi_attrs`) so benchmark scores accurately reflect what `schema-contract.md` supports vs. future schema-contract extensions.
