# Text-to-ERD: Intermediate Representation (IR) Schema Contract

This document defines the formal Intermediate Representation (IR) contract between the **ML Extraction Pipeline** and the **Deterministic Schema-Generation Engine**.

---

## 1. Design Principles & Naming Conventions

### Architectural Boundary: ML Predictions vs. Deterministic Decisions
To keep the system debuggable, testable, and free of silent hallucinations, the IR is split into two distinct contracts:

1. **`ExtractedFacts` (ML Layer Output)**
   - Captures **probabilistic linguistic observations** directly grounded in the input paragraph.
   - Every item carries `evidence` (exact text span and character offsets) and a `confidence` score.
   - Ambiguities (e.g., unknown cardinality, unattached attributes) are preserved explicitly rather than guessed.
   - Contains **no database concepts** (no SQL types, no surrogate primary keys, no foreign keys, no junction tables).

2. **`RelationalSchema` (Deterministic Engine Output)**
   - Captures **deterministic database engineering decisions** derived from `ExtractedFacts`.
   - Every table, column, key, and constraint records its `decision_source` (e.g., `"ml_extracted"`, `"rule_synthesized"`, `"rule_inferred"`) and references the source IR IDs (`source_entity_id`, `source_relationship_id`, etc.).
   - Ambiguous or incomplete facts are never silently invented; they surface in `unresolved_items` and `diagnostics` so the UI can flag them for user review.

### Naming Conventions
- **JSON Keys**: `snake_case` everywhere.
- **Stable ID Prefixes**:
  - `ent_<n>` — Extracted entity
  - `attr_<n>` — Extracted attribute
  - `rel_<n>` — Extracted relationship
  - `amb_<n>` — Extraction ambiguity
  - `tbl_<name>` — Relational table
  - `col_<table_name>_<col_name>` — Relational column
  - `fk_<n>` — Foreign key constraint
  - `rc_<n>` — Relationship constraint
  - `diag_<n>` — Diagnostic / warning
- **SQL Identifiers**: Normalized to singular `snake_case` for tables (e.g., `student`, `student_course`) and `snake_case` for columns (e.g., `student_id`, `full_name`).

---

## 2. Contract 1: `ExtractedFacts`

### Top-Level Structure

```json
{
  "schema_version": "1.0.0",
  "input": {
    "raw_text": "string",
    "sentences": [
      {
        "sentence_index": 0,
        "text": "string",
        "start_char": 0,
        "end_char": 42
      }
    ]
  },
  "entities": [],
  "attributes": [],
  "relationships": [],
  "ambiguities": []
}
```

### Field Explanations

#### Top-Level & `input`
| Field | Type | Why it exists |
| :--- | :--- | :--- |
| `schema_version` | `string` | Enables backward-compatible evolution of the IR contract. |
| `input.raw_text` | `string` | Preserves the exact user input so character offsets in `evidence` remain verifiable. |
| `input.sentences` | `array` | Provides sentence-level boundaries produced by the linguistic preprocessor for traceability and context. |
| `entities` | `array` | Candidate domain objects (future tables) identified by the NER model. |
| `attributes` | `array` | Candidate properties (future columns) identified by the NER model. |
| `relationships` | `array` | Candidate associations and cardinalities between pairs of extracted entities. |
| `ambiguities` | `array` | Explicit record of low-confidence or unresolved linguistic cases so downstream logic does not guess silently. |

#### `evidence` Object (Shared across Entities, Attributes, Relationships)
| Field | Type | Why it exists |
| :--- | :--- | :--- |
| `text` | `string` | Exact substring from `raw_text` supporting the extraction; enables UI highlighting and human audit. |
| `start_char` | `integer` | Zero-based inclusive start offset in `raw_text` for exact span grounding. |
| `end_char` | `integer` | Zero-based exclusive end offset in `raw_text`. |
| `sentence_index` | `integer` | Index into `input.sentences` identifying the sentence where the evidence appeared. |

#### `entities[]`
| Field | Type | Why it exists |
| :--- | :--- | :--- |
| `id` | `string` | Unique identifier (`ent_1`, `ent_2`, ...) referenced by attributes and relationships. |
| `raw_name` | `string` | Surface form as extracted from text (e.g., `"Students"`), before singularization or normalization. |
| `canonical_hint` | `string` | Lemmatized/lowercased form from the NLP preprocessor (e.g., `"student"`) to help deduplicate mentions. |
| `confidence` | `number` | Model probability in `[0.0, 1.0]` indicating confidence that this span is a domain entity. |
| `evidence` | `array<Evidence>` | One or more text spans where this entity was mentioned (supports coreference/repeated mentions). |

#### `attributes[]`
| Field | Type | Why it exists |
| :--- | :--- | :--- |
| `id` | `string` | Unique identifier (`attr_1`, `attr_2`, ...). |
| `raw_name` | `string` | Surface form of the attribute (e.g., `"email address"`). |
| `entity_id` | `string \| null` | ID of the owning entity (`ent_*`), or `null` if ownership is ambiguous. |
| `candidate_entity_ids` | `array<string>` | Possible owning entities when `entity_id` is `null` (or low-confidence). Empty if `entity_id` is certain. |
| `is_identifier_hint` | `boolean` | Linguistic cue that the text explicitly calls this an identifier (e.g., `"student ID"`, `"course code"`). Does **not** force a PK by itself; informs the deterministic engine. |
| `confidence` | `number` | Model probability in `[0.0, 1.0]`. |
| `evidence` | `Evidence` | Exact text span supporting this attribute. |

#### `relationships[]`
| Field | Type | Why it exists |
| :--- | :--- | :--- |
| `id` | `string` | Unique identifier (`rel_1`, `rel_2`, ...). |
| `source_entity_id` | `string` | ID of the first entity (`ent_*`) in the directional relation. |
| `target_entity_id` | `string` | ID of the second entity (`ent_*`) in the directional relation. |
| `predicate_text` | `string` | Verb/preposition phrase linking the entities (e.g., `"enrolls in"`, `"offers"`). |
| `cardinality` | `enum` | Predicted cardinality from `source` to `target`: `"1:1"`, `"1:N"`, `"N:1"`, `"M:N"`, or `"UNKNOWN"`. |
| `cardinality_confidence` | `number` | Model confidence in `[0.0, 1.0]` specifically for the cardinality label. |
| `existence_confidence` | `number` | Model confidence in `[0.0, 1.0]` that a relationship exists at all between these entities. |
| `evidence` | `Evidence` | Exact text span supporting the relationship. |

#### `ambiguities[]`
| Field | Type | Why it exists |
| :--- | :--- | :--- |
| `id` | `string` | Unique identifier (`amb_1`, ...). |
| `type` | `enum` | Category: `"UNATTACHED_ATTRIBUTE"`, `"UNKNOWN_CARDINALITY"`, `"LOW_CONFIDENCE_ENTITY"`, `"LOW_CONFIDENCE_RELATION"`. |
| `target_ir_id` | `string` | ID of the affected `attr_*`, `rel_*`, or `ent_*`. |
| `message` | `string` | Human-readable explanation of what is unclear in the input text. |
| `evidence` | `Evidence` | Text span where the ambiguity arises. |

---

## 3. Contract 2: `RelationalSchema`

### Top-Level Structure

```json
{
  "schema_version": "1.0.0",
  "tables": [],
  "foreign_keys": [],
  "relationship_constraints": [],
  "unresolved_items": [],
  "diagnostics": []
}
```

### Field Explanations

#### Top-Level
| Field | Type | Why it exists |
| :--- | :--- | :--- |
| `schema_version` | `string` | Contract version for serializers (SQL DDL, Mermaid, UI). |
| `tables` | `array` | All relational tables, including regular entity tables and generated M:N junction tables. |
| `foreign_keys` | `array` | Explicit FK definitions linking child columns to parent primary keys. |
| `relationship_constraints` | `array` | High-level ER relationship semantics (`1:1`, `1:N`, `M:N`) used to render the ERD and explain FK/junction choices. |
| `unresolved_items` | `array` | Facts from `ExtractedFacts` that could not be deterministically placed without guessing (e.g., unattached attributes, `UNKNOWN` cardinality). |
| `diagnostics` | `array` | Deterministic audit log of rules applied (e.g., surrogate PK synthesis, junction table creation, type inference). |

#### `tables[]`
| Field | Type | Why it exists |
| :--- | :--- | :--- |
| `id` | `string` | Unique table ID (`tbl_student`, `tbl_student_course`). |
| `name` | `string` | Normalized SQL table name in singular `snake_case`. |
| `is_junction` | `boolean` | Distinguishes associative/junction tables created for `M:N` relationships from core entity tables. |
| `decision_source` | `enum` | `"ml_entity"` (from `ExtractedFacts.entities`) or `"rule_junction_table"` (synthesized by engine for `M:N`). |
| `source_entity_id` | `string \| null` | References `ExtractedFacts.entities[].id` if `decision_source == "ml_entity"`, else `null`. |
| `source_relationship_id` | `string \| null` | References `ExtractedFacts.relationships[].id` if `is_junction == true`, else `null`. |
| `columns` | `array<Column>` | Ordered list of columns in the table. |
| `primary_key` | `array<string>` | Ordered list of column `id`s forming the PK (supports both single-column and composite PKs for junction tables). |

#### `tables[].columns[]`
| Field | Type | Why it exists |
| :--- | :--- | :--- |
| `id` | `string` | Unique column ID (`col_student_student_id`). |
| `name` | `string` | Normalized SQL column name in `snake_case`. |
| `data_type` | `string` | Deterministic ANSI/PostgreSQL SQL type (e.g., `"INT"`, `"VARCHAR(255)"`, `"DECIMAL(10,2)"`, `"BOOLEAN"`, `"TIMESTAMP"`). |
| `type_decision_source` | `enum` | `"rule_name_heuristic"` (inferred from column name), `"rule_surrogate_pk"`, `"rule_fk_match"`, or `"default_fallback"`. |
| `nullable` | `boolean` | `false` for PKs and required FKs; `true` by default for non-PK attributes unless constrained. |
| `unique` | `boolean` | `true` for PKs, `1:1` FKs, or natural identifier attributes. |
| `is_primary_key` | `boolean` | Convenience flag for UI and Mermaid rendering. |
| `is_foreign_key` | `boolean` | Convenience flag for UI and Mermaid rendering. |
| `decision_source` | `enum` | `"ml_attribute"`, `"rule_synthesized_pk"`, or `"rule_synthesized_fk"`. |
| `source_attribute_id` | `string \| null` | References `ExtractedFacts.attributes[].id` when derived from an extracted attribute; `null` for synthesized PK/FKs. |

#### `foreign_keys[]`
| Field | Type | Why it exists |
| :--- | :--- | :--- |
| `id` | `string` | Unique FK constraint ID (`fk_1`, ...). |
| `from_table_id` | `string` | Child table holding the FK column. |
| `from_column_id` | `string` | FK column in `from_table_id`. |
| `to_table_id` | `string` | Referenced parent table. |
| `to_column_id` | `string` | Referenced PK column in `to_table_id`. |
| `on_delete` | `enum` | Deterministic referential action: `"RESTRICT"`, `"CASCADE"`, or `"SET_NULL"`. |
| `source_relationship_id` | `string` | Traces back to `ExtractedFacts.relationships[].id` that caused this FK. |

#### `relationship_constraints[]`
| Field | Type | Why it exists |
| :--- | :--- | :--- |
| `id` | `string` | Unique constraint ID (`rc_1`, ...). |
| `source_table_id` | `string` | First table in the ER relationship. |
| `target_table_id` | `string` | Second table in the ER relationship. |
| `cardinality` | `enum` | Resolved ER cardinality: `"1:1"`, `"1:N"`, `"N:1"`, or `"M:N"`. |
| `label` | `string` | Human-readable label for the ERD edge (derived from `predicate_text`). |
| `implementation` | `enum` | How the relational model enforces it: `"fk_on_target"`, `"fk_on_source"`, `"unique_fk"`, or `"junction_table"`. |
| `junction_table_id` | `string \| null` | Set when `implementation == "junction_table"`. |
| `foreign_key_ids` | `array<string>` | One FK for `1:1` / `1:N`, or two FKs for `M:N` junction tables. |
| `source_relationship_id` | `string` | References `ExtractedFacts.relationships[].id`. |

#### `unresolved_items[]`
| Field | Type | Why it exists |
| :--- | :--- | :--- |
| `id` | `string` | Unique item ID (`unres_1`, ...). |
| `source_ir_id` | `string` | ID in `ExtractedFacts` that was not auto-committed to the schema. |
| `reason` | `enum` | `"AMBIGUOUS_ATTRIBUTE_OWNER"`, `"UNKNOWN_CARDINALITY"`, `"LOW_CONFIDENCE_DROPPED"`. |
| `suggested_options` | `array<string>` | Candidate table/cardinality options presented to the user without silently picking one. |
| `message` | `string` | Clear explanation for the user interface. |

#### `diagnostics[]`
| Field | Type | Why it exists |
| :--- | :--- | :--- |
| `id` | `string` | Unique diagnostic ID (`diag_1`, ...). |
| `severity` | `enum` | `"INFO"` (expected deterministic rule, e.g., surrogate PK added) or `"WARNING"` (ambiguity or fallback used). |
| `code` | `string` | Machine-readable code (e.g., `"SURROGATE_PK_SYNTHESIZED"`, `"JUNCTION_TABLE_CREATED"`, `"TYPE_FALLBACK_VARCHAR"`). |
| `target_schema_id` | `string` | Table, column, or constraint ID affected. |
| `message` | `string` | Human-readable explanation of the deterministic decision. |

---

## 4. Relationship Mapping Rules (1:1, 1:N, M:N)

| `ExtractedFacts.cardinality` | Deterministic Engine Resolution | `RelationalSchema` Representation |
| :--- | :--- | :--- |
| **`1:1`** | Place FK on the target (or dependent) table referencing the source PK, and add `unique: true` on the FK column. | `implementation: "unique_fk"`, 1 entry in `foreign_keys`, `unique: true` on the FK column. |
| **`1:N`** | Place FK on the **`N` (target)** table referencing the **`1` (source)** table's PK. | `implementation: "fk_on_target"`, 1 entry in `foreign_keys`, `unique: false`. |
| **`N:1`** | Place FK on the **`N` (source)** table referencing the **`1` (target)** table's PK. | `implementation: "fk_on_source"`, 1 entry in `foreign_keys`, `unique: false`. |
| **`M:N`** | Create a **junction table** named `<source>_<target>` (alphabetical or source-first) with two FKs referencing both tables and a **composite PK** `(source_fk, target_fk)`. | `is_junction: true` table, `implementation: "junction_table"`, 2 entries in `foreign_keys`, `on_delete: "CASCADE"`. |
| **`UNKNOWN`** | **Do not invent an FK or junction table.** Move to `unresolved_items` with `reason: "UNKNOWN_CARDINALITY"` and emit a `WARNING` diagnostic. | Listed in `unresolved_items[]` and `diagnostics[]`. |

---

## 5. Validation Rules

### Stage 1: `ExtractedFacts` Validation
1. **Referential Integrity**: Every `attributes[].entity_id` (when non-null), `candidate_entity_ids[]`, `relationships[].source_entity_id`, and `relationships[].target_entity_id` MUST exist in `entities[].id`.
2. **Evidence Grounding**: For every `evidence` object, `0 <= start_char < end_char <= len(input.raw_text)` and `input.raw_text[start_char:end_char] == evidence.text`.
3. **Probability Bounds**: All `confidence`, `cardinality_confidence`, and `existence_confidence` values MUST be in `[0.0, 1.0]`.
4. **No Self-Referential Ambiguity Leakage**: If `attributes[].entity_id` is `null`, there MUST be a corresponding entry in `ambiguities[]` with `type: "UNATTACHED_ATTRIBUTE"`.
5. **Cardinality Enum**: `cardinality` MUST be one of `{"1:1", "1:N", "N:1", "M:N", "UNKNOWN"}`.

### Stage 2: `RelationalSchema` Validation
1. **Non-Empty Primary Key**: Every table in `tables[]` MUST have `len(primary_key) >= 1`, and every ID in `primary_key` MUST exist in that table's `columns[]` with `is_primary_key: true` and `nullable: false`.
2. **Unique Names**: All `tables[].name` values MUST be unique. Within each table, all `columns[].name` values MUST be unique.
3. **Foreign Key Integrity**: Every `foreign_keys[]` entry MUST reference valid `from_table_id`/`from_column_id` and `to_table_id`/`to_column_id`, where `to_column_id` is a primary key (or unique) column of `to_table_id`.
4. **Junction Table Invariant**: Every table with `is_junction: true` MUST have `len(primary_key) >= 2` and at least 2 entries in `foreign_keys[]` from distinct FK columns. These normally point to distinct parent tables; a self-referential M:N relationship points both at the same parent table (e.g. `employee_employee.employee_id` and `employee_employee.employee_id_2`).
5. **Provenance Completeness**:
   - Any column with `decision_source == "ml_attribute"` MUST have a non-null `source_attribute_id`.
   - Any column with `decision_source == "rule_synthesized_pk"` or `"rule_synthesized_fk"` MUST have `source_attribute_id == null` and a corresponding `SURROGATE_PK_SYNTHESIZED` or `FK_SYNTHESIZED` entry in `diagnostics[]`.
6. **Zero Silent Drops**: Every entity, attribute, and relationship in `ExtractedFacts` MUST be accounted for in `RelationalSchema`—either materialized in `tables`/`relationship_constraints` or explicitly recorded in `unresolved_items`.

---

## 6. Worked Example: University, Student, Course & Department System

### Input Paragraph
> "A university has many departments, and each department has a name and building. Each department offers multiple courses with a course code, title, and credits. A department also has many students, where each student has a full name, email, and records a phone number. Students can enroll in many courses, and each course can have many students."

*(Notice that `"records a phone number"` is intentionally ambiguous: it could belong to `Student` or `Department`.)*

### `ExtractedFacts` (ML Layer Output)

```json
{
  "schema_version": "1.0.0",
  "input": {
    "raw_text": "A university has many departments, and each department has a name and building. Each department offers multiple courses with a course code, title, and credits. A department also has many students, where each student has a full name, email, and records a phone number. Students can enroll in many courses, and each course can have many students.",
    "sentences": [
      {
        "sentence_index": 0,
        "text": "A university has many departments, and each department has a name and building.",
        "start_char": 0,
        "end_char": 79
      },
      {
        "sentence_index": 1,
        "text": "Each department offers multiple courses with a course code, title, and credits.",
        "start_char": 80,
        "end_char": 159
      },
      {
        "sentence_index": 2,
        "text": "A department also has many students, where each student has a full name, email, and records a phone number.",
        "start_char": 160,
        "end_char": 267
      },
      {
        "sentence_index": 3,
        "text": "Students can enroll in many courses, and each course can have many students.",
        "start_char": 268,
        "end_char": 344
      }
    ]
  },
  "entities": [
    {
      "id": "ent_1",
      "raw_name": "university",
      "canonical_hint": "university",
      "confidence": 0.96,
      "evidence": [
        { "text": "university", "start_char": 2, "end_char": 12, "sentence_index": 0 }
      ]
    },
    {
      "id": "ent_2",
      "raw_name": "departments",
      "canonical_hint": "department",
      "confidence": 0.97,
      "evidence": [
        { "text": "departments", "start_char": 22, "end_char": 33, "sentence_index": 0 },
        { "text": "department", "start_char": 44, "end_char": 54, "sentence_index": 0 },
        { "text": "department", "start_char": 85, "end_char": 95, "sentence_index": 1 },
        { "text": "department", "start_char": 162, "end_char": 172, "sentence_index": 2 }
      ]
    },
    {
      "id": "ent_3",
      "raw_name": "courses",
      "canonical_hint": "course",
      "confidence": 0.95,
      "evidence": [
        { "text": "courses", "start_char": 112, "end_char": 119, "sentence_index": 1 },
        { "text": "courses", "start_char": 296, "end_char": 303, "sentence_index": 3 },
        { "text": "course", "start_char": 314, "end_char": 320, "sentence_index": 3 }
      ]
    },
    {
      "id": "ent_4",
      "raw_name": "students",
      "canonical_hint": "student",
      "confidence": 0.98,
      "evidence": [
        { "text": "students", "start_char": 187, "end_char": 195, "sentence_index": 2 },
        { "text": "student", "start_char": 208, "end_char": 215, "sentence_index": 2 },
        { "text": "Students", "start_char": 268, "end_char": 276, "sentence_index": 3 },
        { "text": "students", "start_char": 335, "end_char": 343, "sentence_index": 3 }
      ]
    }
  ],
  "attributes": [
    {
      "id": "attr_1",
      "raw_name": "name",
      "entity_id": "ent_2",
      "candidate_entity_ids": [],
      "is_identifier_hint": false,
      "confidence": 0.92,
      "evidence": { "text": "name", "start_char": 61, "end_char": 65, "sentence_index": 0 }
    },
    {
      "id": "attr_2",
      "raw_name": "building",
      "entity_id": "ent_2",
      "candidate_entity_ids": [],
      "is_identifier_hint": false,
      "confidence": 0.91,
      "evidence": { "text": "building", "start_char": 70, "end_char": 78, "sentence_index": 0 }
    },
    {
      "id": "attr_3",
      "raw_name": "course code",
      "entity_id": "ent_3",
      "candidate_entity_ids": [],
      "is_identifier_hint": true,
      "confidence": 0.94,
      "evidence": { "text": "course code", "start_char": 127, "end_char": 138, "sentence_index": 1 }
    },
    {
      "id": "attr_4",
      "raw_name": "title",
      "entity_id": "ent_3",
      "candidate_entity_ids": [],
      "is_identifier_hint": false,
      "confidence": 0.93,
      "evidence": { "text": "title", "start_char": 140, "end_char": 145, "sentence_index": 1 }
    },
    {
      "id": "attr_5",
      "raw_name": "credits",
      "entity_id": "ent_3",
      "candidate_entity_ids": [],
      "is_identifier_hint": false,
      "confidence": 0.90,
      "evidence": { "text": "credits", "start_char": 151, "end_char": 158, "sentence_index": 1 }
    },
    {
      "id": "attr_6",
      "raw_name": "full name",
      "entity_id": "ent_4",
      "candidate_entity_ids": [],
      "is_identifier_hint": false,
      "confidence": 0.95,
      "evidence": { "text": "full name", "start_char": 222, "end_char": 231, "sentence_index": 2 }
    },
    {
      "id": "attr_7",
      "raw_name": "email",
      "entity_id": "ent_4",
      "candidate_entity_ids": [],
      "is_identifier_hint": true,
      "confidence": 0.96,
      "evidence": { "text": "email", "start_char": 233, "end_char": 238, "sentence_index": 2 }
    },
    {
      "id": "attr_8",
      "raw_name": "phone number",
      "entity_id": null,
      "candidate_entity_ids": ["ent_4", "ent_2"],
      "is_identifier_hint": false,
      "confidence": 0.84,
      "evidence": { "text": "phone number", "start_char": 254, "end_char": 266, "sentence_index": 2 }
    }
  ],
  "relationships": [
    {
      "id": "rel_1",
      "source_entity_id": "ent_1",
      "target_entity_id": "ent_2",
      "predicate_text": "has many",
      "cardinality": "1:N",
      "cardinality_confidence": 0.95,
      "existence_confidence": 0.97,
      "evidence": {
        "text": "A university has many departments",
        "start_char": 0,
        "end_char": 33,
        "sentence_index": 0
      }
    },
    {
      "id": "rel_2",
      "source_entity_id": "ent_2",
      "target_entity_id": "ent_3",
      "predicate_text": "offers multiple",
      "cardinality": "1:N",
      "cardinality_confidence": 0.93,
      "existence_confidence": 0.96,
      "evidence": {
        "text": "Each department offers multiple courses",
        "start_char": 80,
        "end_char": 119,
        "sentence_index": 1
      }
    },
    {
      "id": "rel_3",
      "source_entity_id": "ent_2",
      "target_entity_id": "ent_4",
      "predicate_text": "has many",
      "cardinality": "1:N",
      "cardinality_confidence": 0.94,
      "existence_confidence": 0.95,
      "evidence": {
        "text": "A department also has many students",
        "start_char": 160,
        "end_char": 195,
        "sentence_index": 2
      }
    },
    {
      "id": "rel_4",
      "source_entity_id": "ent_4",
      "target_entity_id": "ent_3",
      "predicate_text": "enroll in",
      "cardinality": "M:N",
      "cardinality_confidence": 0.96,
      "existence_confidence": 0.98,
      "evidence": {
        "text": "Students can enroll in many courses, and each course can have many students.",
        "start_char": 268,
        "end_char": 344,
        "sentence_index": 3
      }
    }
  ],
  "ambiguities": [
    {
      "id": "amb_1",
      "type": "UNATTACHED_ATTRIBUTE",
      "target_ir_id": "attr_8",
      "message": "Unclear whether 'phone number' belongs to 'student' or 'department' due to clause coordination.",
      "evidence": {
        "text": "and records a phone number",
        "start_char": 240,
        "end_char": 266,
        "sentence_index": 2
      }
    }
  ]
}
```

---

### `RelationalSchema` (Deterministic Engine Output)

```json
{
  "schema_version": "1.0.0",
  "tables": [
    {
      "id": "tbl_university",
      "name": "university",
      "is_junction": false,
      "decision_source": "ml_entity",
      "source_entity_id": "ent_1",
      "source_relationship_id": null,
      "columns": [
        {
          "id": "col_university_university_id",
          "name": "university_id",
          "data_type": "INT",
          "type_decision_source": "rule_surrogate_pk",
          "nullable": false,
          "unique": true,
          "is_primary_key": true,
          "is_foreign_key": false,
          "decision_source": "rule_synthesized_pk",
          "source_attribute_id": null
        }
      ],
      "primary_key": ["col_university_university_id"]
    },
    {
      "id": "tbl_department",
      "name": "department",
      "is_junction": false,
      "decision_source": "ml_entity",
      "source_entity_id": "ent_2",
      "source_relationship_id": null,
      "columns": [
        {
          "id": "col_department_department_id",
          "name": "department_id",
          "data_type": "INT",
          "type_decision_source": "rule_surrogate_pk",
          "nullable": false,
          "unique": true,
          "is_primary_key": true,
          "is_foreign_key": false,
          "decision_source": "rule_synthesized_pk",
          "source_attribute_id": null
        },
        {
          "id": "col_department_university_id",
          "name": "university_id",
          "data_type": "INT",
          "type_decision_source": "rule_fk_match",
          "nullable": false,
          "unique": false,
          "is_primary_key": false,
          "is_foreign_key": true,
          "decision_source": "rule_synthesized_fk",
          "source_attribute_id": null
        },
        {
          "id": "col_department_name",
          "name": "name",
          "data_type": "VARCHAR(255)",
          "type_decision_source": "rule_name_heuristic",
          "nullable": true,
          "unique": false,
          "is_primary_key": false,
          "is_foreign_key": false,
          "decision_source": "ml_attribute",
          "source_attribute_id": "attr_1"
        },
        {
          "id": "col_department_building",
          "name": "building",
          "data_type": "VARCHAR(255)",
          "type_decision_source": "default_fallback",
          "nullable": true,
          "unique": false,
          "is_primary_key": false,
          "is_foreign_key": false,
          "decision_source": "ml_attribute",
          "source_attribute_id": "attr_2"
        }
      ],
      "primary_key": ["col_department_department_id"]
    },
    {
      "id": "tbl_course",
      "name": "course",
      "is_junction": false,
      "decision_source": "ml_entity",
      "source_entity_id": "ent_3",
      "source_relationship_id": null,
      "columns": [
        {
          "id": "col_course_course_id",
          "name": "course_id",
          "data_type": "INT",
          "type_decision_source": "rule_surrogate_pk",
          "nullable": false,
          "unique": true,
          "is_primary_key": true,
          "is_foreign_key": false,
          "decision_source": "rule_synthesized_pk",
          "source_attribute_id": null
        },
        {
          "id": "col_course_department_id",
          "name": "department_id",
          "data_type": "INT",
          "type_decision_source": "rule_fk_match",
          "nullable": false,
          "unique": false,
          "is_primary_key": false,
          "is_foreign_key": true,
          "decision_source": "rule_synthesized_fk",
          "source_attribute_id": null
        },
        {
          "id": "col_course_course_code",
          "name": "course_code",
          "data_type": "VARCHAR(50)",
          "type_decision_source": "rule_name_heuristic",
          "nullable": false,
          "unique": true,
          "is_primary_key": false,
          "is_foreign_key": false,
          "decision_source": "ml_attribute",
          "source_attribute_id": "attr_3"
        },
        {
          "id": "col_course_title",
          "name": "title",
          "data_type": "VARCHAR(255)",
          "type_decision_source": "rule_name_heuristic",
          "nullable": true,
          "unique": false,
          "is_primary_key": false,
          "is_foreign_key": false,
          "decision_source": "ml_attribute",
          "source_attribute_id": "attr_4"
        },
        {
          "id": "col_course_credits",
          "name": "credits",
          "data_type": "INT",
          "type_decision_source": "rule_name_heuristic",
          "nullable": true,
          "unique": false,
          "is_primary_key": false,
          "is_foreign_key": false,
          "decision_source": "ml_attribute",
          "source_attribute_id": "attr_5"
        }
      ],
      "primary_key": ["col_course_course_id"]
    },
    {
      "id": "tbl_student",
      "name": "student",
      "is_junction": false,
      "decision_source": "ml_entity",
      "source_entity_id": "ent_4",
      "source_relationship_id": null,
      "columns": [
        {
          "id": "col_student_student_id",
          "name": "student_id",
          "data_type": "INT",
          "type_decision_source": "rule_surrogate_pk",
          "nullable": false,
          "unique": true,
          "is_primary_key": true,
          "is_foreign_key": false,
          "decision_source": "rule_synthesized_pk",
          "source_attribute_id": null
        },
        {
          "id": "col_student_department_id",
          "name": "department_id",
          "data_type": "INT",
          "type_decision_source": "rule_fk_match",
          "nullable": false,
          "unique": false,
          "is_primary_key": false,
          "is_foreign_key": true,
          "decision_source": "rule_synthesized_fk",
          "source_attribute_id": null
        },
        {
          "id": "col_student_full_name",
          "name": "full_name",
          "data_type": "VARCHAR(255)",
          "type_decision_source": "rule_name_heuristic",
          "nullable": true,
          "unique": false,
          "is_primary_key": false,
          "is_foreign_key": false,
          "decision_source": "ml_attribute",
          "source_attribute_id": "attr_6"
        },
        {
          "id": "col_student_email",
          "name": "email",
          "data_type": "VARCHAR(255)",
          "type_decision_source": "rule_name_heuristic",
          "nullable": false,
          "unique": true,
          "is_primary_key": false,
          "is_foreign_key": false,
          "decision_source": "ml_attribute",
          "source_attribute_id": "attr_7"
        }
      ],
      "primary_key": ["col_student_student_id"]
    },
    {
      "id": "tbl_student_course",
      "name": "student_course",
      "is_junction": true,
      "decision_source": "rule_junction_table",
      "source_entity_id": null,
      "source_relationship_id": "rel_4",
      "columns": [
        {
          "id": "col_student_course_student_id",
          "name": "student_id",
          "data_type": "INT",
          "type_decision_source": "rule_fk_match",
          "nullable": false,
          "unique": false,
          "is_primary_key": true,
          "is_foreign_key": true,
          "decision_source": "rule_synthesized_fk",
          "source_attribute_id": null
        },
        {
          "id": "col_student_course_course_id",
          "name": "course_id",
          "data_type": "INT",
          "type_decision_source": "rule_fk_match",
          "nullable": false,
          "unique": false,
          "is_primary_key": true,
          "is_foreign_key": true,
          "decision_source": "rule_synthesized_fk",
          "source_attribute_id": null
        }
      ],
      "primary_key": [
        "col_student_course_student_id",
        "col_student_course_course_id"
      ]
    }
  ],
  "foreign_keys": [
    {
      "id": "fk_1",
      "from_table_id": "tbl_department",
      "from_column_id": "col_department_university_id",
      "to_table_id": "tbl_university",
      "to_column_id": "col_university_university_id",
      "on_delete": "RESTRICT",
      "source_relationship_id": "rel_1"
    },
    {
      "id": "fk_2",
      "from_table_id": "tbl_course",
      "from_column_id": "col_course_department_id",
      "to_table_id": "tbl_department",
      "to_column_id": "col_department_department_id",
      "on_delete": "RESTRICT",
      "source_relationship_id": "rel_2"
    },
    {
      "id": "fk_3",
      "from_table_id": "tbl_student",
      "from_column_id": "col_student_department_id",
      "to_table_id": "tbl_department",
      "to_column_id": "col_department_department_id",
      "on_delete": "RESTRICT",
      "source_relationship_id": "rel_3"
    },
    {
      "id": "fk_4",
      "from_table_id": "tbl_student_course",
      "from_column_id": "col_student_course_student_id",
      "to_table_id": "tbl_student",
      "to_column_id": "col_student_student_id",
      "on_delete": "CASCADE",
      "source_relationship_id": "rel_4"
    },
    {
      "id": "fk_5",
      "from_table_id": "tbl_student_course",
      "from_column_id": "col_student_course_course_id",
      "to_table_id": "tbl_course",
      "to_column_id": "col_course_course_id",
      "on_delete": "CASCADE",
      "source_relationship_id": "rel_4"
    }
  ],
  "relationship_constraints": [
    {
      "id": "rc_1",
      "source_table_id": "tbl_university",
      "target_table_id": "tbl_department",
      "cardinality": "1:N",
      "label": "has many",
      "implementation": "fk_on_target",
      "junction_table_id": null,
      "foreign_key_ids": ["fk_1"],
      "source_relationship_id": "rel_1"
    },
    {
      "id": "rc_2",
      "source_table_id": "tbl_department",
      "target_table_id": "tbl_course",
      "cardinality": "1:N",
      "label": "offers multiple",
      "implementation": "fk_on_target",
      "junction_table_id": null,
      "foreign_key_ids"f: ["fk_2"],
      "source_relationship_id": "rel_2"
    },
    {
      "id": "rc_3",
      "source_table_id": "tbl_department",
      "target_table_id": "tbl_student",
      "cardinality": "1:N",
      "label": "has many",
      "implementation": "fk_on_target",
      "junction_table_id": null,
      "foreign_key_ids": ["fk_3"],
      "source_relationship_id": "rel_3"
    },
    {
      "id": "rc_4",
      "source_table_id": "tbl_student",
      "target_table_id": "tbl_course",
      "cardinality": "M:N",
      "label": "enroll in",
      "implementation": "junction_table",
      "junction_table_id": "tbl_student_course",
      "foreign_key_ids": ["fk_4", "fk_5"],
      "source_relationship_id": "rel_4"
    }
  ],
  "unresolved_items": [
    {
      "id": "unres_1",
      "source_ir_id": "attr_8",
      "reason": "AMBIGUOUS_ATTRIBUTE_OWNER",
      "suggested_options": ["tbl_student", "tbl_department"],
      "message": "Attribute 'phone_number' could not be deterministically assigned; candidate tables are 'student' and 'department'."
    }
  ],
  "diagnostics": [
    {
      "id": "diag_1",
      "severity": "INFO",
      "code": "SURROGATE_PK_SYNTHESIZED",
      "target_schema_id": "tbl_university",
      "message": "No attributes extracted for 'university'; synthesized surrogate primary key 'university_id'."
    },
    {
      "id": "diag_2",
      "severity": "INFO",
      "code": "JUNCTION_TABLE_CREATED",
      "target_schema_id": "tbl_student_course",
      "message": "Resolved M:N relationship 'rel_4' (student <-> course) by creating junction table 'student_course'."
    },
    {
      "id": "diag_3",
      "severity": "WARNING",
      "code": "AMBIGUOUS_ATTRIBUTE_SKIPPED",
      "target_schema_id": "attr_8",
      "message": "Skipped auto-placing 'phone_number' into a table; surfaced in unresolved_items."
    }
  ]
}
```
