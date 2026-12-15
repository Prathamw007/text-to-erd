# Relationship Deduplication & Reconciliation Fix Report

## 1. Root Cause

Live browser testing with:

> `"A university has multiple departments. Each department offers multiple courses. Students enroll in courses, and each student can enroll in multiple courses. Each course can have multiple students."`

produced a conflicting schema containing both a `student_course` junction table (`M:N`) and a direct `student.course_id` foreign key (`1:N`), along with two conflicting Student–Course `relationship_constraints`.

Tracing the pipeline showed this was **not** a Model 2 classification error inside a single sentence, but a missing cross-sentence reconciliation step:

1. **Sentence 2** (`"Students enroll in courses, and each student can enroll in multiple courses."`) produced `ent_4 (student) -> ent_3 (course)`: `M:N` (`0.9185`, `"enroll in"`).
2. **Sentence 3** (`"Each course can have multiple students."`) was evaluated independently as a separate sentence and produced `ent_3 (course) -> ent_4 (student)`: `1:N` (`0.8594`, `"can have multiple"`).
3. Neither `TextToERDPipeline.predict_extracted_facts` in [src/inference/pipeline.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/inference/pipeline.py) nor `generate_relational_schema` in [src/engine/schema_generator.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/engine/schema_generator.py) reconciled multiple mentions of the same unordered entity pair across sentences before creating foreign keys and junction tables.

---

## 2. Implementation

Added `reconcile_entity_pair_relationships(relationships)` in [src/engine/schema_generator.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/engine/schema_generator.py) and applied it in both:

- [src/inference/pipeline.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/inference/pipeline.py) (`predict_extracted_facts`), before returning `ExtractedFacts` (with clean sequential `rel_1..rel_n` IDs), and
- [src/engine/schema_generator.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/engine/schema_generator.py) (`generate_relational_schema`), as a deterministic guard when generating tables, foreign keys, and `relationship_constraints`.

### Reconciliation Rules

1. Group relationships by unordered entity pair `tuple(sorted((source_entity_id, target_entity_id)))`.
2. **Preserve genuinely distinct same-direction associations:** If all items in a group share the same `(source, target)` direction, have no `UNKNOWN` or conflicting `M:N` labels, and have distinct non-generic domain predicate tokens (e.g., `creates` vs. `reviews`), keep them as separate relationships.
3. **Reconcile reciprocal / repeated / conflicting mentions:** Orient every mention into a canonical direction (preferring `M:N` or specific-predicate orientation) via `_flip_cardinality`:
   - `M:N` + compatible `1:N`/`N:1`/`UNKNOWN` → single `M:N` (retaining the `M:N` predicate/evidence).
   - Reciprocal `1:N` + `N:1` (i.e., `A -> B: 1:N` and `B -> A: 1:N`) → single `M:N` with `min` directional confidence.
   - Repeated same-direction/equivalent directional predictions → single relationship with highest confidence.
   - Genuine conflict (`1:1` vs `1:N`/`N:1`/`M:N`) → `UNKNOWN`.

No model checkpoints, `0.55` threshold, Strategy E logic, or frontend styling were modified.

---

## 3. Regression Tests Added

- [tests/test_schema_engine.py](file:///Users/pratham/Desktop/Projects/text-to-erd/tests/test_schema_engine.py): `test_reconcile_conflicting_and_reciprocal_relationships_without_losing_distinct_ones`
  - Verifies `M:N` + reciprocal `1:N` collapses to one `student_course` junction table with no `student.course_id` FK.
  - Verifies reciprocal `1:N` + `1:N` across two statements reconciles to `M:N`.
  - Verifies distinct same-direction domain associations (`creates` vs. `reviews`) are preserved.
- [tests/test_inference_and_api.py](file:///Users/pratham/Desktop/Projects/text-to-erd/tests/test_inference_and_api.py): `test_university_multi_sentence_student_course_no_duplicate_fk_or_conflict`
  - Exercises the exact University prompt end-to-end through FastAPI `/api/generate-erd` and SQLite (`PRAGMA foreign_keys = ON`), verifying `3` relationships (`university -> department` `1:N`, `department -> course` `1:N`, `student <-> course` `M:N`), `1` `student_course` junction table, `4` foreign keys, and `student` columns `['student_id']`.

---

## 4. Verification Results

- **Backend pytest suite (`.venv/bin/pytest -v`):** **`50 passed, 1 warning in 11.31s`** (`0` failed, `0` skipped).
- **Frontend production build (`npm --prefix frontend run build`):** **`vite build` succeeded in `2.66s`**.
- **Live FastAPI request (`POST http://localhost:8000/api/generate-erd`):** HTTP `200`
  - **Relationships (`3`):** `rel_1` (`university -> department`, `1:N`, `"has multiple"`), `rel_2` (`department -> course`, `1:N`, `"offers multiple"`), `rel_3` (`student -> course`, `M:N`, `"enroll in"`).
  - **Tables (`5`):** `university` (`['university_id']`), `department` (`['department_id', 'university_id']`), `course` (`['course_id', 'department_id']`), `student` (`['student_id']`), `student_course` (`['student_id', 'course_id']`, `is_junction: true`).
  - **Foreign keys (`4`):** `fk_1` (`department.university_id`), `fk_2` (`course.department_id`), `fk_3` (`student_course.student_id`), `fk_4` (`student_course.course_id`).
  - **Mermaid ERD:**

```mermaid
erDiagram
    UNIVERSITY {
        INT university_id PK
    }
    DEPARTMENT {
        INT department_id PK
        INT university_id FK
    }
    COURSE {
        INT course_id PK
        INT department_id FK
    }
    STUDENT {
        INT student_id PK
    }
    STUDENT_COURSE {
        INT student_id PK,FK
        INT course_id PK,FK
    }
    UNIVERSITY ||--o{ DEPARTMENT : "has multiple"
    DEPARTMENT ||--o{ COURSE : "offers multiple"
    STUDENT ||--o{ STUDENT_COURSE : "enroll in"
    COURSE ||--o{ STUDENT_COURSE : "enroll in"
```
