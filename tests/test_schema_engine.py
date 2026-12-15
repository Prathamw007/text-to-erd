"""Unit tests for the deterministic schema-generation engine and serializers."""

import sqlite3

import pytest

from src.engine import (
    generate_relational_schema,
    to_mermaid_erd,
    to_sql_ddl,
    validate_extracted_facts,
)
from src.engine.schema_generator import reconcile_entity_pair_relationships


def _university_facts() -> dict:
    raw = (
        "A university has many departments, and each department has a name and building. "
        "Each department offers multiple courses with a course code, title, and credits. "
        "A department also has many students, where each student has a full name, email, and records a phone number. "
        "Students can enroll in many courses, and each course can have many students."
    )
    return {
        "schema_version": "1.0.0",
        "input": {
            "raw_text": raw,
            "sentences": [{"sentence_index": 0, "text": raw, "start_char": 0, "end_char": len(raw)}],
        },
        "entities": [
            {"id": "ent_1", "raw_name": "university", "canonical_hint": "university", "confidence": 0.96, "evidence": [{"text": "university", "start_char": raw.index("university"), "end_char": raw.index("university") + 10, "sentence_index": 0}]},
            {"id": "ent_2", "raw_name": "departments", "canonical_hint": "department", "confidence": 0.97, "evidence": [{"text": "departments", "start_char": raw.index("departments"), "end_char": raw.index("departments") + 11, "sentence_index": 0}]},
            {"id": "ent_3", "raw_name": "courses", "canonical_hint": "course", "confidence": 0.95, "evidence": [{"text": "courses", "start_char": raw.index("courses"), "end_char": raw.index("courses") + 7, "sentence_index": 0}]},
            {"id": "ent_4", "raw_name": "students", "canonical_hint": "student", "confidence": 0.98, "evidence": [{"text": "students", "start_char": raw.index("students"), "end_char": raw.index("students") + 8, "sentence_index": 0}]},
        ],
        "attributes": [
            {"id": "attr_1", "raw_name": "name", "entity_id": "ent_2", "candidate_entity_ids": [], "is_identifier_hint": False, "confidence": 0.92, "evidence": {"text": "name", "start_char": raw.index("name"), "end_char": raw.index("name") + 4, "sentence_index": 0}},
            {"id": "attr_2", "raw_name": "building", "entity_id": "ent_2", "candidate_entity_ids": [], "is_identifier_hint": False, "confidence": 0.91, "evidence": {"text": "building", "start_char": raw.index("building"), "end_char": raw.index("building") + 8, "sentence_index": 0}},
            {"id": "attr_3", "raw_name": "course code", "entity_id": "ent_3", "candidate_entity_ids": [], "is_identifier_hint": True, "confidence": 0.94, "evidence": {"text": "course code", "start_char": raw.index("course code"), "end_char": raw.index("course code") + 11, "sentence_index": 0}},
            {"id": "attr_4", "raw_name": "credits", "entity_id": "ent_3", "candidate_entity_ids": [], "is_identifier_hint": False, "confidence": 0.90, "evidence": {"text": "credits", "start_char": raw.index("credits"), "end_char": raw.index("credits") + 7, "sentence_index": 0}},
            {"id": "attr_5", "raw_name": "email", "entity_id": "ent_4", "candidate_entity_ids": [], "is_identifier_hint": True, "confidence": 0.96, "evidence": {"text": "email", "start_char": raw.index("email"), "end_char": raw.index("email") + 5, "sentence_index": 0}},
            {"id": "attr_6", "raw_name": "phone number", "entity_id": None, "candidate_entity_ids": ["ent_4", "ent_2"], "is_identifier_hint": False, "confidence": 0.84, "evidence": {"text": "phone number", "start_char": raw.index("phone number"), "end_char": raw.index("phone number") + 12, "sentence_index": 0}},
        ],
        "relationships": [
            {"id": "rel_1", "source_entity_id": "ent_1", "target_entity_id": "ent_2", "predicate_text": "has many", "cardinality": "1:N", "cardinality_confidence": 0.95, "existence_confidence": 0.97},
            {"id": "rel_2", "source_entity_id": "ent_2", "target_entity_id": "ent_3", "predicate_text": "offers multiple", "cardinality": "1:N", "cardinality_confidence": 0.93, "existence_confidence": 0.96},
            {"id": "rel_3", "source_entity_id": "ent_2", "target_entity_id": "ent_4", "predicate_text": "has many", "cardinality": "1:N", "cardinality_confidence": 0.94, "existence_confidence": 0.95},
            {"id": "rel_4", "source_entity_id": "ent_4", "target_entity_id": "ent_3", "predicate_text": "enroll in", "cardinality": "M:N", "cardinality_confidence": 0.96, "existence_confidence": 0.98},
        ],
        "ambiguities": [
            {"id": "amb_1", "type": "UNATTACHED_ATTRIBUTE", "target_ir_id": "attr_6", "message": "Unclear owner for phone number."}
        ],
    }


def test_university_schema_generation_sql_and_mermaid():
    facts = _university_facts()
    schema = generate_relational_schema(facts)

    tbl_names = [t["name"] for t in schema["tables"]]
    assert tbl_names == ["university", "department", "course", "student", "student_course"]

    junction = next(t for t in schema["tables"] if t["name"] == "student_course")
    assert junction["is_junction"] is True
    assert len(junction["primary_key"]) == 2

    course = next(t for t in schema["tables"] if t["name"] == "course")
    col_map = {c["name"]: c for c in course["columns"]}
    assert col_map["course_code"]["data_type"] == "VARCHAR(50)"
    assert col_map["course_code"]["unique"] is True
    assert col_map["credits"]["data_type"] == "INT"

    assert len(schema["unresolved_items"]) == 1
    assert schema["unresolved_items"][0]["reason"] == "AMBIGUOUS_ATTRIBUTE_OWNER"

    ddl = to_sql_ddl(schema)
    assert "CREATE TABLE student_course" in ddl
    # Verify generated SQL DDL executes cleanly in SQLite
    conn = sqlite3.connect(":memory:")
    conn.executescript(ddl)
    conn.close()

    mermaid = to_mermaid_erd(schema)
    assert mermaid.startswith("erDiagram")
    assert "STUDENT_COURSE" in mermaid
    assert "UNIVERSITY ||--o{ DEPARTMENT" in mermaid


def test_one_to_one_n_to_one_and_unknown_cardinality():
    raw = "A loan application becomes a loan. Each room belongs to one room type. Users view reports."
    facts = {
        "schema_version": "1.0.0",
        "input": {"raw_text": raw, "sentences": [{"sentence_index": 0, "text": raw, "start_char": 0, "end_char": len(raw)}]},
        "entities": [
            {"id": "ent_1", "raw_name": "loan application", "canonical_hint": "loan application", "evidence": [{"text": "loan application", "start_char": 2, "end_char": 18, "sentence_index": 0}]},
            {"id": "ent_2", "raw_name": "loan", "canonical_hint": "loan", "evidence": [{"text": "loan", "start_char": 29, "end_char": 33, "sentence_index": 0}]},
            {"id": "ent_3", "raw_name": "room", "canonical_hint": "room", "evidence": [{"text": "room", "start_char": 40, "end_char": 44, "sentence_index": 0}]},
            {"id": "ent_4", "raw_name": "room type", "canonical_hint": "room type", "evidence": [{"text": "room type", "start_char": 60, "end_char": 69, "sentence_index": 0}]},
        ],
        "attributes": [],
        "relationships": [
            {"id": "rel_1", "source_entity_id": "ent_1", "target_entity_id": "ent_2", "predicate_text": "becomes", "cardinality": "1:1"},
            {"id": "rel_2", "source_entity_id": "ent_3", "target_entity_id": "ent_4", "predicate_text": "belongs to", "cardinality": "N:1"},
            {"id": "rel_3", "source_entity_id": "ent_1", "target_entity_id": "ent_4", "predicate_text": "links", "cardinality": "UNKNOWN"},
        ],
        "ambiguities": [],
    }
    schema = generate_relational_schema(facts)

    loan = next(t for t in schema["tables"] if t["name"] == "loan")
    fk_col = next(c for c in loan["columns"] if c["name"] == "loan_application_id")
    assert fk_col["is_foreign_key"] is True
    assert fk_col["unique"] is True  # 1:1 unique FK

    room = next(t for t in schema["tables"] if t["name"] == "room")
    rt_fk = next(c for c in room["columns"] if c["name"] == "room_type_id")
    assert rt_fk["is_foreign_key"] is True
    assert rt_fk["unique"] is False  # N:1 FK on source

    assert len(schema["unresolved_items"]) == 1
    assert schema["unresolved_items"][0]["reason"] == "UNKNOWN_CARDINALITY"


def test_validator_rejects_unattached_attribute_without_ambiguity():
    facts = _university_facts()
    facts["ambiguities"] = []
    with pytest.raises(ValueError, match="UNATTACHED_ATTRIBUTE"):
        validate_extracted_facts(facts)


def test_explicit_entity_id_promoted_to_pk_without_duplicate_or_overpromotion():
    raw = (
        "A Teacher has multiple Students. "
        "A Student has a name, address, student id, email, and tax id. "
        "A student has multiple subjects."
    )
    facts = {
        "schema_version": "1.0.0",
        "input": {
            "raw_text": raw,
            "sentences": [{"sentence_index": 0, "text": raw, "start_char": 0, "end_char": len(raw)}],
        },
        "entities": [
            {"id": "ent_1", "raw_name": "Teacher", "canonical_hint": "teacher", "evidence": [{"text": "Teacher", "start_char": raw.index("Teacher"), "end_char": raw.index("Teacher") + 7, "sentence_index": 0}]},
            {"id": "ent_2", "raw_name": "Students", "canonical_hint": "student", "evidence": [{"text": "Students", "start_char": raw.index("Students"), "end_char": raw.index("Students") + 8, "sentence_index": 0}]},
            {"id": "ent_3", "raw_name": "subjects", "canonical_hint": "subject", "evidence": [{"text": "subjects", "start_char": raw.index("subjects"), "end_char": raw.index("subjects") + 8, "sentence_index": 0}]},
        ],
        "attributes": [
            {"id": "attr_1", "raw_name": "name", "entity_id": "ent_2", "candidate_entity_ids": [], "is_identifier_hint": False, "evidence": {"text": "name", "start_char": raw.index("name"), "end_char": raw.index("name") + 4, "sentence_index": 0}},
            {"id": "attr_2", "raw_name": "address", "entity_id": "ent_2", "candidate_entity_ids": [], "is_identifier_hint": False, "evidence": {"text": "address", "start_char": raw.index("address"), "end_char": raw.index("address") + 7, "sentence_index": 0}},
            {"id": "attr_3", "raw_name": "student id", "entity_id": "ent_2", "candidate_entity_ids": [], "is_identifier_hint": True, "evidence": {"text": "student id", "start_char": raw.index("student id"), "end_char": raw.index("student id") + 10, "sentence_index": 0}},
            {"id": "attr_4", "raw_name": "email", "entity_id": "ent_2", "candidate_entity_ids": [], "is_identifier_hint": True, "evidence": {"text": "email", "start_char": raw.index("email"), "end_char": raw.index("email") + 5, "sentence_index": 0}},
            {"id": "attr_5", "raw_name": "tax id", "entity_id": "ent_2", "candidate_entity_ids": [], "is_identifier_hint": False, "evidence": {"text": "tax id", "start_char": raw.index("tax id"), "end_char": raw.index("tax id") + 6, "sentence_index": 0}},
        ],
        "relationships": [
            {"id": "rel_1", "source_entity_id": "ent_1", "target_entity_id": "ent_2", "predicate_text": "has multiple", "cardinality": "1:N"},
            {"id": "rel_2", "source_entity_id": "ent_2", "target_entity_id": "ent_3", "predicate_text": "has multiple", "cardinality": "1:N"},
        ],
        "ambiguities": [],
    }
    schema = generate_relational_schema(facts)

    # 1. Explicit student_id is promoted to PK with no student_id_2 duplicate
    student = next(t for t in schema["tables"] if t["name"] == "student")
    s_cols = {c["name"]: c for c in student["columns"]}
    assert "student_id_2" not in s_cols
    assert s_cols["student_id"]["is_primary_key"] is True
    assert s_cols["student_id"]["decision_source"] == "ml_attribute"
    assert s_cols["student_id"]["source_attribute_id"] == "attr_3"
    assert s_cols["student_id"]["data_type"] == "VARCHAR(255)"

    # 2. Natural unique key (email) stays UNIQUE non-PK
    assert s_cols["email"]["is_primary_key"] is False
    assert s_cols["email"]["unique"] is True

    # 3. Ordinary attribute containing "id" (tax_id) is NOT promoted to PK
    assert s_cols["tax_id"]["is_primary_key"] is False
    assert s_cols["tax_id"]["unique"] is False

    # 4. Entities without explicit <entity>_id still get synthesized surrogate INT PKs
    teacher = next(t for t in schema["tables"] if t["name"] == "teacher")
    t_pk = next(c for c in teacher["columns"] if c["is_primary_key"])
    assert t_pk["name"] == "teacher_id"
    assert t_pk["decision_source"] == "rule_synthesized_pk"
    assert t_pk["data_type"] == "INT"

    # 5. FK referencing student(student_id) matches promoted PK type and executes in SQLite
    subject = next(t for t in schema["tables"] if t["name"] == "subject")
    subj_fk = next(c for c in subject["columns"] if c["name"] == "student_id")
    assert subj_fk["is_foreign_key"] is True
    assert subj_fk["data_type"] == "VARCHAR(255)"

    ddl = to_sql_ddl(schema)
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(ddl)
    conn.close()


def test_reconcile_conflicting_and_reciprocal_relationships_without_losing_distinct_ones():
    # Case 1: M:N + reciprocal 1:N for the same entity pair collapses to one M:N junction table
    facts = _university_facts()
    facts["attributes"] = []
    facts["ambiguities"] = []
    facts["relationships"] = [
        {"id": "rel_1", "source_entity_id": "ent_1", "target_entity_id": "ent_2", "predicate_text": "has multiple", "cardinality": "1:N", "cardinality_confidence": 0.92, "existence_confidence": 0.96},
        {"id": "rel_2", "source_entity_id": "ent_2", "target_entity_id": "ent_3", "predicate_text": "offers multiple", "cardinality": "1:N", "cardinality_confidence": 0.91, "existence_confidence": 0.96},
        {"id": "rel_3", "source_entity_id": "ent_4", "target_entity_id": "ent_3", "predicate_text": "enroll in", "cardinality": "M:N", "cardinality_confidence": 0.92, "existence_confidence": 0.97},
        {"id": "rel_4", "source_entity_id": "ent_3", "target_entity_id": "ent_4", "predicate_text": "can have multiple", "cardinality": "1:N", "cardinality_confidence": 0.86, "existence_confidence": 0.96},
    ]
    schema = generate_relational_schema(facts)
    table_names = [t["name"] for t in schema["tables"]]
    assert table_names.count("student_course") == 1
    student_tbl = next(t for t in schema["tables"] if t["name"] == "student")
    assert [c["name"] for c in student_tbl["columns"]] == ["student_id"]
    assert len(schema["relationship_constraints"]) == 3
    assert len(schema["foreign_keys"]) == 4

    # Case 2: Reciprocal 1:N across two statements reconciles to M:N
    reciprocal = reconcile_entity_pair_relationships(
        [
            {"id": "r1", "source_entity_id": "ent_a", "target_entity_id": "ent_b", "predicate_text": "enrolls in", "cardinality": "1:N", "cardinality_confidence": 0.80, "existence_confidence": 0.90},
            {"id": "r2", "source_entity_id": "ent_b", "target_entity_id": "ent_a", "predicate_text": "has", "cardinality": "1:N", "cardinality_confidence": 0.78, "existence_confidence": 0.88},
        ]
    )
    assert len(reciprocal) == 1
    assert reciprocal[0]["cardinality"] == "M:N"

    # Case 3: Genuinely distinct same-direction domain associations are preserved
    distinct = reconcile_entity_pair_relationships(
        [
            {"id": "r1", "source_entity_id": "ent_user", "target_entity_id": "ent_ticket", "predicate_text": "creates", "cardinality": "1:N", "cardinality_confidence": 0.90, "existence_confidence": 0.95},
            {"id": "r2", "source_entity_id": "ent_user", "target_entity_id": "ent_ticket", "predicate_text": "reviews", "cardinality": "1:N", "cardinality_confidence": 0.88, "existence_confidence": 0.94},
        ]
    )
    assert len(distinct) == 2


def test_p1_1_reconcile_preserves_distinct_predicates_blocks_false_mn_and_keeps_evidence():
    # 1. Distinct same-pair predicates with DIFFERENT cardinalities (1:N + M:N) are preserved
    raw = "Illustrators draw issues and collect issues."
    facts = {
        "schema_version": "1.0.0",
        "input": {
            "raw_text": raw,
            "sentences": [{"sentence_index": 0, "text": raw, "start_char": 0, "end_char": len(raw)}],
        },
        "entities": [
            {"id": "ent_1", "raw_name": "illustrator", "canonical_hint": "illustrator", "confidence": 0.95, "evidence": []},
            {"id": "ent_2", "raw_name": "issue", "canonical_hint": "issue", "confidence": 0.95, "evidence": []},
        ],
        "attributes": [],
        "relationships": [
            {
                "id": "rel_1",
                "source_entity_id": "ent_1",
                "target_entity_id": "ent_2",
                "predicate_text": "draws",
                "cardinality": "1:N",
                "cardinality_confidence": 0.91,
                "existence_confidence": 0.95,
                "evidence": {"text": raw, "start_char": 0, "end_char": len(raw), "sentence_index": 0},
            },
            {
                "id": "rel_2",
                "source_entity_id": "ent_1",
                "target_entity_id": "ent_2",
                "predicate_text": "collects",
                "cardinality": "M:N",
                "cardinality_confidence": 0.94,
                "existence_confidence": 0.97,
                "evidence": {"text": raw, "start_char": 0, "end_char": len(raw), "sentence_index": 0},
            },
        ],
        "ambiguities": [],
    }
    reconciled = reconcile_entity_pair_relationships(facts["relationships"])
    assert len(reconciled) == 2
    assert {(r["predicate_text"], r["cardinality"]) for r in reconciled} == {
        ("draws", "1:N"),
        ("collects", "M:N"),
    }
    schema = generate_relational_schema(facts)
    assert any(fk["from_table_id"] == "tbl_issue" and fk["to_table_id"] == "tbl_illustrator" for fk in schema["foreign_keys"])
    assert any(t["name"] == "illustrator_issue" and t["is_junction"] for t in schema["tables"])
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(to_sql_ddl(schema))
    conn.close()

    # 2. Distinct predicates with UNKNOWN + M:N are both preserved (UNKNOWN edge not deleted)
    unk_plus_mn = reconcile_entity_pair_relationships(
        [
            {"id": "r1", "source_entity_id": "ent_user", "target_entity_id": "ent_article", "predicate_text": "authors", "cardinality": "UNKNOWN", "cardinality_confidence": 0.85, "existence_confidence": 0.92},
            {"id": "r2", "source_entity_id": "ent_user", "target_entity_id": "ent_article", "predicate_text": "bookmarks", "cardinality": "M:N", "cardinality_confidence": 0.96, "existence_confidence": 0.98},
        ]
    )
    assert len(unk_plus_mn) == 2
    assert {(r["predicate_text"], r["cardinality"]) for r in unk_plus_mn} == {
        ("authors", "UNKNOWN"),
        ("bookmarks", "M:N"),
    }

    # 3. Distinct opposite-direction predicates with 1:1 + M:N are both preserved
    one_to_one_and_mn = reconcile_entity_pair_relationships(
        [
            {"id": "r1", "source_entity_id": "ent_ens", "target_entity_id": "ent_mus", "predicate_text": "principal", "cardinality": "1:1", "cardinality_confidence": 0.93, "existence_confidence": 0.97},
            {"id": "r2", "source_entity_id": "ent_mus", "target_entity_id": "ent_ens", "predicate_text": "performs in", "cardinality": "M:N", "cardinality_confidence": 0.95, "existence_confidence": 0.98},
        ]
    )
    assert len(one_to_one_and_mn) == 2
    assert {(r["predicate_text"], r["cardinality"]) for r in one_to_one_and_mn} == {
        ("principal", "1:1"),
        ("performs in", "M:N"),
    }

    # 4. Opposing N:1 + N:1 across opposite directions MUST NOT synthesize M:N -> resolves to UNKNOWN
    false_mn_n1_pair = reconcile_entity_pair_relationships(
        [
            {"id": "r1", "source_entity_id": "ent_emp", "target_entity_id": "ent_badge", "predicate_text": "assigned", "cardinality": "N:1", "cardinality_confidence": 0.89, "existence_confidence": 0.94},
            {"id": "r2", "source_entity_id": "ent_badge", "target_entity_id": "ent_emp", "predicate_text": "belongs", "cardinality": "N:1", "cardinality_confidence": 0.95, "existence_confidence": 0.96},
        ]
    )
    assert len(false_mn_n1_pair) == 1
    assert false_mn_n1_pair[0]["cardinality"] == "UNKNOWN"

    # 5. Same-direction 1:N vs N:1 contradiction MUST NOT synthesize M:N -> resolves to UNKNOWN
    same_dir_conflict = reconcile_entity_pair_relationships(
        [
            {"id": "r1", "source_entity_id": "ent_a", "target_entity_id": "ent_b", "predicate_text": "manages", "cardinality": "1:N", "cardinality_confidence": 0.84, "existence_confidence": 0.93},
            {"id": "r2", "source_entity_id": "ent_a", "target_entity_id": "ent_b", "predicate_text": "manages", "cardinality": "N:1", "cardinality_confidence": 0.82, "existence_confidence": 0.91},
        ]
    )
    assert len(same_dir_conflict) == 1
    assert same_dir_conflict[0]["cardinality"] == "UNKNOWN"

    # 6. Active/passive same-verb mentions merge into 1 relationship, keep evidence, and validate cleanly
    s0 = "Each illustrator draws many issues."
    s1 = "Each issue is drawn by one illustrator."
    full_txt = f"{s0} {s1}"
    ap_facts = {
        "schema_version": "1.0.0",
        "input": {
            "raw_text": full_txt,
            "sentences": [
                {"sentence_index": 0, "text": s0, "start_char": 0, "end_char": len(s0)},
                {"sentence_index": 1, "text": s1, "start_char": len(s0) + 1, "end_char": len(full_txt)},
            ],
        },
        "entities": [
            {"id": "ent_1", "raw_name": "illustrator", "canonical_hint": "illustrator", "confidence": 0.96, "evidence": []},
            {"id": "ent_2", "raw_name": "issue", "canonical_hint": "issue", "confidence": 0.96, "evidence": []},
        ],
        "attributes": [],
        "relationships": [
            {
                "id": "rel_1",
                "source_entity_id": "ent_1",
                "target_entity_id": "ent_2",
                "predicate_text": "draws",
                "cardinality": "1:N",
                "cardinality_confidence": 0.90,
                "existence_confidence": 0.96,
                "evidence": {"text": s0, "start_char": 0, "end_char": len(s0), "sentence_index": 0},
            },
            {
                "id": "rel_2",
                "source_entity_id": "ent_2",
                "target_entity_id": "ent_1",
                "predicate_text": "is drawn by",
                "cardinality": "N:1",
                "cardinality_confidence": 0.88,
                "existence_confidence": 0.95,
                "evidence": {"text": s1, "start_char": len(s0) + 1, "end_char": len(full_txt), "sentence_index": 1},
            },
        ],
        "ambiguities": [],
    }
    ap_facts["relationships"] = reconcile_entity_pair_relationships(ap_facts["relationships"])
    assert len(ap_facts["relationships"]) == 1
    merged_rel = ap_facts["relationships"][0]
    assert merged_rel["cardinality"] == "1:N"
    assert merged_rel["predicate_text"] == "draws"
    assert len(merged_rel["supporting_evidence"]) == 2
    ap_schema = generate_relational_schema(ap_facts)
    assert len(ap_schema["foreign_keys"]) == 1

    # 7. Truncated multi-clause gap fragments do not split a single association
    noisy_gap_merged = reconcile_entity_pair_relationships(
        [
            {"id": "r1", "source_entity_id": "ent_enc", "target_entity_id": "ent_sen", "predicate_text": "houses several animals and", "cardinality": "UNKNOWN", "cardinality_confidence": 0.91, "existence_confidence": 0.95},
            {"id": "r2", "source_entity_id": "ent_enc", "target_entity_id": "ent_sen", "predicate_text": "is installed in one", "cardinality": "1:N", "cardinality_confidence": 0.95, "existence_confidence": 0.98},
        ]
    )
    assert len(noisy_gap_merged) == 1
    assert noisy_gap_merged[0]["cardinality"] == "1:N"
    assert noisy_gap_merged[0]["predicate_text"] == "is installed in one"
