"""Unit tests for the deterministic schema-generation engine and serializers."""

import sqlite3

import pytest

from src.engine import (
    generate_relational_schema,
    to_mermaid_erd,
    to_sql_ddl,
    validate_extracted_facts,
)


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
