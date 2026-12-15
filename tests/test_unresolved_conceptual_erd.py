"""Generalized regression tests for unresolved conceptual relationships & coordinated objects."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from src.engine import (
    generate_relational_schema,
    to_conceptual_mermaid_erd,
    to_mermaid_erd,
    to_sql_ddl,
)
from src.engine.schema_generator import apply_cardinality_overrides
from src.engine.validator import validate_extracted_facts, validate_relational_schema
from src.inference.pipeline import TextToERDPipeline

FACTORED_CKPT = Path("models/exp_relation_factored_v1/best_model")


@pytest.fixture(scope="module")
def factored_pipe() -> TextToERDPipeline:
    if not FACTORED_CKPT.exists():
        pytest.skip("Factored checkpoint not available locally.")
    return TextToERDPipeline(
        inference_backend="onnx",
        rel_architecture="factored",
        factored_rel_model_dir=FACTORED_CKPT,
        use_factored_lattice=True,
    )


# ---------------------------------------------------------------------------
# 1. Generalized coordinated-object tests (all 4 required diagnostic examples)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "subject", "obj1", "obj2"),
    [
        ("A company has employees and departments.", "company", "employee", "department"),
        ("A hospital manages doctors and patients.", "hospital", "doctor", "patient"),
        ("A university has students and courses.", "university", "student", "course"),
        ("A library maintains books and journals.", "library", "book", "journal"),
    ],
)
def test_coordinated_objects_preserve_conceptual_unknown_relationships_without_inventing_fks(
    factored_pipe: TextToERDPipeline,
    text: str,
    subject: str,
    obj1: str,
    obj2: str,
) -> None:
    res = factored_pipe.run(text)
    facts = res["extracted_facts"]
    schema = res["relational_schema"]
    sql = res["sql_ddl"]
    mermaid = res["mermaid_erd"]

    validate_extracted_facts(facts)
    validate_relational_schema(schema)

    # Every extracted UNKNOWN relationship appears visibly in conceptual unresolved_relationships
    urels = schema["unresolved_relationships"]
    assert len(urels) == 2
    pairs = {frozenset((u["source_table_name"], u["target_table_name"])) for u in urels}
    assert pairs == {frozenset((subject, obj1)), frozenset((subject, obj2))}
    assert all(u["cardinality"] == "UNKNOWN" for u in urels)
    assert all(u["implementation"] == "conceptual_unresolved" for u in urels)

    # Zero invented physical FKs, junction tables, or crow's-foot cardinality syntax
    assert schema["foreign_keys"] == []
    assert schema["relationship_constraints"] == []
    assert not any(t["is_junction"] for t in schema["tables"])
    assert "FOREIGN KEY" not in sql
    assert "}o..o{" not in mermaid
    assert "||--o{" not in mermaid
    assert "}o--||" not in mermaid
    assert "||--||" not in mermaid

    # Conceptual Mermaid comment lines document both edges explicitly as UNKNOWN
    assert mermaid.count("UNRESOLVED_CONCEPTUAL:") == 2
    assert "[UNKNOWN]" in mermaid

    # SQL DDL still executes cleanly in SQLite
    conn = sqlite3.connect(":memory:")
    conn.executescript(sql)
    conn.close()


# ---------------------------------------------------------------------------
# 2. Exact user scenario: University + Student-Course M:N + clarification cycle
# ---------------------------------------------------------------------------


def test_university_coordinated_objects_plus_mn_and_clarification_replacement(
    factored_pipe: TextToERDPipeline,
) -> None:
    text = (
        "A University has Students and Courses. "
        "A Student is enrolled in many courses. "
        "A Course can be taken by many students."
    )
    res = factored_pipe.run(text)
    facts = res["extracted_facts"]
    schema = res["relational_schema"]
    sql = res["sql_ddl"]
    mermaid = res["mermaid_erd"]

    validate_extracted_facts(facts)
    validate_relational_schema(schema)

    # Tables: university, student, course, student_course (exactly one junction)
    table_names = {t["name"] for t in schema["tables"]}
    assert table_names == {"university", "student", "course", "student_course"}
    juncs = [t for t in schema["tables"] if t["is_junction"]]
    assert len(juncs) == 1 and juncs[0]["name"] == "student_course"

    # Physical relationship_constraints: ONLY Student-Course M:N
    assert len(schema["relationship_constraints"]) == 1
    assert schema["relationship_constraints"][0]["cardinality"] == "M:N"
    assert "STUDENT ||--o{ STUDENT_COURSE" in mermaid
    assert "COURSE ||--o{ STUDENT_COURSE" in mermaid

    # Conceptual Mermaid: NO junction box, direct STUDENT }o--o{ COURSE (M:N) edge!
    conceptual = res["conceptual_mermaid_erd"]
    assert "STUDENT_COURSE" not in conceptual
    assert 'STUDENT }o--o{ COURSE : "is enrolled in (M:N)"' in conceptual
    assert conceptual.count("UNRESOLVED_CONCEPTUAL:") == 2
    assert to_conceptual_mermaid_erd(schema) == conceptual

    # Conceptual unresolved_relationships: UNIVERSITY-STUDENT and UNIVERSITY-COURSE
    urels = schema["unresolved_relationships"]
    assert len(urels) == 2
    urel_pairs = {frozenset((u["source_table_name"], u["target_table_name"])) for u in urels}
    assert urel_pairs == {frozenset(("university", "student")), frozenset(("university", "course"))}

    # Two clarification items remain visible; zero university FKs invented
    unk_items = [u for u in schema["unresolved_items"] if u["reason"] == "UNKNOWN_CARDINALITY"]
    assert len(unk_items) == 2
    assert "REFERENCES university" not in sql
    assert "}o..o{" not in mermaid

    # Resolve ONE relationship (university -> student = 1:N): replaces its provisional link cleanly, no duplicates
    rel_u_s = next(
        u["source_relationship_id"]
        for u in urels
        if frozenset((u["source_table_name"], u["target_table_name"])) == frozenset(("university", "student"))
    )
    updated_facts = apply_cardinality_overrides(facts, {rel_u_s: "1:N"})
    rebuilt_schema = generate_relational_schema(updated_facts)
    rebuilt_sql = to_sql_ddl(rebuilt_schema)
    rebuilt_mermaid = to_mermaid_erd(rebuilt_schema)

    assert len(rebuilt_schema["unresolved_relationships"]) == 1
    assert frozenset(
        (
            rebuilt_schema["unresolved_relationships"][0]["source_table_name"],
            rebuilt_schema["unresolved_relationships"][0]["target_table_name"],
        )
    ) == frozenset(("university", "course"))
    assert len(rebuilt_schema["relationship_constraints"]) == 2
    assert "UNIVERSITY ||--o{ STUDENT" in rebuilt_mermaid
    assert "FOREIGN KEY (university_id) REFERENCES university(university_id)" in rebuilt_sql
    # Ensure no duplicate constraint or duplicate conceptual edge for university-student
    assert not any(
        u["source_relationship_id"] == rel_u_s for u in rebuilt_schema["unresolved_relationships"]
    )


# ---------------------------------------------------------------------------
# 3. Multiple distinct UNKNOWN relationships between the same entity pair
# ---------------------------------------------------------------------------


def test_multiple_distinct_unknown_relationships_same_pair_remain_distinct() -> None:
    raw = "Each order has a billing address. Each order has a shipping address."
    facts = {
        "schema_version": "1.0.0",
        "input": {
            "raw_text": raw,
            "sentences": [
                {"sentence_index": 0, "text": "Each order has a billing address.", "start_char": 0, "end_char": 33},
                {"sentence_index": 1, "text": "Each order has a shipping address.", "start_char": 34, "end_char": 68},
            ],
        },
        "entities": [
            {"id": "ent_1", "raw_name": "order", "canonical_hint": "order", "evidence": [{"text": "order", "start_char": 5, "end_char": 10, "sentence_index": 0}]},
            {"id": "ent_2", "raw_name": "address", "canonical_hint": "address", "evidence": [{"text": "address", "start_char": 25, "end_char": 32, "sentence_index": 0}]},
        ],
        "attributes": [],
        "relationships": [
            {"id": "rel_1", "source_entity_id": "ent_1", "target_entity_id": "ent_2", "predicate_text": "has billing", "cardinality": "UNKNOWN"},
            {"id": "rel_2", "source_entity_id": "ent_1", "target_entity_id": "ent_2", "predicate_text": "has shipping", "cardinality": "UNKNOWN"},
        ],
        "ambiguities": [],
    }
    schema = generate_relational_schema(facts)
    assert len(schema["unresolved_relationships"]) == 2
    assert {u["label"] for u in schema["unresolved_relationships"]} == {"has billing", "has shipping"}
    assert schema["foreign_keys"] == []
    assert schema["relationship_constraints"] == []
    mermaid = to_mermaid_erd(schema)
    assert "}o..o{" not in mermaid
    assert mermaid.count("UNRESOLVED_CONCEPTUAL:") == 2


# ---------------------------------------------------------------------------
# 4. Resolved 1:N and 1:1 relationships remain completely unchanged
# ---------------------------------------------------------------------------


def test_resolved_1toN_and_1to1_have_no_unresolved_relationships(
    factored_pipe: TextToERDPipeline,
) -> None:
    res = factored_pipe.run(
        "Each department offers multiple courses, and each course belongs to one department. "
        "Each bullion vault is secured by at most one master key. "
        "Each master key unlocks only one bullion vault."
    )
    schema = res["relational_schema"]
    assert schema["unresolved_relationships"] == []
    assert len(schema["relationship_constraints"]) == 2
    cards = {rc["cardinality"] for rc in schema["relationship_constraints"]}
    assert cards == {"1:N", "1:1"} or cards == {"N:1", "1:1"}
    assert "UNRESOLVED_CONCEPTUAL:" not in res["mermaid_erd"]
