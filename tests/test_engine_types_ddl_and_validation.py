"""Regression and branch tests for the deterministic schema engine.

Covers SQL type inference, reserved-word quoting, globally unique column ids,
self-referential relationships, cardinality overrides, ExtractedFacts /
RelationalSchema validation errors, and the pure-NumPy factored decoders.
"""

from __future__ import annotations

import copy
import sqlite3

import numpy as np
import pytest

from src.engine import (
    generate_relational_schema,
    to_conceptual_mermaid_erd,
    to_mermaid_erd,
    to_sql_ddl,
    validate_extracted_facts,
    validate_relational_schema,
)
from src.engine.directional_lattice import (
    decode_factored_logits_np,
    join_directional_states,
    map_lattice_to_cardinality,
    reorient_factored_observation,
    resolve_lattice_cardinality,
    validate_factored_marker_spans_np,
    validate_factored_observation,
)
from src.engine.schema_generator import apply_cardinality_overrides, infer_sql_type
from src.engine.serializers import _q


def _facts(raw: str, entities: list[str], attrs: list[tuple[int, str]], rels: list[dict]) -> dict:
    """Build minimal valid single-sentence ExtractedFacts for `raw`."""

    def ev(word: str) -> dict:
        i = raw.index(word)
        return {"text": word, "start_char": i, "end_char": i + len(word), "sentence_index": 0}

    return {
        "schema_version": "1.0.0",
        "input": {
            "raw_text": raw,
            "sentences": [{"sentence_index": 0, "text": raw, "start_char": 0, "end_char": len(raw)}],
        },
        "entities": [
            {"id": f"ent_{k}", "raw_name": name, "evidence": [ev(name)]}
            for k, name in enumerate(entities, start=1)
        ],
        "attributes": [
            {"id": f"attr_{k}", "raw_name": name, "entity_id": f"ent_{ent}", "evidence": ev(name)}
            for k, (ent, name) in enumerate(attrs, start=1)
        ],
        "relationships": rels,
        "ambiguities": [],
    }


def _rel(rel_id: str, src: int, tgt: int, cardinality: str, predicate: str = "has") -> dict:
    return {
        "id": rel_id,
        "source_entity_id": f"ent_{src}",
        "target_entity_id": f"ent_{tgt}",
        "predicate_text": predicate,
        "cardinality": cardinality,
    }


def _employee_facts(cardinality: str) -> dict:
    return _facts(
        "An employee mentors many employees.",
        ["employee"],
        [],
        [_rel("rel_1", 1, 1, cardinality, "mentors")],
    )


# ---------------------------------------------------------------------------
# SQL type inference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "col_name, expected",
    [
        # Substring false positives that used to be mistyped.
        ("manager_name", "VARCHAR(255)"),  # "age" in "manager" -> INT
        ("message", "VARCHAR(255)"),  # "age" in "message" -> INT
        ("language", "VARCHAR(255)"),  # "age" in "language" -> INT
        ("image_url", "VARCHAR(255)"),  # "age" in "image" -> INT
        ("page_title", "VARCHAR(255)"),  # "age" in "page" -> INT
        ("account_number", "VARCHAR(255)"),  # "count" in "account" -> INT
        ("corporate_name", "VARCHAR(255)"),  # "rate" in "corporate" -> DECIMAL
        ("coffee_type", "VARCHAR(255)"),  # "fee" in "coffee" -> DECIMAL
        ("parent_name", "VARCHAR(255)"),  # "rent" in "parent" -> DECIMAL
        ("file_attachment", "VARCHAR(255)"),  # "_at" in "_attachment" -> TIMESTAMP
        ("candidate_name", "VARCHAR(255)"),  # "date_" in "candidate_name" -> DATE
        ("overtime_hours", "INT"),  # "time_" in "overtime_hours" -> TIME
        ("feedback_score", "INT"),  # "fee" in "feedback" -> DECIMAL
        ("province", "VARCHAR(255)"),  # "vin" in "province" -> VARCHAR(50)
        ("biology_grade", "VARCHAR(255)"),  # "bio" in "biology" -> TEXT
        ("operating_system", "VARCHAR(255)"),  # "rating" in "operating" -> INT
        # Intended behaviour that must be preserved.
        ("created_at", "TIMESTAMP"),
        ("updated_at", "TIMESTAMP"),
        ("event_timestamp", "TIMESTAMP"),
        ("created_date", "TIMESTAMP"),
        ("date", "DATE"),
        ("date_of_birth", "DATE"),
        ("due_date", "DATE"),
        ("submission_deadline", "DATE"),
        ("start_time", "TIME"),
        ("recorded_time", "TIME"),
        ("is_active", "BOOLEAN"),
        ("has_parking", "BOOLEAN"),
        ("vip_flag", "BOOLEAN"),
        ("unit_price", "DECIMAL(10,2)"),
        ("ticket_prices", "DECIMAL(10,2)"),
        ("late_fees", "DECIMAL(10,2)"),
        ("hourly_rate", "DECIMAL(10,2)"),
        ("monthly_rent", "DECIMAL(10,2)"),
        ("lifetime_value", "DECIMAL(10,2)"),
        ("credits", "INT"),
        ("age", "INT"),
        ("seat_count", "INT"),
        ("num_pages", "INT"),
        ("number_of_pages", "INT"),
        ("birth_year", "INT"),
        ("rating", "INT"),
        ("user_ratings", "INT"),
        ("notes", "TEXT"),
        ("bio", "TEXT"),
        ("course_code", "VARCHAR(50)"),
        ("zipcode", "VARCHAR(50)"),
        ("sku", "VARCHAR(50)"),
        ("isbn", "VARCHAR(50)"),
        ("name", "VARCHAR(255)"),
        ("username", "VARCHAR(255)"),
        ("email", "VARCHAR(255)"),
        ("phone_number", "VARCHAR(255)"),
        ("student_id", "VARCHAR(255)"),
    ],
)
def test_infer_sql_type_matches_whole_tokens(col_name: str, expected: str) -> None:
    assert infer_sql_type(col_name)[0] == expected


def test_infer_sql_type_reports_decision_source() -> None:
    assert infer_sql_type("price") == ("DECIMAL(10,2)", "rule_name_heuristic")
    assert infer_sql_type("message") == ("VARCHAR(255)", "default_fallback")
    assert infer_sql_type("message", is_identifier_hint=True) == ("VARCHAR(255)", "rule_name_heuristic")


def test_generated_schema_does_not_type_manager_name_as_int() -> None:
    facts = _facts(
        "A department has a manager name and a language.",
        ["department"],
        [(1, "manager name"), (1, "language")],
        [],
    )
    schema = generate_relational_schema(facts)
    cols = {c["name"]: c for c in schema["tables"][0]["columns"]}
    assert cols["manager_name"]["data_type"] == "VARCHAR(255)"
    assert cols["language"]["data_type"] == "VARCHAR(255)"


# ---------------------------------------------------------------------------
# Reserved identifier quoting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ident", ["order", "user", "group", "grant", "window", "offset", "Grant"])
def test_reserved_identifiers_are_quoted(ident: str) -> None:
    assert _q(ident) == f'"{ident}"'


@pytest.mark.parametrize("ident", ["student", "course", "grant_amount", "windows"])
def test_ordinary_identifiers_are_not_quoted(ident: str) -> None:
    assert _q(ident) == ident


def test_ddl_quotes_grant_table_and_executes() -> None:
    facts = _facts(
        "A researcher holds many grants. A grant has a title.",
        ["researcher", "grant"],
        [(2, "title")],
        [_rel("rel_1", 1, 2, "1:N", "holds")],
    )
    ddl = to_sql_ddl(generate_relational_schema(facts))
    assert 'CREATE TABLE "grant" (' in ddl
    assert "REFERENCES researcher(researcher_id)" in ddl
    sqlite3.connect(":memory:").executescript(ddl)


# ---------------------------------------------------------------------------
# Column id uniqueness
# ---------------------------------------------------------------------------


def test_column_ids_are_unique_across_tables() -> None:
    # Table `order` + column `item_status` and table `order_item` + column
    # `status` both used to produce id `col_order_item_status`.
    facts = _facts(
        "An order has an item status. An order item has a status.",
        ["order", "order item"],
        [(1, "item status"), (2, "status")],
        [_rel("rel_1", 1, 2, "1:N")],
    )
    schema = generate_relational_schema(facts)
    ids = [c["id"] for t in schema["tables"] for c in t["columns"]]
    assert len(ids) == len(set(ids))

    by_table = {t["name"]: {c["name"]: c["id"] for c in t["columns"]} for t in schema["tables"]}
    assert by_table["order"]["item_status"] == "col_order_item_status"
    assert by_table["order_item"]["status"] == "col_order_item_status_2"
    # Non-colliding ids keep their established format.
    assert by_table["order_item"]["order_id"] == "col_order_item_order_id"

    (fk,) = schema["foreign_keys"]
    fk_col = next(c for t in schema["tables"] for c in t["columns"] if c["id"] == fk["from_column_id"])
    assert fk_col["name"] == "order_id"


# ---------------------------------------------------------------------------
# Self-referential relationships
# ---------------------------------------------------------------------------


def test_self_referential_one_to_many_fk_is_nullable_and_insertable() -> None:
    schema = generate_relational_schema(_employee_facts("1:N"))
    (tbl,) = schema["tables"]
    fk_col = next(c for c in tbl["columns"] if c["is_foreign_key"])
    assert fk_col["name"] == "employee_id_2"
    assert fk_col["nullable"] is True

    ddl = to_sql_ddl(schema)
    assert "employee_id_2 INT NOT NULL" not in ddl
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(ddl)
    # The root employee has no mentor; a NOT NULL self-FK would make this impossible.
    conn.execute("INSERT INTO employee (employee_id, employee_id_2) VALUES (1, NULL)")
    conn.execute("INSERT INTO employee (employee_id, employee_id_2) VALUES (2, 1)")


def test_non_self_fk_stays_not_null() -> None:
    facts = _facts("A library has many books.", ["library", "books"], [], [_rel("rel_1", 1, 2, "1:N")])
    schema = generate_relational_schema(facts)
    fk_col = next(c for t in schema["tables"] for c in t["columns"] if c["is_foreign_key"])
    assert fk_col["nullable"] is False


def test_self_referential_many_to_many_builds_junction() -> None:
    schema = generate_relational_schema(_employee_facts("M:N"))
    junction = next(t for t in schema["tables"] if t["is_junction"])
    assert junction["name"] == "employee_employee"
    assert [c["name"] for c in junction["columns"]] == ["employee_id", "employee_id_2"]
    assert all(not c["nullable"] for c in junction["columns"])
    assert {fk["to_table_id"] for fk in schema["foreign_keys"]} == {"tbl_employee"}

    ddl = to_sql_ddl(schema)
    assert "PRIMARY KEY (employee_id, employee_id_2)" in ddl
    sqlite3.connect(":memory:").executescript(ddl)
    assert "EMPLOYEE ||--o{ EMPLOYEE_EMPLOYEE" in to_mermaid_erd(schema)
    assert 'EMPLOYEE }o--o{ EMPLOYEE : "mentors (M:N)"' in to_conceptual_mermaid_erd(schema)


# ---------------------------------------------------------------------------
# Cardinality overrides
# ---------------------------------------------------------------------------


def _override_facts() -> dict:
    facts = _facts("A team has players.", ["team", "players"], [], [_rel("rel_1", 1, 2, "UNKNOWN")])
    facts["relationships"][0]["cardinality_resolution"] = "unresolved_unknown"
    facts["relationships"][0]["inferred_inverse_direction"] = "dir_21"
    return facts


def test_override_by_pair_key_without_mutating_input() -> None:
    facts = _override_facts()
    updated = apply_cardinality_overrides(facts, {"ent_1::ent_2": "1:N"})
    rel = updated["relationships"][0]
    assert rel["cardinality"] == "1:N"
    assert rel["original_cardinality"] == "UNKNOWN"
    assert rel["original_cardinality_resolution"] == "unresolved_unknown"
    assert rel["decision_source"] == "user_clarified"
    assert rel["cardinality_resolution"] == "user_override"
    assert rel["inferred_inverse_direction"] is None
    assert facts["relationships"][0]["cardinality"] == "UNKNOWN"


def test_override_back_to_unknown_restores_model_provenance() -> None:
    once = apply_cardinality_overrides(_override_facts(), {"rel_1": "M:N"})
    reset = apply_cardinality_overrides(once, {"rel_1": "UNKNOWN"})
    rel = reset["relationships"][0]
    assert rel["cardinality"] == "UNKNOWN"
    assert rel["decision_source"] == "model"
    assert rel["cardinality_resolution"] == "unresolved_unknown"


def test_override_rejects_invalid_value_and_ignores_unmatched_keys() -> None:
    with pytest.raises(ValueError, match="Invalid cardinality override"):
        apply_cardinality_overrides(_override_facts(), {"rel_1": "2:2"})
    untouched = apply_cardinality_overrides(_override_facts(), {"rel_999": "1:1"})
    assert untouched["relationships"][0]["cardinality"] == "UNKNOWN"
    assert apply_cardinality_overrides(_override_facts(), None) == _override_facts()


# ---------------------------------------------------------------------------
# ExtractedFacts validation errors
# ---------------------------------------------------------------------------


def _valid_facts() -> dict:
    return _facts(
        "A library has many books with a title.",
        ["library", "books"],
        [(2, "title")],
        [_rel("rel_1", 1, 2, "1:N")],
    )


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda f: f["entities"][0]["evidence"][0].update(end_char=999), "invalid offsets"),
        (lambda f: f["entities"][0]["evidence"][0].update(text="LIBRARY"), "text mismatch"),
        (lambda f: f["entities"][0]["evidence"][0].update(sentence_index=3), "invalid sentence_index"),
        (lambda f: f["entities"][0].update(confidence=1.5), "out of"),
        (lambda f: f["attributes"][0].update(entity_id="ent_9"), "unknown entity_id"),
        (lambda f: f["attributes"][0].update(candidate_entity_ids=["ent_9"]), "unknown candidate_entity_id"),
        (lambda f: f["relationships"][0].update(source_entity_id="ent_9"), "unknown source_entity_id"),
        (lambda f: f["relationships"][0].update(target_entity_id="ent_9"), "unknown target_entity_id"),
        (lambda f: f["relationships"][0].update(cardinality="1:M"), "invalid cardinality"),
        (lambda f: f["relationships"][0].update(existence_confidence=-0.1), "out of"),
        (
            lambda f: f["ambiguities"].append({"id": "amb_1", "type": "X", "target_ir_id": "nope"}),
            "unknown target_ir_id",
        ),
        (lambda f: f["attributes"][0].update(entity_id=None), "missing UNATTACHED_ATTRIBUTE"),
    ],
)
def test_validate_extracted_facts_rejects_invalid_input(mutate, message: str) -> None:
    facts = _valid_facts()
    mutate(facts)
    with pytest.raises(ValueError, match=message):
        validate_extracted_facts(facts)


def test_validate_extracted_facts_checks_relationship_and_ambiguity_evidence() -> None:
    facts = _valid_facts()
    facts["relationships"][0]["evidence"] = {"text": "has", "start_char": 0, "end_char": 3, "sentence_index": 0}
    with pytest.raises(ValueError, match="text mismatch"):
        validate_extracted_facts(facts)

    facts = _valid_facts()
    facts["attributes"][0]["entity_id"] = None
    facts["ambiguities"].append(
        {
            "id": "amb_1",
            "type": "UNATTACHED_ATTRIBUTE",
            "target_ir_id": "attr_1",
            "evidence": {"text": "title", "start_char": 0, "end_char": 5, "sentence_index": 0},
        }
    )
    with pytest.raises(ValueError, match="text mismatch"):
        validate_extracted_facts(facts)


# ---------------------------------------------------------------------------
# RelationalSchema validation errors
# ---------------------------------------------------------------------------


def _valid_schema() -> dict:
    facts = _facts(
        "Students enroll in many courses.",
        ["Students", "courses"],
        [],
        [_rel("rel_1", 1, 2, "M:N", "enroll in")],
    )
    return generate_relational_schema(facts)


def _table(schema: dict, name: str) -> dict:
    return next(t for t in schema["tables"] if t["name"] == name)


def _drop_one_junction_fk(schema: dict) -> None:
    junction_id = _table(schema, "student_course")["id"]
    first = next(fk for fk in schema["foreign_keys"] if fk["from_table_id"] == junction_id)
    schema["foreign_keys"].remove(first)


def _duplicate_first_student_column(schema: dict) -> None:
    cols = _table(schema, "student")["columns"]
    cols.append({**cols[0], "id": "col_student_dup"})


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda s: _table(s, "course").update(name="student"), "Duplicate table names"),
        (lambda s: _table(s, "student").update(primary_key=[]), "empty primary_key"),
        (_duplicate_first_student_column, "duplicate column names"),
        (lambda s: _table(s, "student").update(primary_key=["col_missing"]), "not in columns"),
        (lambda s: _table(s, "student")["columns"][0].update(nullable=True), "must be is_primary_key=True"),
        (
            lambda s: _table(s, "student")["columns"][0].update(decision_source="ml_attribute"),
            "without source_attribute_id",
        ),
        (
            lambda s: _table(s, "student")["columns"][0].update(source_attribute_id="attr_1"),
            "must have source_attribute_id=None",
        ),
        (lambda s: s["foreign_keys"][0].update(to_table_id="tbl_nope"), "unknown table"),
        (
            lambda s: s["foreign_keys"][0].update(to_column_id=s["foreign_keys"][1]["from_column_id"]),
            "column/table mismatch",
        ),
        (
            lambda s: _table(s, "student_course").update(primary_key=_table(s, "student_course")["primary_key"][:1]),
            "composite PK",
        ),
        (_drop_one_junction_fk, "distinct FK columns"),
        (
            lambda s: s["unresolved_relationships"].append(
                {"id": "u1", "source_table_id": "tbl_x", "target_table_id": "tbl_student", "cardinality": "UNKNOWN"}
            ),
            "unknown table",
        ),
        (
            lambda s: s["unresolved_relationships"].append(
                {"id": "u1", "source_table_id": "tbl_student", "target_table_id": "tbl_course", "cardinality": "1:N"}
            ),
            "must have cardinality='UNKNOWN'",
        ),
    ],
)
def test_validate_relational_schema_rejects_invalid_schema(mutate, message: str) -> None:
    schema = copy.deepcopy(_valid_schema())
    mutate(schema)
    with pytest.raises(ValueError, match=message):
        validate_relational_schema(schema)


def test_validate_relational_schema_rejects_fk_to_non_key_column() -> None:
    facts = _facts(
        "A library has many books. A library has a city.",
        ["library", "books"],
        [(1, "city")],
        [_rel("rel_1", 1, 2, "1:N")],
    )
    schema = generate_relational_schema(facts)
    city_col = next(c for c in _table(schema, "library")["columns"] if c["name"] == "city")
    schema["foreign_keys"][0]["to_column_id"] = city_col["id"]
    with pytest.raises(ValueError, match="is not PK or unique"):
        validate_relational_schema(schema)


# ---------------------------------------------------------------------------
# Directional lattice + pure-NumPy factored decoding (ONNX runtime path)
# ---------------------------------------------------------------------------


def _obs(**overrides) -> dict:
    obs = {
        "exist": "YES",
        "exist_probs": {"NO": 0.1, "YES": 0.9},
        "dir_12": "MANY",
        "dir_12_probs": {"ONE": 0.1, "MANY": 0.8, "UNKNOWN": 0.1},
        "dir_21": "ONE",
        "dir_21_probs": {"ONE": 0.7, "MANY": 0.2, "UNKNOWN": 0.1},
        "source_entity_id": "ent_1",
        "target_entity_id": "ent_2",
    }
    obs.update(overrides)
    return obs


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"exist": "MAYBE"}, "invalid exist"),
        ({"exist_probs": [0.1, 0.9]}, "must be a dict"),
        ({"exist_probs": {"NO": 0.1}}, "missing key 'YES'"),
        ({"exist_probs": {"NO": True, "YES": 0.9}}, "must be numeric"),
        ({"exist_probs": {"NO": float("nan"), "YES": 0.9}}, r"outside \[0.0, 1.0\]"),
        ({"dir_12": "SOME"}, "invalid dir_12"),
        ({"dir_21": "SOME"}, "invalid dir_21"),
        ({"dir_12_raw": "SOME"}, "invalid dir_12_raw"),
        ({"dir_21_raw": "SOME"}, "invalid dir_21_raw"),
    ],
)
def test_validate_factored_observation_rejects_malformed(overrides: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_factored_observation(_obs(**overrides))


def test_validate_factored_observation_rejects_non_dict() -> None:
    with pytest.raises(ValueError, match="expected dict"):
        validate_factored_observation(["YES"])


def test_reorient_swaps_directions_for_reversed_pair_and_rejects_foreign_pair() -> None:
    same = reorient_factored_observation(_obs(), canon_src="ent_1", canon_tgt="ent_2")
    assert (same["dir_12"], same["dir_21"], same["reoriented"]) == ("MANY", "ONE", False)

    flipped = reorient_factored_observation(_obs(), canon_src="ent_2", canon_tgt="ent_1")
    assert (flipped["dir_12"], flipped["dir_21"]) == ("ONE", "MANY")
    assert flipped["dir_12_probs"]["ONE"] == 0.7
    assert flipped["source_entity_id"] == "ent_2"
    assert flipped["reoriented"] is True

    with pytest.raises(ValueError, match="Cannot reorient"):
        reorient_factored_observation(_obs(), canon_src="ent_1", canon_tgt="ent_3")
    with pytest.raises(ValueError, match="must include 'source_entity_id'"):
        reorient_factored_observation(_obs(source_entity_id=None), canon_src="ent_1", canon_tgt="ent_2")


def test_lattice_join_and_resolution_rules() -> None:
    assert join_directional_states("UNKNOWN", "MANY") == "MANY"
    assert join_directional_states("ONE", "UNKNOWN") == "ONE"
    assert join_directional_states("ONE", "MANY") == "CONFLICT"
    assert join_directional_states("CONFLICT", "ONE") == "CONFLICT"
    with pytest.raises(ValueError, match="Invalid directional lattice states"):
        join_directional_states("ONE", "SOME")

    cw = "closed_world_many"
    assert map_lattice_to_cardinality("YES", "ONE", "ONE") == "1:1"
    assert map_lattice_to_cardinality("YES", "MANY", "MANY") == "M:N"
    assert map_lattice_to_cardinality("YES", "ONE", "MANY") == "N:1"
    assert map_lattice_to_cardinality("YES", "MANY", "UNKNOWN") == "UNKNOWN"
    assert map_lattice_to_cardinality("YES", "MANY", "UNKNOWN", policy=cw) == "1:N"
    assert map_lattice_to_cardinality("YES", "UNKNOWN", "MANY", policy=cw) == "N:1"
    assert map_lattice_to_cardinality("YES", "ONE", "UNKNOWN", policy=cw) == "UNKNOWN"
    assert resolve_lattice_cardinality("YES", "CONFLICT", "ONE")["cardinality_resolution"] == "conflict"
    assert resolve_lattice_cardinality("NO", "SOME", "MANY")["original_dir_12"] == "UNKNOWN"

    with pytest.raises(ValueError, match="Invalid cardinality policy"):
        resolve_lattice_cardinality("YES", "ONE", "ONE", policy="open_world")
    with pytest.raises(ValueError, match="Invalid exist state"):
        resolve_lattice_cardinality("MAYBE", "ONE", "ONE")
    with pytest.raises(ValueError, match="Invalid directional lattice states"):
        resolve_lattice_cardinality("YES", "SOME", "ONE")


def test_decode_factored_logits_np_thresholds_and_gating() -> None:
    exist = np.array([[0.0, 5.0], [5.0, 0.0], [0.0, 5.0]])
    # Direction order: ONE, MANY, UNKNOWN.
    d12 = np.array([[0.0, 5.0, 0.0], [0.0, 5.0, 0.0], [1.0, 1.2, 1.0]])
    d21 = np.array([[5.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 5.0]])
    out = decode_factored_logits_np(exist, d12, d21, dir_threshold=0.55)

    assert out[0]["exist"] == "YES"
    assert (out[0]["dir_12"], out[0]["dir_21"], out[0]["mapped_six_class"]) == ("MANY", "ONE", "1:N")
    assert out[0]["contradiction_gated"] is False
    assert abs(sum(out[0]["dir_12_probs"].values()) - 1.0) < 1e-5

    # exist=NO gates confident directions to UNKNOWN and flags the contradiction.
    assert out[1]["exist"] == "NO"
    assert out[1]["dir_12"] == "UNKNOWN" and out[1]["dir_12_raw"] == "MANY"
    assert out[1]["mapped_six_class"] == "NO_RELATION"
    assert out[1]["contradiction_gated"] is True

    # Low-confidence argmax (MANY ~0.38) falls below dir_threshold -> UNKNOWN.
    assert out[2]["dir_12"] == "UNKNOWN"
    assert out[2]["mapped_six_class"] == "UNKNOWN"


def test_validate_factored_marker_spans_np() -> None:
    e1o, e1c, e2o, e2c = 101, 102, 103, 104
    ids = {"e1_open_id": e1o, "e1_close_id": e1c, "e2_open_id": e2o, "e2_close_id": e2c}
    mask = np.array([[1, 1, 1, 1, 1, 1, 1, 0]])
    ok = np.array([[1, e1o, 7, e1c, e2o, 8, e2c, 0]])
    validate_factored_marker_spans_np(ok, mask, **ids)

    with pytest.raises(ValueError, match="Expected 2D matching"):
        validate_factored_marker_spans_np(ok[0], mask[0], **ids)
    missing = np.array([[1, e1o, 7, e1c, 9, 8, 9, 0]])
    with pytest.raises(ValueError, match="Missing E2 entity marker"):
        validate_factored_marker_spans_np(missing, mask, **ids)
    empty = np.array([[1, e1o, e1c, 7, e2o, 8, e2c, 0]])
    with pytest.raises(ValueError, match="Malformed or empty E1"):
        validate_factored_marker_spans_np(empty, mask, **ids)
    # A marker hidden by the attention mask does not count.
    masked = np.array([[1, e1o, 7, e1c, e2o, 8, 9, e2c]])
    with pytest.raises(ValueError, match="Missing E2 entity marker"):
        validate_factored_marker_spans_np(masked, mask, **ids)
