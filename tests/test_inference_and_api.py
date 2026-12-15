"""Integration tests for Text-to-ERD inference pipeline and FastAPI endpoints."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.inference.pipeline import DEFAULT_NER_MODEL_DIR, DEFAULT_REL_MODEL_DIR

MODELS_PRESENT = DEFAULT_NER_MODEL_DIR.exists() and DEFAULT_REL_MODEL_DIR.exists()


def test_health_endpoint():
    client = TestClient(app)
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    if MODELS_PRESENT:
        assert body["status"] == "ok"
    else:
        assert body["status"] == "missing_models"


def test_generate_erd_rejects_empty_text():
    client = TestClient(app)
    res = client.post("/api/generate-erd", json={"text": "short"})
    assert res.status_code == 422


@pytest.mark.skipif(not MODELS_PRESENT, reason="Trained DistilBERT checkpoints not yet placed in models/")
def test_generate_erd_end_to_end_with_real_checkpoints():
    client = TestClient(app)
    paragraph = (
        "A university has many departments, and each department has a name and building. "
        "Each department offers multiple courses with a course code and title. "
        "Students enroll in many courses, and each course can have many students."
    )
    res = client.post("/api/generate-erd", json={"text": paragraph})
    assert res.status_code == 200
    data = res.json()
    assert "extracted_facts" in data
    assert "relational_schema" in data
    assert "sql_ddl" in data
    assert "mermaid_erd" in data
    assert data["mermaid_erd"].startswith("erDiagram")
    assert "CREATE TABLE" in data["sql_ddl"]
    assert len(data["relational_schema"]["tables"]) >= 1


@pytest.mark.skipif(not MODELS_PRESENT, reason="Trained DistilBERT checkpoints not yet placed in models/")
def test_subscriber_remains_single_entity_subword_reconstruction():
    from src.api.main import get_pipeline

    pipe = get_pipeline()
    text = "A subscriber can follow many podcasts, and each podcast can have many subscribers."
    facts = pipe.predict_extracted_facts(text)
    canon_names = [e["canonical_hint"] for e in facts["entities"]]
    assert "sub" not in canon_names
    assert "scriber" not in canon_names
    assert "subscriber" in canon_names


@pytest.mark.skipif(not MODELS_PRESENT, reason="Trained DistilBERT checkpoints not yet placed in models/")
def test_coordinated_predicate_attribute_ownership_and_genuine_ambiguity():
    from src.api.main import get_pipeline

    pipe = get_pipeline()
    # Coordinated predicate: "ride" is nsubjpass of "assigned" and shared subject of "records"
    ride_text = (
        "Each ride is assigned to one driver and records a pickup location, "
        "dropoff location, and fare."
    )
    ride_facts = pipe.predict_extracted_facts(ride_text)
    ent_by_id = {e["id"]: e["canonical_hint"] for e in ride_facts["entities"]}
    attr_owners = {a["raw_name"]: ent_by_id.get(a["entity_id"]) for a in ride_facts["attributes"]}
    assert attr_owners.get("pickup location") == "ride"
    assert attr_owners.get("dropoff location") == "ride"
    assert attr_owners.get("fare") == "ride"

    # Genuine verb-attached PP ambiguity should remain unresolved rather than guessed
    amb_text = "A member joins a gym with a unique membership number and email."
    amb_facts = pipe.predict_extracted_facts(amb_text)
    assert any(a["entity_id"] is None for a in amb_facts["attributes"])


def test_hospital_appointment_no_invented_patient_doctor_fk():
    from src.engine import generate_relational_schema, to_sql_ddl

    facts = {
        "schema_version": "1.0.0",
        "input": {
            "raw_text": "Hospital test",
            "sentences": [{"sentence_index": 0, "text": "Hospital test", "start_char": 0, "end_char": 13}],
        },
        "entities": [
            {"id": "ent_1", "raw_name": "patient", "canonical_hint": "patient", "confidence": 0.9, "evidence": []},
            {"id": "ent_2", "raw_name": "appointment", "canonical_hint": "appointment", "confidence": 0.9, "evidence": []},
            {"id": "ent_3", "raw_name": "doctor", "canonical_hint": "doctor", "confidence": 0.9, "evidence": []},
        ],
        "attributes": [],
        "relationships": [
            {"id": "rel_1", "source_entity_id": "ent_1", "target_entity_id": "ent_2", "predicate_text": "books", "cardinality": "1:N", "cardinality_confidence": 0.8, "existence_confidence": 0.9, "evidence": {"text": "Hospital test", "start_char": 0, "end_char": 13, "sentence_index": 0}},
            {"id": "rel_2", "source_entity_id": "ent_2", "target_entity_id": "ent_3", "predicate_text": "with", "cardinality": "N:1", "cardinality_confidence": 0.8, "existence_confidence": 0.9, "evidence": {"text": "Hospital test", "start_char": 0, "end_char": 13, "sentence_index": 0}},
        ],
        "ambiguities": [],
    }
    schema = generate_relational_schema(facts)
    tbl_cols = {t["name"]: [c["name"] for c in t["columns"]] for t in schema["tables"]}
    assert "patient_id" not in tbl_cols["doctor"]
    assert "patient_id" in tbl_cols["appointment"]
    assert "doctor_id" in tbl_cols["appointment"]
    assert "FOREIGN KEY" in to_sql_ddl(schema)


def test_mn_junction_table_and_relationship_direction():
    from src.engine import generate_relational_schema, to_mermaid_erd, to_sql_ddl

    facts = {
        "schema_version": "1.0.0",
        "input": {
            "raw_text": "Gym and Podcast test",
            "sentences": [{"sentence_index": 0, "text": "Gym and Podcast test", "start_char": 0, "end_char": 20}],
        },
        "entities": [
            {"id": "ent_1", "raw_name": "member", "canonical_hint": "member", "confidence": 0.9, "evidence": []},
            {"id": "ent_2", "raw_name": "gym", "canonical_hint": "gym", "confidence": 0.9, "evidence": []},
            {"id": "ent_3", "raw_name": "fitness class", "canonical_hint": "fitness_class", "confidence": 0.9, "evidence": []},
        ],
        "attributes": [],
        "relationships": [
            {"id": "rel_1", "source_entity_id": "ent_1", "target_entity_id": "ent_2", "predicate_text": "joins", "cardinality": "N:1", "cardinality_confidence": 0.8, "existence_confidence": 0.9, "evidence": {"text": "Gym and Podcast test", "start_char": 0, "end_char": 20, "sentence_index": 0}},
            {"id": "rel_2", "source_entity_id": "ent_1", "target_entity_id": "ent_3", "predicate_text": "attends", "cardinality": "M:N", "cardinality_confidence": 0.8, "existence_confidence": 0.9, "evidence": {"text": "Gym and Podcast test", "start_char": 0, "end_char": 20, "sentence_index": 0}},
        ],
        "ambiguities": [],
    }
    schema = generate_relational_schema(facts)
    tbls = {t["name"]: t for t in schema["tables"]}
    # N:1 direction: member belongs to gym -> gym_id on member, NOT member_id on gym
    assert "gym_id" in [c["name"] for c in tbls["member"]["columns"]]
    assert "member_id" not in [c["name"] for c in tbls["gym"]["columns"]]
    # M:N junction table generated
    junctions = [t for t in schema["tables"] if t["is_junction"]]
    assert len(junctions) == 1
    j_cols = [c["name"] for c in junctions[0]["columns"]]
    assert "member_id" in j_cols and "fitness_class_id" in j_cols
    assert "CREATE TABLE" in to_sql_ddl(schema)
    assert "erDiagram" in to_mermaid_erd(schema)


@pytest.mark.skipif(not MODELS_PRESENT, reason="Trained DistilBERT checkpoints not yet placed in models/")
def test_v2_six_class_id2label_and_unknown_prediction_no_keyerror(monkeypatch):
    import torch
    from src.api.main import get_pipeline

    get_pipeline.cache_clear()
    pipe = get_pipeline()
    assert pipe.rel_confidence_threshold == 0.55
    assert set(pipe.rel_id2label.values()) == {
        "NO_RELATION",
        "1:1",
        "1:N",
        "N:1",
        "M:N",
        "UNKNOWN",
    }

    # Force class 5 (UNKNOWN) logits to verify UNKNOWN never triggers KeyError
    orig_rel_model = pipe.rel_model

    class _UnknownLogitsWrapper:
        config = orig_rel_model.config

        def __call__(self, **kwargs):
            class _Out:
                logits = torch.tensor([[-5.0, -5.0, -5.0, -5.0, -5.0, 10.0]])

            return _Out()

    monkeypatch.setattr(pipe, "rel_model", _UnknownLogitsWrapper())
    res = pipe.run("Drivers complete safety inspections.")
    rels = res["extracted_facts"]["relationships"]
    assert len(rels) == 1
    assert rels[0]["cardinality"] == "UNKNOWN"
    assert any(u["reason"] == "UNKNOWN_CARDINALITY" for u in res["relational_schema"]["unresolved_items"])


@pytest.mark.skipif(not MODELS_PRESENT, reason="Trained DistilBERT checkpoints not yet placed in models/")
def test_v2_demo_prompts_relationships_and_junctions():
    from src.api.main import get_pipeline

    get_pipeline.cache_clear()
    pipe = get_pipeline()

    uni = pipe.run(
        "A university has many departments, and each department has a name and building. "
        "Each department offers multiple courses with a unique course code, title, and credits. "
        "A department also has many students, where each student has a full name, email, and records a phone number. "
        "Students enroll in many courses, and each course can have many students."
    )
    assert any(t["is_junction"] and t["name"] == "student_course" for t in uni["relational_schema"]["tables"])

    ecom = pipe.run(
        "Customers create accounts with a unique email and shipping address. "
        "A customer can place many orders, where each order records an order date and total amount. "
        "Each order contains one or more order items, and each order item references a product with a quantity and unit price."
    )
    ecom_cols = {t["name"]: [c["name"] for c in t["columns"]] for t in ecom["relational_schema"]["tables"]}
    assert "order_id" not in ecom_cols["product"]
    assert "product_id" in ecom_cols["order_item"]

    hosp = pipe.run(
        "A hospital employs many doctors, and each doctor belongs to one medical department. "
        "Each doctor has a full name, specialty, and unique license number. "
        "A patient can book multiple appointments with doctors, and each appointment has an appointment date and notes."
    )
    hosp_cols = {t["name"]: [c["name"] for c in t["columns"]] for t in hosp["relational_schema"]["tables"]}
    assert "patient_id" not in hosp_cols["doctor"]
    assert "patient_id" in hosp_cols["appointment"]
    assert "doctor_id" in hosp_cols["appointment"]


@pytest.mark.skipif(not MODELS_PRESENT, reason="Trained DistilBERT checkpoints not yet placed in models/")
def test_v2_one_to_one_prediction_end_to_end(monkeypatch):
    import torch
    from src.api.main import get_pipeline

    get_pipeline.cache_clear()
    pipe = get_pipeline()
    orig_rel_model = pipe.rel_model

    class _OneToOneLogitsWrapper:
        config = orig_rel_model.config

        def __call__(self, **kwargs):
            class _Out:
                # Class 1 ("1:1") with high confidence
                logits = torch.tensor([[-5.0, 10.0, -5.0, -5.0, -5.0, -5.0]])

            return _Out()

    monkeypatch.setattr(pipe, "rel_model", _OneToOneLogitsWrapper())
    res = pipe.run("Each driver operates one vehicle.")
    rels = res["extracted_facts"]["relationships"]
    assert len(rels) == 1
    assert rels[0]["cardinality"] == "1:1"
    schema = res["relational_schema"]
    assert len(schema["foreign_keys"]) == 1
    assert any(rc["cardinality"] == "1:1" for rc in schema["relationship_constraints"])
    assert "UNIQUE" in res["sql_ddl"]


@pytest.mark.skipif(not MODELS_PRESENT, reason="Trained DistilBERT checkpoints not yet placed in models/")
def test_v2_low_confidence_directional_falls_back_to_unknown(monkeypatch):
    import torch
    from src.api.main import get_pipeline

    get_pipeline.cache_clear()
    pipe = get_pipeline()
    orig_rel_model = pipe.rel_model

    class _LowConfDirectionalWrapper:
        config = orig_rel_model.config

        def __call__(self, **kwargs):
            class _Out:
                # Tie between class 2 ("1:N") and class 3 ("N:1") -> argmax=2 ("1:N") with exact prob 0.50
                logits = torch.tensor([[-100.0, -100.0, 0.0, 0.0, -100.0, -100.0]])

            return _Out()

    monkeypatch.setattr(pipe, "rel_model", _LowConfDirectionalWrapper())
    res = pipe.run("A driver operates a vehicle.")
    rels = res["extracted_facts"]["relationships"]
    assert len(rels) == 1
    assert rels[0]["cardinality_confidence"] == 0.5
    assert rels[0]["cardinality"] == "UNKNOWN"
    schema = res["relational_schema"]
    assert schema["foreign_keys"] == []
    assert not any(t["is_junction"] for t in schema["tables"])
    assert any(u["reason"] == "UNKNOWN_CARDINALITY" for u in schema["unresolved_items"])


@pytest.mark.skipif(not MODELS_PRESENT, reason="Trained DistilBERT checkpoints not yet placed in models/")
def test_with_phrase_attribute_ownership_university_department_and_ambiguity():
    from src.api.main import get_pipeline

    pipe = get_pipeline()

    # 1. University case: "with" phrase after direct object attaches all coordinated attributes to Course
    course_res = pipe.run(
        "Each department offers multiple courses with a unique course code, title, and credits."
    )
    course_facts = course_res["extracted_facts"]
    course_ents = {e["id"]: e["canonical_hint"] for e in course_facts["entities"]}
    course_attrs = {
        a["raw_name"]: course_ents.get(a["entity_id"]) for a in course_facts["attributes"]
    }
    assert course_attrs.get("course code") == "course"
    assert course_attrs.get("title") == "course"
    assert course_attrs.get("credits") == "course"
    assert not any(
        u["reason"] == "AMBIGUOUS_ATTRIBUTE_OWNER"
        for u in course_res["relational_schema"]["unresolved_items"]
    )

    # 2. Attribute phrase clearly belonging to Department (noun-attached "with" + subject)
    dept_res = pipe.run(
        "Each department with a unique department code and building offers multiple courses."
    )
    dept_facts = dept_res["extracted_facts"]
    dept_ents = {e["id"]: e["canonical_hint"] for e in dept_facts["entities"]}
    dept_attrs = {
        a["raw_name"]: dept_ents.get(a["entity_id"]) for a in dept_facts["attributes"]
    }
    assert dept_attrs.get("department code") == "department"
    assert dept_attrs.get("building") == "department"

    # 3. Genuinely ambiguous "with" phrase remains unresolved (AMBIGUOUS_ATTRIBUTE_OWNER)
    amb_res = pipe.run("A member joins a gym with a unique membership number and email.")
    amb_facts = amb_res["extracted_facts"]
    assert any(a["entity_id"] is None for a in amb_facts["attributes"])
    assert any(
        u["reason"] == "AMBIGUOUS_ATTRIBUTE_OWNER"
        for u in amb_res["relational_schema"]["unresolved_items"]
    )


@pytest.mark.skipif(not MODELS_PRESENT, reason="Trained DistilBERT checkpoints not yet placed in models/")
def test_with_phrase_attribute_ownership_edge_cases():
    from src.api.main import get_pipeline

    pipe = get_pipeline()

    def _attr_owners(text: str) -> tuple[dict[str, str | None], list[dict]]:
        res = pipe.run(text)
        facts = res["extracted_facts"]
        ents = {e["id"]: e["canonical_hint"] for e in facts["entities"]}
        owners = {a["raw_name"]: ents.get(a["entity_id"]) for a in facts["attributes"]}
        return owners, res["relational_schema"]["unresolved_items"]

    # Clear object ownership
    owners, _ = _attr_owners("Each department offers courses with a unique course code and title.")
    assert owners.get("course code") == "course"
    assert owners.get("title") == "course"

    owners, _ = _attr_owners("Each order contains products with a SKU and unit price.")
    assert owners.get("SKU") == "product"
    assert owners.get("unit price") == "product"

    owners, _ = _attr_owners("Each library maintains books with an ISBN and publication year.")
    assert owners.get("ISBN") == "book"
    assert owners.get("publication year") == "book"

    # Clear subject ownership
    owners, _ = _attr_owners("Each department with a unique department code offers multiple courses.")
    assert owners.get("code") == "department"

    owners, _ = _attr_owners("Each customer with a membership number places orders.")
    assert owners.get("number") == "customer"

    # Genuine ambiguity (action/purchase verb)
    owners, unresolved = _attr_owners("A customer buys a product with a discount.")
    assert owners.get("discount") is None
    assert any(u["reason"] == "AMBIGUOUS_ATTRIBUTE_OWNER" for u in unresolved)

    # Multiple competing objects ("courses and programs") must stay unresolved
    owners, unresolved = _attr_owners("Each department offers courses and programs with a unique code.")
    assert owners.get("code") is None
    assert any(u["reason"] == "AMBIGUOUS_ATTRIBUTE_OWNER" for u in unresolved)


def test_unique_context_does_not_bleed_across_comma_lists():
    from src.inference.pipeline import _is_identifier_context

    lib_text = "each book has a unique ISBN, title, and publication year."
    assert _is_identifier_context(lib_text, lib_text.index("ISBN"), "ISBN") is True
    assert _is_identifier_context(lib_text, lib_text.index("title"), "title") is False
    assert (
        _is_identifier_context(lib_text, lib_text.index("publication year"), "publication year")
        is False
    )

    inv_text = "each item has a unique SKU, item name, and stock quantity."
    assert _is_identifier_context(inv_text, inv_text.index("SKU"), "SKU") is True
    assert _is_identifier_context(inv_text, inv_text.index("item name"), "item name") is False


@pytest.mark.skipif(not MODELS_PRESENT, reason="Trained DistilBERT checkpoints not yet placed in models/")
def test_cross_domain_api_and_sqlite_validation():
    import sqlite3

    client = TestClient(app)
    domains = [
        (
            "banking",
            "A bank manages many branches, and each branch has a branch code and city. "
            "Each branch holds many accounts, where each account has an account number, account type, and balance. "
            "A customer can own multiple accounts, and each account belongs to one customer.",
            {"bank", "branch", "account", "customer"},
        ),
        (
            "hotel",
            "A hotel has many rooms, and each room has a room number, floor, and nightly rate. "
            "A guest can make multiple reservations, and each reservation has a check in date and total price. "
            "Each reservation books one room.",
            {"hotel", "room", "guest", "reservation"},
        ),
        (
            "hospital_appointments",
            "A clinic employs many physicians, and each physician has a full name, specialty, and phone number. "
            "A patient can schedule multiple visits with physicians, and each visit has a visit date and diagnosis. "
            "Each visit can include many prescriptions, and each prescription has a medication name and dosage.",
            {"clinic", "physician", "patient", "visit", "prescription"},
        ),
        (
            "marketplace",
            "A seller lists many products, and each product has a product name, price, and category. "
            "A buyer can place multiple orders, and each order has an order date and status. "
            "Each order can include many products, and each product can appear in many orders.",
            {"seller", "product", "buyer", "order", "order_product"},
        ),
        (
            "lms",
            "An instructor teaches many courses, and each course has a course code, title, and credits. "
            "Each course contains many modules, where each module has a module title and duration. "
            "A student can enroll in many courses, and each course can have many students.",
            {"instructor", "course", "module", "student", "student_course"},
        ),
    ]

    for name, prompt, expected_tables in domains:
        res = client.post("/api/generate-erd", json={"text": prompt})
        assert res.status_code == 200, f"{name} failed: {res.text}"
        data = res.json()
        tbl_names = {t["name"] for t in data["relational_schema"]["tables"]}
        assert expected_tables.issubset(tbl_names), f"{name}: {tbl_names} missing {expected_tables}"
        assert data["unresolved_items"] == [], f"{name}: unexpected unresolved {data['unresolved_items']}"

        conn = sqlite3.connect(":memory:")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(data["sql_ddl"])
        conn.close()


def test_strategy_e_reconciliation_unit_edge_cases():
    from src.inference.pipeline import (
        _flip_cardinality,
        _reconcile_clause_predictions,
        _split_sentence_clauses,
    )

    # Reversed entity orientation
    assert _flip_cardinality("1:N") == "N:1"
    assert _flip_cardinality("N:1") == "1:N"
    assert _flip_cardinality("1:1") == "1:1"
    assert _flip_cardinality("M:N") == "M:N"

    # Unrelated clauses (no co-occurring clause pair) -> NO_RELATION
    assert _reconcile_clause_predictions([], 0.55) == ("NO_RELATION", 0.0, 0.0)

    # Duplicate mention pairs in the SAME clause must NOT count as independent reciprocal evidence
    same_clause_dup = [
        {"clause_index": 0, "oriented_label": "1:N", "confidence": 0.90, "existence_confidence": 0.95},
        {"clause_index": 0, "oriented_label": "N:1", "confidence": 0.85, "existence_confidence": 0.90},
    ]
    lbl, conf, _ = _reconcile_clause_predictions(same_clause_dup, 0.55)
    assert lbl == "1:N"
    assert conf == 0.90

    # Independent 1:N and N:1 across distinct clauses -> M:N with min confidence
    recip = [
        {"clause_index": 0, "oriented_label": "1:N", "confidence": 0.90, "existence_confidence": 0.95},
        {"clause_index": 1, "oriented_label": "N:1", "confidence": 0.65, "existence_confidence": 0.80},
    ]
    lbl, conf, _ = _reconcile_clause_predictions(recip, 0.55)
    assert lbl == "M:N"
    assert conf == 0.65

    # Conflicting evidence (1:1 vs 1:N across distinct clauses) -> UNKNOWN
    conflict = [
        {"clause_index": 0, "oriented_label": "1:1", "confidence": 0.85, "existence_confidence": 0.90},
        {"clause_index": 1, "oriented_label": "1:N", "confidence": 0.80, "existence_confidence": 0.90},
    ]
    lbl, conf, _ = _reconcile_clause_predictions(conflict, 0.55)
    assert lbl == "UNKNOWN"
    assert conf == 0.80

    # Insufficient confidence across all clauses -> UNKNOWN
    low_conf = [
        {"clause_index": 0, "oriented_label": "1:N", "confidence": 0.54, "existence_confidence": 0.90},
        {"clause_index": 1, "oriented_label": "M:N", "confidence": 0.41, "existence_confidence": 0.60},
    ]
    lbl, _, _ = _reconcile_clause_predictions(low_conf, 0.55)
    assert lbl == "UNKNOWN"

    # Clause splitter preserves offsets
    clauses = _split_sentence_clauses("A reviews B, and A approves C.", 10)
    assert len(clauses) == 2
    assert clauses[0]["text"] == "A reviews B"
    assert clauses[0]["start_char"] == 10
    assert clauses[1]["text"] == "and A approves C."


@pytest.mark.skipif(not MODELS_PRESENT, reason="Trained DistilBERT checkpoints not yet placed in models/")
def test_multi_mention_strategy_e_vs_legacy_across_all_scenarios():
    import sqlite3
    from src.api.main import get_pipeline

    pipe = get_pipeline()
    assert pipe.use_multi_mention_relations is True

    scenarios = [
        (
            "Library",
            "A library has many books, and each book has a unique ISBN, title, and publication year. "
            "A member can borrow multiple books, and each book can be borrowed by many members. "
            "Each member has a full name, email, and membership date.",
            {("library", "book"): "1:N", ("member", "book"): "UNKNOWN"},
            {("library", "book"): "1:N", ("member", "book"): "UNKNOWN"},
        ),
        (
            "Inventory",
            "A warehouse stores many items, and each item has a unique SKU, item name, and stock quantity. "
            "A supplier provides multiple items, and each item can be supplied by many suppliers. "
            "Each supplier has a company name and phone number.",
            {("warehouse", "item"): "1:N", ("supplier", "item"): "1:N"},
            {("warehouse", "item"): "1:N", ("supplier", "item"): "M:N"},
        ),
        (
            "Airline",
            "An airline operates many flights, and each flight has a flight number, origin, and destination. "
            "A passenger can book multiple flights, and each flight can carry many passengers. "
            "Each passenger has a full name, passport number, and email.",
            {("airline", "flight"): "1:N", ("passenger", "flight"): "1:N"},
            {("airline", "flight"): "1:N", ("passenger", "flight"): "M:N"},
        ),
        (
            "University",
            "A university has many departments, and each department has a name and building. "
            "Each department offers multiple courses with a unique course code, title, and credits. "
            "A department also has many students, where each student has a full name, email, and phone number. "
            "Students enroll in many courses, and each course can have many students.",
            {("university", "department"): "1:N", ("department", "course"): "1:N", ("department", "student"): "1:N", ("student", "course"): "M:N"},
            {("university", "department"): "1:N", ("department", "course"): "1:N", ("department", "student"): "1:N", ("student", "course"): "M:N"},
        ),
        (
            "Marketplace",
            "A seller lists many products, and each product has a product name, price, and category. "
            "A buyer can place multiple orders, and each order has an order date and status. "
            "Each order can include many products, and each product can appear in many orders.",
            {("seller", "product"): "1:N", ("buyer", "order"): "1:N", ("order", "product"): "M:N"},
            {("seller", "product"): "1:N", ("buyer", "order"): "1:N", ("order", "product"): "M:N"},
        ),
        (
            "LMS",
            "An instructor teaches many courses, and each course has a course code, title, and credits. "
            "Each course contains many modules, where each module has a module title and duration. "
            "A student can enroll in many courses, and each course can have many students.",
            {("instructor", "course"): "1:N", ("course", "module"): "1:N", ("student", "course"): "M:N"},
            {("instructor", "course"): "1:N", ("course", "module"): "1:N", ("student", "course"): "M:N"},
        ),
        (
            "Banking",
            "A bank manages many branches, and each branch has a branch code and city. "
            "Each branch holds many accounts, where each account has an account number, account type, and balance. "
            "A customer can own multiple accounts, and each account belongs to one customer.",
            {("bank", "branch"): "1:N", ("branch", "account"): "1:N", ("customer", "account"): "1:N"},
            {("bank", "branch"): "1:N", ("branch", "account"): "1:N", ("customer", "account"): "1:N"},
        ),
        (
            "Hotel",
            "A hotel has many rooms, and each room has a room number, floor, and nightly rate. "
            "A guest can make multiple reservations, and each reservation has a check in date and total price. "
            "Each reservation books one room.",
            {("hotel", "room"): "1:N", ("guest", "reservation"): "1:N", ("reservation", "room"): "N:1"},
            {("hotel", "room"): "1:N", ("guest", "reservation"): "1:N", ("reservation", "room"): "N:1"},
        ),
        (
            "E-Commerce",
            "Customers create accounts with a unique email and shipping address. "
            "A customer can place many orders, where each order records an order date and total amount. "
            "Each order contains one or more order items, and each order item references a product with a quantity and unit price.",
            {("customer", "account"): "1:N", ("customer", "order"): "1:N", ("order", "order_item"): "1:N", ("order_item", "product"): "N:1"},
            {("customer", "account"): "1:N", ("customer", "order"): "1:N", ("order", "order_item"): "1:N", ("order_item", "product"): "N:1"},
        ),
        (
            "Hospital",
            "A hospital employs many doctors, and each doctor belongs to one medical department. "
            "Each doctor has a full name, specialty, and unique license number. "
            "A patient can book multiple appointments with doctors, and each appointment has an appointment date and notes.",
            {("hospital", "doctor"): "1:N", ("doctor", "medical_department"): "N:1", ("patient", "appointment"): "1:N", ("appointment", "doctor"): "N:1"},
            {("hospital", "doctor"): "1:N", ("doctor", "medical_department"): "N:1", ("patient", "appointment"): "1:N", ("appointment", "doctor"): "N:1"},
        ),
        (
            "Teacher-Student",
            "A Teacher has multiple Students. A student has multiple subjects. "
            "A Student has a name, address, student id. A subject has multiple Chapters. A chapter has multiple pages.",
            {("teacher", "student"): "1:N", ("student", "subject"): "1:N", ("subject", "chapter"): "1:N", ("chapter", "page"): "1:N"},
            {("teacher", "student"): "1:N", ("student", "subject"): "1:N", ("subject", "chapter"): "1:N", ("chapter", "page"): "1:N"},
        ),
        (
            "True-1N-Control-1",
            "A league organizes many teams, and each team competes in one league.",
            {("league", "team"): "1:N"},
            {("league", "team"): "1:N"},
        ),
        (
            "True-1N-Control-2",
            "A company employs many workers, and each worker reports to one company.",
            {("company", "worker"): "1:N"},
            {("company", "worker"): "1:N"},
        ),
        (
            "True-N1-Control",
            "Each employee belongs to one department.",
            {("employee", "department"): "N:1"},
            {("employee", "department"): "N:1"},
        ),
        (
            "NO_RELATION-Control",
            "A manager reviews budgets, and a manager approves vacations.",
            {("manager", "budget"): "1:N", ("budget", "vacation"): "N:1"},
            {("manager", "budget"): "UNKNOWN", ("manager", "vacation"): "UNKNOWN"},
        ),
        (
            "UNKNOWN-Control",
            "A member joins a gym.",
            {("member", "gym"): "UNKNOWN"},
            {("member", "gym"): "UNKNOWN"},
        ),
    ]

    for name, text, exp_legacy, exp_multi in scenarios:
        res_leg = pipe.run(text, use_multi_mention_relations=False)
        res_mul = pipe.run(text, use_multi_mention_relations=True)

        # Model 1 entities & attributes remain identical
        assert res_leg["extracted_facts"]["entities"] == res_mul["extracted_facts"]["entities"], name
        assert res_leg["extracted_facts"]["attributes"] == res_mul["extracted_facts"]["attributes"], name

        def _rel_map(res: dict) -> dict[tuple[str, str], str]:
            ents = {e["id"]: e["canonical_hint"] for e in res["extracted_facts"]["entities"]}
            return {
                (ents[r["source_entity_id"]], ents[r["target_entity_id"]]): r["cardinality"]
                for r in res["extracted_facts"]["relationships"]
            }

        assert _rel_map(res_leg) == exp_legacy, f"{name} legacy: {_rel_map(res_leg)}"
        assert _rel_map(res_mul) == exp_multi, f"{name} multi: {_rel_map(res_mul)}"

        for mode_name, res in (("legacy", res_leg), ("multi", res_mul)):
            conn = sqlite3.connect(":memory:")
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.executescript(res["sql_ddl"])
            conn.close()


@pytest.mark.skipif(not MODELS_PRESENT, reason="Trained DistilBERT checkpoints not yet placed in models/")
def test_multi_mention_dependency_clause_relevance_across_commas_and_subordinates():
    import sqlite3
    from src.api.main import get_pipeline
    from src.inference.pipeline import _dependency_clause_key

    pipe = get_pipeline()

    # 1. Dependency bridge links matrix subject/object across parenthetical relative/subordinate commas
    s1 = "A company, which operates several offices, employs many workers."
    doc1 = pipe.nlp(s1)
    assert (
        _dependency_clause_key(
            {"start_char": s1.index("company"), "end_char": s1.index("company") + 7},
            {"start_char": s1.index("workers"), "end_char": s1.index("workers") + 7},
            doc1,
            s1,
        )
        is not None
    )
    assert (
        _dependency_clause_key(
            {"start_char": s1.index("offices"), "end_char": s1.index("offices") + 7},
            {"start_char": s1.index("workers"), "end_char": s1.index("workers") + 7},
            doc1,
            s1,
        )
        is None
    )

    # 2. Unrelated coordinated clauses ("reviews budgets, and another manager approves vacations") must NOT bridge
    s5 = "A manager reviews budgets, and another manager approves vacations."
    doc5 = pipe.nlp(s5)
    assert (
        _dependency_clause_key(
            {"start_char": s5.index("budgets"), "end_char": s5.index("budgets") + 7},
            {"start_char": s5.index("vacations"), "end_char": s5.index("vacations") + 9},
            doc5,
            s5,
        )
        is None
    )

    # 3. End-to-end checks on subordinate/relative comma sentences & attribute ownership
    def _rels(res: dict) -> dict[tuple[str, str], str]:
        ents = {e["id"]: e["canonical_hint"] for e in res["extracted_facts"]["entities"]}
        return {
            (ents[r["source_entity_id"]], ents[r["target_entity_id"]]): r["cardinality"]
            for r in res["extracted_facts"]["relationships"]
        }

    # Department with relative-clause attribute + offers courses
    r4 = pipe.run(
        "A department, which has a unique department code, offers multiple courses.",
        use_multi_mention_relations=True,
    )
    assert _rels(r4) == {("department", "course"): "1:N"}
    ents4 = {e["id"]: e["canonical_hint"] for e in r4["extracted_facts"]["entities"]}
    attrs4 = {a["raw_name"]: ents4.get(a["entity_id"]) for a in r4["extracted_facts"]["attributes"]}
    assert attrs4.get("department code") == "department"

    # Order with subordinate passive clause ("after being placed by a customer") avoids false customer->item
    r3 = pipe.run(
        "Each order, after being placed by a customer, contains multiple items.",
        use_multi_mention_relations=True,
    )
    rels3 = _rels(r3)
    assert rels3.get(("order", "customer")) == "N:1"
    assert ("customer", "item") not in rels3

    # Unrelated coordinated clauses never fabricate budget -> vacation
    r5 = pipe.run(s5, use_multi_mention_relations=True)
    assert ("budget", "vacation") not in _rels(r5)

    for res in (r3, r4, r5):
        conn = sqlite3.connect(":memory:")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(res["sql_ddl"])
        conn.close()


@pytest.mark.skipif(not MODELS_PRESENT, reason="Trained DistilBERT checkpoints not yet placed in models/")
def test_chained_comma_clauses_book_page_line_word_token():
    import sqlite3
    from src.api.main import get_pipeline

    pipe = get_pipeline()
    text = (
        "A student has many book. "
        "A book has many pages, a page has many lines. "
        "A line has many words. "
        "A word has only one token."
    )
    res = pipe.run(text, use_multi_mention_relations=True)
    facts = res["extracted_facts"]
    ents = {e["id"]: e["canonical_hint"] for e in facts["entities"]}
    rels = {
        (ents[r["source_entity_id"]], ents[r["target_entity_id"]]): (
            r["cardinality"],
            r["predicate_text"],
        )
        for r in facts["relationships"]
    }

    assert rels.get(("student", "book")) == ("1:N", "has many")
    assert rels.get(("book", "page")) == ("1:N", "has many")
    assert rels.get(("page", "line")) == ("1:N", "has many")
    assert rels.get(("line", "word")) == ("1:N", "has many")
    assert rels.get(("word", "token")) == ("1:1", "has only one")
    assert ("book", "line") not in rels
    assert len(rels) == 5
    for _, pred in rels.values():
        assert "," not in pred

    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(res["sql_ddl"])
    conn.close()


def test_rel_model_env_selection_and_validation(monkeypatch):
    from src.api.main import get_pipeline
    from src.inference.pipeline import (
        DEFAULT_REL_MODEL_DIR,
        REL_MODEL_ENV_VAR,
        REL_MODEL_PRESETS,
        TextToERDPipeline,
        resolve_rel_model_dir,
    )

    monkeypatch.delenv(REL_MODEL_ENV_VAR, raising=False)
    assert resolve_rel_model_dir() == DEFAULT_REL_MODEL_DIR

    monkeypatch.setenv(REL_MODEL_ENV_VAR, "v3_cand_c")
    assert resolve_rel_model_dir() == REL_MODEL_PRESETS["v3_cand_c"]

    monkeypatch.setenv(REL_MODEL_ENV_VAR, "models/nonexistent_rel_model")
    with pytest.raises(FileNotFoundError, match="Model 2 checkpoint not found"):
        TextToERDPipeline()

    get_pipeline.cache_clear()
    client = TestClient(app)
    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "missing_models"

    monkeypatch.delenv(REL_MODEL_ENV_VAR, raising=False)
    get_pipeline.cache_clear()


@pytest.mark.skipif(
    not (MODELS_PRESENT and Path("models/relation_distilbert_v3_cand_c/best_model/config.json").exists()),
    reason="v2 and v3_cand_c checkpoints required",
)
def test_v2_vs_v3_cand_c_api_end_to_end_compatibility(monkeypatch):
    import sqlite3
    from src.api.main import get_pipeline
    from src.inference.pipeline import REL_MODEL_ENV_VAR

    examples = {
        "Library": "A library has many books, and each book has a unique ISBN, title, and publication year. A member can borrow multiple books, and each book can be borrowed by many members. Each member has a full name, email, and membership date.",
        "Inventory": "A warehouse stores many items, and each item has a unique SKU, item name, and stock quantity. A supplier provides multiple items, and each item can be supplied by many suppliers. Each supplier has a company name and phone number.",
        "Airline": "An airline operates many flights, and each flight has a flight number, origin, and destination. A passenger can book multiple flights, and each flight can carry many passengers. Each passenger has a full name, passport number, and email.",
        "University": "A university has many departments, and each department has a name and building. Each department offers multiple courses with a unique course code, title, and credits. A department also has many students, where each student has a full name, email, and phone number. Students enroll in many courses, and each course can have many students.",
        "Book-Page-Line": "A student has many book. A book has many pages, a page has many lines. A line has many words. A word has only one token.",
    }
    expected_keys = {
        "extracted_facts",
        "relational_schema",
        "sql_ddl",
        "mermaid_erd",
        "unresolved_items",
        "diagnostics",
    }

    outputs_by_model = {}
    try:
        for mode_env, expected_suffix in (
            (None, "models/relation_distilbert_v2/best_model"),
            ("v3_cand_c", "models/relation_distilbert_v3_cand_c/best_model"),
        ):
            if mode_env is None:
                monkeypatch.delenv(REL_MODEL_ENV_VAR, raising=False)
            else:
                monkeypatch.setenv(REL_MODEL_ENV_VAR, mode_env)
            get_pipeline.cache_clear()
            client = TestClient(app)

            health = client.get("/api/health").json()
            assert health["status"] == "ok"
            assert health["rel_model"] == expected_suffix

            pipe = get_pipeline()
            assert pipe.rel_confidence_threshold == 0.55
            assert set(pipe.rel_id2label.values()) == {
                "NO_RELATION",
                "1:1",
                "1:N",
                "N:1",
                "M:N",
                "UNKNOWN",
            }

            outputs_by_model[expected_suffix] = {}
            for name, prompt in examples.items():
                res = client.post("/api/generate-erd", json={"text": prompt})
                assert res.status_code == 200
                data = res.json()
                assert expected_keys.issubset(data.keys())
                conn = sqlite3.connect(":memory:")
                conn.execute("PRAGMA foreign_keys = ON;")
                conn.executescript(data["sql_ddl"])
                conn.close()
                outputs_by_model[expected_suffix][name] = data
    finally:
        monkeypatch.delenv(REL_MODEL_ENV_VAR, raising=False)
        get_pipeline.cache_clear()

    # Verify key expected behavior in each model
    def _rels(data):
        ents = {e["id"]: e["canonical_hint"] for e in data["extracted_facts"]["entities"]}
        return {
            (ents[r["source_entity_id"]], ents[r["target_entity_id"]]): r["cardinality"]
            for r in data["extracted_facts"]["relationships"]
        }

    v2_out = outputs_by_model["models/relation_distilbert_v2/best_model"]
    c_out = outputs_by_model["models/relation_distilbert_v3_cand_c/best_model"]
    assert _rels(v2_out["Library"])[("member", "book")] == "UNKNOWN"
    assert _rels(c_out["Library"])[("member", "book")] == "M:N"
    assert _rels(v2_out["Inventory"])[("supplier", "item")] == "M:N"
    assert _rels(c_out["Inventory"])[("supplier", "item")] == "M:N"


def test_university_multi_sentence_student_course_no_duplicate_fk_or_conflict():
    """Reconcile cross-sentence M:N + reciprocal 1:N into a single M:N junction table."""
    import sqlite3

    client = TestClient(app)
    prompt = (
        "A university has multiple departments. Each department offers multiple courses. "
        "Students enroll in courses, and each student can enroll in multiple courses. "
        "Each course can have multiple students."
    )
    res = client.post("/api/generate-erd", json={"text": prompt})
    assert res.status_code == 200
    data = res.json()

    entities = {e["id"]: e["canonical_hint"] for e in data["extracted_facts"]["entities"]}
    assert set(entities.values()) == {"university", "department", "course", "student"}

    rels = data["extracted_facts"]["relationships"]
    assert len(rels) == 3
    rel_pairs = [
        ({entities[r["source_entity_id"]], entities[r["target_entity_id"]]}, r["cardinality"])
        for r in rels
    ]
    assert ({"university", "department"}, "1:N") in rel_pairs
    assert ({"department", "course"}, "1:N") in rel_pairs
    assert ({"student", "course"}, "M:N") in rel_pairs

    schema = data["relational_schema"]
    tables = {t["name"]: t for t in schema["tables"]}
    assert list(tables).count("student_course") == 1
    assert tables["student_course"]["is_junction"] is True
    assert [c["name"] for c in tables["student"]["columns"]] == ["student_id"]
    assert len(schema["relationship_constraints"]) == 3
    assert len(schema["foreign_keys"]) == 4

    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(data["sql_ddl"])
    conn.close()


def test_unknown_cardinality_clarification_overrides_and_reset_end_to_end():
    """Verify UNKNOWN preservation, all 4 override cardinalities, multi-rel revision, and reset."""
    import sqlite3

    client = TestClient(app)

    # 1. Start from an initial /api/generate-erd response on Library (member -> book is UNKNOWN at 0.55)
    prompt = (
        "A library has multiple books. "
        "A member can borrow multiple books, and each book can be borrowed by many members."
    )
    gen_res = client.post("/api/generate-erd", json={"text": prompt})
    assert gen_res.status_code == 200
    base = gen_res.json()
    base_facts = base["extracted_facts"]

    # Confirm member <-> book is UNKNOWN initially and no member_book junction exists yet
    ents = {e["id"]: e["canonical_hint"] for e in base_facts["entities"]}
    unk_rel = next(r for r in base_facts["relationships"] if r["cardinality"] == "UNKNOWN")
    assert {ents[unk_rel["source_entity_id"]], ents[unk_rel["target_entity_id"]]} == {"member", "book"}
    assert len(base["unresolved_items"]) == 1
    assert not any(t["is_junction"] for t in base["relational_schema"]["tables"])

    # 2. Test all 4 cardinality overrides via /api/rebuild-schema and verify SQL + Mermaid + tables
    for card in ("1:1", "1:N", "N:1", "M:N"):
        rb = client.post(
            "/api/rebuild-schema",
            json={
                "extracted_facts": base_facts,
                "cardinality_overrides": {unk_rel["id"]: card},
            },
        )
        assert rb.status_code == 200
        d = rb.json()
        assert d["unresolved_items"] == []
        rel_out = next(r for r in d["extracted_facts"]["relationships"] if r["id"] == unk_rel["id"])
        assert rel_out["cardinality"] == card
        assert rel_out["original_cardinality"] == "UNKNOWN"
        assert rel_out["decision_source"] == "user_clarified"

        if card == "1:1":
            assert "UNIQUE" in d["sql_ddl"]
            assert "||--||" in d["mermaid_erd"]
        elif card == "1:N":
            assert any(rc["implementation"] == "fk_on_target" and rc["source_relationship_id"] == unk_rel["id"] for rc in d["relational_schema"]["relationship_constraints"])
            assert "||--o{" in d["mermaid_erd"]
        elif card == "N:1":
            assert any(rc["implementation"] == "fk_on_source" and rc["source_relationship_id"] == unk_rel["id"] for rc in d["relational_schema"]["relationship_constraints"])
            assert "}o--||" in d["mermaid_erd"]
        elif card == "M:N":
            j_tbls = [t for t in d["relational_schema"]["tables"] if t["is_junction"]]
            assert len(j_tbls) == 1
            assert f"PRIMARY KEY ({', '.join(c['name'] for c in j_tbls[0]['columns'])})" in d["sql_ddl"]

        conn = sqlite3.connect(":memory:")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(d["sql_ddl"])
        conn.close()

    # 3. Reset back to UNKNOWN restores unresolved_items and removes junction/FK
    reset_res = client.post(
        "/api/rebuild-schema",
        json={
            "extracted_facts": base_facts,
            "cardinality_overrides": {unk_rel["id"]: "UNKNOWN"},
        },
    )
    assert reset_res.status_code == 200
    rd = reset_res.json()
    assert len(rd["unresolved_items"]) == 1
    assert not any(t["is_junction"] for t in rd["relational_schema"]["tables"])

    # 4. Multiple UNKNOWN relationships: resolve one while preserving the second, then revise & resolve both
    two_unk_facts = {
        "schema_version": "1.0.0",
        "input": base_facts["input"],
        "entities": [
            {"id": "ent_a", "raw_name": "traveler", "canonical_hint": "traveler", "confidence": 0.95, "evidence": base_facts["entities"][0]["evidence"]},
            {"id": "ent_b", "raw_name": "villa", "canonical_hint": "villa", "confidence": 0.95, "evidence": base_facts["entities"][0]["evidence"]},
            {"id": "ent_c", "raw_name": "guide", "canonical_hint": "guide", "confidence": 0.95, "evidence": base_facts["entities"][0]["evidence"]},
        ],
        "attributes": [],
        "relationships": [
            {"id": "rel_u1", "source_entity_id": "ent_a", "target_entity_id": "ent_b", "predicate_text": "books", "cardinality": "UNKNOWN", "cardinality_confidence": 0.45, "existence_confidence": 0.9},
            {"id": "rel_u2", "source_entity_id": "ent_b", "target_entity_id": "ent_c", "predicate_text": "assigns", "cardinality": "UNKNOWN", "cardinality_confidence": 0.42, "existence_confidence": 0.9},
        ],
        "ambiguities": [],
    }
    step1 = client.post(
        "/api/rebuild-schema",
        json={"extracted_facts": two_unk_facts, "cardinality_overrides": {"rel_u1": "1:N"}},
    ).json()
    assert [u["source_ir_id"] for u in step1["unresolved_items"]] == ["rel_u2"]
    assert len(step1["relational_schema"]["foreign_keys"]) == 1

    # Revise rel_u1 from 1:N -> M:N and also resolve rel_u2 -> N:1
    step2 = client.post(
        "/api/rebuild-schema",
        json={"extracted_facts": two_unk_facts, "cardinality_overrides": {"rel_u1": "M:N", "rel_u2": "N:1"}},
    ).json()
    assert step2["unresolved_items"] == []
    assert any(t["name"] == "traveler_villa" and t["is_junction"] for t in step2["relational_schema"]["tables"])
    assert any(rc["source_relationship_id"] == "rel_u2" and rc["cardinality"] == "N:1" for rc in step2["relational_schema"]["relationship_constraints"])


def test_inference_backend_selection_and_error_handling(monkeypatch, tmp_path):
    """Verify default pytorch, explicit onnx, invalid backend, missing ONNX, and Candidate C errors."""
    import builtins
    from src.api.main import get_pipeline
    from src.inference.pipeline import (
        DEFAULT_INFERENCE_BACKEND,
        DEFAULT_NER_MODEL_DIR,
        DEFAULT_ONNX_NER_MODEL_DIR,
        DEFAULT_ONNX_REL_MODEL_DIR,
        DEFAULT_REL_MODEL_DIR,
        INFERENCE_BACKEND_ENV_VAR,
        REL_MODEL_ENV_VAR,
        TextToERDPipeline,
        resolve_inference_backend,
        resolve_runtime_model_dirs,
    )

    client = TestClient(app)

    try:
        # 1. Default remains pytorch
        monkeypatch.delenv(INFERENCE_BACKEND_ENV_VAR, raising=False)
        monkeypatch.delenv(REL_MODEL_ENV_VAR, raising=False)
        get_pipeline.cache_clear()
        assert resolve_inference_backend() == DEFAULT_INFERENCE_BACKEND == "pytorch"
        assert resolve_runtime_model_dirs() == ("pytorch", DEFAULT_NER_MODEL_DIR, DEFAULT_REL_MODEL_DIR)
        h_pt = client.get("/api/health").json()
        assert h_pt["status"] == "ok"
        assert h_pt["inference_backend"] == "pytorch"

        # 2. Explicit ONNX selection via environment variable
        monkeypatch.setenv(INFERENCE_BACKEND_ENV_VAR, "onnx")
        get_pipeline.cache_clear()
        assert resolve_inference_backend() == "onnx"
        assert resolve_runtime_model_dirs() == ("onnx", DEFAULT_ONNX_NER_MODEL_DIR, DEFAULT_ONNX_REL_MODEL_DIR)
        h_ox = client.get("/api/health").json()
        assert h_ox["status"] == "ok"
        assert h_ox["inference_backend"] == "onnx"
        assert h_ox["ner_model"] == str(DEFAULT_ONNX_NER_MODEL_DIR)
        assert h_ox["rel_model"] == str(DEFAULT_ONNX_REL_MODEL_DIR)
        ox_pipe = get_pipeline()
        assert ox_pipe.rel_confidence_threshold == 0.55
        assert ox_pipe.use_multi_mention_relations is True
        assert set(ox_pipe.rel_id2label.values()) == {"NO_RELATION", "1:1", "1:N", "N:1", "M:N", "UNKNOWN"}
        for tok, expected_id in [("[E1]", 30522), ("[/E1]", 30523), ("[E2]", 30524), ("[/E2]", 30525)]:
            assert ox_pipe.rel_tokenizer.convert_tokens_to_ids(tok) == expected_id

        # 3. Candidate C incompatibility with ONNX fails clearly (no silent fallback)
        monkeypatch.setenv(REL_MODEL_ENV_VAR, "v3_cand_c")
        get_pipeline.cache_clear()
        with pytest.raises(ValueError, match="Candidate C"):
            resolve_runtime_model_dirs()
        h_cfg = client.get("/api/health").json()
        assert h_cfg["status"] == "configuration_error"
        res_cfg = client.post("/api/generate-erd", json={"text": "A university has many departments."})
        assert res_cfg.status_code == 400
        assert "Candidate C" in res_cfg.json()["detail"]

        # 4. Invalid inference backend fails clearly
        monkeypatch.delenv(REL_MODEL_ENV_VAR, raising=False)
        monkeypatch.setenv(INFERENCE_BACKEND_ENV_VAR, "tensorrt")
        get_pipeline.cache_clear()
        with pytest.raises(ValueError, match="Unsupported TEXT_TO_ERD_INFERENCE_BACKEND"):
            resolve_inference_backend()
        assert client.get("/api/health").json()["status"] == "configuration_error"
        assert client.post("/api/generate-erd", json={"text": "A university has many departments."}).status_code == 400

        # 5. Missing ONNX artifact raises FileNotFoundError / 503 (never falls back to PyTorch)
        monkeypatch.setenv(INFERENCE_BACKEND_ENV_VAR, "onnx")
        missing_dir = tmp_path / "missing_onnx"
        with pytest.raises(FileNotFoundError, match="ONNX Model 2 export"):
            TextToERDPipeline(inference_backend="onnx", rel_model_dir=missing_dir)
        monkeypatch.setenv(REL_MODEL_ENV_VAR, str(missing_dir))
        get_pipeline.cache_clear()
        assert client.get("/api/health").json()["status"] == "missing_models"
        assert client.post("/api/generate-erd", json={"text": "A university has many departments."}).status_code == 503

        # 6. Missing onnxruntime package fails clearly instead of falling back
        monkeypatch.delenv(REL_MODEL_ENV_VAR, raising=False)
        orig_import = builtins.__import__

        def _block_ort(name, *args, **kwargs):
            if name == "onnxruntime":
                raise ImportError("mocked missing onnxruntime")
            return orig_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _block_ort)
        with pytest.raises(RuntimeError, match="fallback to PyTorch is disabled"):
            TextToERDPipeline(inference_backend="onnx")
    finally:
        monkeypatch.delenv(INFERENCE_BACKEND_ENV_VAR, raising=False)
        monkeypatch.delenv(REL_MODEL_ENV_VAR, raising=False)
        get_pipeline.cache_clear()


@pytest.mark.skipif(not MODELS_PRESENT, reason="Trained DistilBERT checkpoints not yet placed in models/")
def test_onnx_vs_pytorch_full_eight_examples_and_api_parity(monkeypatch):
    """Compare PyTorch vs ONNX end-to-end across all 8 regression examples and /api/rebuild-schema."""
    import sqlite3
    from src.api.main import get_pipeline
    from src.inference.pipeline import INFERENCE_BACKEND_ENV_VAR, REL_MODEL_ENV_VAR

    examples = {
        "University": (
            "A university has many departments, and each department has a name and building. "
            "Each department offers multiple courses with a unique course code, title, and credits. "
            "A department also has many students, where each student has a full name, email, and phone number. "
            "Students enroll in many courses, and each course can have many students."
        ),
        "E-Commerce": (
            "Customers create accounts with a unique email and shipping address. "
            "A customer can place many orders, where each order records an order date and total amount. "
            "Each order contains one or more order items, and each order item references a product with a quantity and unit price."
        ),
        "Hospital": (
            "A hospital employs many doctors, and each doctor belongs to one medical department. "
            "Each doctor has a full name, specialty, and unique license number. "
            "A patient can book multiple appointments with doctors, and each appointment has an appointment date and notes."
        ),
        "Teacher-Student": (
            "A Teacher has multiple Students. A student has multiple subjects. "
            "A Student has a name, address, student id. "
            "A subject has multiple Chapters. A chapter has multiple pages."
        ),
        "Library": (
            "A library has multiple books. "
            "A member can borrow multiple books, and each book can be borrowed by many members."
        ),
        "Inventory": (
            "A warehouse stores many items. "
            "A supplier provides multiple items, and each item can be supplied by many suppliers."
        ),
        "Airline": (
            "An airline operates many flights. "
            "A passenger can book multiple flights, and each flight can carry many passengers."
        ),
        "Book-Page-Line": (
            "A student has many book. A book has many pages, a page has many lines. "
            "A line has many words. A word has only one token."
        ),
    }

    client = TestClient(app)
    results_by_backend: dict[str, dict[str, dict]] = {}
    try:
        for backend in ("pytorch", "onnx"):
            monkeypatch.delenv(REL_MODEL_ENV_VAR, raising=False)
            monkeypatch.setenv(INFERENCE_BACKEND_ENV_VAR, backend)
            get_pipeline.cache_clear()
            assert client.get("/api/health").json()["inference_backend"] == backend

            results_by_backend[backend] = {}
            for name, prompt in examples.items():
                res = client.post("/api/generate-erd", json={"text": prompt})
                assert res.status_code == 200
                data = res.json()
                conn = sqlite3.connect(":memory:")
                conn.execute("PRAGMA foreign_keys = ON;")
                conn.executescript(data["sql_ddl"])
                conn.close()
                results_by_backend[backend][name] = data

            # Also confirm /api/rebuild-schema works seamlessly after ONNX /api/generate-erd
            lib = results_by_backend[backend]["Library"]
            unk_rel = next(
                r for r in lib["extracted_facts"]["relationships"] if r["cardinality"] == "UNKNOWN"
            )
            rb = client.post(
                "/api/rebuild-schema",
                json={
                    "extracted_facts": lib["extracted_facts"],
                    "cardinality_overrides": {unk_rel["id"]: "M:N"},
                },
            )
            assert rb.status_code == 200
            assert rb.json()["unresolved_items"] == []
            assert any(t["name"] == "member_book" and t["is_junction"] for t in rb.json()["relational_schema"]["tables"])
    finally:
        monkeypatch.delenv(INFERENCE_BACKEND_ENV_VAR, raising=False)
        monkeypatch.delenv(REL_MODEL_ENV_VAR, raising=False)
        get_pipeline.cache_clear()

    for name in examples:
        pt = results_by_backend["pytorch"][name]
        ox = results_by_backend["onnx"][name]

        pt_ents = [e["canonical_hint"] for e in pt["extracted_facts"]["entities"]]
        ox_ents = [e["canonical_hint"] for e in ox["extracted_facts"]["entities"]]
        assert pt_ents == ox_ents, f"{name}: entities mismatch"

        pt_attrs = [(a["raw_name"], a["entity_id"]) for a in pt["extracted_facts"]["attributes"]]
        ox_attrs = [(a["raw_name"], a["entity_id"]) for a in ox["extracted_facts"]["attributes"]]
        assert pt_attrs == ox_attrs, f"{name}: attributes mismatch"

        pt_rels = pt["extracted_facts"]["relationships"]
        ox_rels = ox["extracted_facts"]["relationships"]
        assert len(pt_rels) == len(ox_rels), f"{name}: rel count mismatch"
        for pr, xr in zip(pt_rels, ox_rels):
            assert pr["source_entity_id"] == xr["source_entity_id"]
            assert pr["target_entity_id"] == xr["target_entity_id"]
            assert pr["cardinality"] == xr["cardinality"]
            assert abs(pr["cardinality_confidence"] - xr["cardinality_confidence"]) <= 1e-3

        assert pt["unresolved_items"] == ox["unresolved_items"]
        assert pt["relational_schema"]["tables"] == ox["relational_schema"]["tables"]
        assert pt["relational_schema"]["foreign_keys"] == ox["relational_schema"]["foreign_keys"]
        assert pt["mermaid_erd"] == ox["mermaid_erd"]
        assert pt["sql_ddl"] == ox["sql_ddl"]


def test_cors_origins_parsing_and_validation():
    from src.api.main import DEFAULT_CORS_ORIGINS, resolve_cors_origins

    assert resolve_cors_origins("") == DEFAULT_CORS_ORIGINS
    assert resolve_cors_origins("https://app.pages.dev/, http://localhost:5173 ") == [
        "https://app.pages.dev",
        "http://localhost:5173",
    ]
    with pytest.raises(ValueError, match="Wildcard"):
        resolve_cors_origins("*")
    with pytest.raises(ValueError, match="Invalid origin"):
        resolve_cors_origins("not-a-url")
    with pytest.raises(ValueError, match="must not include a path"):
        resolve_cors_origins("https://app.pages.dev/subpath")


@pytest.mark.skipif(not MODELS_PRESENT, reason="ONNX exports not present")
def test_onnx_startup_works_without_torch_installed():
    """Verify ONNX backend imports and runs cleanly in a subprocess where torch is unavailable."""
    import subprocess
    import sys

    code = (
        "import sys; sys.modules['torch'] = None; "
        "from src.api.main import app; "
        "from src.inference.pipeline import TextToERDPipeline; "
        "p = TextToERDPipeline(inference_backend='onnx'); "
        "r = p.run('A university has many departments. Each department offers multiple courses.'); "
        "assert [t['name'] for t in r['relational_schema']['tables']] == ['university', 'department', 'course']"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
