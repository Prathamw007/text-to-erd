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
