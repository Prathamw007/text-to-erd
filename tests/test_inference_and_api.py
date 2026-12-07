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
