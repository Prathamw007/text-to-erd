"""Regression tests for generalizable semantic entity/attribute/relationship refinement."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import app, get_pipeline

MODELS_PRESENT = (
    Path("models/ner_distilbert_smoke/best_model").exists()
    and Path("models/relation_distilbert_v2/best_model").exists()
)
ONNX_MODELS_PRESENT = (
    Path("models/onnx/ner_smoke/model.onnx").exists()
    and Path("models/onnx/relation_v2/model.onnx").exists()
)

BOOKSTORE_PROMPT = (
    "A company wants to develop an online bookstore where users can browse books, "
    "place orders, and make payments. The system should also allow authors and "
    "publishers to manage their book listings. The bookstore must track inventory, "
    "customer details, and order history."
)


def _exec_sqlite(sql_ddl: str) -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(sql_ddl)
    conn.close()


@pytest.mark.skipif(not MODELS_PRESENT, reason="Trained DistilBERT checkpoints not present")
def test_bookstore_removes_contextual_noise_promotes_transactions_and_links_domain_entities():
    client = TestClient(app)
    res = client.post("/api/generate-erd", json={"text": BOOKSTORE_PROMPT})
    assert res.status_code == 200, res.text
    data = res.json()

    table_names = {t["name"] for t in data["relational_schema"]["tables"]}
    assert {"user", "book", "order", "payment", "author", "publisher"} == table_names
    for spurious in ("company", "online", "bookstore", "system", "company_online", "book_listing"):
        assert spurious not in table_names

    facts = data["extracted_facts"]
    ents = {e["id"]: e["canonical_hint"] for e in facts["entities"]}
    rel_pairs = {(ents[r["source_entity_id"]], ents[r["target_entity_id"]]) for r in facts["relationships"]}
    assert ("user", "book") in rel_pairs
    assert ("user", "order") in rel_pairs
    assert ("user", "payment") in rel_pairs
    assert ("author", "book") in rel_pairs
    assert ("publisher", "book") in rel_pairs

    _exec_sqlite(data["sql_ddl"])

    # Verify interactive UNKNOWN clarification still rebuilds Bookstore relationships cleanly
    unk_rel = next(
        r
        for r in facts["relationships"]
        if r["cardinality"] == "UNKNOWN"
        and ents[r["source_entity_id"]] == "author"
        and ents[r["target_entity_id"]] == "book"
    )
    rb = client.post(
        "/api/rebuild-schema",
        json={
            "extracted_facts": facts,
            "cardinality_overrides": {unk_rel["id"]: "M:N"},
        },
    )
    assert rb.status_code == 200, rb.text
    rb_data = rb.json()
    assert any(t["is_junction"] and {"author", "book"} <= set(t["name"].split("_")) for t in rb_data["relational_schema"]["tables"])
    _exec_sqlite(rb_data["sql_ddl"])


@pytest.mark.skipif(not MODELS_PRESENT, reason="Trained DistilBERT checkpoints not present")
def test_contextual_vs_domain_role_generalization_tests_a_through_d():
    get_pipeline.cache_clear()
    pipe = get_pipeline()

    # Test A: Company requesting HR platform -> company/application/platform excluded, Employee/Department/LeaveRequest kept
    test_a = (
        "A company wants to develop an employee management platform. The application should "
        "allow employees and managers to update profiles, submit leave requests, and check "
        "schedules. Each employee belongs to a department. The company must track attendance, "
        "salary payments, and employee records."
    )
    res_a = pipe.run(test_a)
    tables_a = {t["name"] for t in res_a["relational_schema"]["tables"]}
    assert {"employee", "manager", "leave_request", "department"} <= tables_a
    for ctx_noise in ("company", "application", "employee_management_platform", "platform"):
        assert ctx_noise not in tables_a
    _exec_sqlite(res_a["sql_ddl"])

    # Test B: Hospital requesting appointment app -> hospital & appointment_management excluded
    test_b = (
        "A hospital wants to develop an appointment management system where patients can "
        "book appointments with doctors and receive notifications. The hospital must maintain "
        "patient records and appointment history."
    )
    res_b = pipe.run(test_b)
    tables_b = {t["name"] for t in res_b["relational_schema"]["tables"]}
    assert {"patient", "appointment", "doctor"} == tables_b
    _exec_sqlite(res_b["sql_ddl"])

    # Test C: Genuine Company entity with attributes & employees preserved while Application is excluded
    test_c = (
        "An application must maintain profiles for multiple companies. Each company has a "
        "legal name, registration number, and address. A company can employ multiple employees."
    )
    res_c = pipe.run(test_c)
    tables_c = {t["name"] for t in res_c["relational_schema"]["tables"]}
    assert {"profile", "company", "employee"} == tables_c
    assert "application" not in tables_c
    cols_c = {t["name"]: {c["name"] for c in t["columns"]} for t in res_c["relational_schema"]["tables"]}
    assert {"legal_name", "registration_number", "address"} <= cols_c["company"]
    _exec_sqlite(res_c["sql_ddl"])

    # Test D: Genuine Multi-Bookstore marketplace preserves Bookstore + opening hours while removing Online modifier
    test_d = (
        "An online marketplace manages multiple independent bookstores. Each bookstore has "
        "an address, opening hours, and inventory. Customers can purchase books from these bookstores."
    )
    res_d = pipe.run(test_d)
    tables_d = {t["name"] for t in res_d["relational_schema"]["tables"]}
    assert {"bookstore", "customer", "book"} <= tables_d
    assert "online" not in tables_d
    cols_d = {t["name"]: {c["name"] for c in t["columns"]} for t in res_d["relational_schema"]["tables"]}
    assert {"address", "opening_hours", "inventory"} <= cols_d["bookstore"]
    _exec_sqlite(res_d["sql_ddl"])


@pytest.mark.skipif(not ONNX_MODELS_PRESENT, reason="Exported ONNX models not present")
def test_semantic_refiner_preserves_pytorch_onnx_parity():
    from src.inference.pipeline import TextToERDPipeline

    pt_pipe = TextToERDPipeline(inference_backend="pytorch")
    onnx_pipe = TextToERDPipeline(inference_backend="onnx")

    pt_res = pt_pipe.run(BOOKSTORE_PROMPT)
    onnx_res = onnx_pipe.run(BOOKSTORE_PROMPT)

    assert [e["canonical_hint"] for e in pt_res["extracted_facts"]["entities"]] == [
        e["canonical_hint"] for e in onnx_res["extracted_facts"]["entities"]
    ]
    assert [t["name"] for t in pt_res["relational_schema"]["tables"]] == [
        t["name"] for t in onnx_res["relational_schema"]["tables"]
    ]
    assert [
        (r["source_entity_id"], r["target_entity_id"], r["cardinality"])
        for r in pt_res["extracted_facts"]["relationships"]
    ] == [
        (r["source_entity_id"], r["target_entity_id"], r["cardinality"])
        for r in onnx_res["extracted_facts"]["relationships"]
    ]


SEMANTIC_V2_PRESENT = (
    Path("models/ner_distilbert_semantic_v2/best_model").exists()
    and Path("models/relation_distilbert_semantic_v2/best_model").exists()
)


@pytest.mark.skipif(not SEMANTIC_V2_PRESENT, reason="Experimental semantic_v2 candidate checkpoints not present")
def test_experimental_semantic_v2_candidates_end_to_end_without_changing_defaults():
    from src.inference.pipeline import DEFAULT_NER_MODEL_DIR, DEFAULT_REL_MODEL_DIR, TextToERDPipeline

    # Verify production defaults remain unchanged
    assert DEFAULT_NER_MODEL_DIR == Path("models/ner_distilbert_smoke/best_model")
    assert DEFAULT_REL_MODEL_DIR == Path("models/relation_distilbert_v2/best_model")

    pipe = TextToERDPipeline(
        ner_model_dir=Path("models/ner_distilbert_semantic_v2/best_model"),
        rel_model_dir=Path("models/relation_distilbert_semantic_v2/best_model"),
    )
    bs = pipe.run(BOOKSTORE_PROMPT)
    bs_tables = {t["name"] for t in bs["relational_schema"]["tables"]}
    assert bs_tables == {"user", "book", "order", "payment", "author", "publisher"}
    _exec_sqlite(bs["sql_ddl"])

    test_c = pipe.run(
        "An application must maintain profiles for multiple companies. Each company has a "
        "legal name, registration number, and address. A company can employ multiple employees."
    )
    assert {t["name"] for t in test_c["relational_schema"]["tables"]} == {"profile", "company", "employee"}
    _exec_sqlite(test_c["sql_ddl"])


SEMANTIC_V3_PRESENT = (
    Path("models/ner_distilbert_semantic_v3/best_model").exists()
    and Path("models/relation_distilbert_semantic_v3/best_model").exists()
)


@pytest.mark.skipif(not MODELS_PRESENT, reason="Trained DistilBERT checkpoints not present")
def test_diverse_real_world_domains_and_styles_with_sqlite():
    """Verify diverse non-repetitive prompts across domains and writing styles (including verification.txt scenarios)."""
    get_pipeline.cache_clear()
    prod_pipe = get_pipeline()

    # 1. Hospital (verification.txt style): coordinated objects "many doctors and many departments" must NOT create doctor_department junction
    hosp_v = prod_pipe.run(
        "One hospital can have many doctors and many departments. "
        "One department may have many doctors, and each doctor works in one department. "
        "Patients visit a hospital. A doctor looks at many patients, and a patient can have many appointments with many doctors."
    )
    hosp_tables = {t["name"] for t in hosp_v["relational_schema"]["tables"]}
    assert "doctor_department" not in hosp_tables
    assert {"hospital", "doctor", "department", "patient", "appointment"} <= hosp_tables
    _exec_sqlite(hosp_v["sql_ddl"])

    # 2. Clinic & Pharmacy (verification.txt style): no false pharmacist_patient junction
    clinic_v = prod_pipe.run(
        "One clinic can have many pharmacists and many patients. Each pharmacist works in one clinic. "
        "A patient visits a clinic and can receive many prescriptions. "
        "One prescription can have many medicines, and one pharmacist can dispense many medicines."
    )
    clinic_tables = {t["name"] for t in clinic_v["relational_schema"]["tables"]}
    assert "pharmacist_patient" not in clinic_tables
    assert {"clinic", "pharmacist", "patient", "prescription", "medicine"} == clinic_tables
    _exec_sqlite(clinic_v["sql_ddl"])

    # 3. Food Delivery: alias unification (food_order -> order, delivery_driver -> driver) + no startup/platform/pay noise
    food = prod_pipe.run(
        "A startup wants to launch a food delivery platform where customers browse restaurants, place food orders, and pay online. "
        "Each restaurant offers multiple menu items with a name and price. "
        "A delivery driver delivers many orders, and each order is assigned to one driver."
    )
    food_tables = {t["name"] for t in food["relational_schema"]["tables"]}
    assert {"customer", "restaurant", "order", "menu_item", "driver"} == food_tables
    assert all(a["raw_name"].lower() != "pay" for a in food["extracted_facts"]["attributes"])
    _exec_sqlite(food["sql_ddl"])

    # 4. Airline: no spurious 'day' table and no duplicate passenger -> ticket relationships
    airline = prod_pipe.run(
        "An airline operates a fleet of aircraft and schedules multiple flights every day. "
        "Each flight uses one aircraft and departs from an airport. "
        "Passengers purchase tickets for flights, where each ticket has a seat number and fare. "
        "A passenger can buy many tickets, and each ticket belongs to one flight."
    )
    airline_tables = {t["name"] for t in airline["relational_schema"]["tables"]}
    assert "day" not in airline_tables
    a_ents = {e["id"]: e["canonical_hint"] for e in airline["extracted_facts"]["entities"]}
    pt_rels = [
        r
        for r in airline["extracted_facts"]["relationships"]
        if {a_ents[r["source_entity_id"]], a_ents[r["target_entity_id"]]} == {"passenger", "ticket"}
    ]
    assert len(pt_rels) == 1
    _exec_sqlite(airline["sql_ddl"])

    # 5. Real Estate: no spurious 'sale' table from "for sale"
    re_res = prod_pipe.run(
        "Agents represent multiple sellers and list properties for sale. "
        "Each property has an address, square footage, and asking price, and is listed by one agent. "
        "Buyers can schedule multiple viewings for properties, and each viewing is for one property and one buyer."
    )
    assert "sale" not in {t["name"] for t in re_res["relational_schema"]["tables"]}
    _exec_sqlite(re_res["sql_ddl"])

    # 6. Inventory: ", each with a warehouse code and location" attaches cleanly to warehouse
    inv = prod_pipe.run(
        "A logistics firm maintains multiple warehouses, each with a warehouse code and location. "
        "Suppliers deliver products to warehouses. A product can be supplied by many suppliers, and each supplier provides many products."
    )
    inv_ents = {e["id"]: e["canonical_hint"] for e in inv["extracted_facts"]["entities"]}
    inv_attrs = {a["raw_name"]: inv_ents.get(a["entity_id"]) for a in inv["extracted_facts"]["attributes"]}
    assert inv_attrs.get("warehouse code") == "warehouse"
    assert inv_attrs.get("location") == "warehouse"
    _exec_sqlite(inv["sql_ddl"])

    # 7. Online Course: no single-char 'e' table from "e-learning" and no enrolled_student duplicate
    course = prod_pipe.run(
        "Instructors publish courses on an e-learning platform. Each course is divided into multiple lessons. "
        "Students enroll in multiple courses, and each course can have many enrolled students. "
        "When a student completes a course, the student earns one certificate with a unique certificate code and issue date."
    )
    course_tables = {t["name"] for t in course["relational_schema"]["tables"]}
    assert "e" not in course_tables
    assert "enrolled_student" not in course_tables
    _exec_sqlite(course["sql_ddl"])

    # 8. Experimental semantic_v3 verification on Clinic/Pharmacy + Airline (if checkpoints present)
    if SEMANTIC_V3_PRESENT:
        from src.inference.pipeline import TextToERDPipeline

        v3_pipe = TextToERDPipeline(
            ner_model_dir=Path("models/ner_distilbert_semantic_v3/best_model"),
            rel_model_dir=Path("models/relation_distilbert_semantic_v3/best_model"),
        )
        c3 = v3_pipe.run(
            "One clinic can have many pharmacists and many patients. Each pharmacist works in one clinic. "
            "A patient visits a clinic and can receive many prescriptions. "
            "One prescription can have many medicines, and one pharmacist can dispense many medicines."
        )
        c3_ents = {e["id"]: e["canonical_hint"] for e in c3["extracted_facts"]["entities"]}
        c3_rels = {
            (c3_ents[r["source_entity_id"]], c3_ents[r["target_entity_id"]]): r["cardinality"]
            for r in c3["extracted_facts"]["relationships"]
        }
        assert c3_rels.get(("pharmacist", "clinic")) == "N:1"
        # Either equivalent orientation (clinic->patient 1:N or patient->clinic N:1 via 'visits')
        assert c3_rels.get(("clinic", "patient")) == "1:N" or c3_rels.get(("patient", "clinic")) == "N:1"
        assert c3_rels.get(("patient", "prescription")) == "1:N"
        assert c3_rels.get(("prescription", "medicine")) == "1:N"
        assert c3_rels.get(("medicine", "pharmacist")) == "N:1"
        _exec_sqlite(c3["sql_ddl"])


