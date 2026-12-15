"""Regression tests for P1.3: General Entity Normalization via spaCy lemmatization."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.engine.schema_generator import (
    generate_relational_schema,
    normalize_table_name,
    singularize_token,
)

ONNX_MODELS_PRESENT = (
    Path("models/onnx/ner_wave3/model.onnx").exists()
    and Path("models/onnx/relation_wave3/model.onnx").exists()
)


def test_required_and_classical_irregular_plurals():
    cases = [
        ("people", "person"),
        ("children", "child"),
        ("criteria", "criterion"),
        ("indices", "index"),
        ("indexes", "index"),
        ("matrices", "matrix"),
        ("taxa", "taxon"),
        ("alumni", "alumnus"),
        # Additional irregular & classical plurals via spaCy lexicon (no manual list)
        ("analyses", "analysis"),
        ("diagnoses", "diagnosis"),
        ("hypotheses", "hypothesis"),
        ("phenomena", "phenomenon"),
        ("herbaria", "herbarium"),
        ("curricula", "curriculum"),
        ("fungi", "fungus"),
        ("nuclei", "nucleus"),
        ("radii", "radius"),
        ("stimuli", "stimulus"),
        ("syllabi", "syllabus"),
        ("cacti", "cactus"),
        ("vertices", "vertex"),
        ("appendices", "appendix"),
        ("mice", "mouse"),
        ("geese", "goose"),
        ("men", "man"),
        ("women", "woman"),
        ("feet", "foot"),
        ("teeth", "tooth"),
        ("oxen", "ox"),
        ("leaves", "leaf"),
        ("knives", "knife"),
        ("wives", "wife"),
        ("wolves", "wolf"),
        ("shelves", "shelf"),
        ("halves", "half"),
        ("lives", "life"),
        ("heroes", "hero"),
        ("potatoes", "potato"),
        ("quizzes", "quiz"),
    ]
    for plural, expected in cases:
        assert normalize_table_name(plural) == expected, f"{plural} -> {normalize_table_name(plural)}"
        assert normalize_table_name(expected) == expected, f"idempotency failed on {expected}"


def test_regular_plurals_and_oov_domain_terms():
    cases = [
        ("statuses", "status"),
        ("branches", "branch"),
        ("batches", "batch"),
        ("classes", "class"),
        ("addresses", "address"),
        ("courses", "course"),
        ("houses", "house"),
        ("warehouses", "warehouse"),
        ("policies", "policy"),
        ("libraries", "library"),
        ("companies", "company"),
        ("facilities", "facility"),
        ("categories", "category"),
        ("deliveries", "delivery"),
        ("activities", "activity"),
        ("properties", "property"),
        ("copies", "copy"),
        ("entries", "entry"),
        ("securities", "security"),
        ("beneficiaries", "beneficiary"),
        ("boxes", "box"),
        ("taxes", "tax"),
        ("buses", "bus"),
        ("passes", "pass"),
        ("masses", "mass"),
        ("losses", "loss"),
        ("taxis", "taxi"),
        ("bonsais", "bonsai"),
        ("rooms", "room"),
        ("stations", "station"),
        ("devices", "device"),
        ("services", "service"),
        ("metrics", "metric"),
        ("clinics", "clinic"),
        ("topics", "topic"),
        # OOV domain neologisms & pluralized acronyms
        ("microservices", "microservice"),
        ("webhooks", "webhook"),
        ("watchmakers", "watchmaker"),
        ("glasshouses", "glasshouse"),
        ("shipwrecks", "shipwreck"),
        ("APIs", "api"),
        ("SKUs", "sku"),
        ("URLs", "url"),
        ("IDs", "id"),
        ("PDFs", "pdf"),
        ("CSVs", "csv"),
        ("skus", "sku"),
    ]
    for plural, expected in cases:
        assert normalize_table_name(plural) == expected, f"{plural} -> {normalize_table_name(plural)}"


def test_multi_word_entity_names():
    cases = [
        ("child taxa", "child_taxon"),
        ("evaluation criteria", "evaluation_criterion"),
        ("search indices", "search_index"),
        ("confusion matrices", "confusion_matrix"),
        ("delivery drivers", "delivery_driver"),
        ("bonsai trees", "bonsai_tree"),
        ("alumni associations", "alumni_association"),
        ("sales people", "sales_person"),
        ("sales orders", "sales_order"),
        ("REST APIs", "rest_api"),
        ("product SKUs", "product_sku"),
        ("AWS regions", "aws_region"),
        ("customer-addresses", "customer_address"),
        ("OrderStatuses", "order_status"),
    ]
    for raw, expected in cases:
        assert normalize_table_name(raw) == expected, f"{raw} -> {normalize_table_name(raw)}"


def test_invariant_and_domain_specific_terms_remain_unchanged():
    unchanged = [
        "status",
        "campus",
        "bus",
        "virus",
        "bonus",
        "focus",
        "radius",
        "alumnus",
        "analysis",
        "diagnosis",
        "thesis",
        "crisis",
        "basis",
        "axis",
        "series",
        "species",
        "chassis",
        "class",
        "address",
        "access",
        "process",
        "business",
        "progress",
        "glass",
        "lens",
        "canvas",
        "atlas",
        "gas",
        "alias",
        "bias",
        "data",
        "metadata",
        "media",
        "news",
        "physics",
        "economics",
        "analytics",
        "logistics",
        "electronics",
        "robotics",
        "diagnostics",
        "statistics",
        "aquaponics",
        "customs",
        "headquarters",
        "premises",
        "goods",
        "savings",
        "earnings",
        "belongings",
        "proceedings",
        "clothes",
        "means",
        "glasses",
        "staff",
        "aircraft",
        "bonsai",
    ]
    for term in unchanged:
        assert normalize_table_name(term) == term, f"{term} was mutated to {normalize_table_name(term)}"

    for acro in ("AWS", "SMS", "GPS", "DNS", "TLS", "HTTPS", "IOS"):
        assert normalize_table_name(acro) == acro.lower(), f"{acro} -> {normalize_table_name(acro)}"


def test_distinct_entities_are_not_accidentally_merged():
    distinct_pairs = [
        ("customs", "custom"),
        ("glasses", "glass"),
        ("savings", "saving"),
        ("goods", "good"),
        ("news", "new"),
        ("media", "medium"),
        ("data", "datum"),
        ("species", "specie"),
        ("series", "serie"),
        ("taxes", "taxis"),
        ("basis", "base"),
        ("axis", "axe"),
    ]
    for a, b in distinct_pairs:
        assert normalize_table_name(a) != normalize_table_name(b), (
            f"Distinct entities {a!r} and {b!r} merged to {normalize_table_name(a)!r}"
        )


def test_attribute_column_names_are_not_lemmatized_by_schema_generator():
    raw = "A course has credits, hours, case notes, and class schedules."

    def _ev(sub: str) -> dict:
        s = raw.index(sub)
        return {"text": sub, "start_char": s, "end_char": s + len(sub), "sentence_index": 0}

    facts = {
        "schema_version": "1.0.0",
        "input": {
            "raw_text": raw,
            "sentences": [{"sentence_index": 0, "text": raw, "start_char": 0, "end_char": len(raw)}],
        },
        "entities": [
            {"id": "ent_1", "raw_name": "courses", "canonical_hint": "course", "confidence": 0.99, "evidence": [_ev("course")]}
        ],
        "attributes": [
            {"id": "a1", "raw_name": "credits", "entity_id": "ent_1", "candidate_entity_ids": ["ent_1"], "is_identifier_hint": False, "confidence": 0.95, "evidence": _ev("credits")},
            {"id": "a2", "raw_name": "hours", "entity_id": "ent_1", "candidate_entity_ids": ["ent_1"], "is_identifier_hint": False, "confidence": 0.95, "evidence": _ev("hours")},
            {"id": "a3", "raw_name": "case notes", "entity_id": "ent_1", "candidate_entity_ids": ["ent_1"], "is_identifier_hint": False, "confidence": 0.95, "evidence": _ev("case notes")},
            {"id": "a4", "raw_name": "class schedules", "entity_id": "ent_1", "candidate_entity_ids": ["ent_1"], "is_identifier_hint": False, "confidence": 0.95, "evidence": _ev("class schedules")},
        ],
        "relationships": [],
        "ambiguities": [],
    }
    schema = generate_relational_schema(facts)
    tbl = schema["tables"][0]
    assert tbl["name"] == "course"
    col_names = {c["name"] for c in tbl["columns"]}
    assert {"credits", "hours", "case_notes", "class_schedules"} <= col_names


@pytest.mark.skipif(not ONNX_MODELS_PRESENT, reason="ONNX Wave 3 artifacts not present locally")
def test_cross_sentence_singular_and_plural_mentions_unify_end_to_end():
    from src.inference.pipeline import TextToERDPipeline

    pipe = TextToERDPipeline(inference_backend="onnx")

    # 1. Irregular plural criteria / criterion (BG-44 pattern)
    res_crit = pipe.run(
        "Each jury evaluates multiple criteria, and each criterion belongs to one jury. "
        "Each criterion has a weight and rubric title."
    )
    crit_tables = {t["name"] for t in res_crit["relational_schema"]["tables"]}
    assert "criteria" not in crit_tables
    assert {"jury", "criterion"} <= crit_tables

    # 2. Irregular plural children / child across sentences
    res_child = pipe.run(
        "A parent raises multiple children. Each child belongs to one parent and has a birth date."
    )
    child_tables = {t["name"] for t in res_child["relational_schema"]["tables"]}
    assert "children" not in child_tables
    assert {"parent", "child"} <= child_tables

    # 3. Irregular plural alumni / alumnus across sentences
    res_alum = pipe.run(
        "A college tracks multiple alumni. Each alumnus belongs to one college and has a graduation year."
    )
    alum_tables = {t["name"] for t in res_alum["relational_schema"]["tables"]}
    assert "alumni" not in alum_tables
    assert {"college", "alumnus"} <= alum_tables

    # 4. Irregular plural people / person across sentences
    res_people = pipe.run(
        "A household includes multiple people. Each person belongs to one household and has a full name."
    )
    people_tables = {t["name"] for t in res_people["relational_schema"]["tables"]}
    assert "people" not in people_tables
    assert {"household", "person"} <= people_tables
