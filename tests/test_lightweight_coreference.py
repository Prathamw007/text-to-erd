"""Regression tests for P1.4: Lightweight Cross-Sentence Coreference Resolution."""

from __future__ import annotations

from pathlib import Path

import pytest
import spacy

from src.engine.validator import validate_extracted_facts
from src.inference.coreference import (
    is_pronominal_entity_span,
    resolve_lightweight_coreferences,
)

NLP = spacy.load("en_core_web_sm")
ONNX_MODELS_PRESENT = (
    Path("models/onnx/ner_wave3/model.onnx").exists()
    and Path("models/onnx/relation_wave3/model.onnx").exists()
)


def _split_sents(raw: str) -> list[dict]:
    doc = NLP(raw)
    return [
        {
            "sentence_index": idx,
            "text": s.text,
            "start_char": s.start_char,
            "end_char": s.end_char,
        }
        for idx, s in enumerate(doc.sents)
    ]


def _make_entities(raw: str, sents: list[dict], specs: list[tuple[str, str, list[tuple[int, str]]]]) -> list[dict]:
    """specs: [(id, canonical_hint, [(sent_idx, surface_text), ...])]"""
    out = []
    for eid, canon, mentions in specs:
        evs = []
        for si, surf in mentions:
            s = sents[si]
            rel_idx = s["text"].index(surf)
            sc = s["start_char"] + rel_idx
            evs.append(
                {
                    "text": surf,
                    "start_char": sc,
                    "end_char": sc + len(surf),
                    "sentence_index": si,
                }
            )
        out.append(
            {
                "id": eid,
                "raw_name": mentions[0][1],
                "canonical_hint": canon,
                "confidence": 0.99,
                "evidence": evs,
            }
        )
    return out


def test_positive_clear_plural_and_distributive_references():
    # 1. "Each of them" -> unique plural antecedent (departments)
    t1 = "A university has multiple departments. Each of them offers several courses."
    s1 = _split_sents(t1)
    e1 = _make_entities(t1, s1, [
        ("ent_1", "university", [(0, "university")]),
        ("ent_2", "department", [(0, "departments")]),
        ("ent_3", "course", [(1, "courses")]),
    ])
    res1 = resolve_lightweight_coreferences(t1, s1, e1, NLP(t1))
    assert len(res1) == 1
    assert res1[0].entity_id == "ent_2"
    assert res1[0].text == "them"
    assert res1[0].role == "nominal"
    assert res1[0].expression == "each of them"
    assert t1[res1[0].start_char : res1[0].end_char] == "them"

    # 2. "They" -> unique plural antecedent (engineers)
    t2 = "A company employs several engineers. They work on multiple projects."
    s2 = _split_sents(t2)
    e2 = _make_entities(t2, s2, [
        ("ent_1", "company", [(0, "company")]),
        ("ent_2", "engineer", [(0, "engineers")]),
        ("ent_3", "project", [(1, "projects")]),
    ])
    res2 = resolve_lightweight_coreferences(t2, s2, e2, NLP(t2))
    assert len(res2) == 1
    assert res2[0].entity_id == "ent_2"
    assert res2[0].text == "They"
    assert res2[0].role == "nominal"

    # 3. Binding Condition B + distributive singular: "Each of them supervises multiple employees." -> manager
    t3 = "Each employee reports to one manager. Each of them supervises multiple employees."
    s3 = _split_sents(t3)
    e3 = _make_entities(t3, s3, [
        ("ent_1", "employee", [(0, "employee"), (1, "employees")]),
        ("ent_2", "manager", [(0, "manager")]),
    ])
    res3 = resolve_lightweight_coreferences(t3, s3, e3, NLP(t3))
    assert len(res3) == 1
    assert res3[0].entity_id == "ent_2"
    assert res3[0].expression == "each of them"

    # 4. Binding Condition B + "Each one": garment excluded -> pattern
    t4 = "Each garment uses at most one pattern. Each one is drafted exclusively for a single garment."
    s4 = _split_sents(t4)
    e4 = _make_entities(t4, s4, [
        ("ent_1", "garment", [(0, "garment"), (1, "garment")]),
        ("ent_2", "pattern", [(0, "pattern")]),
    ])
    res4 = resolve_lightweight_coreferences(t4, s4, e4, NLP(t4))
    assert len(res4) == 1
    assert res4[0].entity_id == "ent_2"
    assert res4[0].text == "one"
    assert res4[0].expression == "each one"

    # 5. "Each one" distributing over a unique plural antecedent
    t5 = "A company owns multiple warehouses. Each one stores products."
    s5 = _split_sents(t5)
    e5 = _make_entities(t5, s5, [
        ("ent_1", "company", [(0, "company")]),
        ("ent_2", "warehouse", [(0, "warehouses")]),
        ("ent_3", "product", [(1, "products")]),
    ])
    res5 = resolve_lightweight_coreferences(t5, s5, e5, NLP(t5))
    assert len(res5) == 1
    assert res5[0].entity_id == "ent_2"


def test_positive_clear_singular_and_possessive_references():
    # 1. Unique singular entity vs plural entity -> "It" = university
    t1 = "A university has multiple departments. It has a founding year."
    s1 = _split_sents(t1)
    e1 = _make_entities(t1, s1, [
        ("ent_1", "university", [(0, "university")]),
        ("ent_2", "department", [(0, "departments")]),
    ])
    res1 = resolve_lightweight_coreferences(t1, s1, e1, NLP(t1))
    assert len(res1) == 1
    assert res1[0].entity_id == "ent_1"
    assert res1[0].text == "It"

    # 2. Human vs inanimate singular -> "It" = course (not student)
    t2 = "A student enrolls in a course. It has a credit value."
    s2 = _split_sents(t2)
    e2 = _make_entities(t2, s2, [
        ("ent_1", "student", [(0, "student")]),
        ("ent_2", "course", [(0, "course")]),
    ])
    res2 = resolve_lightweight_coreferences(t2, s2, e2, NLP(t2))
    assert len(res2) == 1
    assert res2[0].entity_id == "ent_2"
    assert res2[0].role == "nominal"

    # 3. Possessive "Their" -> unique plural (engineers), marked possessive
    t3 = "A company employs several engineers. Their salaries are tracked."
    s3 = _split_sents(t3)
    e3 = _make_entities(t3, s3, [
        ("ent_1", "company", [(0, "company")]),
        ("ent_2", "engineer", [(0, "engineers")]),
    ])
    res3 = resolve_lightweight_coreferences(t3, s3, e3, NLP(t3))
    assert len(res3) == 1
    assert res3[0].entity_id == "ent_2"
    assert res3[0].role == "possessive"
    assert res3[0].expression == "their"

    # 4. Possessive "Its" -> unique inanimate singular (appointment, not patient)
    t4 = "A patient books an appointment. Its duration is recorded."
    s4 = _split_sents(t4)
    e4 = _make_entities(t4, s4, [
        ("ent_1", "patient", [(0, "patient")]),
        ("ent_2", "appointment", [(0, "appointment")]),
    ])
    res4 = resolve_lightweight_coreferences(t4, s4, e4, NLP(t4))
    assert len(res4) == 1
    assert res4[0].entity_id == "ent_2"
    assert res4[0].role == "possessive"


def test_negative_ambiguous_and_pleonastic_references_are_not_guessed():
    # 1. Two singular inanimate antecedents -> ambiguous "It"
    t1 = "A book is stored on a shelf. It has a label."
    s1 = _split_sents(t1)
    e1 = _make_entities(t1, s1, [
        ("ent_1", "book", [(0, "book")]),
        ("ent_2", "shelf", [(0, "shelf")]),
    ])
    assert resolve_lightweight_coreferences(t1, s1, e1, NLP(t1)) == []

    # 2. Two singular inanimate antecedents -> ambiguous "Its" (BG-36 pattern)
    t2 = "A dome houses one telescope, and each telescope stands inside one dome. Its diameter is logged."
    s2 = _split_sents(t2)
    e2 = _make_entities(t2, s2, [
        ("ent_1", "dome", [(0, "dome")]),
        ("ent_2", "telescope", [(0, "telescope")]),
    ])
    assert resolve_lightweight_coreferences(t2, s2, e2, NLP(t2)) == []

    # 3. Two plural antecedents -> ambiguous "They"
    t3 = "A company employs several engineers and multiple designers. They work on projects."
    s3 = _split_sents(t3)
    e3 = _make_entities(t3, s3, [
        ("ent_1", "company", [(0, "company")]),
        ("ent_2", "engineer", [(0, "engineers")]),
        ("ent_3", "designer", [(0, "designers")]),
        ("ent_4", "project", [(1, "projects")]),
    ])
    assert resolve_lightweight_coreferences(t3, s3, e3, NLP(t3)) == []

    # 4. Two human antecedents with neuter "It" -> 0 inanimate candidates -> unresolved
    t4 = "A student consults an advisor. It has a schedule."
    s4 = _split_sents(t4)
    e4 = _make_entities(t4, s4, [
        ("ent_1", "student", [(0, "student")]),
        ("ent_2", "advisor", [(0, "advisor")]),
    ])
    assert resolve_lightweight_coreferences(t4, s4, e4, NLP(t4)) == []

    # 5. Expletive / pleonastic "It" must never resolve to an entity
    t5 = "A university manages a department. It is required that courses have codes."
    s5 = _split_sents(t5)
    e5 = _make_entities(t5, s5, [
        ("ent_1", "university", [(0, "university")]),
        ("ent_2", "department", [(0, "department")]),
    ])
    assert resolve_lightweight_coreferences(t5, s5, e5, NLP(t5)) == []


def test_intervening_unrelated_sentence_breaks_or_redirects_coreference():
    # 1. Intervening sentence with no entities prevents reaching back to si - 2
    t1 = "A university has multiple departments. Everything runs smoothly. Each of them offers several courses."
    s1 = _split_sents(t1)
    e1 = _make_entities(t1, s1, [
        ("ent_1", "university", [(0, "university")]),
        ("ent_2", "department", [(0, "departments")]),
        ("ent_3", "course", [(2, "courses")]),
    ])
    assert resolve_lightweight_coreferences(t1, s1, e1, NLP(t1)) == []

    # 2. Intervening sentence with new entities resolves against si - 1, not si - 2
    t2 = "A university has multiple departments. A student borrows a book. It has a title."
    s2 = _split_sents(t2)
    e2 = _make_entities(t2, s2, [
        ("ent_1", "university", [(0, "university")]),
        ("ent_2", "department", [(0, "departments")]),
        ("ent_3", "student", [(1, "student")]),
        ("ent_4", "book", [(1, "book")]),
    ])
    res2 = resolve_lightweight_coreferences(t2, s2, e2, NLP(t2))
    assert len(res2) == 1
    assert res2[0].entity_id == "ent_4"  # book from si-1, not university from si-2


def test_pronouns_are_rejected_as_database_entities():
    text = "Each one is drafted for them. It has its own value, and they track their records."
    doc = NLP(text)
    for word in ("one", "them", "It", "its", "they", "their"):
        idx = text.index(word)
        sp = {"type": "ENTITY", "text": word, "start_char": idx, "end_char": idx + len(word)}
        assert is_pronominal_entity_span(sp, doc) is True, f"Failed to reject pronoun {word!r}"

    # Real domain noun must NOT be rejected
    noun_text = "A customer places an order."
    ndoc = NLP(noun_text)
    c_idx = noun_text.index("customer")
    assert is_pronominal_entity_span(
        {"type": "ENTITY", "text": "customer", "start_char": c_idx, "end_char": c_idx + len("customer")},
        ndoc,
    ) is False


@pytest.mark.skipif(not ONNX_MODELS_PRESENT, reason="ONNX Wave 3 artifacts not present locally")
def test_end_to_end_onnx_coreference_relationships_attributes_and_safety():
    from src.inference.pipeline import TextToERDPipeline

    pipe = TextToERDPipeline(inference_backend="onnx")

    # 1. Prompt Example 1: "Each of them" -> department -> course ("offers")
    r1 = pipe.run("A university has multiple departments. Each of them offers several courses.")
    f1 = r1["extracted_facts"]
    validate_extracted_facts(f1)
    t1 = {t["name"] for t in r1["relational_schema"]["tables"]}
    assert {"university", "department", "course"} <= t1
    assert not ({"them", "each", "it", "they", "one"} & t1)
    e1 = {e["id"]: e["canonical_hint"] for e in f1["entities"]}
    pairs1 = {(e1[r["source_entity_id"]], e1[r["target_entity_id"]], r["predicate_text"]) for r in f1["relationships"]}
    assert ("department", "course", "offers") in pairs1, pairs1

    # 2. Prompt Example 2: "It" -> course; attaches credit value without inventing any relationship
    r2 = pipe.run("A student enrolls in a course. It has a credit value.")
    f2 = r2["extracted_facts"]
    validate_extracted_facts(f2)
    e2 = {e["id"]: e["canonical_hint"] for e in f2["entities"]}
    attr_owners2 = {a["raw_name"].lower(): e2.get(a["entity_id"]) for a in f2["attributes"]}
    assert attr_owners2.get("credit value") == "course", attr_owners2
    assert len(f2["relationships"]) == 1  # only student <-> course, no invented relationship

    # 3. Prompt Example 3: "They" -> engineer -> project ("works on")
    r3 = pipe.run("A company employs several engineers. They work on multiple projects.")
    f3 = r3["extracted_facts"]
    validate_extracted_facts(f3)
    e3 = {e["id"]: e["canonical_hint"] for e in f3["entities"]}
    pairs3 = {(e3[r["source_entity_id"]], e3[r["target_entity_id"]], r["predicate_text"]) for r in f3["relationships"]}
    assert ("engineer", "project", "works on") in pairs3, pairs3

    # 4. BG-33: "Each of them" resolves to cavern -> yields speleologist -> cavern (1:N) + FK!
    r_bg33 = pipe.run("A speleologist maps multiple caverns. Each of them is surveyed by only one speleologist.")
    f33 = r_bg33["extracted_facts"]
    validate_extracted_facts(f33)
    e33 = {e["id"]: e["canonical_hint"] for e in f33["entities"]}
    rels33 = [(e33[r["source_entity_id"]], e33[r["target_entity_id"]], r["cardinality"]) for r in f33["relationships"]]
    assert ("speleologist", "cavern", "1:N") in rels33, rels33

    # 5. BG-35: "Each one" must NEVER create table "one", and must link evidence to pattern
    r_bg35 = pipe.run("Each garment uses at most one pattern. Each one is drafted exclusively for a single garment.")
    f35 = r_bg35["extracted_facts"]
    validate_extracted_facts(f35)
    t35 = {t["name"] for t in r_bg35["relational_schema"]["tables"]}
    assert t35 == {"garment", "pattern"}
    pattern_ent = next(e for e in f35["entities"] if e["canonical_hint"] == "pattern")
    assert any(ev.get("coreference_expression") == "each one" for ev in pattern_ent["evidence"])

    # 6. Ambiguous "It" must preserve ambiguity (no guess on book vs shelf)
    r_amb = pipe.run("A book is stored on a shelf. It has a label.")
    f_amb = r_amb["extracted_facts"]
    validate_extracted_facts(f_amb)
    label_attr = next((a for a in f_amb["attributes"] if "label" in a["raw_name"].lower()), None)
    if label_attr is not None:
        assert label_attr["entity_id"] is None

    # 7. Possessive "Their" attaches attribute without inventing a relationship
    r_poss = pipe.run("A company employs several engineers. Their salaries are approved by a manager.")
    f_poss = r_poss["extracted_facts"]
    validate_extracted_facts(f_poss)
    e_poss = {e["id"]: e["canonical_hint"] for e in f_poss["entities"]}
    # Must NOT invent a direct relationship between engineer and manager solely from possessive "Their"
    poss_pairs = {frozenset((e_poss[r["source_entity_id"]], e_poss[r["target_entity_id"]])) for r in f_poss["relationships"]}
    assert frozenset(("engineer", "manager")) not in poss_pairs, poss_pairs

    # 8. Prompt Example 4 E2E: "Each of them" -> manager (Condition B excludes employee)
    r_ex4 = pipe.run("Each employee reports to one manager. Each of them supervises multiple employees.")
    f_ex4 = r_ex4["extracted_facts"]
    validate_extracted_facts(f_ex4)
    e_ex4 = {e["id"]: e["canonical_hint"] for e in f_ex4["entities"]}
    mgr_ent = next(e for e in f_ex4["entities"] if e["canonical_hint"] == "manager")
    assert any(
        ev.get("coreference_role") == "nominal"
        and ev.get("coreference_expression") == "each of them"
        and ev["sentence_index"] == 1
        for ev in mgr_ent["evidence"]
    ), mgr_ent["evidence"]
    assert any(
        {e_ex4[r["source_entity_id"]], e_ex4[r["target_entity_id"]]} == {"employee", "manager"}
        and r["cardinality"] == "N:1"
        and len(r.get("supporting_evidence", [])) == 2
        for r in f_ex4["relationships"]
    ), f_ex4["relationships"]

    # 9. Object-position "them" E2E: "A company employs several engineers. A manager supervises them."
    r_obj = pipe.run("A company employs several engineers. A manager supervises them.")
    f_obj = r_obj["extracted_facts"]
    validate_extracted_facts(f_obj)
    e_obj = {e["id"]: e["canonical_hint"] for e in f_obj["entities"]}
    eng_ent = next(e for e in f_obj["entities"] if e["canonical_hint"] == "engineer")
    assert any(
        ev.get("coreference_role") == "nominal" and ev["text"] == "them" and ev["sentence_index"] == 1
        for ev in eng_ent["evidence"]
    ), eng_ent["evidence"]
    pairs_obj = {
        (e_obj[r["source_entity_id"]], e_obj[r["target_entity_id"]], r["predicate_text"])
        for r in f_obj["relationships"]
    }
    assert ("manager", "engineer", "supervises") in pairs_obj, pairs_obj


def test_p1_4_1_local_antecedent_precedence_and_clause_boundaries():
    # Regression 1: intra-sentence possessive "its" prefers local department over S0 university
    t1 = "A university has multiple departments. Each department tracks its budget."
    s1 = _split_sents(t1)
    e1 = _make_entities(t1, s1, [
        ("ent_1", "university", [(0, "university")]),
        ("ent_2", "department", [(0, "departments"), (1, "department")]),
    ])
    res1 = resolve_lightweight_coreferences(t1, s1, e1, NLP(t1))
    assert len(res1) == 1
    assert res1[0].entity_id == "ent_2"
    assert res1[0].role == "possessive"
    assert res1[0].text == "its"

    # Regression 2: coordinated clause "and it offers courses" prefers local department over S0 university
    t2 = "A university has multiple departments. Each department has a code, and it offers courses."
    s2 = _split_sents(t2)
    e2 = _make_entities(t2, s2, [
        ("ent_1", "university", [(0, "university")]),
        ("ent_2", "department", [(0, "departments"), (1, "department")]),
        ("ent_3", "course", [(1, "courses")]),
    ])
    res2 = resolve_lightweight_coreferences(t2, s2, e2, NLP(t2))
    assert len(res2) == 1
    assert res2[0].entity_id == "ent_2"
    assert res2[0].role == "nominal"
    assert res2[0].text == "it"

    # Regression 3: shared-subject VP "treats patients and logs their notes" prefers local patients over S0 wards
    t3 = "A hospital has multiple wards. Each doctor treats patients and logs their notes."
    s3 = _split_sents(t3)
    e3 = _make_entities(t3, s3, [
        ("ent_1", "hospital", [(0, "hospital")]),
        ("ent_2", "ward", [(0, "wards")]),
        ("ent_3", "doctor", [(1, "doctor")]),
        ("ent_4", "patient", [(1, "patients")]),
    ])
    res3 = resolve_lightweight_coreferences(t3, s3, e3, NLP(t3))
    assert len(res3) == 1
    assert res3[0].entity_id == "ent_4"
    assert res3[0].role == "possessive"
    assert res3[0].text == "their"

    # Ambiguous local coordinated clause: library vs book -> must NOT guess and must NOT jump to S0 university
    t4 = "A university has multiple departments. A library holds a book, and it has a title."
    s4 = _split_sents(t4)
    e4 = _make_entities(t4, s4, [
        ("ent_1", "university", [(0, "university")]),
        ("ent_2", "department", [(0, "departments")]),
        ("ent_3", "library", [(1, "library")]),
        ("ent_4", "book", [(1, "book")]),
    ])
    assert resolve_lightweight_coreferences(t4, s4, e4, NLP(t4)) == []

    # Separate subordinate clause boundary: first "its" -> department; second "its" (after human employee
    # in separate "while" clause) must NOT resolve to employee, department, company, or warehouse.
    t5 = "A company owns a warehouse. Each department tracks its budget while each employee checks its status."
    s5 = _split_sents(t5)
    e5 = _make_entities(t5, s5, [
        ("ent_1", "company", [(0, "company")]),
        ("ent_2", "warehouse", [(0, "warehouse")]),
        ("ent_3", "department", [(1, "department")]),
        ("ent_4", "employee", [(1, "employee")]),
    ])
    res5 = resolve_lightweight_coreferences(t5, s5, e5, NLP(t5))
    assert len(res5) == 1
    assert res5[0].entity_id == "ent_3"
    assert t5[res5[0].start_char : res5[0].end_char + 7] == "its budget"

    # Coordinated singular entities in S1 block plural "they"/"their" from jumping to S0 wards
    t6 = "A hospital has multiple wards. Each doctor treats a patient and a nurse, and they update their charts."
    s6 = _split_sents(t6)
    e6 = _make_entities(t6, s6, [
        ("ent_1", "hospital", [(0, "hospital")]),
        ("ent_2", "ward", [(0, "wards")]),
        ("ent_3", "doctor", [(1, "doctor")]),
        ("ent_4", "patient", [(1, "patient")]),
        ("ent_5", "nurse", [(1, "nurse")]),
    ])
    assert resolve_lightweight_coreferences(t6, s6, e6, NLP(t6)) == []

    # Single human candidate with neuter "It" must not resolve
    t7 = "A student registers. It has a code."
    s7 = _split_sents(t7)
    e7 = _make_entities(t7, s7, [("ent_1", "student", [(0, "student")])])
    assert resolve_lightweight_coreferences(t7, s7, e7, NLP(t7)) == []


@pytest.mark.skipif(not ONNX_MODELS_PRESENT, reason="ONNX Wave 3 artifacts not present locally")
def test_p1_4_1_end_to_end_onnx_intra_sentence_precedence_regressions():
    from src.inference.pipeline import TextToERDPipeline

    pipe = TextToERDPipeline(inference_backend="onnx")

    # Regression 1 E2E: department owns budget (not university)
    r1 = pipe.run("A university has multiple departments. Each department tracks its budget.")
    f1 = r1["extracted_facts"]
    validate_extracted_facts(f1)
    e1 = {e["id"]: e["canonical_hint"] for e in f1["entities"]}
    attrs1 = {a["raw_name"].lower(): e1.get(a["entity_id"]) for a in f1["attributes"]}
    assert attrs1.get("budget") == "department", attrs1
    univ_ent = next(e for e in f1["entities"] if e["canonical_hint"] == "university")
    assert not any(ev.get("coreference_role") for ev in univ_ent["evidence"])

    # Regression 2 E2E: department -> course ('offers'), NOT university -> course
    r2 = pipe.run("A university has multiple departments. Each department has a code, and it offers courses.")
    f2 = r2["extracted_facts"]
    validate_extracted_facts(f2)
    e2 = {e["id"]: e["canonical_hint"] for e in f2["entities"]}
    pairs2 = {(e2[r["source_entity_id"]], e2[r["target_entity_id"]], r["predicate_text"]) for r in f2["relationships"]}
    assert ("department", "course", "offers") in pairs2, pairs2
    assert not any(
        {e2[r["source_entity_id"]], e2[r["target_entity_id"]]} == {"university", "course"}
        for r in f2["relationships"]
    ), pairs2

    # Regression 3 E2E: "their" resolves to patient (NOT ward), and no spurious ward/patient->note edge invented
    r3 = pipe.run("A hospital has multiple wards. Each doctor treats patients and logs their notes.")
    f3 = r3["extracted_facts"]
    validate_extracted_facts(f3)
    ward_ent = next(e for e in f3["entities"] if e["canonical_hint"] == "ward")
    patient_ent = next(e for e in f3["entities"] if e["canonical_hint"] == "patient")
    assert not any(ev.get("coreference_role") for ev in ward_ent["evidence"]), ward_ent["evidence"]
    assert any(
        ev.get("coreference_role") == "possessive" and ev["text"] == "their"
        for ev in patient_ent["evidence"]
    ), patient_ent["evidence"]
    # Also verify attribute attachment directly when the possessed noun is an attribute
    e3 = {e["id"]: e["canonical_hint"] for e in f3["entities"]}
    for a in f3["attributes"]:
        if "note" in a["raw_name"].lower():
            assert e3.get(a["entity_id"]) == "patient"
