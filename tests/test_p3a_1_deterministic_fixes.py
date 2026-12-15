"""Focused P3A.1 regression tests for Fixes A (POS-drop guard), B (semicolon split), and C (role modifiers)."""

from __future__ import annotations

from pathlib import Path

import pytest
import spacy

from src.engine.schema_generator import (
    normalize_table_name,
    reconcile_entity_pair_relationships,
)
from src.engine.validator import validate_extracted_facts, validate_relational_schema
from src.inference.pipeline import (
    TextToERDPipeline,
    split_top_level_semicolon_clauses,
)
from src.inference.predicate_orientation import extract_oriented_predicate
from src.inference.semantic_refiner import refine_ner_spans

FACTORED_CKPT = Path("models/exp_relation_factored_v1/best_model")


@pytest.fixture(scope="module")
def nlp() -> spacy.language.Language:
    return spacy.load("en_core_web_sm")


def _sentences_for(raw_text: str, nlp: spacy.language.Language) -> list[dict]:
    doc = nlp(raw_text)
    out: list[dict] = []
    for sent in doc.sents:
        s_txt = sent.text.strip()
        if not s_txt:
            continue
        lead = len(sent.text) - len(sent.text.lstrip())
        start = sent.start_char + lead
        out.append(
            {
                "sentence_index": len(out),
                "text": s_txt,
                "start_char": start,
                "end_char": start + len(s_txt),
            }
        )
    return out


def _sent_for_offset(offset: int, sentences: list[dict]) -> int:
    for s in sentences:
        if s["start_char"] <= offset < s["end_char"]:
            return int(s["sentence_index"])
    return 0


# ---------------------------------------------------------------------------
# Fix A — Confirmed-entity POS-drop guard
# ---------------------------------------------------------------------------


def test_fix_a_protects_confirmed_homograph_and_rare_noun_entities(nlp) -> None:
    # "pump" in clause 2 is mis-tagged VERB by en_core_web_sm, but confirmed NOUN in clause 1
    raw = "Each tank relies on a single pump, and one pump circulates fluid for several tanks."
    doc = nlp(raw)
    sents = _sentences_for(raw, nlp)
    p1 = raw.index("pump")
    p2 = raw.index("pump", p1 + 1)
    spans = [
        {"text": "tank", "type": "ENTITY", "start_char": 5, "end_char": 9, "confidence": 0.99},
        {"text": "pump", "type": "ENTITY", "start_char": p1, "end_char": p1 + 4, "confidence": 0.99},
        {"text": "pump", "type": "ENTITY", "start_char": p2, "end_char": p2 + 4, "confidence": 0.99},
        {"text": "tanks", "type": "ENTITY", "start_char": raw.index("tanks"), "end_char": raw.index("tanks") + 5, "confidence": 0.99},
    ]
    refined, _, _ = refine_ner_spans(
        raw, spans, doc, sents, sentence_for_offset=_sent_for_offset, normalize_fn=normalize_table_name
    )
    pump_mentions = [s for s in refined if s["text"].lower() == "pump"]
    assert len(pump_mentions) == 2

    # Rare noun "luthier" in clause 1 mis-tagged VERB, confirmed NOUN in clause 2
    raw2 = "Each luthier carves multiple cellos, and each cello is crafted by exactly one luthier."
    doc2 = nlp(raw2)
    sents2 = _sentences_for(raw2, nlp)
    l1 = raw2.index("luthier")
    l2 = raw2.index("luthier", l1 + 1)
    spans2 = [
        {"text": "luthier", "type": "ENTITY", "start_char": l1, "end_char": l1 + 7, "confidence": 0.99},
        {"text": "cellos", "type": "ENTITY", "start_char": raw2.index("cellos"), "end_char": raw2.index("cellos") + 6, "confidence": 0.99},
        {"text": "cello", "type": "ENTITY", "start_char": raw2.index("cello", raw2.index("cellos") + 6), "end_char": raw2.index("cello", raw2.index("cellos") + 6) + 5, "confidence": 0.99},
        {"text": "luthier", "type": "ENTITY", "start_char": l2, "end_char": l2 + 7, "confidence": 0.98},
    ]
    refined2, _, _ = refine_ner_spans(
        raw2, spans2, doc2, sents2, sentence_for_offset=_sent_for_offset, normalize_fn=normalize_table_name
    )
    luthier_mentions = [s for s in refined2 if s["text"].lower() == "luthier"]
    assert len(luthier_mentions) == 2


def test_fix_a_still_suppresses_genuine_verb_false_positives(nlp) -> None:
    raw = "A member can pay fees for tickets presented at booths."
    doc = nlp(raw)
    sents = _sentences_for(raw, nlp)
    pay_i = raw.index("pay")
    pres_i = raw.index("presented")
    spans = [
        {"text": "member", "type": "ENTITY", "start_char": 2, "end_char": 8, "confidence": 0.99},
        # True verb with modal auxiliary "can pay" -> must stay suppressed even at high confidence
        {"text": "pay", "type": "ENTITY", "start_char": pay_i, "end_char": pay_i + 3, "confidence": 0.95},
        # True past-participle verb "presented" -> must stay suppressed
        {"text": "presented", "type": "ENTITY", "start_char": pres_i, "end_char": pres_i + 9, "confidence": 0.95},
        {"text": "tickets", "type": "ENTITY", "start_char": raw.index("tickets"), "end_char": raw.index("tickets") + 7, "confidence": 0.99},
    ]
    refined, _, _ = refine_ner_spans(
        raw, spans, doc, sents, sentence_for_offset=_sent_for_offset, normalize_fn=normalize_table_name
    )
    kept_texts = {s["text"].lower() for s in refined}
    assert "member" in kept_texts and "tickets" in kept_texts
    assert "pay" not in kept_texts
    assert "presented" not in kept_texts

    # Low-confidence (< 0.75) mis-tagged verb span must NOT be rescued by the guard
    raw_low = "Each tank relies on a single pump, and one pump circulates fluid."
    doc_low = nlp(raw_low)
    sents_low = _sentences_for(raw_low, nlp)
    p1 = raw_low.index("pump")
    p2 = raw_low.index("pump", p1 + 1)
    spans_low = [
        {"text": "pump", "type": "ENTITY", "start_char": p1, "end_char": p1 + 4, "confidence": 0.99},
        {"text": "pump", "type": "ENTITY", "start_char": p2, "end_char": p2 + 4, "confidence": 0.50},
    ]
    refined_low, _, _ = refine_ner_spans(
        raw_low, spans_low, doc_low, sents_low, sentence_for_offset=_sent_for_offset, normalize_fn=normalize_table_name
    )
    assert len([s for s in refined_low if s["text"].lower() == "pump"]) == 1


# ---------------------------------------------------------------------------
# Fix B — Top-level semicolon clause splitting
# ---------------------------------------------------------------------------


def test_fix_b_splits_top_level_semicolons_with_exact_offsets() -> None:
    raw = "Intro sentence. Each department offers multiple courses; each course belongs to one department."
    start = raw.index("Each department")
    sent = {"sentence_index": 1, "text": raw[start:], "start_char": start, "end_char": len(raw)}
    segs = split_top_level_semicolon_clauses(sent)
    assert len(segs) == 2
    assert segs[0]["text"] == "Each department offers multiple courses"
    assert segs[1]["text"] == "each course belongs to one department."
    for seg in segs:
        assert seg["sentence_index"] == 1
        assert raw[seg["start_char"] : seg["end_char"]] == seg["text"]


def test_fix_b_ignores_semicolons_in_quotes_and_nested_brackets() -> None:
    cases = [
        'Each book has a tag ("rare; signed") and belongs to one shelf.',
        "Each driver's license stores notes ('active; verified') for one driver.",
        "Each sensor logs values [min; max] and {low; high} for one station.",
    ]
    for txt in cases:
        sent = {"sentence_index": 0, "text": txt, "start_char": 0, "end_char": len(txt)}
        segs = split_top_level_semicolon_clauses(sent)
        assert len(segs) == 1
        assert segs[0]["text"] == txt

    # Mixed: quoted semicolon ignored while top-level semicolon IS split
    mixed = 'Each item stores a label ("a; b"); each item belongs to one bin.'
    sent_m = {"sentence_index": 0, "text": mixed, "start_char": 0, "end_char": len(mixed)}
    segs_m = split_top_level_semicolon_clauses(sent_m)
    assert len(segs_m) == 2
    assert segs_m[0]["text"] == 'Each item stores a label ("a; b")'
    assert segs_m[1]["text"] == "each item belongs to one bin."
    for seg in segs_m:
        assert mixed[seg["start_char"] : seg["end_char"]] == seg["text"]


# ---------------------------------------------------------------------------
# Fix C — P1.2 pre-nominal role-modifier retention
# ---------------------------------------------------------------------------


def test_fix_c_retains_meaningful_role_modifiers_and_avoids_overmerging(nlp) -> None:
    # 1. Pre-nominal role modifier on light verb ("has principal", "has lead")
    s1 = "Each ensemble has exactly one principal musician."
    d1 = nlp(s1)
    p1 = extract_oriented_predicate(
        d1,
        s1,
        {"start_char": 5, "end_char": 13, "text": "ensemble"},
        {"start_char": 30, "end_char": 48, "text": "principal musician"},
    )
    assert p1.forward == "has principal"
    assert p1.inverse == "is principal of"
    assert p1.orientation == "direct"

    # 2. Sibling `as <role>` phrase on verb ("acts as lead for")
    s2 = "Each project has one lead engineer, and each engineer acts as lead for at most one project."
    d2 = nlp(s2)
    p2a = extract_oriented_predicate(
        d2,
        s2,
        {"start_char": 5, "end_char": 12, "text": "project"},
        {"start_char": 21, "end_char": 34, "text": "lead engineer"},
    )
    assert p2a.forward == "has lead"
    assert p2a.inverse == "is lead of"

    p2b = extract_oriented_predicate(
        d2,
        s2,
        {"start_char": 45, "end_char": 53, "text": "engineer"},
        {"start_char": 83, "end_char": 90, "text": "project"},
    )
    assert "lead" in p2b.forward

    # 3. Distinct role modifiers ("billing" vs "shipping") stay separate in P1.1 reconciliation
    s3 = "Each order has one billing address. Each order has one shipping address."
    d3 = nlp(s3)
    p_bill = extract_oriented_predicate(
        d3,
        s3,
        {"start_char": 5, "end_char": 10, "text": "order"},
        {"start_char": 19, "end_char": 34, "text": "billing address"},
    )
    p_ship = extract_oriented_predicate(
        d3,
        s3,
        {"start_char": 41, "end_char": 46, "text": "order"},
        {"start_char": 55, "end_char": 71, "text": "shipping address"},
    )
    assert p_bill.forward == "has billing"
    assert p_ship.forward == "has shipping"
    reconciled = reconcile_entity_pair_relationships(
        [
            {
                "id": "rel_1",
                "source_entity_id": "ent_1",
                "target_entity_id": "ent_2",
                "predicate_text": p_bill.forward,
                "inverse_predicate_text": p_bill.inverse,
                "predicate_orientation": p_bill.orientation,
                "cardinality": "UNKNOWN",
                "cardinality_confidence": 0.9,
                "existence_confidence": 0.99,
                "evidence": {"text": s3[:35], "start_char": 0, "end_char": 35, "sentence_index": 0},
            },
            {
                "id": "rel_2",
                "source_entity_id": "ent_1",
                "target_entity_id": "ent_2",
                "predicate_text": p_ship.forward,
                "inverse_predicate_text": p_ship.inverse,
                "predicate_orientation": p_ship.orientation,
                "cardinality": "UNKNOWN",
                "cardinality_confidence": 0.9,
                "existence_confidence": 0.99,
                "evidence": {"text": s3[36:], "start_char": 36, "end_char": len(s3), "sentence_index": 1},
            },
        ]
    )
    assert len(reconciled) == 2
    assert {r["predicate_text"] for r in reconciled} == {"has billing", "has shipping"}


def test_fix_c_does_not_keep_descriptive_non_role_adjectives(nlp) -> None:
    s1 = "Each university has multiple academic departments."
    d1 = nlp(s1)
    p1 = extract_oriented_predicate(
        d1,
        s1,
        {"start_char": 5, "end_char": 15, "text": "university"},
        {"start_char": 38, "end_char": 49, "text": "departments"},
    )
    assert p1.forward == "has"

    s2 = "Each patron has at most one custom mannequin."
    d2 = nlp(s2)
    p2 = extract_oriented_predicate(
        d2,
        s2,
        {"start_char": 5, "end_char": 11, "text": "patron"},
        {"start_char": 28, "end_char": 44, "text": "custom mannequin"},
    )
    assert p2.forward == "has"


# ---------------------------------------------------------------------------
# End-to-end integration checks (Factored + Lattice)
# ---------------------------------------------------------------------------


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


def test_e2e_fixes_a_b_c_on_unseen_probes(factored_pipe: TextToERDPipeline) -> None:
    # Fix A: rare noun "luthier" in clause 1 preserved -> 1:N
    res_a = factored_pipe.run(
        "Each luthier carves multiple cellos, and each cello is crafted by exactly one luthier."
    )
    validate_extracted_facts(res_a["extracted_facts"])
    validate_relational_schema(res_a["relational_schema"])
    rels_a = res_a["extracted_facts"]["relationships"]
    assert len(rels_a) == 1
    assert rels_a[0]["cardinality"] in ("1:N", "N:1")

    # Fix B: 4-clause semicolon compound cleanly isolated -> M:N + N:1 (no conflict!)
    res_b = factored_pipe.run(
        "Each pilot can fly multiple gliders, and each glider can be flown by multiple pilots; "
        "every glider is stored in one hangar, and each hangar shelters multiple gliders."
    )
    validate_extracted_facts(res_b["extracted_facts"])
    validate_relational_schema(res_b["relational_schema"])
    ents_b = {e["id"]: e["canonical_hint"] for e in res_b["extracted_facts"]["entities"]}
    by_pair_b = {
        frozenset((ents_b[r["source_entity_id"]], ents_b[r["target_entity_id"]])): r["cardinality"]
        for r in res_b["extracted_facts"]["relationships"]
    }
    assert by_pair_b[frozenset(("pilot", "glider"))] == "M:N"
    assert by_pair_b[frozenset(("glider", "hangar"))] in ("1:N", "N:1")

    # Fix B: cross-semicolon reciprocal merges cleanly via lattice
    res_b2 = factored_pipe.run(
        "Each department offers multiple courses; each course belongs to one department."
    )
    validate_extracted_facts(res_b2["extracted_facts"])
    validate_relational_schema(res_b2["relational_schema"])
    assert len(res_b2["extracted_facts"]["relationships"]) == 1
    assert res_b2["extracted_facts"]["relationships"][0]["cardinality"] in ("1:N", "N:1")
