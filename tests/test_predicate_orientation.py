"""Regression tests for P1.2: Syntax-driven Predicate Orientation."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import spacy

from src.engine.schema_generator import (
    generate_relational_schema,
    reconcile_entity_pair_relationships,
)
from src.inference.predicate_orientation import (
    clean_fallback_predicate,
    choose_oriented_predicate,
    extract_oriented_predicate,
)

NLP = spacy.load("en_core_web_sm")
ONNX_MODELS_PRESENT = (
    Path("models/onnx/ner_wave3/model.onnx").exists()
    and Path("models/onnx/relation_wave3/model.onnx").exists()
)

_CARDINALITY_WORD_RE = re.compile(
    r"\b(?:many|multiple|several|numerous|single|exactly|only|most|least|lots|one|two|three)\b|\b\d+\b",
    re.I,
)


def _span(text: str, sub: str, entity_id: str | None = None, occurrence: int = 0) -> dict:
    low_text = text.lower()
    low_sub = sub.lower()
    start = -1
    for _ in range(occurrence + 1):
        start = low_text.index(low_sub, start + 1)
    out = {"start_char": start, "end_char": start + len(sub), "text": text[start : start + len(sub)]}
    if entity_id is not None:
        out["entity_id"] = entity_id
    return out


def test_active_voice_direct_and_reversed_entity_order():
    text = "An illustrator draws many issues."
    doc = NLP(text)
    ill = _span(text, "illustrator", "ent_ill")
    iss = _span(text, "issues", "ent_iss")

    fwd = extract_oriented_predicate(doc, text, ill, iss)
    assert fwd.forward == "draws"
    assert fwd.inverse == "is drawn by"
    assert fwd.orientation == "direct"

    rev = extract_oriented_predicate(doc, text, iss, ill)
    assert rev.forward == "is drawn by"
    assert rev.inverse == "draws"
    assert rev.orientation == "inverted"


def test_passive_voice_direct_and_reversed_entity_order():
    cases = [
        ("Each patent is reviewed by one examiner.", "patent", "examiner", "is reviewed by", "reviews"),
        ("Courses are taught by instructors.", "Courses", "instructors", "is taught by", "teaches"),
        ("Each hive is tended by many beekeepers.", "hive", "beekeepers", "is tended by", "tends"),
        ("Each bullion vault is secured by at most one master key.", "bullion vault", "master key", "is secured by", "secures"),
        ("Every tapestry is commissioned by a single patron.", "tapestry", "patron", "is commissioned by", "commissions"),
    ]
    for text, pat_sub, ag_sub, expected_pat_to_ag, expected_ag_to_pat in cases:
        doc = NLP(text)
        pat = _span(text, pat_sub)
        ag = _span(text, ag_sub)

        direct = extract_oriented_predicate(doc, text, pat, ag)
        assert direct.forward == expected_pat_to_ag, f"{text}: got {direct}"
        assert direct.inverse == expected_ag_to_pat, f"{text}: got {direct}"
        assert direct.orientation == "direct"

        inverted = extract_oriented_predicate(doc, text, ag, pat)
        assert inverted.forward == expected_ag_to_pat, f"{text}: got {inverted}"
        assert inverted.inverse == expected_pat_to_ag, f"{text}: got {inverted}"
        assert inverted.orientation == "inverted"


def test_quantifiers_and_cardinality_words_excluded_from_predicates():
    cases = [
        ("Each conductor owns at most one ceremonial baton.", "conductor", "ceremonial baton", "owns", "is owned by"),
        ("Each skipper commands at most one yacht.", "skipper", "yacht", "commands", "is commanded by"),
        ("A department employs up to 50 engineers.", "department", "engineers", "employs", "is employed by"),
        ("So basically a bakery bakes lots of pastries.", "bakery", "pastries", "bakes", None),
        ("Each sculpture may optionally be displayed in at most one gallery.", "sculpture", "gallery", "is displayed in", None),
        ("A crew consists of between 2 and 8 sailors.", "crew", "sailors", "consists of", None),
        ("Each botanist can examine multiple specimens.", "botanist", "specimens", "examines", "is examined by"),
    ]
    for text, src_sub, tgt_sub, exp_fwd, exp_rev in cases:
        doc = NLP(text)
        src = _span(text, src_sub)
        tgt = _span(text, tgt_sub)

        fwd = extract_oriented_predicate(doc, text, src, tgt)
        assert fwd.forward == exp_fwd, f"{text}: got {fwd}"
        assert not _CARDINALITY_WORD_RE.search(fwd.forward), f"Cardinality word leaked into {fwd.forward!r}"

        if exp_rev is not None:
            rev = extract_oriented_predicate(doc, text, tgt, src)
            assert rev.forward == exp_rev, f"{text} reversed: got {rev}"
            assert not _CARDINALITY_WORD_RE.search(rev.forward)


def test_varied_grammatical_constructions():
    cases = [
        # Coordinated VP sharing subject
        ("A vineyard has a region and produces multiple vintages.", "vineyard", "vintages", "produces"),
        # Parenthetical relative clause interrupting subject and verb
        ("A botanist, who has an email, can study multiple specimens.", "botanist", "specimens", "studies"),
        # Reduced participial modifier + direct object + prepositional phrase
        ("Every barrel, identified by a unique serial number, holds wine from a single vintage.", "barrel", "vintage", "holds wine from"),
        # Non-entity intermediate noun + preposition
        ("Each examiner drafts reports for many patents.", "examiner", "patents", "drafts reports for"),
        ("Each cafe buys beans from many roasters.", "cafe", "roasters", "buys beans from"),
        ("Each manuscript can receive bids from multiple buyers.", "manuscript", "buyers", "receives bids from"),
        # Phrasal verb with particle + preposition
        ("Each examiner also signs off on many patents.", "examiner", "patents", "signs off on"),
        # Prepositional verbs
        ("A player competes in multiple tournaments.", "player", "tournaments", "competes in"),
        ("A printmaker exhibits in several galleries.", "printmaker", "galleries", "exhibits in"),
        ("Each tank relies on a single pump.", "tank", "pump", "relies on"),
        ("A musician serves as principal of at most one ensemble.", "musician", "ensemble", "serves as principal of"),
        # Relative clause reversed direction
        ("The students who take a course receive grades.", "course", "students", "is taken by"),
        # Non-invertible prepositional passive / belong-to falls back safely when reversed
        ("Each sensor is installed in one enclosure.", "sensor", "enclosure", "is installed in"),
        ("Each sensor is installed in one enclosure.", "enclosure", "sensor", "has"),
        ("Each employee belongs to exactly one department.", "employee", "department", "belongs to"),
        ("Each employee belongs to exactly one department.", "department", "employee", "has"),
    ]
    for text, src_sub, tgt_sub, expected in cases:
        doc = NLP(text)
        src = _span(text, src_sub)
        tgt = _span(text, tgt_sub)
        pred = extract_oriented_predicate(doc, text, src, tgt)
        assert pred.forward == expected, f"{text} ({src_sub} -> {tgt_sub}): got {pred}"


def test_choose_oriented_predicate_prefers_direct_clause_over_reversed_higher_confidence_clause():
    # Mirrors Strategy E selecting the second (reversed) clause with higher confidence
    text = "Each recipe fills many kegs, and every keg contains only one recipe."
    doc = NLP(text)
    c1_recipe = _span(text, "recipe", "ent_recipe", 0)
    c1_keg = _span(text, "kegs", "ent_keg", 0)
    c2_keg = _span(text, "keg", "ent_keg", 1)
    c2_recipe = _span(text, "recipe", "ent_recipe", 1)

    # Even if clause 2 (keg -> recipe) had higher confidence, orientation for source=ent_recipe
    # must pick the direct clause ("fills") rather than inverting/slicing "contains only one".
    chosen = choose_oriented_predicate(
        doc,
        text,
        source_entity_id="ent_recipe",
        span_candidates=[
            (c1_recipe, c1_keg, 0.80),
            (c2_keg, c2_recipe, 0.96),
        ],
    )
    assert chosen.forward == "fills"
    assert chosen.orientation == "direct"

    # When source=ent_keg, clause 2 is direct ("contains")
    chosen_rev = choose_oriented_predicate(
        doc,
        text,
        source_entity_id="ent_keg",
        span_candidates=[
            (c1_recipe, c1_keg, 0.96),
            (c2_keg, c2_recipe, 0.80),
        ],
    )
    assert chosen_rev.forward == "contains"
    assert chosen_rev.orientation == "direct"


def test_clean_fallback_predicate_strips_quantifiers_and_punctuation():
    assert clean_fallback_predicate(", where each barrel") == "barrel"
    assert clean_fallback_predicate("can assemble multiple") == "assemble"
    assert clean_fallback_predicate("is assigned to exactly 1") == "is assigned"


def test_reconcile_sentence_order_permutation_invariance_and_p1_1_compatibility():
    # Active sentence + passive sentence in BOTH orders must yield the same canonical
    # active source -> target predicate and cardinality, while preserving all evidence.
    rel_active = {
        "id": "rel_1",
        "source_entity_id": "ent_ill",
        "target_entity_id": "ent_iss",
        "predicate_text": "draws",
        "inverse_predicate_text": "is drawn by",
        "predicate_orientation": "direct",
        "cardinality": "1:N",
        "cardinality_confidence": 0.88,
        "existence_confidence": 0.95,
        "evidence": {"text": "An illustrator draws many issues.", "start_char": 0, "end_char": 33, "sentence_index": 0},
    }
    rel_passive = {
        "id": "rel_2",
        "source_entity_id": "ent_iss",
        "target_entity_id": "ent_ill",
        "predicate_text": "is drawn by",
        "inverse_predicate_text": "draws",
        "predicate_orientation": "direct",
        "cardinality": "N:1",
        "cardinality_confidence": 0.94,
        "existence_confidence": 0.96,
        "evidence": {"text": "Each issue is drawn by one illustrator.", "start_char": 34, "end_char": 73, "sentence_index": 1},
    }

    order_a = reconcile_entity_pair_relationships([rel_active, rel_passive])
    order_b = reconcile_entity_pair_relationships([rel_passive, rel_active])

    assert len(order_a) == 1 and len(order_b) == 1
    for out in (order_a[0], order_b[0]):
        assert out["source_entity_id"] == "ent_ill"
        assert out["target_entity_id"] == "ent_iss"
        assert out["predicate_text"] == "draws"
        assert out["inverse_predicate_text"] == "is drawn by"
        assert out["predicate_orientation"] == "direct"
        assert out["cardinality"] == "1:N"
        assert len(out.get("supporting_evidence", [])) == 2

    # Silent-e verb active + passive ("serves" / "is served by") clusters cleanly via
    # inverse_predicate_text tokens even when simple suffix stems differ ("serve" vs "serv").
    rel_serves = {
        "id": "rel_s1",
        "source_entity_id": "ent_chef",
        "target_entity_id": "ent_dish",
        "predicate_text": "serves",
        "inverse_predicate_text": "is served by",
        "predicate_orientation": "direct",
        "cardinality": "1:N",
        "cardinality_confidence": 0.85,
        "existence_confidence": 0.92,
    }
    rel_served_by = {
        "id": "rel_s2",
        "source_entity_id": "ent_dish",
        "target_entity_id": "ent_chef",
        "predicate_text": "is served by",
        "inverse_predicate_text": "serves",
        "predicate_orientation": "direct",
        "cardinality": "N:1",
        "cardinality_confidence": 0.91,
        "existence_confidence": 0.94,
    }
    merged_silent_e = reconcile_entity_pair_relationships([rel_served_by, rel_serves])
    assert len(merged_silent_e) == 1
    assert merged_silent_e[0]["source_entity_id"] == "ent_chef"
    assert merged_silent_e[0]["predicate_text"] == "serves"
    assert merged_silent_e[0]["cardinality"] == "1:N"

    # P1.1 guarantee preserved: distinct domain predicates on the same entity pair stay separate
    rel_collects = {
        "id": "rel_3",
        "source_entity_id": "ent_ill",
        "target_entity_id": "ent_iss",
        "predicate_text": "collects",
        "inverse_predicate_text": "is collected by",
        "predicate_orientation": "direct",
        "cardinality": "M:N",
        "cardinality_confidence": 0.95,
        "existence_confidence": 0.97,
    }
    distinct = reconcile_entity_pair_relationships([rel_passive, rel_active, rel_collects])
    assert len(distinct) == 2
    assert {(r["source_entity_id"], r["target_entity_id"], r["predicate_text"], r["cardinality"]) for r in distinct} == {
        ("ent_ill", "ent_iss", "draws", "1:N"),
        ("ent_ill", "ent_iss", "collects", "M:N"),
    }


def test_reconcile_prefers_direct_over_inverted_generic_fallback():
    # "Each enclosure contains multiple sensors." (direct) +
    # "Each sensor is installed in one enclosure." (inverted to "has" when oriented enclosure->sensor)
    rel_inv = {
        "id": "r1",
        "source_entity_id": "ent_enc",
        "target_entity_id": "ent_sen",
        "predicate_text": "has",
        "inverse_predicate_text": "is installed in",
        "predicate_orientation": "inverted",
        "cardinality": "1:N",
        "cardinality_confidence": 0.95,
        "existence_confidence": 0.97,
    }
    rel_dir = {
        "id": "r2",
        "source_entity_id": "ent_enc",
        "target_entity_id": "ent_sen",
        "predicate_text": "contains",
        "inverse_predicate_text": "is contained by",
        "predicate_orientation": "direct",
        "cardinality": "1:N",
        "cardinality_confidence": 0.85,
        "existence_confidence": 0.94,
    }
    out = reconcile_entity_pair_relationships([rel_inv, rel_dir])
    assert len(out) == 1
    assert out[0]["predicate_text"] == "contains"
    assert out[0]["predicate_orientation"] == "direct"


@pytest.mark.skipif(not ONNX_MODELS_PRESENT, reason="ONNX Wave 3 artifacts not present locally")
def test_end_to_end_onnx_pipeline_predicate_orientation_and_sentence_permutations():
    from src.inference.pipeline import TextToERDPipeline

    pipe = TextToERDPipeline(inference_backend="onnx")

    def _rels_by_names(text: str) -> list[tuple[str, str, str, str]]:
        res = pipe.run(text)
        facts = res["extracted_facts"]
        ents = {e["id"]: e["canonical_hint"] for e in facts["entities"]}
        return [
            (ents[r["source_entity_id"]], ents[r["target_entity_id"]], r["predicate_text"], r["cardinality"])
            for r in facts["relationships"]
        ]

    # 1. Reversed passive clause in same sentence must not produce backwards label
    r_vessel = _rels_by_names(
        "Each salvage vessel deploys multiple divers, and each diver is assigned to one salvage vessel."
    )
    assert any(s == "salvage_vessel" and t == "diver" and p == "deploys" for s, t, p, _ in r_vessel), r_vessel

    # 2. Multi-predicate same entity pair (BG-29 & BG-30): distinct, oriented, no cardinality words
    r_ill = _rels_by_names(
        "An illustrator draws many issues, and each issue is drawn by one illustrator. "
        "An illustrator can also collect many issues, and each issue can be collected by many illustrators."
    )
    assert ("illustrator", "issue", "draws", "1:N") in r_ill, r_ill
    assert ("illustrator", "issue", "collects", "M:N") in r_ill, r_ill

    # 3. Sentence-order permutation across active + passive sentences yields identical canonical predicate
    r_order_1 = _rels_by_names(
        "A telescope captures multiple observations. Each observation is recorded by exactly one telescope."
    )
    r_order_2 = _rels_by_names(
        "Each observation is recorded by exactly one telescope. A telescope captures multiple observations."
    )
    assert ("telescope", "observation", "captures", "1:N") in r_order_1, r_order_1
    assert ("telescope", "observation", "captures", "1:N") in r_order_2, r_order_2

    # 4. Quantifier phrases ("at most one", "in at most one") leave clean predicates
    r_regatta = _rels_by_names(
        "Each skipper commands at most one yacht, and each yacht is commanded by only one skipper. "
        "A yacht can enter multiple regattas, and each regatta hosts many yachts."
    )
    assert ("skipper", "yacht", "commands", "1:1") in r_regatta, r_regatta
    assert ("yacht", "regatta", "enters", "M:N") in r_regatta, r_regatta
    for _, _, pred, _ in r_regatta:
        assert not _CARDINALITY_WORD_RE.search(pred), f"Cardinality word leaked into {pred!r}"

    # 5. Reversed sentence order on Regatta (BG-16) still reads naturally source -> target
    r_regatta_rev = _rels_by_names(
        "Each regatta hosts many yachts, and a yacht can enter multiple regattas. "
        "Each yacht is commanded by only one skipper, and each skipper commands at most one yacht."
    )
    assert ("regatta", "yacht", "hosts", "M:N") in r_regatta_rev, r_regatta_rev
    assert ("yacht", "skipper", "is commanded by", "1:1") in r_regatta_rev, r_regatta_rev
