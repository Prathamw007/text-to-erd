"""Focused positive, negative, configurability, and E2E tests for probability-gated
general NER rules R1, R2b, and R3.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import spacy

from src.inference.pipeline import DEFAULT_ONNX_NER_MODEL_DIR, TextToERDPipeline
from src.inference.semantic_refiner import apply_probability_gated_ner_rules

ROOT = Path(__file__).resolve().parents[1]
ONNX_NER_P3A2 = ROOT / DEFAULT_ONNX_NER_MODEL_DIR
PT_NER_P3A2 = ROOT / "models/exp_ner_p3a2_v1/seed_13/best_model"
PT_REL_S2 = ROOT / "models/exp_relation_factored_stage2_dir_only/best_model"


@pytest.fixture(scope="module")
def nlp():
    return spacy.load("en_core_web_sm")


def _make_words(doc, overrides: dict[str, tuple[str, dict[str, float]]]) -> list[dict]:
    words = []
    for i, tok in enumerate(doc):
        if tok.text in overrides:
            lbl, lp = overrides[tok.text]
        else:
            lbl = "O"
            lp = {"O": 0.99, "B-ENTITY": 0.0025, "I-ENTITY": 0.0025, "B-ATTR": 0.0025, "I-ATTR": 0.0025}
        prob = lp[lbl]
        words.append(
            {
                "word_id": i,
                "start_char": tok.idx,
                "end_char": tok.idx + len(tok.text),
                "text": tok.text,
                "label": lbl,
                "prob": prob,
                "raw_label": lbl,
                "raw_prob": prob,
                "label_probs": dict(lp),
                "ner_rule_applied": None,
            }
        )
    return words


# ---------------------------------------------------------------------------
# Unit tests: R1 (Coordinated bare plural NNS objects of "have")
# ---------------------------------------------------------------------------

def test_r1_positive_promotes_uncertain_coordinated_plural_objects_and_preserves_raw(nlp) -> None:
    doc = nlp("A company has employees and departments.")
    words = _make_words(
        doc,
        {
            "company": ("B-ENTITY", {"O": 0.03, "B-ENTITY": 0.88, "I-ENTITY": 0.04, "B-ATTR": 0.04, "I-ATTR": 0.01}),
            "employees": ("B-ATTR", {"O": 0.04, "B-ENTITY": 0.31, "I-ENTITY": 0.04, "B-ATTR": 0.60, "I-ATTR": 0.01}),
            "departments": ("B-ATTR", {"O": 0.03, "B-ENTITY": 0.22, "I-ENTITY": 0.03, "B-ATTR": 0.71, "I-ATTR": 0.01}),
        },
    )
    diags = apply_probability_gated_ner_rules(words, doc, enable_r1=True, enable_r2b=False, enable_r3=False)
    by_text = {w["text"]: w for w in words}
    assert len(diags) == 2
    for tok in ("employees", "departments"):
        assert by_text[tok]["label"] == "B-ENTITY"
        assert by_text[tok]["raw_label"] == "B-ATTR"  # raw preserved
        assert by_text[tok]["ner_rule_applied"] == "R1_COORDINATED_PLURAL_HAVE"
        assert by_text[tok]["label_probs"]["B-ATTR"] >= 0.60  # probs preserved


def test_r1_negative_preserves_confident_plural_attrs_and_singular_attrs(nlp) -> None:
    # Confident plural attributes (P(B-ATTR) >= 0.80 or P(ENTITY) < 0.20) must NOT be promoted
    doc = nlp("A user has preferences and skills.")
    words = _make_words(
        doc,
        {
            "user": ("B-ENTITY", {"O": 0.01, "B-ENTITY": 0.96, "I-ENTITY": 0.01, "B-ATTR": 0.01, "I-ATTR": 0.01}),
            "preferences": ("B-ATTR", {"O": 0.02, "B-ENTITY": 0.08, "I-ENTITY": 0.01, "B-ATTR": 0.88, "I-ATTR": 0.01}),
            "skills": ("B-ATTR", {"O": 0.02, "B-ENTITY": 0.12, "I-ENTITY": 0.01, "B-ATTR": 0.84, "I-ATTR": 0.01}),
        },
    )
    diags = apply_probability_gated_ner_rules(words, doc, enable_r1=True, enable_r2b=False, enable_r3=False)
    assert diags == []
    by_text = {w["text"]: w for w in words}
    assert by_text["preferences"]["label"] == "B-ATTR"
    assert by_text["skills"]["label"] == "B-ATTR"

    # Singular coordinated attributes must NOT be promoted even when uncertain
    doc_sing = nlp("A user has name and email.")
    words_sing = _make_words(
        doc_sing,
        {
            "user": ("B-ENTITY", {"O": 0.01, "B-ENTITY": 0.96, "I-ENTITY": 0.01, "B-ATTR": 0.01, "I-ATTR": 0.01}),
            "name": ("B-ATTR", {"O": 0.04, "B-ENTITY": 0.30, "I-ENTITY": 0.05, "B-ATTR": 0.60, "I-ATTR": 0.01}),
            "email": ("B-ATTR", {"O": 0.04, "B-ENTITY": 0.30, "I-ENTITY": 0.05, "B-ATTR": 0.60, "I-ATTR": 0.01}),
        },
    )
    assert apply_probability_gated_ner_rules(words_sing, doc_sing, enable_r1=True, enable_r2b=False, enable_r3=False) == []


def test_r1_toggle_off_disables_rule(nlp) -> None:
    doc = nlp("A company has employees and departments.")
    words = _make_words(
        doc,
        {
            "employees": ("B-ATTR", {"O": 0.04, "B-ENTITY": 0.31, "I-ENTITY": 0.04, "B-ATTR": 0.60, "I-ATTR": 0.01}),
            "departments": ("B-ATTR", {"O": 0.03, "B-ENTITY": 0.22, "I-ENTITY": 0.03, "B-ATTR": 0.71, "I-ATTR": 0.01}),
        },
    )
    assert apply_probability_gated_ner_rules(words, doc, enable_r1=False, enable_r2b=False, enable_r3=False) == []


# ---------------------------------------------------------------------------
# Unit tests: R2b (BIO-split ENTITY rescue for active nsubj)
# ---------------------------------------------------------------------------

def test_r2b_positive_rescues_bio_split_subject(nlp) -> None:
    doc = nlp("A library maintains books and journals.")
    words = _make_words(
        doc,
        {
            "library": ("O", {"O": 0.425, "B-ENTITY": 0.369, "I-ENTITY": 0.105, "B-ATTR": 0.087, "I-ATTR": 0.014}),
            "books": ("B-ENTITY", {"O": 0.15, "B-ENTITY": 0.36, "I-ENTITY": 0.19, "B-ATTR": 0.27, "I-ATTR": 0.03}),
            "journals": ("B-ENTITY", {"O": 0.14, "B-ENTITY": 0.37, "I-ENTITY": 0.18, "B-ATTR": 0.28, "I-ATTR": 0.03}),
        },
    )
    diags = apply_probability_gated_ner_rules(words, doc, enable_r1=False, enable_r2b=True, enable_r3=False)
    by_text = {w["text"]: w for w in words}
    assert len(diags) == 1
    assert by_text["library"]["label"] == "B-ENTITY"
    assert by_text["library"]["raw_label"] == "O"
    assert by_text["library"]["ner_rule_applied"] == "R2B_BIO_SPLIT_SUBJECT"


def test_r2b_negative_respects_meta_software_heads_and_probability_bounds(nlp) -> None:
    # Software container nouns in _META_SOFTWARE_HEADS must NEVER be rescued
    doc_sys = nlp("The platform manages books and journals.")
    words_sys = _make_words(
        doc_sys,
        {
            "platform": ("O", {"O": 0.40, "B-ENTITY": 0.38, "I-ENTITY": 0.12, "B-ATTR": 0.08, "I-ATTR": 0.02}),
            "books": ("B-ENTITY", {"O": 0.05, "B-ENTITY": 0.90, "I-ENTITY": 0.02, "B-ATTR": 0.02, "I-ATTR": 0.01}),
            "journals": ("B-ENTITY", {"O": 0.05, "B-ENTITY": 0.90, "I-ENTITY": 0.02, "B-ATTR": 0.02, "I-ATTR": 0.01}),
        },
    )
    assert apply_probability_gated_ner_rules(words_sys, doc_sys, enable_r1=False, enable_r2b=True, enable_r3=False) == []

    # When P(B-ENTITY) + P(I-ENTITY) <= P(O), must NOT rescue
    doc_low = nlp("A library maintains books and journals.")
    words_low = _make_words(
        doc_low,
        {
            "library": ("O", {"O": 0.55, "B-ENTITY": 0.31, "I-ENTITY": 0.10, "B-ATTR": 0.03, "I-ATTR": 0.01}),
            "books": ("B-ENTITY", {"O": 0.05, "B-ENTITY": 0.90, "I-ENTITY": 0.02, "B-ATTR": 0.02, "I-ATTR": 0.01}),
        },
    )
    assert apply_probability_gated_ner_rules(words_low, doc_low, enable_r1=False, enable_r2b=True, enable_r3=False) == []


# ---------------------------------------------------------------------------
# Unit tests: R3 (Possessive singular attribute rescue)
# ---------------------------------------------------------------------------

def test_r3_positive_rescues_possessive_singular_attribute(nlp) -> None:
    doc = nlp("Each department tracks its budget.")
    words = _make_words(
        doc,
        {
            "department": ("B-ENTITY", {"O": 0.01, "B-ENTITY": 0.97, "I-ENTITY": 0.01, "B-ATTR": 0.005, "I-ATTR": 0.005}),
            "budget": ("O", {"O": 0.598, "B-ENTITY": 0.017, "I-ENTITY": 0.004, "B-ATTR": 0.335, "I-ATTR": 0.046}),
        },
    )
    diags = apply_probability_gated_ner_rules(words, doc, enable_r1=False, enable_r2b=False, enable_r3=True)
    by_text = {w["text"]: w for w in words}
    assert len(diags) == 1
    assert by_text["budget"]["label"] == "B-ATTR"
    assert by_text["budget"]["raw_label"] == "O"
    assert by_text["budget"]["ner_rule_applied"] == "R3_POSSESSIVE_ATTR"


def test_r3_negative_rejects_plural_objects_and_low_attr_mass(nlp) -> None:
    # Plural object ("its employees") must NOT be promoted to ATTR
    doc_pl = nlp("Each department manages its employees.")
    words_pl = _make_words(
        doc_pl,
        {
            "department": ("B-ENTITY", {"O": 0.01, "B-ENTITY": 0.97, "I-ENTITY": 0.01, "B-ATTR": 0.005, "I-ATTR": 0.005}),
            "employees": ("O", {"O": 0.55, "B-ENTITY": 0.05, "I-ENTITY": 0.02, "B-ATTR": 0.35, "I-ATTR": 0.03}),
        },
    )
    assert apply_probability_gated_ner_rules(words_pl, doc_pl, enable_r1=False, enable_r2b=False, enable_r3=True) == []

    # Below 0.25 ATTR mass must NOT fire
    doc_low = nlp("Each department tracks its budget.")
    words_low = _make_words(
        doc_low,
        {
            "department": ("B-ENTITY", {"O": 0.01, "B-ENTITY": 0.97, "I-ENTITY": 0.01, "B-ATTR": 0.005, "I-ATTR": 0.005}),
            "budget": ("O", {"O": 0.78, "B-ENTITY": 0.02, "I-ENTITY": 0.01, "B-ATTR": 0.17, "I-ATTR": 0.02}),
        },
    )
    assert apply_probability_gated_ner_rules(words_low, doc_low, enable_r1=False, enable_r2b=False, enable_r3=True) == []


# ---------------------------------------------------------------------------
# End-to-end integration tests on real P3A.2 ONNX + Factored Stage 2 ONNX
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def onnx_p3a2_pipe() -> TextToERDPipeline:
    if not (ONNX_NER_P3A2 / "model.onnx").exists():
        pytest.skip("P3A.2 NER ONNX export not present locally.")
    return TextToERDPipeline(
        inference_backend="onnx",
        rel_architecture="factored",
        cardinality_policy="closed_world_many",
    )


def test_e2e_all_five_regression_prompts_and_plural_traps(onnx_p3a2_pipe: TextToERDPipeline) -> None:
    # 1. Coordinated plural objects
    for text, expected_ents in (
        ("A company has employees and departments.", {"company", "employee", "department"}),
        ("A university has students and courses.", {"university", "student", "course"}),
    ):
        res = onnx_p3a2_pipe.run(text)
        ents = {e["canonical_hint"] for e in res["extracted_facts"]["entities"]}
        assert ents == expected_ents
        assert len(res["extracted_facts"]["relationships"]) == 2

    # 2. Contextual setting noun (library)
    res_lib = onnx_p3a2_pipe.run("A library maintains books and journals.")
    assert {e["canonical_hint"] for e in res_lib["extracted_facts"]["entities"]} == {"library", "book", "journal"}
    assert len(res_lib["extracted_facts"]["relationships"]) == 2

    # 3. Possessive attribute (budget)
    res_bud = onnx_p3a2_pipe.run("A university has multiple departments. Each department tracks its budget.")
    ename = {e["id"]: e["canonical_hint"] for e in res_bud["extracted_facts"]["entities"]}
    attrs = {a["raw_name"].lower(): ename.get(a["entity_id"]) for a in res_bud["extracted_facts"]["attributes"]}
    assert attrs.get("budget") == "department"

    # 4. Plural attribute traps must remain ATTR (0 false entity promotions)
    for trap_text, expected_attrs in (
        ("A user has preferences and skills.", {"preferences", "skills"}),
        ("A product has tags and dimensions.", {"tags", "dimensions"}),
        ("A patient has allergies and symptoms.", {"allergies", "symptoms"}),
    ):
        res_t = onnx_p3a2_pipe.run(trap_text)
        got_attrs = {a["raw_name"].lower() for a in res_t["extracted_facts"]["attributes"]}
        assert expected_attrs <= got_attrs
        assert len(res_t["extracted_facts"]["relationships"]) == 0


@pytest.mark.skipif(
    not (PT_NER_P3A2.exists() and (ONNX_NER_P3A2 / "model.onnx").exists() and PT_REL_S2.exists()),
    reason="P3A.2 PyTorch/ONNX checkpoints not present locally.",
)
def test_pytorch_and_onnx_identical_with_r1_r2b_r3_enabled() -> None:
    pt_pipe = TextToERDPipeline(
        inference_backend="pytorch",
        ner_model_dir=PT_NER_P3A2,
        rel_architecture="factored",
        factored_rel_model_dir=PT_REL_S2,
        cardinality_policy="closed_world_many",
    )
    onnx_pipe = TextToERDPipeline(
        inference_backend="onnx",
        rel_architecture="factored",
        cardinality_policy="closed_world_many",
    )
    for text in (
        "A company has employees and departments.",
        "A university has students and courses.",
        "A library maintains books and journals.",
        "A university has multiple departments. Each department tracks its budget.",
    ):
        pt_sp = [(s["text"], s["type"], s.get("ner_rule_applied")) for s in pt_pipe._predict_ner_spans(text)]
        ox_sp = [(s["text"], s["type"], s.get("ner_rule_applied")) for s in onnx_pipe._predict_ner_spans(text)]
        assert pt_sp == ox_sp
