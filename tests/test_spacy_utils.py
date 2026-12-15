"""Unit tests for shared spaCy span utilities (P1.4.2)."""

from __future__ import annotations

import spacy

from src.inference.spacy_utils import span_head_token, span_tokens

NLP = spacy.load("en_core_web_sm")


def _span(text: str, sub: str) -> dict:
    s = text.index(sub)
    return {"start_char": s, "end_char": s + len(sub), "text": sub}


def test_span_tokens_and_head_on_single_and_multiword_phrases():
    text = "Each conductor owns at most one ceremonial baton with a unique serial number."
    doc = NLP(text)

    s_cond = _span(text, "conductor")
    assert [t.text for t in span_tokens(s_cond, doc)] == ["conductor"]
    assert span_head_token(s_cond, doc).text == "conductor"

    s_baton = _span(text, "ceremonial baton")
    assert [t.text for t in span_tokens(s_baton, doc)] == ["ceremonial", "baton"]
    assert span_head_token(s_baton, doc).text == "baton"

    s_serial = _span(text, "serial number")
    assert [t.text for t in span_tokens(s_serial, doc)] == ["serial", "number"]
    assert span_head_token(s_serial, doc).text == "number"


def test_span_head_token_handles_sentence_root_inside_multiword_span():
    # In this bare-plural sentence, spaCy parses "sculptures" as ROOT (t.head == t)
    # with "Glassblowers" and "craft" as compound modifiers.
    text = "Glassblowers craft sculptures."
    doc = NLP(text)
    full = _span(text, "Glassblowers craft sculptures")
    head = span_head_token(full, doc)
    assert head is not None
    assert head.text == "sculptures"
    assert head.head.i == head.i


def test_span_head_token_empty_or_out_of_range_returns_none():
    doc = NLP("A university has departments.")
    assert span_tokens({"start_char": 100, "end_char": 110}, doc) == []
    assert span_head_token({"start_char": 100, "end_char": 110}, doc) is None
    assert span_head_token({"start_char": 2, "end_char": 2}, doc) is None
