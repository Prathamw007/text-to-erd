"""Shared lightweight spaCy span utilities for inference modules."""

from __future__ import annotations

import spacy


def span_tokens(span: dict, spacy_doc: spacy.tokens.Doc) -> list[spacy.tokens.Token]:
    """Return spaCy tokens whose start offset falls within `[start_char, end_char)`."""
    start_char = span["start_char"]
    end_char = span["end_char"]
    return [t for t in spacy_doc if start_char <= t.idx < end_char]


def span_head_token(
    span: dict,
    spacy_doc: spacy.tokens.Doc,
) -> spacy.tokens.Token | None:
    """Return the syntactic head token of a character-offset span in `spacy_doc`.

    Selects the first token inside the span whose dependency head lies outside
    the span, or which is itself the sentence ROOT (`t.head.i == t.i`).
    """
    toks = span_tokens(span, spacy_doc)
    if not toks:
        return None
    ids = {t.i for t in toks}
    for t in toks:
        if t.head.i not in ids or t.head.i == t.i:
            return t
    return toks[-1]
