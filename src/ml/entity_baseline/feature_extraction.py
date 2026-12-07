"""Dalpiaz-style raw numeric feature extraction (without feature scaling)."""

from __future__ import annotations

import json
from collections import Counter

import pandas as pd

from .candidate_extraction import CandidateRecord
from .preprocessing import get_stopwords, normalize_phrase, stem_token

FEATURE_COLUMNS: list[str] = [
    "count",
    "noun",
    "subject",
    "compound",
    "gerund",
    "part_of_frequent_ngram",
    "user_role_freq",
    "action_freq",
    "benefit_freq",
]


def compute_frequent_ngram_tokens(
    stories: list[tuple[int, str]],
    stop_words: set[str] | None = None,
    n: int = 4,
    min_freq: int = 2,
) -> set[str]:
    """Return stemmed tokens appearing in any n-gram occurring at least min_freq times."""
    sw = stop_words if stop_words is not None else get_stopwords()
    ngram_counts: Counter[tuple[str, ...]] = Counter()

    for _, line in stories:
        norm_tokens = [
            stem_token(tok)
            for tok in normalize_phrase(line).split()
            if tok not in sw and len(tok) > 1
        ]
        if len(norm_tokens) < n:
            continue
        for i in range(len(norm_tokens) - n + 1):
            ngram_counts[tuple(norm_tokens[i : i + n])] += 1

    frequent_tokens: set[str] = set()
    for ngram, freq in ngram_counts.items():
        if freq >= min_freq:
            frequent_tokens.update(ngram)
    return frequent_tokens


def extract_features_for_project(
    candidates: list[CandidateRecord],
    stories: list[tuple[int, str]],
    stop_words: set[str] | None = None,
) -> pd.DataFrame:
    """Compute raw Dalpiaz-style features and provenance columns for project candidates."""
    frequent_tokens = compute_frequent_ngram_tokens(stories, stop_words=stop_words)
    rows: list[dict[str, object]] = []

    for rec in candidates:
        occs = rec.occurrences
        noun_count = sum(1 for o in occs if any("NN" in p for p in o.pos_tags))
        subject_count = sum(1 for o in occs if "nsubj" in o.dep_tags)
        compound_count = sum(1 for o in occs if "compound" in o.dep_tags)
        gerund_count = sum(1 for o in occs if any("VBG" in p for p in o.pos_tags))

        cand_stemmed_tokens = rec.stemmed_phrase.split()
        in_freq_ngram = int(any(tok in frequent_tokens for tok in cand_stemmed_tokens))

        user_role_freq = sum(1 for o in occs if o.segment == "user_role")
        action_freq = sum(1 for o in occs if o.segment == "action")
        benefit_freq = sum(1 for o in occs if o.segment == "benefit")

        first_occ = occs[0]
        occurrences_payload = [
            {
                "story_index": o.story_index,
                "start_char": o.start_char,
                "end_char": o.end_char,
                "surface_text": o.surface_text,
                "segment": o.segment,
            }
            for o in occs
        ]

        rows.append(
            {
                "project": rec.project,
                "source_file": rec.source_file,
                "normalized_phrase": rec.normalized_phrase,
                "stemmed_phrase": rec.stemmed_phrase,
                "original_word": rec.original_word,
                "surface_forms": json.dumps(rec.surface_forms),
                "first_story_index": first_occ.story_index,
                "first_start_char": first_occ.start_char,
                "first_end_char": first_occ.end_char,
                "occurrences_json": json.dumps(occurrences_payload),
                "count": len(occs),
                "noun": noun_count,
                "subject": subject_count,
                "compound": compound_count,
                "gerund": gerund_count,
                "part_of_frequent_ngram": in_freq_ngram,
                "user_role_freq": user_role_freq,
                "action_freq": action_freq,
                "benefit_freq": benefit_freq,
            }
        )

    return pd.DataFrame(rows)
