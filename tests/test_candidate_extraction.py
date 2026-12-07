"""Unit tests for candidate extraction and provenance preservation."""

import spacy

from src.ml.entity_baseline.candidate_extraction import extract_candidates_from_stories

NLP = spacy.load("en_core_web_sm")


def test_extracts_single_and_compound_nouns_with_exact_offsets():
    stories = [
        (0, "As a camp worker, I want to view camper attendance, so that I know who arrived."),
        (1, "As a parent, I want to submit a consent form, so that camp workers are informed."),
    ]
    records = extract_candidates_from_stories(
        project="TestProj",
        source_file="test.txt",
        stories=stories,
        nlp=NLP,
    )
    by_norm = {r.normalized_phrase: r for r in records}

    assert "camp worker" in by_norm
    assert "camp workers" in by_norm  # not silently merged by Porter stemmer
    assert "consent form" in by_norm
    assert "camper attendance" in by_norm

    for rec in records:
        assert rec.project == "TestProj"
        assert rec.source_file == "test.txt"
        for occ in rec.occurrences:
            line = stories[occ.story_index][1]
            assert line[occ.start_char : occ.end_char] == occ.surface_text


def test_filters_stopwords_and_single_char_tokens():
    stories = [(0, "As a user, I want to see x and y in the order list.")]
    records = extract_candidates_from_stories(
        project="TestProj",
        source_file="test.txt",
        stories=stories,
        nlp=NLP,
    )
    norms = {r.normalized_phrase for r in records}
    assert "x" not in norms
    assert "y" not in norms
    assert "order list" in norms
