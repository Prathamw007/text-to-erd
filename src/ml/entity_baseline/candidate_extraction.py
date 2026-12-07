"""Candidate single-noun and compound-noun extraction with full provenance."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from spacy.language import Language
from spacy.tokens import Token

from .preprocessing import (
    get_stopwords,
    normalize_phrase,
    segment_for_span,
    split_connextra_segments,
    stem_phrase,
)


@dataclass(frozen=True)
class CandidateOccurrence:
    """Single grounded occurrence of a candidate noun or compound noun in a user story."""

    story_index: int
    start_char: int
    end_char: int
    surface_text: str
    segment: str
    pos_tags: tuple[str, ...]
    dep_tags: tuple[str, ...]


@dataclass
class CandidateRecord:
    """Project-level candidate aggregated across all occurrences, preserving provenance."""

    project: str
    source_file: str
    normalized_phrase: str
    stemmed_phrase: str
    original_word: str
    surface_forms: list[str] = field(default_factory=list)
    occurrences: list[CandidateOccurrence] = field(default_factory=list)


def _is_valid_token(token: Token, stop_words: set[str]) -> bool:
    """Filter out stopwords, punctuation, and single-character tokens."""
    if token.is_punct or token.is_space:
        return False
    text = token.text.strip()
    if len(text) <= 1:
        return False
    return text.lower() not in stop_words


def _is_noun(token: Token) -> bool:
    return "NN" in token.tag_


def extract_candidates_from_stories(
    project: str,
    source_file: str,
    stories: list[tuple[int, str]],
    nlp: Language,
    stop_words: set[str] | None = None,
) -> list[CandidateRecord]:
    """Extract single-noun and 2/3-word compound-noun candidates with character offsets."""
    sw = stop_words if stop_words is not None else get_stopwords()
    grouped: dict[str, list[CandidateOccurrence]] = {}

    for story_idx, line in stories:
        doc = nlp(line)
        segments = split_connextra_segments(line)
        filtered: list[Token] = [t for t in doc if _is_valid_token(t, sw)]

        for i, t1 in enumerate(filtered):
            if not _is_noun(t1):
                continue

            spans: list[tuple[Token, ...]] = [(t1,)]
            if (
                i + 1 < len(filtered)
                and filtered[i + 1].i == t1.i + 1
                and _is_noun(filtered[i + 1])
            ):
                t2 = filtered[i + 1]
                spans.append((t1, t2))
                if (
                    i + 2 < len(filtered)
                    and filtered[i + 2].i == t2.i + 1
                    and _is_noun(filtered[i + 2])
                ):
                    spans.append((t1, t2, filtered[i + 2]))

            for span_tokens in spans:
                start_char = span_tokens[0].idx
                end_char = span_tokens[-1].idx + len(span_tokens[-1].text)
                surface = line[start_char:end_char]
                norm = normalize_phrase(surface)
                if not norm:
                    continue

                occ = CandidateOccurrence(
                    story_index=story_idx,
                    start_char=start_char,
                    end_char=end_char,
                    surface_text=surface,
                    segment=segment_for_span(start_char, end_char, segments),
                    pos_tags=tuple(t.tag_ for t in span_tokens),
                    dep_tags=tuple(t.dep_ for t in span_tokens),
                )
                grouped.setdefault(norm, []).append(occ)

    records: list[CandidateRecord] = []
    for norm in sorted(grouped):
        occs = grouped[norm]
        surface_counts = Counter(o.surface_text for o in occs)
        most_common_surface = surface_counts.most_common(1)[0][0]
        records.append(
            CandidateRecord(
                project=project,
                source_file=source_file,
                normalized_phrase=norm,
                stemmed_phrase=stem_phrase(norm),
                original_word=most_common_surface,
                surface_forms=sorted(surface_counts.keys()),
                occurrences=occs,
            )
        )
    return records
