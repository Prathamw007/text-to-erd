"""Character-offset to DistilBERT subword BIO label alignment."""

from __future__ import annotations

from dataclasses import dataclass

from transformers import PreTrainedTokenizerBase

LABEL_LIST: list[str] = ["O", "B-ENTITY", "I-ENTITY", "B-ATTR", "I-ATTR"]
LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(LABEL_LIST)}
ID2LABEL: dict[int, str] = {idx: label for idx, label in enumerate(LABEL_LIST)}
IGNORE_INDEX: int = -100


@dataclass(frozen=True)
class CharSpan:
    """Character-level entity or attribute span."""

    start_char: int
    end_char: int
    label_type: str  # "ENTITY" or "ATTR"


def extract_char_spans(doc: dict) -> list[CharSpan]:
    """Extract sorted, non-overlapping ENTITY and ATTR spans from an annotation record.

    Ambiguous attributes (entity_id is None) are included as ATTR spans because
    BIO tagging only identifies attribute mentions, not ownership.
    """
    raw = doc["input"]["raw_text"]
    spans: list[CharSpan] = []

    for ent in doc["entities"]:
        for ev in ent["evidence"]:
            s, e = int(ev["start_char"]), int(ev["end_char"])
            assert raw[s:e] == ev["text"], f"{doc['doc_id']}: entity span mismatch"
            spans.append(CharSpan(start_char=s, end_char=e, label_type="ENTITY"))

    for attr in doc["attributes"]:
        ev = attr["evidence"]
        s, e = int(ev["start_char"]), int(ev["end_char"])
        assert raw[s:e] == ev["text"], f"{doc['doc_id']}: attr span mismatch"
        spans.append(CharSpan(start_char=s, end_char=e, label_type="ATTR"))

    spans.sort(key=lambda sp: (sp.start_char, sp.end_char))
    for i in range(len(spans) - 1):
        if spans[i].end_char > spans[i + 1].start_char:
            raise ValueError(
                f"{doc['doc_id']}: overlapping spans {spans[i]} and {spans[i + 1]}"
            )
    return spans


def align_spans_to_subwords(
    raw_text: str,
    spans: list[CharSpan],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 512,
) -> dict[str, object]:
    """Tokenize raw_text with a fast tokenizer and align char spans to BIO labels."""
    if not tokenizer.is_fast:
        raise ValueError("A Hugging Face fast tokenizer is required for offset mapping.")

    encoding = tokenizer(
        raw_text,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
    )
    offsets: list[tuple[int, int]] = [tuple(pair) for pair in encoding["offset_mapping"]]
    sequence_ids = encoding.sequence_ids()

    labels: list[int] = []
    bio_tags: list[str] = []
    started_spans: set[int] = set()

    for tok_idx, (tok_start, tok_end) in enumerate(offsets):
        seq_id = sequence_ids[tok_idx]
        if seq_id is None or (tok_start == 0 and tok_end == 0):
            labels.append(IGNORE_INDEX)
            bio_tags.append("[SPECIAL]")
            continue

        matched_span_idx: int | None = None
        for sp_idx, sp in enumerate(spans):
            if tok_start < sp.end_char and tok_end > sp.start_char:
                if matched_span_idx is not None:
                    raise ValueError(
                        f"Token ({tok_start}, {tok_end}) overlaps multiple spans."
                    )
                matched_span_idx = sp_idx

        if matched_span_idx is None:
            labels.append(LABEL2ID["O"])
            bio_tags.append("O")
        else:
            sp = spans[matched_span_idx]
            prefix = "I" if matched_span_idx in started_spans else "B"
            started_spans.add(matched_span_idx)
            tag = f"{prefix}-{sp.label_type}"
            labels.append(LABEL2ID[tag])
            bio_tags.append(tag)

    return {
        "input_ids": list(encoding["input_ids"]),
        "attention_mask": list(encoding["attention_mask"]),
        "offset_mapping": [[s, e] for s, e in offsets],
        "labels": labels,
        "bio_tags": bio_tags,
        "tokens": tokenizer.convert_ids_to_tokens(encoding["input_ids"]),
    }
