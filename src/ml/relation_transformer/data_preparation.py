"""Data preparation for Model 2 (Relation & Cardinality Sequence Classification)."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

REL_LABEL_LIST: list[str] = ["NO_RELATION", "1:1", "1:N", "N:1", "M:N"]
REL_LABEL2ID: dict[str, int] = {lbl: i for i, lbl in enumerate(REL_LABEL_LIST)}
REL_ID2LABEL: dict[int, str] = {i: lbl for i, lbl in enumerate(REL_LABEL_LIST)}
ENTITY_MARKER_TOKENS: list[str] = ["[E1]", "[/E1]", "[E2]", "[/E2]"]

DEFAULT_RELATIONS_FILE = Path("data/annotation/relations_50.jsonl")
DEFAULT_NER_METADATA = Path("data/processed/ner/dataset_metadata.json")
DEFAULT_TOKENIZER_PATH = Path("models/tokenizers/distilbert-base-uncased")
DEFAULT_OUTPUT_DIR = Path("data/processed/relation_transformer")


def format_marked_sentence(
    sentence_text: str,
    sentence_start_char: int,
    e1_span: dict,
    e2_span: dict,
) -> str:
    """Insert [E1]...[/E1] and [E2]...[/E2] markers around entity spans in a sentence."""
    s1 = int(e1_span["start_char"]) - sentence_start_char
    e1 = int(e1_span["end_char"]) - sentence_start_char
    s2 = int(e2_span["start_char"]) - sentence_start_char
    e2 = int(e2_span["end_char"]) - sentence_start_char

    if not (0 <= s1 < e1 <= s2 < e2 <= len(sentence_text)):
        raise ValueError(
            f"Invalid/out-of-order relative spans ({s1},{e1}) and ({s2},{e2}) "
            f"for sentence {sentence_text!r}"
        )
    if sentence_text[s1:e1] != e1_span["text"]:
        raise ValueError(f"E1 span mismatch: {sentence_text[s1:e1]!r} != {e1_span['text']!r}")
    if sentence_text[s2:e2] != e2_span["text"]:
        raise ValueError(f"E2 span mismatch: {sentence_text[s2:e2]!r} != {e2_span['text']!r}")

    return (
        sentence_text[:s1]
        + "[E1]"
        + sentence_text[s1:e1]
        + "[/E1]"
        + sentence_text[e1:s2]
        + "[E2]"
        + sentence_text[s2:e2]
        + "[/E2]"
        + sentence_text[e2:]
    )


def prepare_relation_dataset(
    relations_file: Path = DEFAULT_RELATIONS_FILE,
    ner_metadata_path: Path = DEFAULT_NER_METADATA,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    tokenizer_name_or_path: str | Path = DEFAULT_TOKENIZER_PATH,
    allow_draft_smoke_test: bool = False,
    max_length: int = 256,
) -> dict[str, object]:
    """Tokenize marked entity-pair sentences into aligned train/val/test splits."""
    doc_records = [
        json.loads(line)
        for line in relations_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    draft_docs = [
        d for d in doc_records if d["provenance"]["annotation_status"] != "human_verified"
    ]
    if draft_docs and not allow_draft_smoke_test:
        raise ValueError(
            f"Found {len(draft_docs)} unverified draft records. "
            "Pass --allow-draft-smoke-test to build experimental smoke-test splits."
        )
    if draft_docs:
        logger.warning(
            "EXPERIMENTAL DRAFT SMOKE-TEST MODE: %d/%d relation docs are 'draft_unverified'. "
            "Do NOT report results as production-quality performance.",
            len(draft_docs),
            len(doc_records),
        )

    ner_meta = json.loads(ner_metadata_path.read_text(encoding="utf-8"))
    split_doc_ids: dict[str, set[str]] = {
        sname: set(sinfo["doc_ids"]) for sname, sinfo in ner_meta["splits"].items()
    }

    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        str(tokenizer_name_or_path)
    )
    tokenizer.add_special_tokens({"additional_special_tokens": ENTITY_MARKER_TOKENS})

    output_dir.mkdir(parents=True, exist_ok=True)
    split_rows: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}

    for doc in doc_records:
        doc_id = doc["doc_id"]
        target_split = next(
            (sname for sname, ids in split_doc_ids.items() if doc_id in ids), None
        )
        if target_split is None:
            raise ValueError(f"doc_id {doc_id} not found in {ner_metadata_path}")

        for pair in doc["pairs"]:
            marked_text = format_marked_sentence(
                sentence_text=pair["sentence_text"],
                sentence_start_char=int(pair["sentence_start_char"]),
                e1_span=pair["e1_span"],
                e2_span=pair["e2_span"],
            )
            enc = tokenizer(marked_text, truncation=True, max_length=max_length)
            label_str = pair["label"]
            if label_str not in REL_LABEL2ID:
                raise ValueError(f"Unknown label {label_str!r} in {pair['pair_id']}")

            split_rows[target_split].append(
                {
                    "pair_id": pair["pair_id"],
                    "doc_id": doc_id,
                    "domain": doc["domain"],
                    "sentence_index": pair["sentence_index"],
                    "source_entity_id": pair["source_entity_id"],
                    "target_entity_id": pair["target_entity_id"],
                    "source_entity_name": pair["source_entity_name"],
                    "target_entity_name": pair["target_entity_name"],
                    "marked_text": marked_text,
                    "label_str": label_str,
                    "label": REL_LABEL2ID[label_str],
                    "input_ids": list(enc["input_ids"]),
                    "attention_mask": list(enc["attention_mask"]),
                    "provenance": doc["provenance"],
                    "experimental_draft_smoke_test": doc["provenance"]["annotation_status"]
                    != "human_verified",
                }
            )

    split_stats: dict[str, dict[str, object]] = {}
    for sname, rows in split_rows.items():
        (output_dir / f"{sname}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        lbl_counts = Counter(r["label_str"] for r in rows)
        split_stats[sname] = {
            "num_pairs": len(rows),
            "num_documents": len({r["doc_id"] for r in rows}),
            "label_counts": dict(lbl_counts),
        }

    metadata = {
        "task": "Model 2 Relation & Cardinality Sequence Classification Data Preparation",
        "tokenizer": str(tokenizer_name_or_path),
        "entity_marker_tokens": ENTITY_MARKER_TOKENS,
        "label_list": REL_LABEL_LIST,
        "experimental_draft_smoke_test": bool(draft_docs),
        "total_pairs": sum(len(v) for v in split_rows.values()),
        "splits": split_stats,
    }
    (output_dir / "dataset_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Prepare Model 2 relation classification splits.")
    parser.add_argument("--allow-draft-smoke-test", action="store_true")
    args = parser.parse_args()

    meta = prepare_relation_dataset(allow_draft_smoke_test=args.allow_draft_smoke_test)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
