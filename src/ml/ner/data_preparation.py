"""Document-level BIO training data preparation pipeline for Model 1."""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from .label_alignment import (
    IGNORE_INDEX,
    LABEL_LIST,
    align_spans_to_subwords,
    extract_char_spans,
)

logger = logging.getLogger(__name__)

DEFAULT_TOKENIZER_PATH = Path("models/tokenizers/distilbert-base-uncased")
DEFAULT_INPUT_FILES = [
    Path("data/annotation/pilot.jsonl"),
    Path("data/annotation/expansion_batch_001.jsonl"),
]
DEFAULT_OUTPUT_DIR = Path("data/processed/ner")


def _token_set(text: str) -> set[str]:
    return {w.strip(".,;:!?").lower() for w in text.split() if w.strip(".,;:!?")}


def cluster_near_duplicates(
    docs: list[dict], jaccard_threshold: float = 0.80
) -> list[list[dict]]:
    """Group near-duplicate documents into atomic clusters so they never cross splits."""
    n = len(docs)
    token_sets = [_token_set(d["input"]["raw_text"]) for d in docs]
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            s1, s2 = token_sets[i], token_sets[j]
            if not s1 or not s2:
                continue
            if len(s1 & s2) / len(s1 | s2) >= jaccard_threshold:
                union(i, j)

    clusters: dict[int, list[dict]] = defaultdict(list)
    for idx, doc in enumerate(docs):
        clusters[find(idx)].append(doc)
    return list(clusters.values())


def split_documents(
    docs: list[dict],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
    jaccard_threshold: float = 0.80,
) -> dict[str, list[dict]]:
    """Assign document clusters to train/validation/test splits deterministically."""
    clusters = cluster_near_duplicates(docs, jaccard_threshold=jaccard_threshold)
    rng = random.Random(seed)
    # Sort first for platform-independent determinism, then shuffle within domain order
    clusters.sort(key=lambda c: (c[0]["domain"], c[0]["doc_id"]))
    rng.shuffle(clusters)

    total = len(docs)
    target_train = round(total * train_ratio)
    target_val = round(total * val_ratio)

    splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for cluster in clusters:
        if len(splits["train"]) < target_train:
            splits["train"].extend(cluster)
        elif len(splits["validation"]) < target_val:
            splits["validation"].extend(cluster)
        else:
            splits["test"].extend(cluster)
    return splits


def prepare_ner_dataset(
    input_files: list[Path] = DEFAULT_INPUT_FILES,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    tokenizer_name_or_path: str | Path = DEFAULT_TOKENIZER_PATH,
    allow_draft_smoke_test: bool = False,
    seed: int = 42,
) -> dict[str, object]:
    """Convert annotated JSONL paragraphs into tokenized BIO train/val/test splits."""
    raw_docs: list[dict] = []
    seen_ids: set[str] = set()
    for path in input_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            doc = json.loads(line)
            if doc["doc_id"] in seen_ids:
                raise ValueError(f"Duplicate doc_id {doc['doc_id']}")
            seen_ids.add(doc["doc_id"])
            raw_docs.append(doc)

    draft_docs = [
        d for d in raw_docs if d["provenance"]["annotation_status"] != "human_verified"
    ]
    if draft_docs and not allow_draft_smoke_test:
        raise ValueError(
            f"Found {len(draft_docs)} unverified draft records. "
            "Pass allow_draft_smoke_test=True (--allow-draft-smoke-test) to run "
            "an explicit experimental smoke-test build."
        )

    if draft_docs:
        logger.warning(
            "EXPERIMENTAL DRAFT SMOKE-TEST MODE: %d/%d records are 'draft_unverified' "
            "('synthetic_draft'). Do NOT report results as human-verified ground truth.",
            len(draft_docs),
            len(raw_docs),
        )

    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        str(tokenizer_name_or_path)
    )

    doc_splits = split_documents(raw_docs, seed=seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_stats: dict[str, dict[str, object]] = {}
    for split_name, docs in doc_splits.items():
        out_path = output_dir / f"{split_name}.jsonl"
        label_counts: Counter[str] = Counter()
        domain_counts: Counter[str] = Counter()
        prov_counts: Counter[str] = Counter()
        records_out: list[str] = []

        for doc in docs:
            spans = extract_char_spans(doc)
            aligned = align_spans_to_subwords(
                raw_text=doc["input"]["raw_text"],
                spans=spans,
                tokenizer=tokenizer,
            )
            for tag, lbl_id in zip(aligned["bio_tags"], aligned["labels"]):
                if lbl_id != IGNORE_INDEX:
                    label_counts[tag] += 1

            domain_counts[doc["domain"]] += 1
            prov_counts[doc["provenance"]["annotation_status"]] += 1

            record = {
                "doc_id": doc["doc_id"],
                "domain": doc["domain"],
                "scenario_id": doc.get("scenario_id"),
                "provenance": doc["provenance"],
                "experimental_draft_smoke_test": doc["provenance"]["annotation_status"]
                != "human_verified",
                "raw_text": doc["input"]["raw_text"],
                "input_ids": aligned["input_ids"],
                "attention_mask": aligned["attention_mask"],
                "offset_mapping": aligned["offset_mapping"],
                "labels": aligned["labels"],
                "bio_tags": aligned["bio_tags"],
            }
            records_out.append(json.dumps(record))

        out_path.write_text("\n".join(records_out) + "\n", encoding="utf-8")
        split_stats[split_name] = {
            "num_documents": len(docs),
            "doc_ids": [d["doc_id"] for d in docs],
            "domains": dict(sorted(domain_counts.items())),
            "annotation_statuses": dict(prov_counts),
            "token_label_counts": dict(label_counts),
        }

    metadata = {
        "task": "Model 1 BIO Token Classification Data Preparation",
        "tokenizer": str(tokenizer_name_or_path),
        "label_list": LABEL_LIST,
        "ignore_index": IGNORE_INDEX,
        "seed": seed,
        "experimental_draft_smoke_test": bool(draft_docs),
        "warning": (
            "Contains synthetic_draft / draft_unverified records. "
            "For pipeline verification and experimental smoke-testing only."
            if draft_docs
            else "All records human_verified."
        ),
        "total_documents": len(raw_docs),
        "splits": split_stats,
    }
    (output_dir / "dataset_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Prepare Model 1 BIO NER dataset splits.")
    parser.add_argument(
        "--inputs", nargs="+", type=Path, default=DEFAULT_INPUT_FILES
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--tokenizer", type=str, default=str(DEFAULT_TOKENIZER_PATH)
    )
    parser.add_argument(
        "--allow-draft-smoke-test",
        action="store_true",
        help="Explicitly allow draft_unverified records for experimental smoke testing.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    metadata = prepare_ner_dataset(
        input_files=args.inputs,
        output_dir=args.output_dir,
        tokenizer_name_or_path=args.tokenizer,
        allow_draft_smoke_test=args.allow_draft_smoke_test,
        seed=args.seed,
    )
    print(json.dumps({k: v for k, v in metadata.items() if k != "splits"}, indent=2))
    for sname, sinfo in metadata["splits"].items():
        print(f"  {sname:10s}: {sinfo['num_documents']:2d} docs | tokens={sinfo['token_label_counts']}")


if __name__ == "__main__":
    main()
