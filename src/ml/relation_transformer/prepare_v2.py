"""Prepare 6-class Model 2 v2 datasets (document-level & unseen-domain holdout splits)."""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from .data_preparation import (
    DEFAULT_TOKENIZER_PATH,
    ENTITY_MARKER_TOKENS,
    format_marked_sentence,
)

logger = logging.getLogger(__name__)

REL_V2_LABEL_LIST: list[str] = [
    "NO_RELATION",
    "1:1",
    "1:N",
    "N:1",
    "M:N",
    "UNKNOWN",
]
REL_V2_LABEL2ID: dict[str, int] = {lbl: i for i, lbl in enumerate(REL_V2_LABEL_LIST)}

DEFAULT_RELATIONS_50 = Path("data/annotation/relations_50.jsonl")
DEFAULT_RELATIONS_EXP = Path("data/annotation/relations_expansion_001.jsonl")
DEFAULT_COMBINED_OUT = Path("data/annotation/relations_150.jsonl")
DEFAULT_V2_OUT_DIR = Path("data/processed/relation_transformer_v2")
DEFAULT_UNSEEN_OUT_DIR = Path("data/processed/relation_transformer_v2_unseen_domain")

UNSEEN_HOLDOUT_DOMAINS: tuple[str, ...] = (
    "hospital",
    "ride_sharing",
    "music_streaming",
    "smart_agriculture",
    "podcast_publishing",
    "fitness_gym",
)


def combine_and_validate_relations(
    files: list[Path],
    combined_out: Path = DEFAULT_COMBINED_OUT,
    allow_draft_smoke_test: bool = False,
) -> list[dict]:
    """Combine relation JSONL files, validate every doc & pair, and write combined JSONL."""
    docs: list[dict] = []
    seen_doc_ids: set[str] = set()
    seen_pair_ids: set[str] = set()

    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            doc = json.loads(line)
            did = doc["doc_id"]
            if did in seen_doc_ids:
                raise ValueError(f"Duplicate doc_id: {did}")
            seen_doc_ids.add(did)

            if doc.get("schema_version") != "1.0.0":
                raise ValueError(f"{did}: unsupported schema_version {doc.get('schema_version')!r}")

            for pair in doc.get("pairs", []):
                pid = pair["pair_id"]
                if pid in seen_pair_ids:
                    raise ValueError(f"Duplicate pair_id: {pid}")
                seen_pair_ids.add(pid)
                if pair["label"] not in REL_V2_LABEL2ID:
                    raise ValueError(f"{pid}: invalid label {pair['label']!r}")
                _ = format_marked_sentence(
                    sentence_text=pair["sentence_text"],
                    sentence_start_char=int(pair["sentence_start_char"]),
                    e1_span=pair["e1_span"],
                    e2_span=pair["e2_span"],
                )
            docs.append(doc)

    draft_docs = [
        d for d in docs if d["provenance"]["annotation_status"] != "human_verified"
    ]
    if draft_docs and not allow_draft_smoke_test:
        raise ValueError(
            f"Found {len(draft_docs)} unverified draft records. "
            "Pass --allow-draft-smoke-test to prepare experimental smoke-test splits."
        )

    combined_out.parent.mkdir(parents=True, exist_ok=True)
    combined_out.write_text(
        "\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8"
    )
    return docs


def _tokenize_docs_to_splits(
    split_docs: dict[str, list[dict]],
    output_dir: Path,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 256,
    extra_meta: dict[str, object] | None = None,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    split_rows: dict[str, list[dict]] = {k: [] for k in split_docs}

    for sname, docs in split_docs.items():
        for doc in docs:
            for pair in doc["pairs"]:
                marked_text = format_marked_sentence(
                    sentence_text=pair["sentence_text"],
                    sentence_start_char=int(pair["sentence_start_char"]),
                    e1_span=pair["e1_span"],
                    e2_span=pair["e2_span"],
                )
                enc = tokenizer(marked_text, truncation=True, max_length=max_length)
                lbl = pair["label"]
                split_rows[sname].append(
                    {
                        "pair_id": pair["pair_id"],
                        "doc_id": doc["doc_id"],
                        "domain": doc["domain"],
                        "sentence_index": pair["sentence_index"],
                        "source_entity_id": pair["source_entity_id"],
                        "target_entity_id": pair["target_entity_id"],
                        "source_entity_name": pair["source_entity_name"],
                        "target_entity_name": pair["target_entity_name"],
                        "marked_text": marked_text,
                        "label_str": lbl,
                        "label": REL_V2_LABEL2ID[lbl],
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
        split_stats[sname] = {
            "num_pairs": len(rows),
            "num_documents": len({r["doc_id"] for r in rows}),
            "domains": sorted({r["domain"] for r in rows}),
            "label_counts": dict(Counter(r["label_str"] for r in rows)),
        }

    metadata: dict[str, object] = {
        "task": "Model 2 v2 6-Class Relation & Cardinality Classification",
        "entity_marker_tokens": ENTITY_MARKER_TOKENS,
        "label_list": REL_V2_LABEL_LIST,
        "experimental_draft_smoke_test": True,
        "total_documents": sum(len(v) for v in split_docs.values()),
        "total_pairs": sum(len(v) for v in split_rows.values()),
        "splits": split_stats,
    }
    if extra_meta:
        metadata.update(extra_meta)
    (output_dir / "dataset_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def _stratified_doc_split(
    docs: list[dict],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, list[dict]]:
    """Split documents greedily by rare-class coverage + target document ratios."""
    rng = random.Random(seed)
    shuffled = list(docs)
    rng.shuffle(shuffled)

    # Sort rarest-label-containing docs first for balanced assignment
    global_counts = Counter(p["label"] for d in docs for p in d["pairs"])

    def doc_rarity(d: dict) -> float:
        lbls = [p["label"] for p in d["pairs"]]
        return min(global_counts[l] for l in lbls) if lbls else 1e9

    shuffled.sort(key=doc_rarity)

    n = len(docs)
    targets = {
        "train": int(round(n * ratios[0])),
        "validation": int(round(n * ratios[1])),
        "test": n - int(round(n * ratios[0])) - int(round(n * ratios[1])),
    }
    split_docs: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    split_lbls: dict[str, Counter[str]] = {k: Counter() for k in split_docs}

    for d in shuffled:
        d_lbls = Counter(p["label"] for p in d["pairs"])
        available = [k for k in ("train", "validation", "test") if len(split_docs[k]) < targets[k]]
        if not available:
            available = ["train"]

        # Score each available split by how underrepresented d's labels are in that split
        def score_split(sname: str) -> tuple[float, float]:
            tot_s = max(1, sum(split_lbls[sname].values()))
            need = sum(
                (d_lbls[l] * (global_counts[l] / max(1, split_lbls[sname][l] + 0.5)))
                for l in d_lbls
            )
            fill_ratio = len(split_docs[sname]) / max(1, targets[sname])
            return (need / tot_s, -fill_ratio)

        best = max(available, key=score_split)
        split_docs[best].append(d)
        split_lbls[best].update(d_lbls)

    return split_docs


def prepare_v2_datasets(
    allow_draft_smoke_test: bool = False,
    seed: int = 42,
) -> dict[str, object]:
    docs = combine_and_validate_relations(
        [DEFAULT_RELATIONS_50, DEFAULT_RELATIONS_EXP],
        combined_out=DEFAULT_COMBINED_OUT,
        allow_draft_smoke_test=allow_draft_smoke_test,
    )

    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        str(DEFAULT_TOKENIZER_PATH)
    )
    tokenizer.add_special_tokens({"additional_special_tokens": ENTITY_MARKER_TOKENS})

    # 1. Stratified document-level split (70/15/15)
    doc_splits = _stratified_doc_split(docs, ratios=(0.70, 0.15, 0.15), seed=seed)
    v2_meta = _tokenize_docs_to_splits(
        doc_splits,
        output_dir=DEFAULT_V2_OUT_DIR,
        tokenizer=tokenizer,
        extra_meta={"split_strategy": "stratified_by_document_70_15_15"},
    )

    # 2. Unseen-domain holdout split (entire domains held out in test)
    holdout_set = set(UNSEEN_HOLDOUT_DOMAINS)
    unseen_test = [d for d in docs if d["domain"] in holdout_set]
    seen_docs = [d for d in docs if d["domain"] not in holdout_set]

    rng = random.Random(seed)
    seen_shuffled = list(seen_docs)
    rng.shuffle(seen_shuffled)
    val_count = max(1, int(round(len(seen_shuffled) * 0.15)))
    unseen_splits = {
        "train": seen_shuffled[val_count:],
        "validation": seen_shuffled[:val_count],
        "test": unseen_test,
    }
    unseen_meta = _tokenize_docs_to_splits(
        unseen_splits,
        output_dir=DEFAULT_UNSEEN_OUT_DIR,
        tokenizer=tokenizer,
        extra_meta={
            "split_strategy": "unseen_domain_holdout",
            "held_out_domains": list(UNSEEN_HOLDOUT_DOMAINS),
        },
    )

    return {"v2_document_split": v2_meta, "v2_unseen_domain_split": unseen_meta}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Prepare 6-class Model 2 v2 splits.")
    parser.add_argument("--allow-draft-smoke-test", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res = prepare_v2_datasets(
        allow_draft_smoke_test=args.allow_draft_smoke_test,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
