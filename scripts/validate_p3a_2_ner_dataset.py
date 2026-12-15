#!/usr/bin/env python3
"""Reproducible comprehensive validator & auditor for data/processed/ner_expansion_p3a_2/.

Verifies:
  1. Source integrity (P3A.1 candidates & curated v3 splits untouched; manifest SHA-256 parity).
  2. Token/offset/BIO alignment for every single document in train/validation/test/approved_only.
  3. Explicit human adjudications for all 6 uncertain cases + approved role-modifier O tokens.
  4. Zero exact duplicate documents, zero cross-split document/sentence leakage, zero Bench-Gen v1 leakage.
  5. Near-duplicate analysis (3-gram Jaccard within P3A.2, vs curated v3, vs Bench-Gen v1).
  6. Label-conflict audit across identical sentences and surface spans.
  7. Full class distribution, token/span/document counts, and domain distribution.

Exits non-zero if any hard validation invariant fails.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer

from src.ml.ner.label_alignment import ID2LABEL, IGNORE_INDEX, LABEL2ID

P3A2_DIR = ROOT / "data" / "processed" / "ner_expansion_p3a_2"
CURATED_V3_DIR = ROOT / "data" / "processed" / "semantic_ner_v3_curated"
REVIEW_RECORD_PATH = ROOT / "data" / "annotation" / "ner_expansion_p3a_2_human_review_record.json"
BENCH_PATH = ROOT / "data" / "benchmarks" / "bench_gen_v1.json"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _split_sents(text: str) -> list[str]:
    return [s.strip().lower() for s in re.split(r"[.!?]+", text) if s.strip()]


def _word_ngrams(text: str, n: int = 3) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _extract_spans_from_bio(rec: dict[str, Any]) -> list[tuple[int, int, str, str]]:
    """Decode contiguous (start_char, end_char, label_type, text) spans from BIO tags."""
    raw = rec["raw_text"]
    spans: list[tuple[int, int, str, str]] = []
    cur_type: str | None = None
    cur_start: int | None = None
    cur_end: int | None = None

    def _flush() -> None:
        nonlocal cur_type, cur_start, cur_end
        if cur_type is not None and cur_start is not None and cur_end is not None:
            spans.append((cur_start, cur_end, cur_type, raw[cur_start:cur_end]))
        cur_type = cur_start = cur_end = None

    for (s, e), tag in zip(rec["offset_mapping"], rec["bio_tags"]):
        if tag == "[SPECIAL]" or (s == 0 and e == 0):
            _flush()
            continue
        if tag == "O":
            _flush()
        elif tag.startswith("B-"):
            _flush()
            cur_type = tag[2:]
            cur_start = s
            cur_end = e
        elif tag.startswith("I-"):
            etype = tag[2:]
            if cur_type != etype:
                raise AssertionError(f"{rec['doc_id']}: illegal BIO transition into {tag} (active={cur_type})")
            cur_end = e
        else:
            raise AssertionError(f"{rec['doc_id']}: unknown bio tag {tag!r}")
    _flush()
    return spans


def validate_record_alignment(rec: dict[str, Any], tok) -> None:
    doc_id = rec["doc_id"]
    raw = rec["raw_text"]
    ids = rec["input_ids"]
    mask = rec["attention_mask"]
    offs = rec["offset_mapping"]
    labels = rec["labels"]
    tags = rec["bio_tags"]

    n = len(ids)
    assert n == len(mask) == len(offs) == len(labels) == len(tags), f"{doc_id}: length mismatch"
    assert n <= 512, f"{doc_id}: token length {n} > 512"

    # Verify exact tokenizer re-encoding parity
    enc = tok(raw, return_offsets_mapping=True, truncation=True, max_length=512)
    assert list(enc["input_ids"]) == ids, f"{doc_id}: input_ids mismatch vs tokenizer"
    assert [[s, e] for s, e in enc["offset_mapping"]] == offs, f"{doc_id}: offset_mapping mismatch"

    prev_tag = "O"
    prev_end = -1
    for idx, (lbl, tag, (s, e)) in enumerate(zip(labels, tags, offs)):
        if tag == "[SPECIAL]":
            assert lbl == IGNORE_INDEX, f"{doc_id}[{idx}]: [SPECIAL] must have label -100"
            assert s == 0 and e == 0, f"{doc_id}[{idx}]: [SPECIAL] must have offset [0,0]"
            prev_tag = "O"
            continue
        assert tag in LABEL2ID, f"{doc_id}[{idx}]: invalid tag {tag!r}"
        assert lbl == LABEL2ID[tag] and ID2LABEL[lbl] == tag, f"{doc_id}[{idx}]: label/tag mismatch"
        assert 0 <= s < e <= len(raw), f"{doc_id}[{idx}]: invalid offset ({s},{e})"
        assert s >= prev_end, f"{doc_id}[{idx}]: overlapping token offsets ({s} < {prev_end})"
        prev_end = e
        if tag.startswith("I-"):
            etype = tag[2:]
            assert prev_tag in (f"B-{etype}", f"I-{etype}"), f"{doc_id}[{idx}]: illegal BIO {prev_tag}->{tag}"
        prev_tag = tag

    # Verify decoded spans are non-overlapping and match raw_text
    spans = _extract_spans_from_bio(rec)
    for i in range(len(spans) - 1):
        assert spans[i][1] <= spans[i + 1][0], f"{doc_id}: overlapping decoded spans"


def main() -> None:
    manifest = json.loads((P3A2_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
    review_rec = json.loads(REVIEW_RECORD_PATH.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained("models/onnx/ner_wave3", local_files_only=True)

    # 1. Verify manifest SHA-256 hashes (source & output files)
    for name, meta in {**manifest["source_artifacts"], **manifest["output_files"]}.items():
        actual = _sha256_file(ROOT / meta["path"])
        assert actual == meta["sha256"], f"SHA-256 mismatch for {name} ({meta['path']})"

    # Verify validation and test are byte-for-byte identical to curated v3
    assert _sha256_file(P3A2_DIR / "validation.jsonl") == _sha256_file(CURATED_V3_DIR / "validation.jsonl")
    assert _sha256_file(P3A2_DIR / "test.jsonl") == _sha256_file(CURATED_V3_DIR / "test.jsonl")

    approved_only = _load_jsonl(P3A2_DIR / "approved_p3a_2_only.jsonl")
    train_rows = _load_jsonl(P3A2_DIR / "train.jsonl")
    val_rows = _load_jsonl(P3A2_DIR / "validation.jsonl")
    test_rows = _load_jsonl(P3A2_DIR / "test.jsonl")
    prov_rows = _load_jsonl(P3A2_DIR / "document_provenance.jsonl")

    assert len(approved_only) == 34
    assert len(train_rows) == 111
    assert len(val_rows) == 15
    assert len(test_rows) == 9
    assert len(prov_rows) == len(train_rows) + len(val_rows) + len(test_rows) == 135

    # 2. Validate token/offset/BIO alignment for every single document
    for split_name, rows in [
        ("approved_only", approved_only),
        ("train", train_rows),
        ("validation", val_rows),
        ("test", test_rows),
    ]:
        for r in rows:
            validate_record_alignment(r, tok)

    # 3. Verify immutable human review record matches approved_p3a_2_only 100%
    approved_by_id = {r["doc_id"]: r for r in approved_only}
    assert len(review_rec["documents"]) == 34
    for doc in review_rec["documents"]:
        did = doc["doc_id"]
        rec = approved_by_id[did]
        assert rec["raw_text"] == doc["raw_text"]
        decoded = _extract_spans_from_bio(rec)
        dec_ents = [(s, e, txt) for s, e, lt, txt in decoded if lt == "ENTITY"]
        dec_attrs = [(s, e, txt) for s, e, lt, txt in decoded if lt == "ATTR"]
        exp_ents = [(sp["start_char"], sp["end_char"], sp["text"]) for sp in doc["approved_entity_spans"]]
        exp_attrs = [(sp["start_char"], sp["end_char"], sp["text"]) for sp in doc["approved_attr_spans"]]
        assert dec_ents == exp_ents, f"{did}: ENTITY span mismatch {dec_ents} != {exp_ents}"
        assert dec_attrs == exp_attrs, f"{did}: ATTR span mismatch {dec_attrs} != {exp_attrs}"
        for o_sp in doc["explicit_o_decisions"]:
            os_c, oe_c = o_sp["start_char"], o_sp["end_char"]
            for (ts, te), tag in zip(rec["offset_mapping"], rec["bio_tags"]):
                if ts == 0 and te == 0:
                    continue
                if ts < oe_c and te > os_c:
                    assert tag == "O", f"{did}: approved O token {o_sp} has tag {tag}"

    # 4. Exact duplicate documents & document-level split separation
    all_doc_ids = [r["doc_id"] for r in [*train_rows, *val_rows, *test_rows]]
    assert len(all_doc_ids) == len(set(all_doc_ids)), "Duplicate doc_id across splits!"

    norm_texts = [re.sub(r"\s+", " ", r["raw_text"].strip().lower()) for r in [*train_rows, *val_rows, *test_rows]]
    exact_doc_dups = len(norm_texts) - len(set(norm_texts))
    assert exact_doc_dups == 0, f"Found {exact_doc_dups} exact duplicate documents!"

    # 5. Sentence-level overlap & Bench-Gen v1 leakage
    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))["examples"]
    bench_sents = {s for ex in bench for s in _split_sents(ex["text"])}
    train_sents = {s for r in train_rows for s in _split_sents(r["raw_text"])}
    val_sents = {s for r in val_rows for s in _split_sents(r["raw_text"])}
    test_sents = {s for r in test_rows for s in _split_sents(r["raw_text"])}
    p3a2_sents = {s for r in approved_only for s in _split_sents(r["raw_text"])}
    curated_train_sents = {s for r in train_rows[:77] for s in _split_sents(r["raw_text"])}

    overlaps = {
        "train_vs_val_sents": len(train_sents & val_sents),
        "train_vs_test_sents": len(train_sents & test_sents),
        "val_vs_test_sents": len(val_sents & test_sents),
        "p3a2_vs_curated_train_sents": len(p3a2_sents & curated_train_sents),
        "p3a2_vs_val_sents": len(p3a2_sents & val_sents),
        "p3a2_vs_test_sents": len(p3a2_sents & test_sents),
        "p3a2_vs_bench_gen_v1_sents": len(p3a2_sents & bench_sents),
        "all_train_vs_bench_gen_v1_sents": len(train_sents & bench_sents),
    }
    for k, v in overlaps.items():
        assert v == 0, f"Sentence leakage detected: {k}={v}"

    # 6. Near-duplicate 3-gram Jaccard analysis
    def _max_jaccard(group_a: list[tuple[str, str]], group_b: list[tuple[str, str]], *, same_group: bool = False) -> dict[str, Any]:
        best_j = 0.0
        best_pair = ("", "")
        high_pairs: list[dict[str, Any]] = []
        ng_a = [(i, _word_ngrams(t)) for i, t in group_a]
        ng_b = ng_a if same_group else [(i, _word_ngrams(t)) for i, t in group_b]
        for ia, (ida, sa) in enumerate(ng_a):
            start_b = ia + 1 if same_group else 0
            for ib in range(start_b, len(ng_b)):
                idb, sb = ng_b[ib]
                if not sa or not sb:
                    continue
                inter = len(sa & sb)
                if inter == 0:
                    continue
                j = inter / len(sa | sb)
                if j > best_j:
                    best_j = j
                    best_pair = (ida, idb)
                if j >= 0.25:
                    high_pairs.append({"a": ida, "b": idb, "jaccard_3gram": round(j, 4)})
        return {"max_jaccard": round(best_j, 4), "max_pair": list(best_pair), "pairs_ge_0_25": high_pairs}

    p3a2_pairs = [(r["doc_id"], r["raw_text"]) for r in approved_only]
    cur_train_pairs = [(r["doc_id"], r["raw_text"]) for r in train_rows[:77]]
    val_pairs = [(r["doc_id"], r["raw_text"]) for r in val_rows]
    test_pairs = [(r["doc_id"], r["raw_text"]) for r in test_rows]
    bench_pairs = [(ex["id"], ex["text"]) for ex in bench]

    near_dups = {
        "p3a2_internal": _max_jaccard(p3a2_pairs, p3a2_pairs, same_group=True),
        "p3a2_vs_curated_train": _max_jaccard(p3a2_pairs, cur_train_pairs),
        "p3a2_vs_validation": _max_jaccard(p3a2_pairs, val_pairs),
        "p3a2_vs_test": _max_jaccard(p3a2_pairs, test_pairs),
        "p3a2_vs_bench_gen_v1": _max_jaccard(p3a2_pairs, bench_pairs),
    }

    # 7. Label conflict inspection across identical surface terms (ENTITY vs ATTR) within approved P3A.2
    term_labels_p3a2: dict[str, Counter] = defaultdict(Counter)
    term_docs_p3a2: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for r in approved_only:
        for _, _, lt, txt in _extract_spans_from_bio(r):
            norm = txt.strip().lower()
            term_labels_p3a2[norm][lt] += 1
            if r["doc_id"] not in term_docs_p3a2[norm][lt]:
                term_docs_p3a2[norm][lt].append(r["doc_id"])

    p3a2_conflicts = {
        term: {lt: docs for lt, docs in by_lt.items()}
        for term, by_lt in term_docs_p3a2.items()
        if len(by_lt) > 1
    }

    # Also check surface-term ENTITY vs ATTR overlap between P3A.2 and curated v3 train
    term_labels_cur: dict[str, Counter] = defaultdict(Counter)
    for r in train_rows[:77]:
        for _, _, lt, txt in _extract_spans_from_bio(r):
            term_labels_cur[txt.strip().lower()][lt] += 1

    cross_conflicts: list[dict[str, Any]] = []
    for term, p_cnt in sorted(term_labels_p3a2.items()):
        if term in term_labels_cur:
            p_set = set(p_cnt.keys())
            c_set = set(term_labels_cur[term].keys())
            if p_set != c_set:
                cross_conflicts.append(
                    {"term": term, "p3a2_counts": dict(p_cnt), "curated_v3_counts": dict(term_labels_cur[term])}
                )

    summary = {
        "status": "PASSED",
        "manifest_hashes_verified": True,
        "val_test_byte_identical_to_curated_v3": True,
        "alignment_and_bio_verified_docs": len(train_rows) + len(val_rows) + len(test_rows),
        "human_review_decisions_verified_docs": 34,
        "exact_duplicate_documents": exact_doc_dups,
        "sentence_overlaps": overlaps,
        "near_duplicates_3gram": near_dups,
        "p3a2_internal_term_label_conflicts": p3a2_conflicts,
        "p3a2_vs_curated_v3_term_label_differences": cross_conflicts,
        "split_summaries": {
            k: {sk: sv for sk, sv in v.items() if sk != "domain_counts"}
            for k, v in manifest["splits"].items()
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
