"""Validate PyTorch vs ONNX Runtime numerical, prediction, and E2E parity + CPU latency."""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.inference.pipeline import TextToERDPipeline
from src.ml.ner.label_alignment import ID2LABEL

NER_PT_DIR = Path("models/ner_distilbert_smoke/best_model")
NER_ONNX_DIR = Path("models/onnx/ner_smoke")
REL_PT_DIR = Path("models/relation_distilbert_v2/best_model")
REL_ONNX_DIR = Path("models/onnx/relation_v2")

WARMUP_RUNS = 10
BENCH_RUNS = 50

EXAMPLES = {
    "University": (
        "A university has many departments, and each department has a name and building. "
        "Each department offers multiple courses with a unique course code, title, and credits. "
        "A department also has many students, where each student has a full name, email, and phone number. "
        "Students enroll in many courses, and each course can have many students."
    ),
    "E-Commerce": (
        "Customers create accounts with a unique email and shipping address. "
        "A customer can place many orders, where each order records an order date and total amount. "
        "Each order contains one or more order items, and each order item references a product with a quantity and unit price."
    ),
    "Hospital": (
        "A hospital employs many doctors, and each doctor belongs to one medical department. "
        "Each doctor has a full name, specialty, and unique license number. "
        "A patient can book multiple appointments with doctors, and each appointment has an appointment date and notes."
    ),
    "Teacher-Student": (
        "A Teacher has multiple Students. A student has multiple subjects. "
        "A Student has a name, address, student id. "
        "A subject has multiple Chapters. A chapter has multiple pages."
    ),
    "Library": (
        "A library has multiple books. "
        "A member can borrow multiple books, and each book can be borrowed by many members."
    ),
    "Inventory": (
        "A warehouse stores many items. "
        "A supplier provides multiple items, and each item can be supplied by many suppliers."
    ),
    "Airline": (
        "An airline operates many flights. "
        "A passenger can book multiple flights, and each flight can carry many passengers."
    ),
    "Book-Page-Line": (
        "A student has many book. A book has many pages, a page has many lines. "
        "A line has many words. A word has only one token."
    ),
}


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _create_ort_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def _compare_logits(
    pt_model: torch.nn.Module,
    ort_sess: ort.InferenceSession,
    tokenizer: AutoTokenizer,
    texts: list[str],
    max_length: int,
    token_level: bool,
) -> dict:
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    with torch.no_grad():
        pt_logits = pt_model(
            input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
        ).logits.cpu().numpy()

    ort_inputs = {
        "input_ids": enc["input_ids"].numpy().astype(np.int64),
        "attention_mask": enc["attention_mask"].numpy().astype(np.int64),
    }
    ort_logits = ort_sess.run(["logits"], ort_inputs)[0]

    pt_probs = _softmax(pt_logits)
    ort_probs = _softmax(ort_logits)

    max_logit_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    max_prob_diff = float(np.max(np.abs(pt_probs - ort_probs)))

    if token_level:
        mask = enc["attention_mask"].numpy() == 1
        pt_preds = np.argmax(pt_probs, axis=-1)[mask]
        ort_preds = np.argmax(ort_probs, axis=-1)[mask]
        total = int(mask.sum())
        matches = int(np.sum(pt_preds == ort_preds))
    else:
        pt_preds = np.argmax(pt_probs, axis=-1)
        ort_preds = np.argmax(ort_probs, axis=-1)
        total = int(len(pt_preds))
        matches = int(np.sum(pt_preds == ort_preds))

    return {
        "batch_size": len(texts),
        "seq_len": int(enc["input_ids"].shape[1]),
        "max_abs_logit_diff": round(max_logit_diff, 8),
        "max_abs_prob_diff": round(max_prob_diff, 8),
        "prediction_matches": f"{matches}/{total}",
        "exact_prediction_match": matches == total,
    }


def _benchmark_cpu(
    pt_model: torch.nn.Module,
    ort_sess: ort.InferenceSession,
    tokenizer: AutoTokenizer,
    texts: list[str],
    max_length: int,
) -> dict:
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    pt_ids = enc["input_ids"]
    pt_mask = enc["attention_mask"]
    ort_inputs = {
        "input_ids": pt_ids.numpy().astype(np.int64),
        "attention_mask": pt_mask.numpy().astype(np.int64),
    }

    for _ in range(WARMUP_RUNS):
        with torch.no_grad():
            _ = pt_model(input_ids=pt_ids, attention_mask=pt_mask).logits
        _ = ort_sess.run(["logits"], ort_inputs)

    pt_times: list[float] = []
    for _ in range(BENCH_RUNS):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = pt_model(input_ids=pt_ids, attention_mask=pt_mask).logits
        pt_times.append((time.perf_counter() - t0) * 1000.0)

    ort_times: list[float] = []
    for _ in range(BENCH_RUNS):
        t0 = time.perf_counter()
        _ = ort_sess.run(["logits"], ort_inputs)
        ort_times.append((time.perf_counter() - t0) * 1000.0)

    return {
        "batch_size": len(texts),
        "seq_len": int(pt_ids.shape[1]),
        "warmup_runs": WARMUP_RUNS,
        "measured_runs": BENCH_RUNS,
        "pytorch_avg_ms": round(statistics.mean(pt_times), 3),
        "pytorch_median_ms": round(statistics.median(pt_times), 3),
        "onnx_avg_ms": round(statistics.mean(ort_times), 3),
        "onnx_median_ms": round(statistics.median(ort_times), 3),
    }


def main() -> None:
    onnx.checker.check_model(onnx.load(str(NER_ONNX_DIR / "model.onnx")))
    onnx.checker.check_model(onnx.load(str(REL_ONNX_DIR / "model.onnx")))

    ner_tok_pt = AutoTokenizer.from_pretrained(NER_PT_DIR)
    ner_tok_ox = AutoTokenizer.from_pretrained(NER_ONNX_DIR)
    ner_pt = AutoModelForTokenClassification.from_pretrained(NER_PT_DIR).eval()
    ner_ort = _create_ort_session(NER_ONNX_DIR / "model.onnx")

    rel_tok_pt = AutoTokenizer.from_pretrained(REL_PT_DIR)
    rel_tok_ox = AutoTokenizer.from_pretrained(REL_ONNX_DIR)
    rel_pt = AutoModelForSequenceClassification.from_pretrained(REL_PT_DIR).eval()
    rel_ort = _create_ort_session(REL_ONNX_DIR / "model.onnx")

    marker_tokens = ["[E1]", "[/E1]", "[E2]", "[/E2]"]
    marker_parity = {
        tok: {
            "pt_id": rel_tok_pt.convert_tokens_to_ids(tok),
            "onnx_id": rel_tok_ox.convert_tokens_to_ids(tok),
        }
        for tok in marker_tokens
    }

    ner_parity = [
        _compare_logits(
            ner_pt,
            ner_ort,
            ner_tok_ox,
            ["A department offers courses."],
            512,
            token_level=True,
        ),
        _compare_logits(
            ner_pt,
            ner_ort,
            ner_tok_ox,
            [EXAMPLES["University"] + " " + EXAMPLES["E-Commerce"]],
            512,
            token_level=True,
        ),
        _compare_logits(
            ner_pt,
            ner_ort,
            ner_tok_ox,
            [EXAMPLES["University"], EXAMPLES["Hospital"], EXAMPLES["Library"]],
            512,
            token_level=True,
        ),
    ]

    rel_parity = [
        _compare_logits(
            rel_pt,
            rel_ort,
            rel_tok_ox,
            ["Each [E1] department [/E1] offers [E2] courses [/E2]."],
            256,
            token_level=False,
        ),
        _compare_logits(
            rel_pt,
            rel_ort,
            rel_tok_ox,
            [
                "A [E1] member [/E1] can borrow multiple [E2] books [/E2], "
                "and each book can be borrowed by many members in the public library system "
                "which maintains records across multiple branches and archival collections."
            ],
            256,
            token_level=False,
        ),
        _compare_logits(
            rel_pt,
            rel_ort,
            rel_tok_ox,
            [
                "Each [E1] department [/E1] offers [E2] courses [/E2].",
                "A [E1] member [/E1] can borrow multiple [E2] books [/E2].",
                "A [E1] word [/E1] has only one [E2] token [/E2].",
            ],
            256,
            token_level=False,
        ),
    ]

    # End-to-end pipeline comparison using identical preprocessing & postprocessing
    pt_pipe = TextToERDPipeline()
    onnx_pipe = TextToERDPipeline()

    def _onnx_predict_ner_spans(raw_text: str) -> list[dict]:
        enc = ner_tok_ox(
            raw_text,
            return_offsets_mapping=True,
            return_tensors="np",
            truncation=True,
            max_length=512,
        )
        word_ids = enc.word_ids(batch_index=0)
        offsets = enc.pop("offset_mapping")[0].tolist()
        logits = ner_ort.run(
            ["logits"],
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )[0][0]
        probs = _softmax(logits)
        pred_ids = np.argmax(probs, axis=-1).tolist()

        words: list[dict] = []
        for idx, (tok_s, tok_e) in enumerate(offsets):
            wid = word_ids[idx]
            if wid is None or (tok_s == 0 and tok_e == 0):
                continue
            lbl = ID2LABEL[pred_ids[idx]]
            prob = float(probs[idx, pred_ids[idx]])
            if words and words[-1]["word_id"] == wid:
                words[-1]["end_char"] = max(words[-1]["end_char"], tok_e)
            else:
                words.append(
                    {
                        "word_id": wid,
                        "start_char": tok_s,
                        "end_char": tok_e,
                        "label": lbl,
                        "prob": prob,
                    }
                )
        spans: list[dict] = []
        cur: dict | None = None

        def flush() -> None:
            nonlocal cur
            if cur is not None:
                s, e = cur["start_char"], cur["end_char"]
                text = raw_text[s:e].strip()
                if text:
                    spans.append(
                        {
                            "start_char": s,
                            "end_char": s + len(text),
                            "text": text,
                            "type": cur["type"],
                            "confidence": round(sum(cur["probs"]) / len(cur["probs"]), 4),
                        }
                    )
                cur = None

        for w in words:
            lbl = w["label"]
            prob = w["prob"]
            if lbl == "O" or "-" not in lbl:
                flush()
                continue
            prefix, ent_type = lbl.split("-", 1)
            if prefix == "B" or cur is None or cur["type"] != ent_type:
                flush()
                cur = {
                    "start_char": w["start_char"],
                    "end_char": w["end_char"],
                    "type": ent_type,
                    "probs": [prob],
                }
            else:
                cur["end_char"] = w["end_char"]
                cur["probs"].append(prob)

        flush()
        return spans

    def _onnx_score_marked(marked_text: str) -> tuple[str, float, float]:
        enc = rel_tok_ox(
            marked_text, return_tensors="np", truncation=True, max_length=256
        )
        logits = rel_ort.run(
            ["logits"],
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )[0][0]
        probs = _softmax(logits)
        pred_id = int(np.argmax(probs))
        pred_lbl = onnx_pipe.rel_id2label[pred_id]
        pred_conf = round(float(probs[pred_id]), 4)
        exist_conf = round(1.0 - float(probs[onnx_pipe.no_relation_id]), 4)
        return pred_lbl, pred_conf, exist_conf

    onnx_pipe._predict_ner_spans = _onnx_predict_ner_spans
    onnx_pipe._score_marked_sentence = _onnx_score_marked

    e2e_parity: dict[str, dict] = {}
    for name, prompt in EXAMPLES.items():
        pt_res = pt_pipe.run(prompt)
        ox_res = onnx_pipe.run(prompt)

        pt_ents = [e["canonical_hint"] for e in pt_res["extracted_facts"]["entities"]]
        ox_ents = [e["canonical_hint"] for e in ox_res["extracted_facts"]["entities"]]
        pt_attrs = [
            (a["raw_name"], a["entity_id"])
            for a in pt_res["extracted_facts"]["attributes"]
        ]
        ox_attrs = [
            (a["raw_name"], a["entity_id"])
            for a in ox_res["extracted_facts"]["attributes"]
        ]

        pt_ent_map = {
            e["id"]: e["canonical_hint"] for e in pt_res["extracted_facts"]["entities"]
        }
        ox_ent_map = {
            e["id"]: e["canonical_hint"] for e in ox_res["extracted_facts"]["entities"]
        }
        pt_rels = [
            (
                pt_ent_map[r["source_entity_id"]],
                pt_ent_map[r["target_entity_id"]],
                r["cardinality"],
                r["cardinality_confidence"],
            )
            for r in pt_res["extracted_facts"]["relationships"]
        ]
        ox_rels = [
            (
                ox_ent_map[r["source_entity_id"]],
                ox_ent_map[r["target_entity_id"]],
                r["cardinality"],
                r["cardinality_confidence"],
            )
            for r in ox_res["extracted_facts"]["relationships"]
        ]

        e2e_parity[name] = {
            "entities_match": pt_ents == ox_ents,
            "attributes_match": pt_attrs == ox_attrs,
            "relationships_exact_match": [
                (a, b, c) for a, b, c, _ in pt_rels
            ] == [(a, b, c) for a, b, c, _ in ox_rels],
            "sql_identical": pt_res["sql_ddl"] == ox_res["sql_ddl"],
            "mermaid_identical": pt_res["mermaid_erd"] == ox_res["mermaid_erd"],
            "pt_rels": pt_rels,
            "ox_rels": ox_rels,
        }

    benchmarks = {
        "torch_num_threads": torch.get_num_threads(),
        "ort_providers": ort.get_available_providers(),
        "model_sizes_mb": {
            "ner_pt_safetensors": round(
                (NER_PT_DIR / "model.safetensors").stat().st_size / (1024 * 1024), 2
            ),
            "ner_onnx": round(
                (NER_ONNX_DIR / "model.onnx").stat().st_size / (1024 * 1024), 2
            ),
            "rel_pt_safetensors": round(
                (REL_PT_DIR / "model.safetensors").stat().st_size / (1024 * 1024), 2
            ),
            "rel_onnx": round(
                (REL_ONNX_DIR / "model.onnx").stat().st_size / (1024 * 1024), 2
            ),
        },
        "ner_single": _benchmark_cpu(
            ner_pt, ner_ort, ner_tok_ox, [EXAMPLES["University"]], 512
        ),
        "ner_batch3": _benchmark_cpu(
            ner_pt,
            ner_ort,
            ner_tok_ox,
            [EXAMPLES["University"], EXAMPLES["Hospital"], EXAMPLES["Library"]],
            512,
        ),
        "rel_single": _benchmark_cpu(
            rel_pt,
            rel_ort,
            rel_tok_ox,
            ["Each [E1] department [/E1] offers multiple [E2] courses [/E2]."],
            256,
        ),
        "rel_batch4": _benchmark_cpu(
            rel_pt,
            rel_ort,
            rel_tok_ox,
            [
                "Each [E1] department [/E1] offers multiple [E2] courses [/E2].",
                "A [E1] member [/E1] can borrow multiple [E2] books [/E2].",
                "A [E1] supplier [/E1] provides multiple [E2] items [/E2].",
                "A [E1] word [/E1] has only one [E2] token [/E2].",
            ],
            256,
        ),
    }

    report = {
        "marker_parity": marker_parity,
        "ner_logit_parity": ner_parity,
        "rel_logit_parity": rel_parity,
        "e2e_parity": e2e_parity,
        "benchmarks": benchmarks,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
