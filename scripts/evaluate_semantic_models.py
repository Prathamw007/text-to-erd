"""Comparative evaluation of old vs. new semantic models + semantic_refiner ablation.

Compares:
  - Model 1: ner_distilbert_smoke vs ner_distilbert_semantic_v1
  - Model 2: relation_distilbert_v2 vs relation_distilbert_v3_cand_c vs relation_distilbert_semantic_v1
  - End-to-end 4-way pipeline ablation (raw ML vs ML + semantic_refiner)
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.pipeline import TextToERDPipeline, _split_sentence_clauses
from src.ml.ner.evaluate import compute_ner_metrics
from src.ml.ner.label_alignment import ID2LABEL, IGNORE_INDEX
from src.ml.relation_transformer.evaluate import compute_relation_metrics
from src.ml.relation_transformer.prepare_v2 import REL_V2_LABEL2ID, REL_V2_LABEL_LIST

OUT_JSON = Path("/Users/pratham/.gemini/antigravity/brain/53c2d166-4e7b-4073-bcac-d8383f95cbc4/scratch/semantic_eval_results.json")

END_TO_END_PROMPTS = {
    "Bookstore": (
        "A company wants to develop an online bookstore where users can browse books, "
        "place orders, and make payments. The system should also allow authors and "
        "publishers to manage their book listings. The bookstore must track inventory, "
        "customer details, and order history."
    ),
    "Test_A_Employee": (
        "A company wants to develop an employee management platform. The application should "
        "allow employees and managers to update profiles, submit leave requests, and check "
        "schedules. Each employee belongs to a department. The company must track attendance, "
        "salary payments, and employee records."
    ),
    "Test_B_Hospital_App": (
        "A hospital wants to develop an appointment management system where patients can "
        "book appointments with doctors and receive notifications. The hospital must maintain "
        "patient records and appointment history."
    ),
    "Test_C_Legit_Company": (
        "An application must maintain profiles for multiple companies. Each company has a "
        "legal name, registration number, and address. A company can employ multiple employees."
    ),
    "Test_D_Legit_Bookstore": (
        "An online marketplace manages multiple independent bookstores. Each bookstore has "
        "an address, opening hours, and inventory. Customers can purchase books from these bookstores."
    ),
    "University": (
        "A university has many departments, and each department has a name and building. "
        "Each department offers multiple courses with a unique course code, title, and credits. "
        "A department also has many students, where each student has a full name, email, and records a phone number. "
        "Students enroll in many courses, and each course can have many students."
    ),
    "Library": (
        "A library has multiple books. "
        "A member can borrow multiple books, and each book can be borrowed by many members."
    ),
    "Hospital": (
        "A hospital employs many doctors, and each doctor belongs to one medical department. "
        "Each doctor has a full name, specialty, and unique license number. "
        "A patient can book multiple appointments with doctors, and each appointment has an appointment date and notes."
    ),
}


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def eval_ner_checkpoint(model_dir: Path, test_path: Path) -> dict[str, object]:
    rows = _load_jsonl(test_path)
    model = AutoModelForTokenClassification.from_pretrained(str(model_dir))
    model.eval()
    max_len = max(len(r["input_ids"]) for r in rows)
    preds_pad = np.zeros((len(rows), max_len), dtype=np.int64)
    labels_pad = np.full((len(rows), max_len), IGNORE_INDEX, dtype=np.int64)

    with torch.no_grad():
        for i, r in enumerate(rows):
            ids = torch.tensor([r["input_ids"]], dtype=torch.long)
            mask = torch.tensor([r["attention_mask"]], dtype=torch.long)
            logits = model(input_ids=ids, attention_mask=mask).logits[0].numpy()
            pred_ids = np.argmax(logits, axis=-1)
            L = len(r["labels"])
            preds_pad[i, :L] = pred_ids
            labels_pad[i, :L] = np.array(r["labels"], dtype=np.int64)

    metrics = compute_ner_metrics(preds_pad, labels_pad)
    # Count non-entity tokens labeled ENTITY or ATTR (O-gold -> ENTITY/ATTR false positives)
    fp_ent_tokens = 0
    fp_attr_tokens = 0
    o_gold_tokens = 0
    for i, r in enumerate(rows):
        for pred_id, gold_id in zip(preds_pad[i, : len(r["labels"])], r["labels"]):
            if gold_id == IGNORE_INDEX:
                continue
            if ID2LABEL[int(gold_id)] == "O":
                o_gold_tokens += 1
                pred_tag = ID2LABEL[int(pred_id)]
                if pred_tag.endswith("ENTITY"):
                    fp_ent_tokens += 1
                elif pred_tag.endswith("ATTR"):
                    fp_attr_tokens += 1
    metrics["o_gold_entity_fp"] = fp_ent_tokens
    metrics["o_gold_attr_fp"] = fp_attr_tokens
    metrics["o_gold_total"] = o_gold_tokens
    metrics["o_gold_entity_fp_rate"] = round(fp_ent_tokens / max(1, o_gold_tokens), 4)
    metrics["o_gold_attr_fp_rate"] = round(fp_attr_tokens / max(1, o_gold_tokens), 4)
    ent_tp = int(metrics["ENTITY"]["tp"])
    ent_fn = int(metrics["ENTITY"]["fn"])
    metrics["entity_fn_rate"] = round(ent_fn / max(1, ent_tp + ent_fn), 4)
    return metrics


def eval_rel_rows(model_dir: Path, rows: list[dict], threshold: float = 0.55) -> dict[str, object]:
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model.eval()
    preds_thresh: list[int] = []
    labels: list[int] = []
    thresholded_to_unk = 0

    with torch.no_grad():
        for r in rows:
            enc = tok(r["marked_text"], return_tensors="pt", truncation=True, max_length=256)
            logits = model(**enc).logits[0]
            probs = torch.softmax(logits, dim=-1).numpy()
            raw_id = int(np.argmax(probs))
            raw_lbl = str(model.config.id2label.get(raw_id, REL_V2_LABEL_LIST[raw_id]))
            conf = float(probs[raw_id])
            if raw_lbl not in ("NO_RELATION", "UNKNOWN") and conf < threshold:
                final_lbl = "UNKNOWN"
                thresholded_to_unk += 1
            else:
                final_lbl = raw_lbl
            preds_thresh.append(REL_V2_LABEL2ID[final_lbl])
            labels.append(int(r["label"]))

    metrics = compute_relation_metrics(
        np.array(preds_thresh), np.array(labels), label_list=REL_V2_LABEL_LIST
    )
    mn_idx = REL_V2_LABEL2ID["M:N"]
    false_mn = sum(1 for p, l in zip(preds_thresh, labels) if p == mn_idx and l != mn_idx)
    metrics["false_mn_count"] = false_mn
    metrics["thresholded_to_unknown"] = thresholded_to_unk
    return metrics


def _entity_regex(name: str) -> re.Pattern[str]:
    base = name.strip()
    if base.endswith("y") and not base.endswith(("ay", "ey", "iy", "oy", "uy")):
        pat = rf"(?:{re.escape(base)}|{re.escape(base[:-1])}ies)"
    else:
        pat = rf"{re.escape(base)}(?:es|s)?"
    return re.compile(rf"(?<!\w){pat}(?!\w)", re.I)


def eval_batch001_strategy_e(rel_model_dir: Path, csv_path: Path) -> dict[str, object]:
    pipe = TextToERDPipeline(rel_model_dir=rel_model_dir)
    preds: list[int] = []
    labels: list[int] = []
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            desc = row["description"].strip()
            ea = row["entity_a"].strip()
            eb = row["entity_b"].strip()
            ma = [{"start_char": m.start(), "end_char": m.end(), "text": m.group(0), "sentence_index": 0, "entity_id": "ent_a"} for m in _entity_regex(ea).finditer(desc)]
            mb = [{"start_char": m.start(), "end_char": m.end(), "text": m.group(0), "sentence_index": 0, "entity_id": "ent_b"} for m in _entity_regex(eb).finditer(desc)]
            if not ma or not mb:
                raise ValueError(f"Batch001 match failed for {row['review_id']}: {ea!r}, {eb!r}")
            sent = {"sentence_index": 0, "text": desc, "start_char": 0, "end_char": len(desc)}
            clauses = _split_sentence_clauses(desc, 0)
            doc = pipe.nlp(desc)
            # Determine canonical orientation: whichever appears earliest, or always evaluate canonical "ent_a" -> "ent_b"
            earliest_a = ma[0]["start_char"]
            earliest_b = mb[0]["start_char"]
            canonical_first = "ent_a" if earliest_a <= earliest_b else "ent_b"
            card, _, _, _, _ = pipe._predict_pair_multi_mention(
                sent, clauses, doc, desc, ma if canonical_first == "ent_a" else mb, mb if canonical_first == "ent_a" else ma, canonical_first
            )
            if canonical_first != "ent_a":
                if card == "1:N":
                    card = "N:1"
                elif card == "N:1":
                    card = "1:N"
            preds.append(REL_V2_LABEL2ID[card])
            labels.append(REL_V2_LABEL2ID[row["human_label"].strip()])

    metrics = compute_relation_metrics(
        np.array(preds), np.array(labels), label_list=REL_V2_LABEL_LIST
    )
    mn_idx = REL_V2_LABEL2ID["M:N"]
    metrics["false_mn_count"] = sum(1 for p, l in zip(preds, labels) if p == mn_idx and l != mn_idx)
    return metrics


def run_ablation() -> dict[str, object]:
    configs = [
        ("old_raw", Path("models/ner_distilbert_smoke/best_model"), Path("models/relation_distilbert_v2/best_model"), False),
        ("old_refined", Path("models/ner_distilbert_smoke/best_model"), Path("models/relation_distilbert_v2/best_model"), True),
        ("v1_raw", Path("models/ner_distilbert_semantic_v1/best_model"), Path("models/relation_distilbert_semantic_v1/best_model"), False),
        ("v2_raw", Path("models/ner_distilbert_semantic_v2/best_model"), Path("models/relation_distilbert_semantic_v2/best_model"), False),
        ("v2_refined", Path("models/ner_distilbert_semantic_v2/best_model"), Path("models/relation_distilbert_semantic_v2/best_model"), True),
    ]

    results: dict[str, object] = {}
    for cfg_name, ner_dir, rel_dir, use_refiner in configs:
        pipe = TextToERDPipeline(ner_model_dir=ner_dir, rel_model_dir=rel_dir)
        cfg_out: dict[str, object] = {}

        def _run_case(txt: str) -> dict:
            if use_refiner:
                return pipe.run(txt)
            # Bypass semantic_refiner to observe pure ML model predictions
            with (
                patch("src.inference.pipeline.refine_ner_spans", side_effect=lambda raw, sp, *a, **kw: (sp, {}, set())),
                patch("src.inference.pipeline.filter_and_augment_relationships", side_effect=lambda raw, s, e, rels, *a, **kw: rels),
            ):
                return pipe.run(txt)

        for cname, prompt in END_TO_END_PROMPTS.items():
            res = _run_case(prompt)
            facts = res["extracted_facts"]
            ents = {e["id"]: e["canonical_hint"] for e in facts["entities"]}
            cfg_out[cname] = {
                "tables": [t["name"] for t in res["relational_schema"]["tables"]],
                "attributes": [(a["raw_name"], ents.get(a["entity_id"])) for a in facts["attributes"]],
                "relationships": [
                    (ents[r["source_entity_id"]], ents[r["target_entity_id"]], r["cardinality"], round(r["cardinality_confidence"], 4), r["predicate_text"])
                    for r in facts["relationships"]
                ],
                "unresolved": [u["reason"] for u in res["relational_schema"]["unresolved_items"]],
            }
        results[cfg_name] = cfg_out
    return results


def main() -> None:
    ner_evals = {}
    for mname, mdir in [
        ("smoke", Path("models/ner_distilbert_smoke/best_model")),
        ("semantic_v1", Path("models/ner_distilbert_semantic_v1/best_model")),
        ("semantic_v2", Path("models/ner_distilbert_semantic_v2/best_model")),
    ]:
        ner_evals[f"{mname}_on_orig_test_7"] = eval_ner_checkpoint(mdir, Path("data/processed/ner/test.jsonl"))
        ner_evals[f"{mname}_on_sem_v2_test_8"] = eval_ner_checkpoint(mdir, Path("data/processed/semantic_ner_v2/test.jsonl"))

    v2_test_rows = _load_jsonl(Path("data/processed/relation_transformer_v2/test.jsonl"))
    sem_rel_v2_rows = _load_jsonl(Path("data/processed/semantic_relation_v2/test.jsonl"))
    batch001_path = Path("data/annotation/manual_review_batch_001.csv")

    rel_evals = {}
    for mname, mdir in [
        ("v2", Path("models/relation_distilbert_v2/best_model")),
        ("v3_cand_c", Path("models/relation_distilbert_v3_cand_c/best_model")),
        ("semantic_v1", Path("models/relation_distilbert_semantic_v1/best_model")),
        ("semantic_v2", Path("models/relation_distilbert_semantic_v2/best_model")),
    ]:
        rel_evals[mname] = {
            "v2_test_80": eval_rel_rows(mdir, v2_test_rows),
            "semantic_v2_test_32": eval_rel_rows(mdir, sem_rel_v2_rows),
            "batch001_30_strategy_e": eval_batch001_strategy_e(mdir, batch001_path),
        }

    ablation = run_ablation()
    payload = {
        "ner": ner_evals,
        "relation": rel_evals,
        "ablation": ablation,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote evaluation results to {OUT_JSON}")
    print("NER Summary:", json.dumps({
        k: {
            "overall_f1": v["overall"]["f1"],
            "entity_f1": v["ENTITY"]["f1"],
            "attr_f1": v["ATTR"]["f1"],
            "o_ent_fp": v["o_gold_entity_fp_rate"],
            "o_attr_fp": v["o_gold_attr_fp_rate"],
            "entity_fn_rate": v["entity_fn_rate"],
        }
        for k, v in payload["ner"].items()
    }, indent=2))
    print("REL Summary:", json.dumps({
        m: {
            ds: {
                "accuracy": res["accuracy"],
                "macro_f1": res["macro_f1"],
                "unknown_f1": res["per_class"]["UNKNOWN"]["f1"],
                "no_rel_f1": res["per_class"]["NO_RELATION"]["f1"],
                "false_mn": res["false_mn_count"],
            }
            for ds, res in dsets.items()
        }
        for m, dsets in payload["relation"].items()
    }, indent=2))


if __name__ == "__main__":
    main()
