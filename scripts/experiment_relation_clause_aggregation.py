"""Isolated experiment comparing multi-clause evidence aggregation strategies for Model 2 v2.

Does NOT modify production inference code, checkpoints, datasets, or thresholds.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.main import get_pipeline
from src.engine import generate_relational_schema
from src.ml.relation_transformer.data_preparation import format_marked_sentence

THRESHOLD = 0.55
LABELS = ["NO_RELATION", "1:1", "1:N", "N:1", "M:N", "UNKNOWN"]


def flip_cardinality(label: str) -> str:
    if label == "1:N":
        return "N:1"
    if label == "N:1":
        return "1:N"
    return label


def flip_prob_dist(dist: dict[str, float]) -> dict[str, float]:
    return {
        "NO_RELATION": dist["NO_RELATION"],
        "1:1": dist["1:1"],
        "1:N": dist["N:1"],
        "N:1": dist["1:N"],
        "M:N": dist["M:N"],
        "UNKNOWN": dist["UNKNOWN"],
    }


def split_clauses(sentence_text: str, sentence_start: int) -> list[dict]:
    """Split a sentence into clause spans on comma/semicolon boundaries."""
    clauses: list[dict] = []
    start = 0
    for m in re.finditer(r"[,;]", sentence_text):
        end = m.start()
        frag = sentence_text[start:end]
        l_strip = len(frag) - len(frag.lstrip())
        r_strip = len(frag) - len(frag.rstrip())
        c_start = start + l_strip
        c_end = end - r_strip
        if c_end > c_start:
            clauses.append(
                {
                    "text": sentence_text[c_start:c_end],
                    "start_char": sentence_start + c_start,
                    "end_char": sentence_start + c_end,
                }
            )
        start = m.end()
    frag = sentence_text[start:]
    l_strip = len(frag) - len(frag.lstrip())
    r_strip = len(frag) - len(frag.rstrip())
    c_start = start + l_strip
    c_end = len(sentence_text) - r_strip
    if c_end > c_start:
        clauses.append(
            {
                "text": sentence_text[c_start:c_end],
                "start_char": sentence_start + c_start,
                "end_char": sentence_start + c_end,
            }
        )
    return clauses


def score_marked(pipe, marked_text: str) -> tuple[str, float, dict[str, float]]:
    enc = pipe.rel_tokenizer(
        marked_text, return_tensors="pt", truncation=True, max_length=256
    )
    inputs = {k: v.to(pipe.device) for k, v in enc.items()}
    with torch.no_grad():
        logits = pipe.rel_model(**inputs).logits[0]
        probs = torch.softmax(logits, dim=-1).cpu()
    dist = {
        pipe.rel_id2label[i]: round(float(probs[i].item()), 4)
        for i in range(len(probs))
    }
    pred_id = int(torch.argmax(probs).item())
    pred_lbl = pipe.rel_id2label[pred_id]
    return pred_lbl, dist[pred_lbl], dist


def apply_threshold(label: str, conf: float, threshold: float = THRESHOLD) -> str:
    if label in ("NO_RELATION", "UNKNOWN"):
        return label
    return label if conf >= threshold else "UNKNOWN"


def aggregate_strategy_b_max_conf(clause_results: list[dict]) -> tuple[str, float]:
    """Strategy B: pick the highest-confidence non-NO_RELATION oriented clause prediction."""
    if not clause_results:
        return "NO_RELATION", 0.0
    non_nr = [c for c in clause_results if c["oriented_raw_label"] != "NO_RELATION"]
    pool = non_nr if non_nr else clause_results
    best = max(pool, key=lambda c: c["raw_conf"])
    final_lbl = apply_threshold(best["oriented_raw_label"], best["raw_conf"])
    return final_lbl, best["raw_conf"]


def aggregate_strategy_c_prob_mean(clause_results: list[dict]) -> tuple[str, float]:
    """Strategy C: average oriented 6-class probability distributions across relevant clauses."""
    if not clause_results:
        return "NO_RELATION", 0.0
    avg = {lbl: 0.0 for lbl in LABELS}
    for c in clause_results:
        for lbl in LABELS:
            avg[lbl] += c["oriented_dist"][lbl]
    n = len(clause_results)
    avg = {lbl: round(val / n, 4) for lbl, val in avg.items()}
    best_lbl = max(LABELS, key=lambda l: avg[l])
    best_conf = avg[best_lbl]
    return apply_threshold(best_lbl, best_conf), best_conf


def aggregate_strategy_d_reciprocal(clause_results: list[dict]) -> tuple[str, float]:
    """Strategy D: conservative reciprocal cardinality reconciliation."""
    if not clause_results:
        return "NO_RELATION", 0.0

    # Keep only thresholded predictions per clause
    supported = []
    for c in clause_results:
        lbl = apply_threshold(c["oriented_raw_label"], c["raw_conf"])
        if lbl not in ("NO_RELATION", "UNKNOWN"):
            supported.append((lbl, c["raw_conf"]))

    if not supported:
        # All clauses were NO_RELATION or < threshold (UNKNOWN)
        if all(c["oriented_raw_label"] == "NO_RELATION" for c in clause_results):
            best_nr = max(clause_results, key=lambda c: c["raw_conf"])
            return "NO_RELATION", best_nr["raw_conf"]
        best = max(clause_results, key=lambda c: c["raw_conf"])
        return "UNKNOWN", best["raw_conf"]

    labels_present = {lbl for lbl, _ in supported}

    # Independent 1:N and N:1 in canonical frame -> M:N
    if "1:N" in labels_present and "N:1" in labels_present and "1:1" not in labels_present:
        conf_1n = max(conf for lbl, conf in supported if lbl == "1:N")
        conf_n1 = max(conf for lbl, conf in supported if lbl == "N:1")
        return "M:N", round(min(conf_1n, conf_n1), 4)

    # All supported clauses agree on a single label
    if len(labels_present) == 1:
        only_lbl = next(iter(labels_present))
        max_conf = max(conf for lbl, conf in supported if lbl == only_lbl)
        return only_lbl, max_conf

    # M:N + single directional (1:N or N:1) without 1:1 conflict -> M:N
    if "M:N" in labels_present and "1:1" not in labels_present:
        conf_mn = max(conf for lbl, conf in supported if lbl == "M:N")
        return "M:N", conf_mn

    # Irreconcilable conflict (e.g., 1:1 vs 1:N or 1:1 vs M:N) -> preserve UNKNOWN
    return "UNKNOWN", round(min(conf for _, conf in supported), 4)


def evaluate_text(pipe, text: str) -> list[dict]:
    """Run Model 1 + sentence/clause splitting and compare strategies A, B, C, D per entity pair."""
    facts = pipe.predict_extracted_facts(text)
    entities = facts["entities"]
    ent_by_id = {e["id"]: e for e in entities}
    sentences = facts["input"]["sentences"]

    pair_records = []
    for s in sentences:
        si = s["sentence_index"]
        # Earliest mention per entity in sentence (canonical order = Strategy A)
        earliest: dict[str, dict] = {}
        all_in_sent: dict[str, list[dict]] = {}
        for ent in entities:
            for ev in ent["evidence"]:
                if ev["sentence_index"] == si:
                    all_in_sent.setdefault(ent["id"], []).append({**ev, "entity_id": ent["id"]})
                    if ent["id"] not in earliest or ev["start_char"] < earliest[ent["id"]]["start_char"]:
                        earliest[ent["id"]] = {**ev, "entity_id": ent["id"]}

        ordered = sorted(earliest.values(), key=lambda m: m["start_char"])
        clauses = split_clauses(s["text"], s["start_char"])

        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                e1, e2 = ordered[i], ordered[j]
                id_a, id_b = e1["entity_id"], e2["entity_id"]
                name_a = ent_by_id[id_a]["canonical_hint"]
                name_b = ent_by_id[id_b]["canonical_hint"]

                # Strategy A: exact current pipeline input
                marked_a = format_marked_sentence(s["text"], s["start_char"], e1, e2)
                raw_lbl_a, raw_conf_a, dist_a = score_marked(pipe, marked_a)
                final_a = apply_threshold(raw_lbl_a, raw_conf_a)

                # Clause-level mentions for (id_a, id_b)
                clause_results = []
                for cl in clauses:
                    m_a = [
                        m for m in all_in_sent[id_a]
                        if cl["start_char"] <= m["start_char"] and m["end_char"] <= cl["end_char"]
                    ]
                    m_b = [
                        m for m in all_in_sent[id_b]
                        if cl["start_char"] <= m["start_char"] and m["end_char"] <= cl["end_char"]
                    ]
                    if not m_a or not m_b:
                        continue
                    ma0 = min(m_a, key=lambda m: m["start_char"])
                    mb0 = min(m_b, key=lambda m: m["start_char"])
                    if ma0["start_char"] < mb0["start_char"]:
                        c_e1, c_e2, orientation = ma0, mb0, "forward"
                    else:
                        c_e1, c_e2, orientation = mb0, ma0, "reverse"

                    marked_cl = format_marked_sentence(
                        cl["text"], cl["start_char"], c_e1, c_e2
                    )
                    c_lbl, c_conf, c_dist = score_marked(pipe, marked_cl)
                    oriented_lbl = (
                        c_lbl if orientation == "forward" else flip_cardinality(c_lbl)
                    )
                    oriented_dist = (
                        c_dist if orientation == "forward" else flip_prob_dist(c_dist)
                    )
                    clause_results.append(
                        {
                            "clause_text": cl["text"],
                            "marked_clause": marked_cl,
                            "orientation": orientation,
                            "raw_label": c_lbl,
                            "raw_conf": c_conf,
                            "raw_dist": c_dist,
                            "oriented_raw_label": oriented_lbl,
                            "oriented_dist": oriented_dist,
                        }
                    )

                b_lbl, b_conf = aggregate_strategy_b_max_conf(clause_results)
                c_lbl, c_conf = aggregate_strategy_c_prob_mean(clause_results)
                d_lbl, d_conf = aggregate_strategy_d_reciprocal(clause_results)

                pair_records.append(
                    {
                        "sentence_index": si,
                        "sentence": s["text"],
                        "pair": (name_a, name_b),
                        "A": (final_a, raw_conf_a, raw_lbl_a, dist_a),
                        "B": (b_lbl, b_conf),
                        "C": (c_lbl, c_conf),
                        "D": (d_lbl, d_conf),
                        "clauses": clause_results,
                    }
                )
    return pair_records


CASES = [
    # Target failing cases
    (
        "Library",
        "A library has many books, and each book has a unique ISBN, title, and publication year. A member can borrow multiple books, and each book can be borrowed by many members. Each member has a full name, email, and membership date.",
        {("library", "book"): "1:N", ("member", "book"): "M:N"},
    ),
    (
        "Inventory",
        "A warehouse stores many items, and each item has a unique SKU, item name, and stock quantity. A supplier provides multiple items, and each item can be supplied by many suppliers. Each supplier has a company name and phone number.",
        {("warehouse", "item"): "1:N", ("supplier", "item"): "M:N"},
    ),
    (
        "Airline",
        "An airline operates many flights, and each flight has a flight number, origin, and destination. A passenger can book multiple flights, and each flight can carry many passengers. Each passenger has a full name, passport number, and email.",
        {("airline", "flight"): "1:N", ("passenger", "flight"): "M:N"},
    ),
    # Original 4 demos
    (
        "University",
        "A university has many departments, and each department has a name and building. Each department offers multiple courses with a unique course code, title, and credits. A department also has many students, where each student has a full name, email, and phone number. Students enroll in many courses, and each course can have many students.",
        {("university", "department"): "1:N", ("department", "course"): "1:N", ("department", "student"): "1:N", ("student", "course"): "M:N"},
    ),
    (
        "E-Commerce",
        "Customers create accounts with a unique email and shipping address. A customer can place many orders, where each order records an order date and total amount. Each order contains one or more order items, and each order item references a product with a quantity and unit price.",
        {("customer", "account"): "1:N", ("customer", "order"): "1:N", ("order", "order_item"): "1:N", ("order_item", "product"): "N:1"},
    ),
    (
        "Hospital",
        "A hospital employs many doctors, and each doctor belongs to one medical department. Each doctor has a full name, specialty, and unique license number. A patient can book multiple appointments with doctors, and each appointment has an appointment date and notes.",
        {("hospital", "doctor"): "1:N", ("doctor", "medical_department"): "N:1", ("patient", "appointment"): "1:N", ("appointment", "doctor"): "N:1"},
    ),
    (
        "Teacher-Student",
        "A Teacher has multiple Students. A student has multiple subjects. A Student has a name, address, student id. A subject has multiple Chapters. A chapter has multiple pages.",
        {("teacher", "student"): "1:N", ("student", "subject"): "1:N", ("subject", "chapter"): "1:N", ("chapter", "page"): "1:N"},
    ),
    # Other 5 cross-domain cases
    (
        "Banking",
        "A bank manages many branches, and each branch has a branch code and city. Each branch holds many accounts, where each account has an account number, account type, and balance. A customer can own multiple accounts, and each account belongs to one customer.",
        {("bank", "branch"): "1:N", ("branch", "account"): "1:N", ("customer", "account"): "1:N"},
    ),
    (
        "Hotel",
        "A hotel has many rooms, and each room has a room number, floor, and nightly rate. A guest can make multiple reservations, and each reservation has a check in date and total price. Each reservation books one room.",
        {("hotel", "room"): "1:N", ("guest", "reservation"): "1:N", ("reservation", "room"): "N:1"},
    ),
    (
        "Marketplace",
        "A seller lists many products, and each product has a product name, price, and category. A buyer can place multiple orders, and each order has an order date and status. Each order can include many products, and each product can appear in many orders.",
        {("seller", "product"): "1:N", ("buyer", "order"): "1:N", ("order", "product"): "M:N"},
    ),
    (
        "LMS",
        "An instructor teaches many courses, and each course has a course code, title, and credits. Each course contains many modules, where each module has a module title and duration. A student can enroll in many courses, and each course can have many students.",
        {("instructor", "course"): "1:N", ("course", "module"): "1:N", ("student", "course"): "M:N"},
    ),
    # Explicit true-1:N and unrelated-clause controls
    (
        "True-1N-Control-1",
        "A league organizes many teams, and each team competes in one league.",
        {("league", "team"): "1:N"},
    ),
    (
        "True-1N-Control-2",
        "A company employs many workers, and each worker reports to one company.",
        {("company", "worker"): "1:N"},
    ),
    (
        "Unrelated-Clause-Control",
        "A manager reviews budgets, and a manager approves vacations.",
        {("manager", "budget"): "1:N", ("manager", "vacation"): "1:N", ("budget", "vacation"): "NO_RELATION"},
    ),
]


def main() -> None:
    pipe = get_pipeline()
    for case_name, text, expected_map in CASES:
        print(f"\n================ {case_name} ================")
        records = evaluate_text(pipe, text)
        for rec in records:
            pair = rec["pair"]
            exp = expected_map.get(pair, "NO_RELATION")
            a_lbl, a_conf, a_raw, _ = rec["A"]
            b_lbl, b_conf = rec["B"]
            c_lbl, c_conf = rec["C"]
            d_lbl, d_conf = rec["D"]
            if exp == "NO_RELATION" and all(x[0] == "NO_RELATION" for x in (rec["A"], rec["B"], rec["C"], rec["D"])):
                continue
            print(f"  Pair {pair[0]} -> {pair[1]} | Expected={exp}")
            print(f"    A(first-mention): {a_lbl} ({a_conf}, raw={a_raw})")
            print(f"    B(max-conf)     : {b_lbl} ({b_conf})")
            print(f"    C(prob-mean)    : {c_lbl} ({c_conf})")
            print(f"    D(reciprocal)   : {d_lbl} ({d_conf})")
            if pair in expected_map or a_lbl != d_lbl:
                for idx, cl in enumerate(rec["clauses"], 1):
                    print(
                        f"      Clause {idx} [{cl['orientation']}]: {cl['marked_clause']}\n"
                        f"        raw={cl['raw_label']} ({cl['raw_conf']}) oriented={cl['oriented_raw_label']} "
                        f"dist={cl['raw_dist']}"
                    )

    # Diagnostic check on v2/test.jsonl (without tuning on it)
    test_path = ROOT / "data/processed/relation_transformer_v2/test.jsonl"
    if test_path.exists():
        rows = [
            json.loads(line)
            for line in test_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        # Group by (doc_id, sentence_index) to see how many multi-clause sentences exist in test
        multi_clause_count = sum(1 for r in rows if "," in r["marked_text"] or ";" in r["marked_text"])
        print(f"\n=== v2/test.jsonl Diagnostic (n={len(rows)}) ===")
        print(f"Rows with comma/semicolon in marked_text: {multi_clause_count}/{len(rows)}")
        correct_a = 0
        for r in rows:
            lbl, conf, _ = score_marked(pipe, r["marked_text"])
            pred = apply_threshold(lbl, conf)
            if pred == r["label_str"]:
                correct_a += 1
        print(f"Current checkpoint accuracy (with 0.55 threshold -> UNKNOWN) on test.jsonl: {correct_a}/{len(rows)} ({correct_a/len(rows):.4f})")


if __name__ == "__main__":
    main()
