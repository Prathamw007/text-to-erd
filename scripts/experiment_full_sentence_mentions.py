"""Isolated experiment: full-sentence multi-mention inference for Model 2 v2.

Preserves the ORIGINAL FULL SENTENCE as Model 2's input while selecting
relevant same-clause mention pairs and normalizing orientation.

Does NOT modify production inference code, checkpoints, datasets, or thresholds.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.main import get_pipeline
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
                    "clause_index": len(clauses),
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
                "clause_index": len(clauses),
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


def strategy_b_second_mention(clause_preds: list[dict]) -> tuple[str, float]:
    if not clause_preds:
        return "NO_RELATION", 0.0
    chosen = clause_preds[1] if len(clause_preds) >= 2 else clause_preds[0]
    return apply_threshold(chosen["oriented_raw_label"], chosen["raw_conf"]), chosen["raw_conf"]


def strategy_c_max_conf(clause_preds: list[dict]) -> tuple[str, float]:
    if not clause_preds:
        return "NO_RELATION", 0.0
    non_nr = [c for c in clause_preds if c["oriented_raw_label"] != "NO_RELATION"]
    pool = non_nr if non_nr else clause_preds
    best = max(pool, key=lambda c: c["raw_conf"])
    return apply_threshold(best["oriented_raw_label"], best["raw_conf"]), best["raw_conf"]


def strategy_d_prob_mean(clause_preds: list[dict]) -> tuple[str, float]:
    if not clause_preds:
        return "NO_RELATION", 0.0
    avg = {lbl: 0.0 for lbl in LABELS}
    for c in clause_preds:
        for lbl in LABELS:
            avg[lbl] += c["oriented_dist"][lbl]
    n = len(clause_preds)
    avg = {lbl: round(val / n, 4) for lbl, val in avg.items()}
    best_lbl = max(LABELS, key=lambda l: avg[l])
    best_conf = avg[best_lbl]
    return apply_threshold(best_lbl, best_conf), best_conf


def strategy_e_reciprocal(clause_preds: list[dict]) -> tuple[str, float]:
    if not clause_preds:
        return "NO_RELATION", 0.0

    # At most one prediction per distinct clause_index (guaranteed by construction)
    supported: list[tuple[int, str, float]] = []
    for c in clause_preds:
        lbl = apply_threshold(c["oriented_raw_label"], c["raw_conf"])
        if lbl not in ("NO_RELATION", "UNKNOWN"):
            supported.append((c["clause_index"], lbl, c["raw_conf"]))

    if not supported:
        if all(c["oriented_raw_label"] == "NO_RELATION" for c in clause_preds):
            best_nr = max(clause_preds, key=lambda c: c["raw_conf"])
            return "NO_RELATION", best_nr["raw_conf"]
        best = max(clause_preds, key=lambda c: c["raw_conf"])
        return "UNKNOWN", best["raw_conf"]

    labels_present = {lbl for _, lbl, _ in supported}
    distinct_clauses = {ci for ci, _, _ in supported}

    # Explicit M:N from any sufficiently supported clause (unless 1:1 conflicts)
    if "M:N" in labels_present and "1:1" not in labels_present:
        conf_mn = max(conf for _, lbl, conf in supported if lbl == "M:N")
        return "M:N", conf_mn

    # Independent 1:N and N:1 across distinct clauses -> M:N
    if (
        "1:N" in labels_present
        and "N:1" in labels_present
        and "1:1" not in labels_present
        and len(distinct_clauses) >= 2
    ):
        conf_1n = max(conf for _, lbl, conf in supported if lbl == "1:N")
        conf_n1 = max(conf for _, lbl, conf in supported if lbl == "N:1")
        return "M:N", round(min(conf_1n, conf_n1), 4)

    # All supported clauses agree
    if len(labels_present) == 1:
        only_lbl = next(iter(labels_present))
        max_conf = max(conf for _, lbl, conf in supported if lbl == only_lbl)
        return only_lbl, max_conf

    # Irreconcilable conflict -> UNKNOWN
    return "UNKNOWN", round(min(conf for _, _, conf in supported), 4)


def schema_consequence(pair: tuple[str, str], card: str) -> str:
    a, b = pair
    if card == "NO_RELATION":
        return "none"
    if card == "UNKNOWN":
        return "unresolved (UNKNOWN_CARDINALITY)"
    if card == "1:1":
        return f"FK {b}.{a}_id (UNIQUE)"
    if card == "1:N":
        return f"FK {b}.{a}_id"
    if card == "N:1":
        return f"FK {a}.{b}_id"
    if card == "M:N":
        return f"junction {a}_{b}"
    return card


def evaluate_text(pipe, text: str) -> list[dict]:
    facts = pipe.predict_extracted_facts(text)
    entities = facts["entities"]
    ent_by_id = {e["id"]: e for e in entities}
    sentences = facts["input"]["sentences"]

    records = []
    for s in sentences:
        si = s["sentence_index"]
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

                # Strategy A: current production first-mention prediction
                marked_a = format_marked_sentence(s["text"], s["start_char"], e1, e2)
                raw_lbl_a, raw_conf_a, dist_a = score_marked(pipe, marked_a)
                final_a = apply_threshold(raw_lbl_a, raw_conf_a)

                # Relevant same-clause mention pairs (full sentence preserved!)
                clause_preds = []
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

                    # Preserve FULL SENTENCE context!
                    marked_full = format_marked_sentence(
                        s["text"], s["start_char"], c_e1, c_e2
                    )
                    c_lbl, c_conf, c_dist = score_marked(pipe, marked_full)
                    oriented_lbl = (
                        c_lbl if orientation == "forward" else flip_cardinality(c_lbl)
                    )
                    oriented_dist = (
                        c_dist if orientation == "forward" else flip_prob_dist(c_dist)
                    )
                    clause_preds.append(
                        {
                            "clause_index": cl["clause_index"],
                            "clause_text": cl["text"],
                            "marked_full": marked_full,
                            "e1_text": c_e1["text"],
                            "e1_span": (c_e1["start_char"], c_e1["end_char"]),
                            "e2_text": c_e2["text"],
                            "e2_span": (c_e2["start_char"], c_e2["end_char"]),
                            "orientation": orientation,
                            "raw_label": c_lbl,
                            "raw_conf": c_conf,
                            "raw_dist": c_dist,
                            "oriented_raw_label": oriented_lbl,
                            "oriented_dist": oriented_dist,
                        }
                    )

                b_res = strategy_b_second_mention(clause_preds)
                c_res = strategy_c_max_conf(clause_preds)
                d_res = strategy_d_prob_mean(clause_preds)
                e_res = strategy_e_reciprocal(clause_preds)

                records.append(
                    {
                        "sentence_index": si,
                        "pair": (name_a, name_b),
                        "A": (final_a, raw_conf_a, raw_lbl_a, dist_a, marked_a),
                        "B": b_res,
                        "C": c_res,
                        "D": d_res,
                        "E": e_res,
                        "clauses": clause_preds,
                    }
                )
    return records


CASES = [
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
    (
        "University",
        "A university has many departments, and each department has a name and building. Each department offers multiple courses with a unique course code, title, and credits. A department also has many students, where each student has a full name, email, and phone number. Students enroll in many courses, and each course can have many students.",
        {("university", "department"): "1:N", ("department", "course"): "1:N", ("department", "student"): "1:N", ("student", "course"): "M:N"},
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
        "True-N1-Control",
        "Each employee belongs to one department.",
        {("employee", "department"): "N:1"},
    ),
    (
        "NO_RELATION-Control",
        "A manager reviews budgets, and a manager approves vacations.",
        {("budget", "vacation"): "NO_RELATION"},
    ),
    (
        "UNKNOWN-Control",
        "A member joins a gym.",
        {("member", "gym"): "UNKNOWN"},
    ),
]


def main() -> None:
    pipe = get_pipeline()
    totals = {s: {"correct": 0, "total": 0, "false_mn": 0, "missed_mn": 0, "dir_reg": 0} for s in "ABCDE"}

    for case_name, text, expected_map in CASES:
        print(f"\n================ {case_name} ================")
        records = evaluate_text(pipe, text)
        for rec in records:
            pair = rec["pair"]
            exp = expected_map.get(pair)
            if exp is None:
                continue
            a_lbl, a_conf, a_raw, a_dist, marked_a = rec["A"]
            res_map = {
                "A": (a_lbl, a_conf),
                "B": rec["B"],
                "C": rec["C"],
                "D": rec["D"],
                "E": rec["E"],
            }
            for s_key, (s_lbl, _) in res_map.items():
                totals[s_key]["total"] += 1
                if s_lbl == exp:
                    totals[s_key]["correct"] += 1
                if exp != "M:N" and s_lbl == "M:N":
                    totals[s_key]["false_mn"] += 1
                if exp == "M:N" and s_lbl != "M:N":
                    totals[s_key]["missed_mn"] += 1
                if exp in ("1:N", "N:1") and s_lbl != exp:
                    totals[s_key]["dir_reg"] += 1

            print(f"  Pair {pair[0]} -> {pair[1]} | Expected={exp}")
            for s_key in "ABCDE":
                s_lbl, s_conf = res_map[s_key]
                ok = "OK" if s_lbl == exp else "MISS"
                print(f"    {s_key}: {s_lbl:11s} ({s_conf:.4f}) [{ok}] -> {schema_consequence(pair, s_lbl)}")

            if len(rec["clauses"]) > 1 or res_map["A"][0] != exp or res_map["E"][0] != exp:
                for cl in rec["clauses"]:
                    print(
                        f"      Clause {cl['clause_index']} [{cl['orientation']}] "
                        f"({cl['e1_text']}{cl['e1_span']}, {cl['e2_text']}{cl['e2_span']}): "
                        f"{cl['marked_full']}"
                    )
                    print(
                        f"        raw={cl['raw_label']} ({cl['raw_conf']}) "
                        f"oriented={cl['oriented_raw_label']} dist={cl['raw_dist']}"
                    )

    print("\n================ SUMMARY (across expected pairs) ================")
    for s_key in "ABCDE":
        t = totals[s_key]
        acc = t["correct"] / t["total"] if t["total"] else 0.0
        print(
            f"Strategy {s_key}: {t['correct']}/{t['total']} ({acc:.1%}) | "
            f"false_M:N={t['false_mn']} | missed_M:N={t['missed_mn']} | 1N/N1_regressions={t['dir_reg']}"
        )

    test_path = ROOT / "data/processed/relation_transformer_v2/test.jsonl"
    if test_path.exists():
        rows = [json.loads(l) for l in test_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        correct = sum(
            1 for r in rows
            if apply_threshold(*score_marked(pipe, r["marked_text"])[:2]) == r["label_str"]
        )
        print(f"\nv2/test.jsonl diagnostic (0.55 threshold -> UNKNOWN): {correct}/{len(rows)} ({correct/len(rows):.4f})")


if __name__ == "__main__":
    main()
