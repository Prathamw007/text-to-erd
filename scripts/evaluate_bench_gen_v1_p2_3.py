#!/usr/bin/env python3
"""Controlled 3-way Bench-Gen v1 evaluation for P2.3 (local only).

Evaluates three isolated configurations on the unchanged Bench-Gen v1 benchmark
using the exact same Wave 3 ONNX NER model (`models/onnx/ner_wave3`):
  1. `wave3_baseline`: Existing Wave 3 six-class Model 2 + current pipeline
  2. `factored_no_lattice`: Experimental factored Model 2 WITHOUT lattice aggregation
  3. `factored_with_lattice`: Experimental factored Model 2 WITH directional lattice aggregation

Thresholds (`exist_threshold=0.50`, `dir_threshold=0.55`) are frozen strictly
from `data/processed/relation_factored_v1/validation.jsonl` and never tuned here.
Saves results to `data/benchmarks/bench_gen_v1_p2_3_results.json`.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_bench_gen_v1 import (
    BENCHMARK_PATH,
    _canonical_schema_signature,
    _classify_root_causes,
    _extract_actual_summary,
    _flip_card,
    _match_fks,
    _prf,
)
from src.engine.directional_lattice import (
    DEFAULT_FACTORED_DIR_THRESHOLD,
    DEFAULT_FACTORED_EXIST_THRESHOLD,
)
from src.inference.pipeline import DEFAULT_FACTORED_REL_MODEL_DIR, TextToERDPipeline

OUTPUT_JSON = ROOT / "data" / "benchmarks" / "bench_gen_v1_p2_3_results.json"
FOCUS_SLICES = (
    "S1_cross_sentence",
    "S3_order_voice_permutation",
    "S4_strict_cardinality_contrast",
    "S5_genuine_unknown",
    "S8_coreference_pronouns",
)


def evaluate_pipeline(
    pipe: TextToERDPipeline,
    examples: list[dict[str, Any]],
    *,
    config_name: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ent_tp = ent_fp = ent_fn = 0
    attr_tp = attr_fp = attr_fn = 0
    attr_name_tp = attr_name_fp = attr_name_fn = 0
    rel_tp = rel_fp = rel_fn = 0
    tbl_tp = tbl_fp = tbl_fn = 0
    fk_tp = fk_fp = fk_fn = 0
    junc_tp = junc_fp = junc_fn = 0
    sqlite_pass = mermaid_pass = e2e_pass = 0

    card_classes = ("1:1", "1:N", "N:1", "M:N", "UNKNOWN")
    card_confusion: dict[str, Counter] = {c: Counter() for c in card_classes}
    unnecessary_unknown = 0
    expected_non_unknown_matched = 0
    false_certainty_on_unknown = 0
    expected_unknown_matched = 0
    false_mn = 0
    expected_non_mn_matched = 0
    direction_flips = 0

    uncertain_existence_events = 0
    lattice_conflict_events = 0
    uncertain_existence_examples: list[str] = []
    lattice_conflict_examples: list[str] = []

    per_example: list[dict[str, Any]] = []
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    root_cause_counts: Counter = Counter()
    root_cause_examples: dict[str, list[str]] = defaultdict(list)

    for ex in examples:
        exp = ex["expected"]
        res = pipe.run(ex["text"])
        actual = _extract_actual_summary(res)

        facts = res["extracted_facts"]
        f_diag = facts.get("factored_diagnostics")
        if isinstance(f_diag, dict):
            ue = f_diag.get("uncertain_existence", [])
            lc = f_diag.get("lattice_conflicts", [])
            if ue:
                uncertain_existence_events += len(ue)
                uncertain_existence_examples.append(ex["id"])
            if lc:
                lattice_conflict_events += len(lc)
                lattice_conflict_examples.append(ex["id"])

        exp_ents = set(exp["entities"])
        act_ents = set(actual["entities"])
        e_tp = len(exp_ents & act_ents)
        e_fp = len(act_ents - exp_ents)
        e_fn = len(exp_ents - act_ents)
        ent_tp += e_tp
        ent_fp += e_fp
        ent_fn += e_fn

        exp_attrs = {(a["owner"], a["name"]) for a in exp["attributes"]}
        act_attrs = {(a["owner"], a["name"]) for a in actual["attributes"]}
        a_tp = len(exp_attrs & act_attrs)
        a_fp = len(act_attrs - exp_attrs)
        a_fn = len(exp_attrs - act_attrs)
        attr_tp += a_tp
        attr_fp += a_fp
        attr_fn += a_fn

        exp_attr_names = Counter(a["name"] for a in exp["attributes"])
        act_attr_names = Counter(a["name"] for a in actual["attributes"])
        attr_name_tp += sum((exp_attr_names & act_attr_names).values())
        attr_name_fp += sum((act_attr_names - exp_attr_names).values())
        attr_name_fn += sum((exp_attr_names - act_attr_names).values())

        exp_rel_multiset = Counter(tuple(sorted((r["source"], r["target"]))) for r in exp["relationships"])
        act_rel_multiset = Counter(tuple(sorted((r["source"], r["target"]))) for r in actual["relationships"])
        r_tp = sum((exp_rel_multiset & act_rel_multiset).values())
        r_fp = sum((act_rel_multiset - exp_rel_multiset).values())
        r_fn = sum((exp_rel_multiset - act_rel_multiset).values())
        rel_tp += r_tp
        rel_fp += r_fp
        rel_fn += r_fn

        remaining_act_rels = list(actual["relationships"])
        card_comparisons: list[dict[str, Any]] = []
        for er in exp["relationships"]:
            epair = tuple(sorted((er["source"], er["target"])))
            cands = [
                (idx, ar)
                for idx, ar in enumerate(remaining_act_rels)
                if tuple(sorted((ar["source"], ar["target"]))) == epair
            ]
            if not cands:
                continue
            chosen_idx = cands[0][0]
            chosen_orient_card = (
                cands[0][1]["cardinality"]
                if cands[0][1]["source"] == er["source"]
                else _flip_card(cands[0][1]["cardinality"])
            )
            for idx, ar in cands:
                ocard = ar["cardinality"] if ar["source"] == er["source"] else _flip_card(ar["cardinality"])
                if ocard == er["cardinality"]:
                    chosen_idx = idx
                    chosen_orient_card = ocard
                    break
            chosen_ar = remaining_act_rels.pop(chosen_idx)
            exp_c = er["cardinality"]
            act_c = chosen_orient_card
            card_confusion[exp_c][act_c] += 1
            if exp_c != "UNKNOWN":
                expected_non_unknown_matched += 1
                if act_c == "UNKNOWN":
                    unnecessary_unknown += 1
            else:
                expected_unknown_matched += 1
                if act_c != "UNKNOWN":
                    false_certainty_on_unknown += 1
            if exp_c != "M:N":
                expected_non_mn_matched += 1
                if act_c == "M:N":
                    false_mn += 1
            if (exp_c == "1:N" and act_c == "N:1") or (exp_c == "N:1" and act_c == "1:N"):
                direction_flips += 1
            card_comparisons.append(
                {
                    "pair": [er["source"], er["target"]],
                    "expected": exp_c,
                    "actual": act_c,
                    "confidence": chosen_ar["confidence"],
                    "actual_predicate": chosen_ar["predicate"],
                }
            )

        exp_tbl_keys = {("E", e) for e in exp["entities"]} | {
            ("J", tuple(sorted(j["pair"]))) for j in exp["junction_tables"]
        }
        act_tbl_keys = {("E", e) for e in actual["entities"]} | {
            ("J", tuple(sorted(j["pair"]))) for j in actual["junction_tables"]
        }
        tbl_tp += len(exp_tbl_keys & act_tbl_keys)
        tbl_fp += len(act_tbl_keys - exp_tbl_keys)
        tbl_fn += len(exp_tbl_keys - act_tbl_keys)

        f_tp, f_fp, f_fn = _match_fks(exp["foreign_keys"], actual["foreign_keys"])
        fk_tp += f_tp
        fk_fp += f_fp
        fk_fn += f_fn

        exp_j_set = {(tuple(sorted(j["pair"])), tuple(sorted(j["attributes"]))) for j in exp["junction_tables"]}
        act_j_set = {(tuple(sorted(j["pair"])), tuple(sorted(j["attributes"]))) for j in actual["junction_tables"]}
        j_tp = len(exp_j_set & act_j_set)
        j_fp = len(act_j_set - exp_j_set)
        j_fn = len(exp_j_set - act_j_set)
        junc_tp += j_tp
        junc_fp += j_fp
        junc_fn += j_fn

        exp_unk_set = {tuple(sorted(p)) for p in exp["unresolved_unknown_pairs"]}
        act_unk_set = {tuple(sorted(p)) for p in actual["unresolved_unknown_pairs"]}

        if actual["sqlite_ok"]:
            sqlite_pass += 1
        if actual["mermaid_ok"]:
            mermaid_pass += 1

        e2e_ok = (
            e_fp == 0
            and e_fn == 0
            and f_fp == 0
            and f_fn == 0
            and j_fp == 0
            and j_fn == 0
            and exp_unk_set == act_unk_set
            and r_fp == 0
            and r_fn == 0
            and actual["sqlite_ok"]
            and actual["mermaid_ok"]
        )
        if e2e_ok:
            e2e_pass += 1

        attr_metrics = _prf(a_tp, a_fp, a_fn) if (exp_attrs or act_attrs) else {"f1": 1.0}
        eval_row = {
            "id": ex["id"],
            "category": ex["category"],
            "group_id": ex["group_id"],
            "domain": ex["domain"],
            "entity_tp": e_tp,
            "entity_fp": e_fp,
            "entity_fn": e_fn,
            "attr_tp": a_tp,
            "attr_fp": a_fp,
            "attr_fn": a_fn,
            "attr_f1": attr_metrics["f1"],
            "rel_pair_tp": r_tp,
            "rel_pair_fp": r_fp,
            "rel_pair_fn": r_fn,
            "fk_tp": f_tp,
            "fk_fp": f_fp,
            "fk_fn": f_fn,
            "junc_tp": j_tp,
            "junc_fp": j_fp,
            "junc_fn": j_fn,
            "cardinality_comparisons": card_comparisons,
            "e2e_structural_pass": e2e_ok,
            "canonical_signature": _canonical_schema_signature(actual),
            "expected": exp,
            "actual": actual,
        }
        causes = _classify_root_causes(ex, actual, eval_row)
        eval_row["root_causes"] = causes
        for c in causes:
            root_cause_counts[c] += 1
            root_cause_examples[c].append(ex["id"])

        per_example.append(eval_row)
        by_category[ex["category"]].append(eval_row)
        if ex["group_id"]:
            by_group[ex["group_id"]].append(eval_row)

    card_per_class: dict[str, dict[str, Any]] = {}
    card_total = sum(sum(c.values()) for c in card_confusion.values())
    card_correct = sum(card_confusion[c][c] for c in card_classes)
    f1s = []
    for c in card_classes:
        tp = card_confusion[c][c]
        fn = sum(card_confusion[c].values()) - tp
        fp = sum(card_confusion[other][c] for other in card_classes if other != c)
        m = _prf(tp, fp, fn)
        m["support"] = tp + fn
        card_per_class[c] = m
        if m["support"] > 0:
            f1s.append(m["f1"])

    invariance_groups: dict[str, dict[str, Any]] = {}
    for gid, rows in sorted(by_group.items()):
        sigs = [json.dumps(r["canonical_signature"], sort_keys=True) for r in rows]
        invariance_groups[gid] = {
            "ids": [r["id"] for r in rows],
            "identical_output": len(set(sigs)) == 1,
            "all_correct": all(r["e2e_structural_pass"] for r in rows),
        }

    category_summary: dict[str, dict[str, Any]] = {}
    for cat, rows in sorted(by_category.items()):
        category_summary[cat] = {
            "count": len(rows),
            "e2e_pass": sum(1 for r in rows if r["e2e_structural_pass"]),
            "entity_exact": sum(1 for r in rows if r["entity_fp"] == 0 and r["entity_fn"] == 0),
            "rel_exact": sum(1 for r in rows if r["rel_pair_fp"] == 0 and r["rel_pair_fn"] == 0),
            "card_correct": sum(
                1 for r in rows for cm in r["cardinality_comparisons"] if cm["expected"] == cm["actual"]
            ),
            "card_total": sum(len(r["cardinality_comparisons"]) for r in rows),
        }

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "config_name": config_name,
        "elapsed_seconds": elapsed,
        "pipeline_config": {
            "inference_backend": pipe.inference_backend,
            "ner_model_dir": str(pipe.ner_model_dir),
            "rel_architecture": pipe.rel_architecture,
            "rel_model_dir": str(pipe.rel_model_dir),
            "use_factored_lattice": pipe.use_factored_lattice if pipe.rel_architecture == "factored" else False,
            "rel_confidence_threshold": pipe.rel_confidence_threshold,
            "factored_exist_threshold": pipe.factored_exist_threshold if pipe.rel_architecture == "factored" else None,
            "factored_dir_threshold": pipe.factored_dir_threshold if pipe.rel_architecture == "factored" else None,
            "use_multi_mention_relations": pipe.use_multi_mention_relations,
        },
        "metrics": {
            "entity_extraction": _prf(ent_tp, ent_fp, ent_fn),
            "attribute_extraction_with_owner": _prf(attr_tp, attr_fp, attr_fn),
            "attribute_extraction_name_only": _prf(attr_name_tp, attr_name_fp, attr_name_fn),
            "relationship_pair_extraction": _prf(rel_tp, rel_fp, rel_fn),
            "cardinality": {
                "matched_pairs": card_total,
                "accuracy": round(card_correct / card_total, 4) if card_total else 0.0,
                "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
                "per_class": card_per_class,
                "confusion_matrix": {c: dict(card_confusion[c]) for c in card_classes},
                "unnecessary_unknown_count": unnecessary_unknown,
                "expected_non_unknown_matched": expected_non_unknown_matched,
                "unnecessary_unknown_rate": round(unnecessary_unknown / max(1, expected_non_unknown_matched), 4),
                "false_certainty_on_unknown_count": false_certainty_on_unknown,
                "expected_unknown_matched": expected_unknown_matched,
                "false_certainty_on_unknown_rate": round(false_certainty_on_unknown / max(1, expected_unknown_matched), 4),
                "false_mn_count": false_mn,
                "expected_non_mn_matched": expected_non_mn_matched,
                "false_mn_rate": round(false_mn / max(1, expected_non_mn_matched), 4),
                "direction_flip_count": direction_flips,
            },
            "schema_generation": {
                "tables": _prf(tbl_tp, tbl_fp, tbl_fn),
                "foreign_keys": _prf(fk_tp, fk_fp, fk_fn),
                "junction_tables": _prf(junc_tp, junc_fp, junc_fn),
                "sqlite_valid": f"{sqlite_pass}/{len(examples)}",
                "mermaid_valid": f"{mermaid_pass}/{len(examples)}",
            },
            "end_to_end": {
                "structural_pass": e2e_pass,
                "total": len(examples),
                "pass_rate": round(e2e_pass / len(examples), 4),
            },
            "invariance_groups": invariance_groups,
        },
        "factored_diagnostics_summary": {
            "uncertain_existence_events": uncertain_existence_events,
            "uncertain_existence_examples": uncertain_existence_examples,
            "lattice_conflict_events": lattice_conflict_events,
            "lattice_conflict_examples": lattice_conflict_examples,
        },
        "by_category": category_summary,
        "root_causes": {
            k: {"count": v, "examples": root_cause_examples[k]}
            for k, v in root_cause_counts.most_common()
        },
        "per_example": per_example,
    }


def main() -> None:
    bench = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    examples = bench["examples"]
    assert len(examples) == 48

    print("1/3 Running Wave 3 baseline (six_class ONNX)...")
    pipe_wave3 = TextToERDPipeline(inference_backend="onnx")
    res_wave3 = evaluate_pipeline(pipe_wave3, examples, config_name="wave3_baseline")

    print("2/3 Running Factored Model 2 WITHOUT lattice aggregation...")
    pipe_factored_no_lat = TextToERDPipeline(
        inference_backend="onnx",
        rel_architecture="factored",
        factored_rel_model_dir=DEFAULT_FACTORED_REL_MODEL_DIR,
        use_factored_lattice=False,
        factored_exist_threshold=DEFAULT_FACTORED_EXIST_THRESHOLD,
        factored_dir_threshold=DEFAULT_FACTORED_DIR_THRESHOLD,
    )
    res_no_lat = evaluate_pipeline(pipe_factored_no_lat, examples, config_name="factored_no_lattice")

    print("3/3 Running Factored Model 2 WITH directional lattice aggregation...")
    pipe_factored_lat = TextToERDPipeline(
        inference_backend="onnx",
        rel_architecture="factored",
        factored_rel_model_dir=DEFAULT_FACTORED_REL_MODEL_DIR,
        use_factored_lattice=True,
        factored_exist_threshold=DEFAULT_FACTORED_EXIST_THRESHOLD,
        factored_dir_threshold=DEFAULT_FACTORED_DIR_THRESHOLD,
    )
    res_with_lat = evaluate_pipeline(pipe_factored_lat, examples, config_name="factored_with_lattice")

    focus_slice_comparison: dict[str, dict[str, Any]] = {}
    for sl in FOCUS_SLICES:
        focus_slice_comparison[sl] = {
            "wave3_baseline": res_wave3["by_category"][sl],
            "factored_no_lattice": res_no_lat["by_category"][sl],
            "factored_with_lattice": res_with_lat["by_category"][sl],
        }

    payload = {
        "benchmark": bench["benchmark_name"],
        "stage": "P2.3",
        "num_examples": len(examples),
        "frozen_thresholds_from_validation": {
            "validation_dataset": "data/processed/relation_factored_v1/validation.jsonl",
            "exist_threshold": DEFAULT_FACTORED_EXIST_THRESHOLD,
            "dir_threshold": DEFAULT_FACTORED_DIR_THRESHOLD,
        },
        "pipeline_config": res_with_lat["pipeline_config"],
        "metrics": res_with_lat["metrics"],
        "by_category": res_with_lat["by_category"],
        "root_causes": res_with_lat["root_causes"],
        "focus_slices_comparison": focus_slice_comparison,
        "ablation_runs": {
            "wave3_baseline": res_wave3,
            "factored_no_lattice": res_no_lat,
            "factored_with_lattice": res_with_lat,
        },
        "per_example": res_with_lat["per_example"],
    }

    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved P2.3 3-way evaluation results to {OUTPUT_JSON}")

    print("\n=== 3-WAY SUMMARY ===")
    for name, r in [
        ("Wave 3 Baseline", res_wave3),
        ("Factored (No Lattice)", res_no_lat),
        ("Factored (With Lattice)", res_with_lat),
    ]:
        m = r["metrics"]
        c = m["cardinality"]
        s = m["schema_generation"]
        e = m["end_to_end"]
        print(
            f"{name:24s} | CardAcc={c['accuracy']*100:5.2f}% MacroF1={c['macro_f1']:.4f} "
            f"| RelF1={m['relationship_pair_extraction']['f1']:.4f} "
            f"| FK_F1={s['foreign_keys']['f1']:.4f} JuncF1={s['junction_tables']['f1']:.4f} "
            f"| FalseMN={c['false_mn_count']}/{c['expected_non_mn_matched']} ({c['false_mn_rate']*100:.2f}%) "
            f"| UnnecUNK={c['unnecessary_unknown_count']}/{c['expected_non_unknown_matched']} ({c['unnecessary_unknown_rate']*100:.2f}%) "
            f"| FalseCertUNK={c['false_certainty_on_unknown_count']}/{c['expected_unknown_matched']} ({c['false_certainty_on_unknown_rate']*100:.2f}%) "
            f"| E2E={e['structural_pass']}/{e['total']} | SQLite={s['sqlite_valid']} Mermaid={s['mermaid_valid']}"
        )

    print("\n=== FOCUS SLICES ===")
    for sl in FOCUS_SLICES:
        print(f"  {sl}:")
        for k in ("wave3_baseline", "factored_no_lattice", "factored_with_lattice"):
            d = focus_slice_comparison[sl][k]
            print(
                f"    {k:22s}: E2E={d['e2e_pass']}/{d['count']} "
                f"RelExact={d['rel_exact']}/{d['count']} "
                f"Card={d['card_correct']}/{d['card_total']}"
            )


if __name__ == "__main__":
    main()
