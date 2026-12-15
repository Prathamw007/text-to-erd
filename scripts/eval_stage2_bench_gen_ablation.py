#!/usr/bin/env python3
"""Evaluate all trained Stage 2 experimental checkpoints on frozen Bench-Gen v1 (48 examples)
and compare against our P3A.1 + P2.3 baseline and Factored v1 held-out metrics.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_bench_gen_v1 import BENCHMARK_PATH
from scripts.evaluate_bench_gen_v1_p2_3 import evaluate_pipeline
from src.engine.directional_lattice import (
    DEFAULT_FACTORED_DIR_THRESHOLD,
    DEFAULT_FACTORED_EXIST_THRESHOLD,
)
from src.inference.pipeline import DEFAULT_FACTORED_REL_MODEL_DIR, TextToERDPipeline

WAVE3_NER_CKPT = ROOT / "models" / "exp_ner_distilbert_curated_v1" / "seed_7" / "best_model"
P3A2_NER_S13 = ROOT / "models" / "exp_ner_p3a2_v1" / "seed_13" / "best_model"
P3A2_NER_S7 = ROOT / "models" / "exp_ner_p3a2_v1" / "seed_7" / "best_model"
STAGE2_NER_S13 = ROOT / "models" / "exp_ner_stage2_v1" / "seed_13" / "best_model"
STAGE2_NER_S7 = ROOT / "models" / "exp_ner_stage2_v1" / "seed_7" / "best_model"
STAGE2_M2_CKPT = ROOT / "models" / "exp_relation_factored_stage2_v1" / "best_model"

RESULTS_OUT = ROOT / "data" / "benchmarks" / "bench_gen_v1_stage2_ablation_results.json"


def _summarize_m2_eval(path: Path) -> dict[str, Any]:
    d = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, Any] = {"best_epoch": d["best_epoch"], "selection_score": d["selection_score"]}
    for split_key in ["factored_validation", "factored_test", "factored_contrastive_probe"]:
        s = d[split_key]
        msc = s.get("mapped_six_class") or {}
        sr = s.get("safety_rates") or {}
        out[split_key] = {
            "loss": (s.get("losses") or {}).get("total"),
            "exist_macro_f1": (s.get("head_exist") or {}).get("macro_f1"),
            "dir_12_macro_f1": (s.get("head_dir_12_on_exist_yes") or {}).get("macro_f1"),
            "dir_21_macro_f1": (s.get("head_dir_21_on_exist_yes") or {}).get("macro_f1"),
            "six_class_acc": msc.get("accuracy"),
            "six_class_macro_f1": msc.get("present_macro_f1"),
            "false_mn": sr.get("false_mn_count"),
            "false_cert_unk": sr.get("false_certainty_on_unknown_count"),
        }
    b1 = d["external_diagnostic_batch_001"]["factored"]
    msc = b1.get("mapped_six_class") or {}
    sr = b1.get("safety_rates") or {}
    out["batch_001"] = {
        "six_class_acc": msc.get("accuracy"),
        "six_class_macro_f1": msc.get("present_macro_f1"),
        "false_mn": sr.get("false_mn_count"),
        "false_cert_unk": sr.get("false_certainty_on_unknown_count"),
        "unknown_f1": ((msc.get("per_class") or {}).get("UNKNOWN") or {}).get("f1"),
    }
    return out


def main() -> None:
    print("=== MODEL 2 FACTORED HELD-OUT COMPARISON (Factored v1 vs Factored Stage 2) ===")
    m2_v1 = _summarize_m2_eval(ROOT / "models/exp_relation_factored_v1/evaluation_results.json")
    m2_s2 = _summarize_m2_eval(ROOT / "models/exp_relation_factored_stage2_v1/evaluation_results.json")
    print("Factored v1 (1,264):", json.dumps(m2_v1, indent=2))
    print("Factored S2 (1,400):", json.dumps(m2_s2, indent=2))

    bench = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    examples = bench["examples"]

    cells = [
        ("1_control_wave3_ner__factored_v1", WAVE3_NER_CKPT, DEFAULT_FACTORED_REL_MODEL_DIR),
        ("2_p3a2_s13_ner__factored_v1", P3A2_NER_S13, DEFAULT_FACTORED_REL_MODEL_DIR),
        ("3_stage2_s13_ner__factored_v1", STAGE2_NER_S13, DEFAULT_FACTORED_REL_MODEL_DIR),
        ("4_stage2_s7_ner__factored_v1", STAGE2_NER_S7, DEFAULT_FACTORED_REL_MODEL_DIR),
        ("5_wave3_ner__factored_stage2", WAVE3_NER_CKPT, STAGE2_M2_CKPT),
        ("6_stage2_s13_ner__factored_stage2", STAGE2_NER_S13, STAGE2_M2_CKPT),
        ("7_stage2_s7_ner__factored_stage2", STAGE2_NER_S7, STAGE2_M2_CKPT),
    ]

    ablation: dict[str, Any] = {}
    print("\n=== BENCH-GEN V1 (48 EXAMPLES) CONTROLLED 7-CELL ABLATION ===")
    for cname, ner_dir, rel_dir in cells:
        pipe = TextToERDPipeline(
            inference_backend="pytorch",
            ner_model_dir=ner_dir,
            rel_architecture="factored",
            factored_rel_model_dir=rel_dir,
            use_factored_lattice=True,
            factored_exist_threshold=DEFAULT_FACTORED_EXIST_THRESHOLD,
            factored_dir_threshold=DEFAULT_FACTORED_DIR_THRESHOLD,
        )
        ev = evaluate_pipeline(pipe, examples, config_name=cname)
        m = ev["metrics"]
        c = m["cardinality"]
        s = m["schema_generation"]
        e = m["end_to_end"]
        failed = [r["id"] for r in ev["per_example"] if not r["e2e_structural_pass"]]
        ablation[cname] = {
            "ner_model_dir": str(ner_dir.resolve().relative_to(ROOT)),
            "rel_model_dir": str(rel_dir.resolve().relative_to(ROOT)),
            "metrics": m,
            "root_causes": ev["root_causes"],
            "failed_ids": failed,
        }
        print(
            f"{cname:34s} | E2E={e['structural_pass']:2d}/48 ({e['pass_rate']*100:5.2f}%) "
            f"| EntF1={m['entity_extraction']['f1']:.4f} AttrF1={m['attribute_extraction_name_only']['f1']:.4f} "
            f"| RelF1={m['relationship_pair_extraction']['f1']:.4f} "
            f"| CardAcc={c['accuracy']*100:5.2f}% MF1={c['macro_f1']:.4f} "
            f"| FK={s['foreign_keys']['f1']:.4f} Junc={s['junction_tables']['f1']:.4f} "
            f"| FMN={c['false_mn_count']} UnnecU={c['unnecessary_unknown_count']} FCertU={c['false_certainty_on_unknown_count']}"
        )

    payload = {
        "m2_comparison": {"factored_v1": m2_v1, "factored_stage2": m2_s2},
        "bench_gen_v1_ablation": ablation,
    }
    RESULTS_OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete ablation results to {RESULTS_OUT}")


if __name__ == "__main__":
    main()
