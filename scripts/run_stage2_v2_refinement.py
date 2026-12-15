#!/usr/bin/env python3
"""Stage 2 v2 Policy-Aligned Refinement & Controlled Ablation.

Tests two targeted, hypothesis-driven refinements discovered in the Stage 2 ablation:
  1. Model 1 NER (`ner_expansion_stage2_v2`):
     Aligns the 30 Zenodo CC-BY-4.0 blocks strictly with P3A.2's role/subtype modifier
     convention (tag unified entity heads like `account`, `user`, `basement`, `employee`,
     `session`, `order` instead of UML subclass compounds like `business account` /
     `earth basements` / `creative employees`), preserving all 25 unseen domains & 192
     attribute spans without contradicting P3A.2's modifier discipline.
  2. Model 2 Factored (`relation_factored_stage2_dir_only`):
     Adds ONLY the 44x2 = 88 verified directional Tier 1 pairs (omitting the 24x2 = 48
     pure (UNKNOWN, UNKNOWN) pairs that shifted the directional prior toward UNKNOWN).

Evaluates strictly against frozen Bench-Gen v1 (48 examples), held-out val/test,
and external Batch 001. Does NOT modify any existing datasets or checkpoints.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer

from scripts.build_stage2_curated_datasets import (
    CURATED_M1_DOCS,
    CURATED_M2_PAIRS,
    M1_BASE_DIR,
    M2_BASE_DIR,
    _locate_curated_spans,
    _swap_markers,
    _validate_bio,
)
from scripts.eval_stage2_bench_gen_ablation import _summarize_m2_eval
from scripts.evaluate_bench_gen_v1 import BENCHMARK_PATH
from scripts.evaluate_bench_gen_v1_p2_3 import evaluate_pipeline
from scripts.prepare_factored_relation_dataset import (
    DIR_LABEL2ID,
    EXIST_LABEL2ID,
    map_factored_to_six_class,
)
from scripts.train_and_eval_stage2_models import train_ner_suite
from scripts.train_factored_relation import train_and_evaluate as train_factored_m2
from src.engine.directional_lattice import (
    DEFAULT_FACTORED_DIR_THRESHOLD,
    DEFAULT_FACTORED_EXIST_THRESHOLD,
)
from src.inference.pipeline import DEFAULT_FACTORED_REL_MODEL_DIR, TextToERDPipeline
from src.ml.ner.label_alignment import align_spans_to_subwords

M1_V2_DIR = ROOT / "data" / "processed" / "ner_expansion_stage2_v2"
M2_V2_DIR = ROOT / "data" / "processed" / "relation_factored_stage2_dir_only"
OUT_M1_V2 = ROOT / "models" / "exp_ner_stage2_v2"
OUT_M2_V2 = ROOT / "models" / "exp_relation_factored_stage2_dir_only"
RESULTS_OUT = ROOT / "data" / "benchmarks" / "bench_gen_v1_stage2_v2_results.json"

# UML subclass / adjectival-modifier phrases to unify onto their entity head (matching P3A.2 policy)
SUBCLASS_HEAD_MAP: dict[str, str] = {
    "current accounts": "accounts",
    "savings accounts": "accounts",
    "business account": "account",
    "personal account": "account",
    "personal accounts": "accounts",
    "advertisement page": "page",
    "creative employees": "employees",
    "group session": "session",
    "earth basements": "basements",
    "concrete basements": "basements",
    "regular users": "users",
    "business users": "users",
    "Business users": "users",
    "entertainment order": "order",
    "peer-reviewed papers": "papers",
    "technical report": "report",
    "technical reports": "reports",
    "passenger cars": "cars",
}


def build_datasets() -> None:
    M1_V2_DIR.mkdir(parents=True, exist_ok=True)
    M2_V2_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased", local_files_only=True)

    # 1. M1 Stage 2 v2 (P3A.2-aligned modifier discipline)
    m1_base = [json.loads(l) for l in (M1_BASE_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    m1_new: list[dict[str, Any]] = []
    for doc in CURATED_M1_DOCS:
        raw = doc["raw_text"]
        # Replace UML subclass compounds with unified head nouns (preserving genuine domain compounds like fuel pump, daily price, order line, guided tour)
        aligned_ents: list[str] = []
        for ph in doc["entity_phrases"]:
            mapped = SUBCLASS_HEAD_MAP.get(ph, ph)
            if mapped not in aligned_ents and re.search(r"(?<!\w)" + re.escape(mapped) + r"(?!\w)", raw):
                aligned_ents.append(mapped)
        spans = _locate_curated_spans(raw, aligned_ents, doc["attr_phrases"])
        aligned = align_spans_to_subwords(raw, spans, tokenizer, max_length=256)
        errs = _validate_bio(aligned["bio_tags"])
        if errs:
            raise RuntimeError(f"BIO error in {doc['doc_id']}: {errs}")
        m1_new.append(
            {
                "doc_id": doc["doc_id"] + "_v2",
                "domain": doc["domain"],
                "scenario_id": doc["schema_family_id"],
                "provenance": {
                    "source_type": "external_tier1_zenodo_19599470_p3a2_aligned",
                    "source_record": doc["source_record"],
                    "license": "CC-BY-4.0",
                    "annotation_status": "stage2_v2_curated_verified",
                },
                "experimental_draft_smoke_test": False,
                "raw_text": raw,
                "input_ids": aligned["input_ids"],
                "attention_mask": aligned["attention_mask"],
                "offset_mapping": aligned["offset_mapping"],
                "labels": aligned["labels"],
                "bio_tags": aligned["bio_tags"],
            }
        )
    (M1_V2_DIR / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in (m1_base + m1_new)) + "\n",
        encoding="utf-8",
    )
    (M1_V2_DIR / "validation.jsonl").write_bytes((M1_BASE_DIR / "validation.jsonl").read_bytes())
    (M1_V2_DIR / "test.jsonl").write_bytes((M1_BASE_DIR / "test.jsonl").read_bytes())

    # 2. M2 Stage 2 Directional-Only (ONLY the 44 verified directional pairs x 2 = 88 pairs)
    m2_base = [json.loads(l) for l in (M2_BASE_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    m2_new: list[dict[str, Any]] = []
    for tup in CURATED_M2_PAIRS:
        pid, src_rec, lic, fam, dom, e1_name, e2_name, d12, d21, marked = tup
        if d12 == "UNKNOWN" and d21 == "UNKNOWN":
            continue  # Skip pure (UNKNOWN, UNKNOWN) pairs!
        prov = {
            "source_type": "external_tier1_curated_dir_only",
            "source_record": src_rec,
            "license": lic,
            "schema_family_id": fam,
            "annotation_status": "stage2_v2_curated_verified",
        }
        fwd = {
            "pair_id": pid,
            "original_pair_id": pid,
            "doc_id": src_rec,
            "domain": dom,
            "sentence_index": 0,
            "source_entity_id": f"{pid}_e1",
            "target_entity_id": f"{pid}_e2",
            "source_entity_name": e1_name,
            "target_entity_name": e2_name,
            "marked_text": marked,
            "original_label_str": map_factored_to_six_class("YES", d12, d21),
            "exist": "YES",
            "exist_id": EXIST_LABEL2ID["YES"],
            "dir_12": d12,
            "dir_12_id": DIR_LABEL2ID[d12],
            "dir_12_masked_id": DIR_LABEL2ID[d12],
            "dir_21": d21,
            "dir_21_id": DIR_LABEL2ID[d21],
            "dir_21_masked_id": DIR_LABEL2ID[d21],
            "dir_loss_mask": True,
            "mapped_six_class": map_factored_to_six_class("YES", d12, d21),
            "conversion_rule": "stage2_tier1_verified_directional",
            "is_augmented": False,
            "augmentation_type": None,
            "sample_weight": 1.0,
            "provenance": prov,
        }
        rev = {
            **fwd,
            "pair_id": f"{pid}__rev",
            "source_entity_id": f"{pid}_e2",
            "target_entity_id": f"{pid}_e1",
            "source_entity_name": e2_name,
            "target_entity_name": e1_name,
            "marked_text": _swap_markers(marked),
            "original_label_str": map_factored_to_six_class("YES", d21, d12),
            "dir_12": d21,
            "dir_12_id": DIR_LABEL2ID[d21],
            "dir_12_masked_id": DIR_LABEL2ID[d21],
            "dir_21": d12,
            "dir_21_id": DIR_LABEL2ID[d12],
            "dir_21_masked_id": DIR_LABEL2ID[d12],
            "mapped_six_class": map_factored_to_six_class("YES", d21, d12),
            "is_augmented": True,
            "augmentation_type": "entity_reversal_symmetry",
        }
        m2_new.extend([fwd, rev])

    (M2_V2_DIR / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in (m2_base + m2_new)) + "\n",
        encoding="utf-8",
    )
    for fname in ["validation.jsonl", "test.jsonl", "contrastive_val_probe.jsonl"]:
        (M2_V2_DIR / fname).write_bytes((M2_BASE_DIR / fname).read_bytes())

    print(f"Built M1 v2 train={len(m1_base)+len(m1_new)} (+{len(m1_new)}), M2 dir_only train={len(m2_base)+len(m2_new)} (+{len(m2_new)})")


def main() -> None:
    build_datasets()
    m1_v2 = train_ner_suite("exp_ner_stage2_v2", M1_V2_DIR, OUT_M1_V2)
    train_factored_m2(
        dataset_dir=M2_V2_DIR,
        output_dir=OUT_M2_V2,
        epochs=8,
        batch_size=16,
        lr=5e-5,
        seed=42,
    )
    m2_v2_eval = _summarize_m2_eval(OUT_M2_V2 / "evaluation_results.json")
    print("\n=== M2 Directional-Only Held-Out Summary ===")
    print(json.dumps(m2_v2_eval, indent=2))

    bench = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    examples = bench["examples"]
    p3a2_s13 = ROOT / "models" / "exp_ner_p3a2_v1" / "seed_13" / "best_model"

    cells = [
        ("A_p3a2_s13__factored_v1", p3a2_s13, DEFAULT_FACTORED_REL_MODEL_DIR),
        ("B_stage2_v2_sel__factored_v1", Path(m1_v2["selected_model_dir"]), DEFAULT_FACTORED_REL_MODEL_DIR),
        ("C_stage2_v2_s42__factored_v1", OUT_M1_V2 / "seed_42" / "best_model", DEFAULT_FACTORED_REL_MODEL_DIR),
        ("D_stage2_v2_s13__factored_v1", OUT_M1_V2 / "seed_13" / "best_model", DEFAULT_FACTORED_REL_MODEL_DIR),
        ("E_stage2_v2_s7__factored_v1", OUT_M1_V2 / "seed_7" / "best_model", DEFAULT_FACTORED_REL_MODEL_DIR),
        ("F_p3a2_s13__factored_s2_dir", p3a2_s13, OUT_M2_V2 / "best_model"),
        ("G_stage2_v2_sel__factored_s2_dir", Path(m1_v2["selected_model_dir"]), OUT_M2_V2 / "best_model"),
    ]

    ab: dict[str, Any] = {}
    print("\n=== BENCH-GEN V1 (48 EXAMPLES) STAGE 2 V2 ABLATION ===")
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
        ab[cname] = {"metrics": m, "failed_ids": failed}
        print(
            f"{cname:34s} | E2E={e['structural_pass']:2d}/48 ({e['pass_rate']*100:5.2f}%) "
            f"| EntF1={m['entity_extraction']['f1']:.4f} AttrF1={m['attribute_extraction_name_only']['f1']:.4f} "
            f"| RelF1={m['relationship_pair_extraction']['f1']:.4f} "
            f"| CardAcc={c['accuracy']*100:5.2f}% MF1={c['macro_f1']:.4f} "
            f"| FK={s['foreign_keys']['f1']:.4f} Junc={s['junction_tables']['f1']:.4f} "
            f"| FMN={c['false_mn_count']} UnnecU={c['unnecessary_unknown_count']} FCertU={c['false_certainty_on_unknown_count']}"
        )

    RESULTS_OUT.write_text(
        json.dumps({"m1_v2": m1_v2, "m2_v2": m2_v2_eval, "ablation": ab}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
