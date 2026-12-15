#!/usr/bin/env python3
"""Controlled Stage 2 Local Training & Bench-Gen v1 Ablation Evaluation.

Trains strictly isolated experimental checkpoints:
  1. Model 1 NER — P3A.2 (111 docs): `models/exp_ner_p3a2_v1/seed_{42,13,7}/`
  2. Model 1 NER — Stage 2 (141 docs = P3A.2 + 30 Zenodo CC-BY-4.0): `models/exp_ner_stage2_v1/seed_{42,13,7}/`
  3. Model 2 Factored — Stage 2 (1,400 pairs = Factored v1 + 136 Tier 1): `models/exp_relation_factored_stage2_v1/`

Selects best NER seed strictly on validation span F1 (tie-break val loss).
Then benchmarks all 5 controlled ablation cells on frozen `Bench-Gen v1` (48 examples):
  - Control:    Wave 3 NER (77)  + Factored v1 M2 (1,264)
  - M1 P3A.2:   P3A.2 NER (111)  + Factored v1 M2 (1,264)
  - M1 Stage 2: Stage 2 NER (141)+ Factored v1 M2 (1,264)
  - M2 Stage 2: Wave 3 NER (77)  + Factored Stage 2 M2 (1,400)
  - Combined:   Stage 2 NER (141)+ Factored Stage 2 M2 (1,400)

Does NOT touch any production checkpoints, ONNX exports, existing datasets, or Bench-Gen v1 ground truth.
"""

from __future__ import annotations

import json
import os
import random
import resource
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    get_linear_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_bench_gen_v1 import BENCHMARK_PATH
from scripts.evaluate_bench_gen_v1_p2_3 import evaluate_pipeline
from scripts.run_wave1_experiments import _eval_ner_loader_span_f1, _get_device, _set_seed
from scripts.train_factored_relation import train_and_evaluate as train_factored_m2
from src.engine.directional_lattice import (
    DEFAULT_FACTORED_DIR_THRESHOLD,
    DEFAULT_FACTORED_EXIST_THRESHOLD,
)
from src.inference.pipeline import DEFAULT_FACTORED_REL_MODEL_DIR, TextToERDPipeline
from src.ml.ner.label_alignment import LABEL_LIST as NER_LABEL_LIST

NER_CONFIG_ID2LABEL = {i: lbl for i, lbl in enumerate(NER_LABEL_LIST)}
NER_CONFIG_LABEL2ID = {lbl: i for i, lbl in enumerate(NER_LABEL_LIST)}

P3A2_NER_DIR = ROOT / "data" / "processed" / "ner_expansion_p3a_2"
STAGE2_NER_DIR = ROOT / "data" / "processed" / "ner_expansion_stage2"
STAGE2_M2_DIR = ROOT / "data" / "processed" / "relation_factored_stage2"

OUT_M1_P3A2 = ROOT / "models" / "exp_ner_p3a2_v1"
OUT_M1_STAGE2 = ROOT / "models" / "exp_ner_stage2_v1"
OUT_M2_STAGE2 = ROOT / "models" / "exp_relation_factored_stage2_v1"

WAVE3_NER_CKPT = ROOT / "models" / "exp_ner_distilbert_curated_v1" / "seed_7" / "best_model"
RESULTS_OUT = ROOT / "data" / "benchmarks" / "bench_gen_v1_stage2_ablation_results.json"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


class _BIODataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = [
            {
                "input_ids": r["input_ids"],
                "attention_mask": r["attention_mask"],
                "labels": r["labels"],
            }
            for r in rows
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


def train_ner_suite(
    name: str,
    dataset_dir: Path,
    out_root: Path,
    seeds: list[int] = [42, 13, 7],
    epochs: int = 12,
    batch_size: int = 8,
    lr: float = 5e-5,
) -> dict[str, Any]:
    device = _get_device()
    train_rows = _load_jsonl(dataset_dir / "train.jsonl")
    val_rows = _load_jsonl(dataset_dir / "validation.jsonl")
    test_rows = _load_jsonl(dataset_dir / "test.jsonl")

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased", local_files_only=True)
    collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    val_loader = DataLoader(_BIODataset(val_rows), batch_size=batch_size, shuffle=False, collate_fn=collator)
    test_loader = DataLoader(_BIODataset(test_rows), batch_size=batch_size, shuffle=False, collate_fn=collator)

    print(f"\n=== Training NER suite: {name} (train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}, device={device}) ===")
    seed_results: dict[str, Any] = {}
    best_overall_seed = None
    best_overall_val_f1 = -1.0
    best_overall_val_loss = float("inf")

    for seed in seeds:
        t0 = time.perf_counter()
        _set_seed(seed)
        seed_dir = out_root / f"seed_{seed}"
        best_dir = seed_dir / "best_model"
        best_dir.mkdir(parents=True, exist_ok=True)

        model = AutoModelForTokenClassification.from_pretrained(
            "distilbert-base-uncased",
            num_labels=len(NER_LABEL_LIST),
            id2label=NER_CONFIG_ID2LABEL,
            label2id=NER_CONFIG_LABEL2ID,
            local_files_only=True,
        ).to(device)

        train_loader = DataLoader(_BIODataset(train_rows), batch_size=batch_size, shuffle=True, collate_fn=collator)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = max(1, len(train_loader) * epochs)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=max(1, total_steps // 10),
            num_training_steps=total_steps,
        )

        best_val_f1 = -1.0
        best_val_loss = float("inf")
        best_epoch = 0

        for epoch in range(1, epochs + 1):
            model.train()
            for batch in train_loader:
                optimizer.zero_grad()
                bdev = {k: v.to(device) for k, v in batch.items()}
                out = model(**bdev)
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

            ve = _eval_ner_loader_span_f1(model, val_loader, device)
            vf1, vloss = ve["overall_span"]["f1"], ve["loss"]
            if (vf1 > best_val_f1 + 1e-6) or (abs(vf1 - best_val_f1) <= 1e-6 and vloss < best_val_loss):
                best_val_f1 = vf1
                best_val_loss = vloss
                best_epoch = epoch
                model.save_pretrained(best_dir)
                tokenizer.save_pretrained(best_dir)

        # Reload best checkpoint and evaluate on val & test
        best_model = AutoModelForTokenClassification.from_pretrained(best_dir, local_files_only=True).to(device)
        val_final = _eval_ner_loader_span_f1(best_model, val_loader, device)
        test_final = _eval_ner_loader_span_f1(best_model, test_loader, device)
        dur = round(time.perf_counter() - t0, 1)

        print(
            f"  seed={seed} best_ep={best_epoch:2d} ({dur}s) | "
            f"VAL span_F1={val_final['overall_span']['f1']:.4f} (E={val_final['entity_span']['f1']:.4f}, A={val_final['attr_span']['f1']:.4f}) | "
            f"TEST span_F1={test_final['overall_span']['f1']:.4f} (E={test_final['entity_span']['f1']:.4f}, A={test_final['attr_span']['f1']:.4f})"
        )
        seed_results[str(seed)] = {
            "best_epoch": best_epoch,
            "duration_s": dur,
            "best_model_dir": str(best_dir),
            "val": val_final,
            "test": test_final,
        }
        if (val_final["overall_span"]["f1"] > best_overall_val_f1 + 1e-6) or (
            abs(val_final["overall_span"]["f1"] - best_overall_val_f1) <= 1e-6
            and val_final["loss"] < best_overall_val_loss
        ):
            best_overall_val_f1 = val_final["overall_span"]["f1"]
            best_overall_val_loss = val_final["loss"]
            best_overall_seed = seed

    val_f1s = [seed_results[str(s)]["val"]["overall_span"]["f1"] for s in seeds]
    test_f1s = [seed_results[str(s)]["test"]["overall_span"]["f1"] for s in seeds]
    test_ef1s = [seed_results[str(s)]["test"]["entity_span"]["f1"] for s in seeds]
    test_af1s = [seed_results[str(s)]["test"]["attr_span"]["f1"] for s in seeds]

    summary = {
        "name": name,
        "dataset_dir": str(dataset_dir.relative_to(ROOT)),
        "train_docs": len(train_rows),
        "selected_seed": best_overall_seed,
        "selected_model_dir": str(out_root / f"seed_{best_overall_seed}" / "best_model"),
        "val_span_f1_mean": round(float(np.mean(val_f1s)), 4),
        "val_span_f1_std": round(float(np.std(val_f1s)), 4),
        "test_span_f1_mean": round(float(np.mean(test_f1s)), 4),
        "test_span_f1_std": round(float(np.std(test_f1s)), 4),
        "test_entity_f1_mean": round(float(np.mean(test_ef1s)), 4),
        "test_attr_f1_mean": round(float(np.mean(test_af1s)), 4),
        "seeds": seed_results,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "suite_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"  -> Selected seed={best_overall_seed} | "
        f"Mean VAL F1={summary['val_span_f1_mean']:.4f}±{summary['val_span_f1_std']:.4f} | "
        f"Mean TEST F1={summary['test_span_f1_mean']:.4f}±{summary['test_span_f1_std']:.4f} "
        f"(E={summary['test_entity_f1_mean']:.4f}, A={summary['test_attr_f1_mean']:.4f})"
    )
    return summary


def main() -> None:
    # 1. Train NER P3A.2 (111 docs)
    m1_p3a2 = train_ner_suite("exp_ner_p3a2_v1", P3A2_NER_DIR, OUT_M1_P3A2)

    # 2. Train NER Stage 2 (141 docs)
    m1_stage2 = train_ner_suite("exp_ner_stage2_v1", STAGE2_NER_DIR, OUT_M1_STAGE2)

    # 3. Train Factored M2 Stage 2 (1,400 pairs)
    print("\n=== Training Factored Model 2 Stage 2 (1,400 pairs) ===")
    m2_stage2 = train_factored_m2(
        dataset_dir=STAGE2_M2_DIR,
        output_dir=OUT_M2_STAGE2,
        epochs=8,
        batch_size=16,
        lr=5e-5,
        seed=42,
    )

    # 4. Evaluate all 5 controlled ablation cells on frozen Bench-Gen v1 (48 examples)
    bg_data = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    examples = bg_data["examples"] if isinstance(bg_data, dict) else bg_data

    cells = [
        ("1_control_wave3_ner__factored_v1", WAVE3_NER_CKPT, DEFAULT_FACTORED_REL_MODEL_DIR),
        ("2_p3a2_ner__factored_v1", Path(m1_p3a2["selected_model_dir"]), DEFAULT_FACTORED_REL_MODEL_DIR),
        ("3_stage2_ner__factored_v1", Path(m1_stage2["selected_model_dir"]), DEFAULT_FACTORED_REL_MODEL_DIR),
        ("4_wave3_ner__factored_stage2", WAVE3_NER_CKPT, OUT_M2_STAGE2 / "best_model"),
        ("5_stage2_ner__factored_stage2", Path(m1_stage2["selected_model_dir"]), OUT_M2_STAGE2 / "best_model"),
    ]

    ablation_out: dict[str, Any] = {}
    print("\n=== BENCH-GEN V1 (48 EXAMPLES) CONTROLLED ABLATION ===")
    for cname, ner_dir, rel_dir in cells:
        pipe = TextToERDPipeline(
            ner_model_dir=ner_dir,
            rel_model_dir=rel_dir,
            rel_architecture="factored",
            inference_backend="pytorch",
            use_directional_lattice=True,
            factored_exist_threshold=DEFAULT_FACTORED_EXIST_THRESHOLD,
            factored_dir_threshold=DEFAULT_FACTORED_DIR_THRESHOLD,
        )
        ev = evaluate_pipeline(pipe, examples, cname)
        ablation_out[cname] = {
            "ner_model_dir": str(ner_dir.relative_to(ROOT)),
            "rel_model_dir": str(rel_dir.relative_to(ROOT)),
            "summary": ev["summary"],
            "root_causes": ev.get("root_causes"),
            "failed_ids": [r["id"] for r in ev["per_example"] if not r["e2e_structural_pass"]],
        }
        s = ev["summary"]
        print(
            f"  {cname:34s} | E2E={s['e2e_structural_pass']:2d}/48 ({s['e2e_structural_pass_rate']*100:5.2f}%) "
            f"| EntF1={s['entity_f1']:.4f} | AttrF1={s['attribute_f1']:.4f} | PairF1={s['relationship_pair_f1']:.4f} "
            f"| CardAcc={s['cardinality_accuracy']*100:5.2f}% | CardMF1={s['cardinality_macro_f1']:.4f} "
            f"| FK_F1={s['fk_f1']:.4f} | JuncF1={s['junction_table_f1']:.4f}"
        )

    final = {
        "m1_p3a2_summary": m1_p3a2,
        "m1_stage2_summary": m1_stage2,
        "m2_stage2_eval": {
            "best_epoch": m2_stage2["best_epoch"],
            "selection_score": m2_stage2["selection_score"],
            "val_mapped_6class_macro_f1": m2_stage2["factored_validation"]["mapped_6class"]["present_macro_f1"],
            "test_mapped_6class_macro_f1": m2_stage2["factored_test"]["mapped_6class"]["present_macro_f1"],
            "batch001_acc": m2_stage2["external_diagnostic_batch_001"]["factored"]["mapped_6class"]["accuracy"],
            "batch001_macro_f1": m2_stage2["external_diagnostic_batch_001"]["factored"]["mapped_6class"]["present_macro_f1"],
            "batch001_false_mn": m2_stage2["external_diagnostic_batch_001"]["factored"]["false_mn_count"],
        },
        "bench_gen_v1_ablation": ablation_out,
    }
    RESULTS_OUT.write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete Stage 2 ablation report to {RESULTS_OUT}")


if __name__ == "__main__":
    main()
