"""Wave 2 controlled experiments for Model 2 (M2-B1..M2-B4), seed stability, and validation-only calibration.

Strict safeguards:
  - Saves each experiment to an isolated directory under models/exp_relation_m2_b*/
  - Preserves production checkpoints, M1-A, M2-A, datasets, ONNX files, and src/
  - Selects checkpoints strictly by curated/validation macro-F1 (reporting val_loss & UNKNOWN separately)
  - Fits temperature scaling strictly on curated/validation logits ONLY (never held-out suites)
  - Evaluates fixed production threshold 0.55 across all suites and all 8 E2E Strategy E scenarios
"""

from __future__ import annotations

import json
import os
import random
import resource
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from scripts.evaluate_curated_baseline import (
    CUR_REL_DIR,
    E2E_SCENARIOS,
    PROD_NER_DIR,
    PROD_THRESHOLD,
    REL_LABELS,
    REL_LABEL2ID,
    V2_REL_TEST,
    _load_batch001_as_marked,
    _load_jsonl,
    _score_rel_predictions,
)
from src.inference.pipeline import TextToERDPipeline
from src.ml.relation_transformer.data_preparation import ENTITY_MARKER_TOKENS
from src.ml.relation_transformer.evaluate import compute_relation_metrics

REL_ID2LABEL = {i: lbl for i, lbl in enumerate(REL_LABELS)}


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1024 * 1024), 1) if sys.platform == "darwin" else round(rss / 1024, 1)


def _collect_logits(model: Any, tokenizer: Any, rows: list[dict[str, Any]]) -> tuple[np.ndarray, list[str]]:
    logits_list = []
    labels = []
    model.eval()
    with torch.no_grad():
        for r in rows:
            enc = tokenizer(r["marked_text"], truncation=True, max_length=256, return_tensors="pt")
            logits = model(**enc).logits[0].cpu().numpy()
            logits_list.append(logits)
            labels.append(r["label_str"])
    return np.asarray(logits_list, dtype=np.float64), labels


def _softmax_temp(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-6)
    scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(scaled)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _calibration_metrics(logits: np.ndarray, y_true_str: list[str], temperature: float = 1.0, n_bins: int = 10) -> dict[str, float]:
    probs = _softmax_temp(logits, temperature)
    y_idx = np.array([REL_LABEL2ID[s] for s in y_true_str], dtype=np.int64)
    n = len(y_idx)

    # NLL
    p_true = np.clip(probs[np.arange(n), y_idx], 1e-12, 1.0)
    nll = float(-np.mean(np.log(p_true)))

    # Multi-class Brier score: mean over samples of sum_c (p_c - y_c)^2
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(n), y_idx] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=-1)))

    # 10-bin ECE
    confs = np.max(probs, axis=-1)
    preds = np.argmax(probs, axis=-1)
    accs = (preds == y_idx).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (confs > b0) & (confs <= b1) if b0 > 0 else (confs >= b0) & (confs <= b1)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))

    cor_mask = preds == y_idx
    err_mask = ~cor_mask
    return {
        "temperature": round(float(temperature), 4),
        "nll": round(nll, 4),
        "ece_10bin": round(float(ece), 4),
        "brier_multiclass": round(brier, 4),
        "mean_conf_correct": round(float(np.mean(confs[cor_mask])), 4) if np.any(cor_mask) else 0.0,
        "mean_conf_wrong": round(float(np.mean(confs[err_mask])), 4) if np.any(err_mask) else 0.0,
    }


def _evaluate_from_logits(
    logits: np.ndarray,
    y_true_str: list[str],
    temperature: float = 1.0,
    threshold: float = PROD_THRESHOLD,
) -> dict[str, Any]:
    probs = _softmax_temp(logits, temperature)
    y_raw = []
    y_thr = []
    conv_unk = 0
    for p in probs:
        idx = int(np.argmax(p))
        raw = REL_LABELS[idx]
        conf = float(p[idx])
        if raw not in ("NO_RELATION", "UNKNOWN") and conf < threshold:
            thr = "UNKNOWN"
            conv_unk += 1
        else:
            thr = raw
        y_raw.append(raw)
        y_thr.append(thr)

    return {
        "calibration": _calibration_metrics(logits, y_true_str, temperature=temperature),
        "raw_argmax": _score_rel_predictions(y_true_str, y_raw),
        "threshold_0_55": {
            **_score_rel_predictions(y_true_str, y_thr),
            "threshold": threshold,
            "temperature": round(float(temperature), 4),
            "predictions_converted_to_unknown": conv_unk,
        },
    }


def _fit_temperature_validation_only(val_logits: np.ndarray, val_labels: list[str]) -> float:
    y_idx = np.array([REL_LABEL2ID[s] for s in val_labels], dtype=np.int64)

    def _nll(t: float) -> float:
        probs = _softmax_temp(val_logits, t)
        p_true = np.clip(probs[np.arange(len(y_idx)), y_idx], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(_nll, bounds=(0.25, 5.0), method="bounded")
    return float(res.x)


def run_e2e_with_optional_temp(ner_dir: Path, rel_dir: Path, temperature: float = 1.0) -> list[dict[str, Any]]:
    pipeline = TextToERDPipeline(ner_model_dir=ner_dir, rel_model_dir=rel_dir)

    # If temperature != 1.0, wrap only this instance's Model 2 logits scaling (no src/ edits)
    if abs(temperature - 1.0) > 1e-4:
        orig_forward = pipeline.rel_model.forward

        def _scaled_forward(*args, **kwargs):
            out = orig_forward(*args, **kwargs)
            out.logits = out.logits / temperature
            return out

        pipeline.rel_model.forward = _scaled_forward

    results = []
    for name, prompt in E2E_SCENARIOS:
        out = pipeline.run(prompt)
        facts = out.get("extracted_facts", {})
        schema = out.get("relational_schema", {})
        ent_by_id = {e["id"]: e.get("canonical_hint") or e.get("raw_name") for e in facts.get("entities", [])}
        rels = [
            f"{ent_by_id.get(r.get('source_entity_id'), r.get('source_entity_id'))} -> "
            f"{ent_by_id.get(r.get('target_entity_id'), r.get('target_entity_id'))} ({r.get('cardinality')})"
            for r in facts.get("relationships", [])
        ]
        junctions = [t["name"] for t in schema.get("tables", []) if t.get("is_junction")]
        unresolved = len(schema.get("unresolved_items", []))
        sql = out.get("sql_ddl", "")
        sql_ok = bool(sql.strip())
        if sql_ok:
            try:
                conn = sqlite3.connect(":memory:")
                conn.execute("PRAGMA foreign_keys = ON;")
                conn.executescript(sql)
                conn.close()
            except Exception:
                sql_ok = False
        results.append({
            "scenario": name,
            "relationships": rels,
            "junction_tables": junctions,
            "unresolved_count": unresolved,
            "sqlite_fk_exec_ok": sql_ok,
        })
    return results


def train_and_evaluate_config(
    exp_name: str,
    out_dir: Path,
    batch002_weight: float,
    label_smoothing: float = 0.0,
    early_stop_patience: int | None = None,
    seed: int = 42,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 5e-5,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = _get_device()
    _set_seed(seed)

    train_rows = _load_jsonl(CUR_REL_DIR / "train.jsonl")
    val_rows = _load_jsonl(CUR_REL_DIR / "validation.jsonl")
    assert len(train_rows) == 655 and len(val_rows) == 98

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    tokenizer.add_special_tokens({"additional_special_tokens": list(ENTITY_MARKER_TOKENS)})

    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=len(REL_LABELS),
        id2label=REL_ID2LABEL,
        label2id=REL_LABEL2ID,
    )
    model.resize_token_embeddings(len(tokenizer))
    model = model.to(device)

    train_labels = np.array([r["label"] for r in train_rows])
    present_classes = np.unique(train_labels)
    raw_weights = compute_class_weight(class_weight="balanced", classes=present_classes, y=train_labels)
    weight_vec = np.ones(len(REL_LABELS), dtype=np.float32)
    for cls_id, w in zip(present_classes, raw_weights):
        weight_vec[int(cls_id)] = min(float(w) ** 0.5, 5.0)
    class_weights_t = torch.tensor(weight_vec, device=device)

    loss_fn_train = nn.CrossEntropyLoss(
        weight=class_weights_t,
        reduction="none",
        label_smoothing=label_smoothing,
    )
    loss_fn_eval = nn.CrossEntropyLoss(weight=class_weights_t)

    class _WeightedRelDataset(Dataset):
        def __init__(self, rows: list[dict], b2_w: float) -> None:
            self.rows = []
            for r in rows:
                is_b2 = r.get("provenance", {}).get("batch") == "manual_review_batch_002"
                self.rows.append({
                    "input_ids": r["input_ids"],
                    "attention_mask": r["attention_mask"],
                    "labels": r["label"],
                    "sample_weights": b2_w if is_b2 else 1.0,
                })
        def __len__(self) -> int: return len(self.rows)
        def __getitem__(self, idx: int) -> dict: return self.rows[idx]

    base_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def _collate(features: list[dict]) -> dict:
        copied = [dict(f) for f in features]
        sw = torch.tensor([f.pop("sample_weights") for f in copied], dtype=torch.float32)
        batch = base_collator(copied)
        batch["sample_weights"] = sw
        return batch

    train_loader = DataLoader(_WeightedRelDataset(train_rows, batch002_weight), batch_size=batch_size, shuffle=True, collate_fn=_collate)
    val_loader = DataLoader(_WeightedRelDataset(val_rows, 1.0), batch_size=batch_size, shuffle=False, collate_fn=_collate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps
    )

    best_dir = out_dir / "best_model"
    best_dir.mkdir(parents=True, exist_ok=True)
    best_val_f1 = -1.0
    best_val_loss_at_best_f1 = float("inf")
    best_epoch = 0

    min_val_loss = float("inf")
    no_loss_improve_epochs = 0
    stopped_early_at = None
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            labels = batch["labels"].to(device)
            sw = batch["sample_weights"].to(device)
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            per_sample = loss_fn_train(out.logits, labels)
            loss = (per_sample * sw).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tr_loss += float(loss.item())
        tr_loss /= max(1, len(train_loader))

        # Validation evaluation
        model.eval()
        val_loss = 0.0
        preds_all: list[int] = []
        labels_all: list[int] = []
        with torch.no_grad():
            for batch in val_loader:
                labels = batch["labels"].to(device)
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                val_loss += float(loss_fn_eval(out.logits, labels).item())
                preds_all.extend(torch.argmax(out.logits, dim=-1).cpu().tolist())
                labels_all.extend(labels.cpu().tolist())
        val_loss = round(val_loss / max(1, len(val_loader)), 4)
        vm = compute_relation_metrics(np.array(preds_all), np.array(labels_all), label_list=REL_LABELS)
        v_f1 = round(float(vm["macro_f1"]), 4)
        unk_f1 = round(float(vm.get("per_class", {}).get("UNKNOWN", {}).get("f1", 0.0)), 4)

        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 4),
            "val_loss": val_loss,
            "val_macro_f1": v_f1,
            "val_accuracy": round(float(vm["accuracy"]), 4),
            "val_unknown_f1": unk_f1,
        })

        # Checkpoint selection: validation macro-F1 (tie-break val_loss)
        # For stricter early stopping (M2-B2), require val_loss not diverging sharply (> min_val_loss + 0.08 after ep 3)
        allow_save = True
        if early_stop_patience is not None and epoch >= 4 and val_loss > min_val_loss + 0.08:
            allow_save = False

        if allow_save and (v_f1 > best_val_f1 or (v_f1 == best_val_f1 and val_loss < best_val_loss_at_best_f1)):
            best_val_f1 = v_f1
            best_val_loss_at_best_f1 = val_loss
            best_epoch = epoch
            model.save_pretrained(str(best_dir))
            tokenizer.save_pretrained(str(best_dir))

        if val_loss < min_val_loss - 1e-4:
            min_val_loss = val_loss
            no_loss_improve_epochs = 0
        else:
            no_loss_improve_epochs += 1

        if early_stop_patience is not None and epoch >= 4 and no_loss_improve_epochs >= early_stop_patience:
            stopped_early_at = epoch
            break

    duration_s = round(time.perf_counter() - t0, 2)

    # Evaluate saved best checkpoint across all suites
    best_tok = AutoTokenizer.from_pretrained(str(best_dir))
    best_model = AutoModelForSequenceClassification.from_pretrained(str(best_dir))
    best_model.eval()

    suite_data = {
        "curated_validation": val_rows,
        "legacy_v2_test_diagnostic": _load_jsonl(V2_REL_TEST),
        "batch_001_diagnostic": _load_batch001_as_marked(best_tok),
        "curated_test": _load_jsonl(CUR_REL_DIR / "test.jsonl"),
    }
    suites_eval = {}
    val_logits_cached = None
    val_labels_cached = None
    for sname, srows in suite_data.items():
        lg, ys = _collect_logits(best_model, best_tok, srows)
        suites_eval[sname] = _evaluate_from_logits(lg, ys, temperature=1.0, threshold=PROD_THRESHOLD)
        if sname == "curated_validation":
            val_logits_cached, val_labels_cached = lg, ys

    e2e = run_e2e_with_optional_temp(PROD_NER_DIR, best_dir, temperature=1.0)

    cfg = {
        "experiment": exp_name,
        "architecture": "distilbert-base-uncased (+4 entity markers)",
        "dataset": str(CUR_REL_DIR),
        "seed": seed,
        "epochs_max": epochs,
        "epochs_completed": len(history),
        "stopped_early_at": stopped_early_at,
        "early_stop_patience": early_stop_patience,
        "batch_size": batch_size,
        "learning_rate": lr,
        "weight_decay": 0.01,
        "batch002_weight": batch002_weight,
        "label_smoothing": label_smoothing,
        "fixed_threshold": PROD_THRESHOLD,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "best_val_loss": best_val_loss_at_best_f1,
        "min_val_loss_seen": min_val_loss,
        "device": str(device),
        "duration_seconds": duration_s,
        "peak_rss_mb": _peak_rss_mb(),
    }
    (out_dir / "training_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (out_dir / "training_log.json").write_text(json.dumps(history, indent=2) + "\n")
    (out_dir / "eval_results.json").write_text(json.dumps(suites_eval, indent=2) + "\n")
    (out_dir / "e2e_results.json").write_text(json.dumps(e2e, indent=2) + "\n")

    val_m = suites_eval["curated_validation"]["threshold_0_55"]
    b1_m = suites_eval["batch_001_diagnostic"]["threshold_0_55"]
    v2_m = suites_eval["legacy_v2_test_diagnostic"]["threshold_0_55"]
    ct_m = suites_eval["curated_test"]["threshold_0_55"]
    airline = next(x for x in e2e if x["scenario"] == "Airline")
    lib = next(x for x in e2e if x["scenario"] == "Library")
    print(
        f"[{exp_name} seed={seed}] ep={best_epoch}/{len(history)} ({duration_s}s) | "
        f"valF1={val_m['macro_f1_6class']} (raw={best_val_f1}, vl={best_val_loss_at_best_f1}, UNK={val_m['unknown_recognition']['f1']}) | "
        f"v2F1={v2_m['macro_f1_6class']} | b1F1={b1_m['macro_f1_6class']} (UNK={b1_m['unknown_recognition']['f1']}, fMN={b1_m['directional_errors']['false_MN']}) | "
        f"curTestF1(pres)={ct_m['macro_f1_present_classes']} (UNK={ct_m['unknown_recognition']['f1']}) | "
        f"Airline={airline['relationships']} | Library={lib['relationships']}"
    )
    return {
        "config": cfg,
        "history": history,
        "suites": suites_eval,
        "e2e": e2e,
        "best_dir": str(best_dir),
    }


def main() -> None:
    specs = [
        ("M2-B1", ROOT / "models/exp_relation_m2_b1", 1.0, 0.0, None),
        ("M2-B2", ROOT / "models/exp_relation_m2_b2", 2.0, 0.0, 2),
        ("M2-B3", ROOT / "models/exp_relation_m2_b3", 3.0, 0.0, None),
        ("M2-B4", ROOT / "models/exp_relation_m2_b4", 2.0, 0.05, None),
    ]

    all_results: dict[str, Any] = {}
    for name, out_dir, b2w, ls, pat in specs:
        all_results[name] = train_and_evaluate_config(
            exp_name=name,
            out_dir=out_dir,
            batch002_weight=b2w,
            label_smoothing=ls,
            early_stop_patience=pat,
            seed=42,
        )

    # Select top 2 configurations strictly by curated_validation macro-F1 (at 0.55) then lower val_loss
    ranked = sorted(
        specs,
        key=lambda sp: (
            all_results[sp[0]]["suites"]["curated_validation"]["threshold_0_55"]["macro_f1_6class"],
            all_results[sp[0]]["config"]["best_val_macro_f1"],
            -all_results[sp[0]]["config"]["best_val_loss"],
        ),
        reverse=True,
    )
    top2 = ranked[:2]
    print("\nTop 2 uncalibrated configs by validation macro-F1:", [x[0] for x in top2])

    # Second-seed stability check (seed=13) for top 2 configs
    seed13_results: dict[str, Any] = {}
    for name, out_dir, b2w, ls, pat in top2:
        s13_name = f"{name}_seed13"
        s13_dir = Path(str(out_dir) + "_seed13")
        seed13_results[s13_name] = train_and_evaluate_config(
            exp_name=s13_name,
            out_dir=s13_dir,
            batch002_weight=b2w,
            label_smoothing=ls,
            early_stop_patience=pat,
            seed=13,
        )

    # Validation-only Temperature Scaling on the #1 best uncalibrated checkpoint (seed 42)
    best_name = top2[0][0]
    best_dir = Path(all_results[best_name]["best_dir"])
    print(f"\nRunning validation-only temperature scaling on best uncalibrated checkpoint: {best_name} ({best_dir})")
    best_tok = AutoTokenizer.from_pretrained(str(best_dir))
    best_model = AutoModelForSequenceClassification.from_pretrained(str(best_dir))
    best_model.eval()

    val_rows = _load_jsonl(CUR_REL_DIR / "validation.jsonl")
    val_logits, val_labels = _collect_logits(best_model, best_tok, val_rows)
    opt_temp = _fit_temperature_validation_only(val_logits, val_labels)
    print(f"Optimal validation-only temperature T = {opt_temp:.4f}")

    cal_eval = {}
    suite_map = {
        "curated_validation": val_rows,
        "legacy_v2_test_diagnostic": _load_jsonl(V2_REL_TEST),
        "batch_001_diagnostic": _load_batch001_as_marked(best_tok),
        "curated_test": _load_jsonl(CUR_REL_DIR / "test.jsonl"),
    }
    for sname, srows in suite_map.items():
        lg, ys = _collect_logits(best_model, best_tok, srows)
        cal_eval[sname] = {
            "before_T1": _evaluate_from_logits(lg, ys, temperature=1.0, threshold=PROD_THRESHOLD),
            "after_T_opt": _evaluate_from_logits(lg, ys, temperature=opt_temp, threshold=PROD_THRESHOLD),
        }

    cal_e2e = run_e2e_with_optional_temp(PROD_NER_DIR, best_dir, temperature=opt_temp)

    summary = {
        "primary_seed42": {k: {"config": v["config"], "suites": v["suites"], "e2e": v["e2e"]} for k, v in all_results.items()},
        "top2_selected_by_validation": [x[0] for x in top2],
        "seed13_stability": {k: {"config": v["config"], "suites": v["suites"], "e2e": v["e2e"]} for k, v in seed13_results.items()},
        "calibration_experiment": {
            "source_checkpoint": best_name,
            "checkpoint_path": str(best_dir),
            "fitted_on": "data/processed/semantic_relation_v3_curated/validation.jsonl ONLY",
            "optimal_temperature": round(opt_temp, 4),
            "suites_before_after": cal_eval,
            "e2e_after_calibration": cal_e2e,
        },
    }
    summary_path = ROOT / "models/exp_relation_m2_b1/wave2_complete_summary.json"
    # Save summary at a clean top-level scratch/report JSON inside models/exp_relation_m2_b4/ or docs/data?
    # Keep it inside an experimental dir: models/exp_relation_m2_b2/wave2_summary.json AND print path
    out_summary = ROOT / "models/exp_relation_m2_b4/wave2_complete_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWave 2 complete summary saved to: {out_summary}")

    print("\n=== CALIBRATION BEFORE vs AFTER (curated_validation) ===")
    vb = cal_eval["curated_validation"]["before_T1"]
    va = cal_eval["curated_validation"]["after_T_opt"]
    print("  BEFORE:", vb["calibration"], "thr0.55 F1=", vb["threshold_0_55"]["macro_f1_6class"], "UNK=", vb["threshold_0_55"]["unknown_recognition"])
    print("  AFTER :", va["calibration"], "thr0.55 F1=", va["threshold_0_55"]["macro_f1_6class"], "UNK=", va["threshold_0_55"]["unknown_recognition"])
    print("\n=== CALIBRATED E2E ===")
    for s in cal_e2e:
        print(" ", s["scenario"], "rels=", s["relationships"], "junc=", s["junction_tables"], "unres=", s["unresolved_count"], "sql_ok=", s["sqlite_fk_exec_ok"])


if __name__ == "__main__":
    main()
