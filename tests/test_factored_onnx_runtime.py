"""Tests for production-compatible Factored Model 2 ONNX export, parity, torch-free
isolation, and truthful /api/health reporting (Option B).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
from fastapi.testclient import TestClient

from src.api.main import app, get_pipeline
from src.engine.directional_lattice import (
    decode_factored_logits_np,
    validate_factored_marker_spans_np,
)
from src.inference.pipeline import (
    CARDINALITY_POLICY_ENV_VAR,
    DEFAULT_ONNX_FACTORED_REL_MODEL_DIR,
    DEFAULT_ONNX_NER_MODEL_DIR,
    INFERENCE_BACKEND_ENV_VAR,
    NER_MODEL_ENV_VAR,
    REL_ARCH_ENV_VAR,
    TextToERDPipeline,
)
from src.ml.relation_transformer.factored_model import (
    DistilBertFactoredRelation,
    decode_factored_logits,
)

ROOT = Path(__file__).resolve().parents[1]
PT_S2_DIR = ROOT / "models" / "exp_relation_factored_stage2_dir_only" / "best_model"
ONNX_S2_DIR = ROOT / DEFAULT_ONNX_FACTORED_REL_MODEL_DIR

PARITY_SENTENCES = [
    "Each [E1]department[/E1] employs multiple [E2]professors[/E2], and each professor belongs to one department.",
    "A [E1]student[/E1] enrolls in many [E2]courses[/E2].",
    "Many [E1]courses[/E1] are taken by a [E2]student[/E2].",
    "Each [E1]citizen[/E1] holds exactly one [E2]passport[/E2], and each passport belongs to one citizen.",
    "A [E1]manager[/E1] reviews budgets, and another manager approves [E2]vacations[/E2].",
    "Each [E1]satellite[/E1] transmits telemetry to a single [E2]ground station[/E2].",
    "A [E1]library[/E1] manages [E2]books[/E2] and members.",
    "Each [E1]doctor[/E1] treats multiple [E2]patients[/E2], and each patient can visit several doctors.",
]


@pytest.mark.skipif(
    not (PT_S2_DIR.exists() and (ONNX_S2_DIR / "model.onnx").exists()),
    reason="Stage 2 PyTorch checkpoint or ONNX export not present locally.",
)
def test_pytorch_vs_onnx_three_head_logit_and_decode_parity() -> None:
    pt_model, tokenizer = DistilBertFactoredRelation.from_pretrained(PT_S2_DIR, map_location="cpu")
    pt_model.eval()

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    ort_sess = ort.InferenceSession(
        str(ONNX_S2_DIR / "model.onnx"),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    enc = tokenizer(
        PARITY_SENTENCES,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]

    with torch.no_grad():
        pt_out = pt_model(input_ids=input_ids, attention_mask=attention_mask)

    ort_exist, ort_d12, ort_d21 = ort_sess.run(
        ["exist_logits", "dir_12_logits", "dir_21_logits"],
        {
            "input_ids": input_ids.numpy().astype(np.int64),
            "attention_mask": attention_mask.numpy().astype(np.int64),
        },
    )

    assert float(np.max(np.abs(pt_out.exist_logits.numpy() - ort_exist))) < 1e-4
    assert float(np.max(np.abs(pt_out.dir_12_logits.numpy() - ort_d12))) < 1e-4
    assert float(np.max(np.abs(pt_out.dir_21_logits.numpy() - ort_d21))) < 1e-4

    pt_decoded = decode_factored_logits(
        pt_out.exist_logits, pt_out.dir_12_logits, pt_out.dir_21_logits,
        exist_threshold=0.50, dir_threshold=0.55,
    )
    np_decoded = decode_factored_logits_np(
        ort_exist, ort_d12, ort_d21,
        exist_threshold=0.50, dir_threshold=0.55,
    )
    assert len(pt_decoded) == len(np_decoded) == len(PARITY_SENTENCES)
    for pt_d, np_d in zip(pt_decoded, np_decoded):
        assert pt_d["exist"] == np_d["exist"]
        assert pt_d["dir_12"] == np_d["dir_12"]
        assert pt_d["dir_21"] == np_d["dir_21"]
        assert pt_d["mapped_six_class"] == np_d["mapped_six_class"]
        assert pt_d["contradiction_gated"] == np_d["contradiction_gated"]
        for k in ("NO", "YES"):
            assert pt_d["exist_probs"][k] == pytest.approx(np_d["exist_probs"][k], abs=1e-4)
        for k in ("ONE", "MANY", "UNKNOWN"):
            assert pt_d["dir_12_probs"][k] == pytest.approx(np_d["dir_12_probs"][k], abs=1e-4)
            assert pt_d["dir_21_probs"][k] == pytest.approx(np_d["dir_21_probs"][k], abs=1e-4)


def test_validate_factored_marker_spans_np_rejects_malformed() -> None:
    # Missing E2 close marker
    ids = np.array([[101, 30522, 2000, 30523, 30524, 2001, 102]], dtype=np.int64)
    mask = np.ones_like(ids)
    with pytest.raises(ValueError, match="Missing E2"):
        validate_factored_marker_spans_np(
            ids, mask, e1_open_id=30522, e1_close_id=30523, e2_open_id=30524, e2_close_id=30525
        )

    # Empty E1 span ([E1] immediately followed by [/E1])
    ids_empty = np.array([[101, 30522, 30523, 30524, 2001, 30525, 102]], dtype=np.int64)
    with pytest.raises(ValueError, match="Malformed or empty E1"):
        validate_factored_marker_spans_np(
            ids_empty, mask, e1_open_id=30522, e1_close_id=30523, e2_open_id=30524, e2_close_id=30525
        )


@pytest.mark.skipif(
    not (ONNX_S2_DIR / "model.onnx").exists(),
    reason="ONNX factored model not exported locally.",
)
def test_onnx_factored_pipeline_runs_without_importing_torch() -> None:
    """Block `import torch` completely in a fresh subprocess and verify ONNX factored
    inference + closed_world_many works end-to-end with zero PyTorch dependency."""
    script = """
import sys
sys.modules["torch"] = None
from src.inference.pipeline import TextToERDPipeline
pipe = TextToERDPipeline(
    inference_backend="onnx",
    rel_architecture="factored",
    cardinality_policy="closed_world_many",
)
assert pipe.factored_rel_runtime == "onnx"
assert pipe.effective_cardinality_policy == "closed_world_many"
assert sys.modules.get("torch") is None

res = pipe.run(
    "A University has many Hostel Blocks. A Hostel Blocks can have many floors. "
    "A Floor has many number of rooms. A room can accomodate a lot of people."
)
rels = res["extracted_facts"]["relationships"]
assert len(rels) == 4
assert all(r["cardinality"] == "1:N" for r in rels)
assert all(r["cardinality_resolution"] == "inferred_one_sided_many" for r in rels)
assert len(res["relational_schema"]["foreign_keys"]) == 4
assert len(res["relational_schema"]["unresolved_relationships"]) == 0
assert sys.modules.get("torch") is None
print("TORCH_FREE_ONNX_FACTORED_OK")
"""
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONPATH"] = str(ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "TORCH_FREE_ONNX_FACTORED_OK" in proc.stdout


@pytest.mark.skipif(
    not (ONNX_S2_DIR / "model.onnx").exists(),
    reason="ONNX factored model not exported locally.",
)
def test_health_reports_actual_loaded_pipeline_not_stale_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    get_pipeline.cache_clear()
    monkeypatch.setenv(INFERENCE_BACKEND_ENV_VAR, "onnx")
    monkeypatch.setenv(REL_ARCH_ENV_VAR, "factored")
    monkeypatch.setenv(CARDINALITY_POLICY_ENV_VAR, "closed_world_many")

    # Instantiate cached factored ONNX pipeline
    pipe = get_pipeline()
    assert pipe.rel_architecture == "factored"
    assert pipe.factored_rel_runtime == "onnx"

    # Mutate env vars AFTER model load — /api/health must still report the actual loaded pipeline!
    monkeypatch.setenv(REL_ARCH_ENV_VAR, "six_class")
    monkeypatch.setenv(CARDINALITY_POLICY_ENV_VAR, "strict")
    monkeypatch.setenv(NER_MODEL_ENV_VAR, "wave3")
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["models_loaded"] is True
    assert body["ner_model"] == str(DEFAULT_ONNX_NER_MODEL_DIR)
    assert body["rel_architecture"] == "factored"
    assert body["rel_runtime"] == "onnx"
    assert body["cardinality_policy"] == "closed_world_many"
    assert body["rel_model"] == "models/onnx/relation_factored_stage2"

    get_pipeline.cache_clear()


@pytest.mark.skipif(
    not (
        (ROOT / "models/exp_ner_p3a2_v1/seed_13/best_model").exists()
        and (ROOT / DEFAULT_ONNX_NER_MODEL_DIR / "model.onnx").exists()
    ),
    reason="P3A.2 NER PyTorch checkpoint or ONNX export not present locally.",
)
def test_p3a2_ner_pytorch_vs_onnx_span_parity() -> None:
    pt_pipe = TextToERDPipeline(
        inference_backend="pytorch",
        ner_model_dir=ROOT / "models/exp_ner_p3a2_v1/seed_13/best_model",
        rel_architecture="factored",
        factored_rel_model_dir=PT_S2_DIR,
    )
    onnx_pipe = TextToERDPipeline(
        inference_backend="onnx",
        rel_architecture="factored",
    )
    assert onnx_pipe.ner_model_dir == DEFAULT_ONNX_NER_MODEL_DIR
    assert onnx_pipe.ner_id2label == pt_pipe.ner_id2label

    samples = [
        "A University has many Hostel Blocks. A Hostel Blocks can have many floors. A Floor has many number of rooms. A room can accomodate a lot of people.",
        "Customers create accounts with a unique email and shipping address. A customer can place many orders, where each order records an order date and total amount.",
        "Each department employs multiple professors, and each professor teaches several courses with a course code and title.",
    ]
    for txt in samples:
        pt_spans = pt_pipe._predict_ner_spans(txt)
        onnx_spans = onnx_pipe._predict_ner_spans(txt)
        assert [(s["start_char"], s["end_char"], s["text"], s["type"]) for s in pt_spans] == [
            (s["start_char"], s["end_char"], s["text"], s["type"]) for s in onnx_spans
        ]
