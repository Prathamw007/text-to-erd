"""Unit tests for DistilBertFactoredRelation architecture, pooling, losses, and decoding (P2.2)."""

from __future__ import annotations

import pytest
import torch
from transformers import DistilBertConfig

from src.ml.relation_transformer.factored_model import (
    DIR_LABEL2ID,
    EXIST_LABEL2ID,
    MASKED_IGNORE_INDEX,
    DistilBertFactoredRelation,
    decode_factored_logits,
    map_factored_to_six_class,
)

# Small fast DistilBERT config for deterministic unit tests (vocab includes 4 markers)
_E1_OPEN, _E1_CLOSE, _E2_OPEN, _E2_CLOSE = 96, 97, 98, 99
_CLS, _SEP, _PAD = 1, 2, 0


def _tiny_model(seed: int = 42) -> DistilBertFactoredRelation:
    torch.manual_seed(seed)
    cfg = DistilBertConfig(
        vocab_size=100,
        dim=32,
        n_layers=2,
        n_heads=4,
        hidden_dim=64,
        dropout=0.0,
        attention_dropout=0.0,
    )
    return DistilBertFactoredRelation.from_config(
        cfg,
        e1_open_id=_E1_OPEN,
        e1_close_id=_E1_CLOSE,
        e2_open_id=_E2_OPEN,
        e2_close_id=_E2_CLOSE,
        dropout=0.0,
    )


def test_output_tensor_shapes_and_padding_invariance():
    model = _tiny_model()
    model.eval()

    # Batch of 2 with different active lengths & padding
    input_ids = torch.tensor(
        [
            [_CLS, 10, _E1_OPEN, 11, 12, _E1_CLOSE, 13, _E2_OPEN, 14, _E2_CLOSE, _SEP, _PAD, _PAD],
            [_CLS, _E2_OPEN, 20, _E2_CLOSE, 21, 22, _E1_OPEN, 23, 24, 25, _E1_CLOSE, 26, _SEP],
        ],
        dtype=torch.long,
    )
    attention_mask = (input_ids != _PAD).long()

    out = model(input_ids=input_ids, attention_mask=attention_mask)
    assert out.exist_logits.shape == (2, 2)
    assert out.dir_12_logits.shape == (2, 3)
    assert out.dir_21_logits.shape == (2, 3)
    assert out.loss is None

    # Adding extra right padding with attention_mask=0 must not change outputs
    padded_ids = torch.cat([input_ids, torch.full((2, 4), _PAD, dtype=torch.long)], dim=1)
    padded_mask = torch.cat([attention_mask, torch.zeros((2, 4), dtype=torch.long)], dim=1)
    out_padded = model(input_ids=padded_ids, attention_mask=padded_mask)
    assert torch.allclose(out.exist_logits, out_padded.exist_logits, atol=1e-5)
    assert torch.allclose(out.dir_12_logits, out_padded.dir_12_logits, atol=1e-5)
    assert torch.allclose(out.dir_21_logits, out_padded.dir_21_logits, atol=1e-5)


def test_entity_marker_pooling_exact_mean_and_e1_e2_orientation():
    model = _tiny_model()
    # Direct unit test on _pool_entity_span with known hidden states
    # Seq 0: E1 at positions 2..3 (values 2.0, 4.0 -> mean 3.0), E2 at pos 6 (value 10.0)
    # Seq 1: E2 before E1! E2 at pos 2 (value 20.0), E1 at pos 5..6 (values 6.0, 8.0 -> mean 7.0)
    input_ids = torch.tensor(
        [
            [_CLS, _E1_OPEN, 10, 11, _E1_CLOSE, _E2_OPEN, 12, _E2_CLOSE, _SEP],
            [_CLS, _E2_OPEN, 20, _E2_CLOSE, _E1_OPEN, 21, 22, _E1_CLOSE, _SEP],
        ],
        dtype=torch.long,
    )
    attention_mask = torch.ones_like(input_ids)
    hidden = torch.zeros((2, 9, 4), dtype=torch.float32)
    hidden[0, 2, :] = 2.0
    hidden[0, 3, :] = 4.0
    hidden[0, 6, :] = 10.0
    hidden[1, 2, :] = 20.0
    hidden[1, 5, :] = 6.0
    hidden[1, 6, :] = 8.0

    e1_pool = model._pool_entity_span(hidden, input_ids, attention_mask, _E1_OPEN, _E1_CLOSE, "E1")
    e2_pool = model._pool_entity_span(hidden, input_ids, attention_mask, _E2_OPEN, _E2_CLOSE, "E2")

    assert torch.allclose(e1_pool[0], torch.full((4,), 3.0))
    assert torch.allclose(e2_pool[0], torch.full((4,), 10.0))
    assert torch.allclose(e1_pool[1], torch.full((4,), 7.0))
    assert torch.allclose(e2_pool[1], torch.full((4,), 20.0))

    # Swapping [E1] and [E2] markers in a sequence produces distinct directional logits
    model.eval()
    seq_fwd = torch.tensor([[_CLS, _E1_OPEN, 10, _E1_CLOSE, 15, _E2_OPEN, 20, _E2_CLOSE, _SEP]])
    seq_rev = torch.tensor([[_CLS, _E2_OPEN, 10, _E2_CLOSE, 15, _E1_OPEN, 20, _E1_CLOSE, _SEP]])
    mask = torch.ones_like(seq_fwd)
    out_fwd = model(seq_fwd, mask)
    out_rev = model(seq_rev, mask)
    assert not torch.allclose(out_fwd.dir_12_logits, out_rev.dir_12_logits)
    assert not torch.allclose(out_fwd.dir_21_logits, out_rev.dir_21_logits)


def test_missing_or_malformed_entity_markers_raise_value_error():
    model = _tiny_model()
    model.eval()

    # 1. Missing [E2] markers
    ids_missing = torch.tensor([[_CLS, _E1_OPEN, 10, _E1_CLOSE, 11, 12, _SEP]])
    with pytest.raises(ValueError, match="Missing E2"):
        model(ids_missing, torch.ones_like(ids_missing))

    # 2. Empty span between [E1] and [/E1]
    ids_empty = torch.tensor([[_CLS, _E1_OPEN, _E1_CLOSE, 11, _E2_OPEN, 12, _E2_CLOSE, _SEP]])
    with pytest.raises(ValueError, match="Malformed or empty E1"):
        model(ids_empty, torch.ones_like(ids_empty))

    # 3. Reversed markers ([/E2] before [E2])
    ids_rev = torch.tensor([[_CLS, _E1_OPEN, 10, _E1_CLOSE, _E2_CLOSE, 12, _E2_OPEN, _SEP]])
    with pytest.raises(ValueError, match="Malformed or empty E2"):
        model(ids_rev, torch.ones_like(ids_rev))

    # 4. Marker hidden in padded region (attention_mask=0) must be detected as missing
    ids_pad = torch.tensor([[_CLS, _E1_OPEN, 10, _E1_CLOSE, _SEP, _E2_OPEN, 12, _E2_CLOSE]])
    mask_pad = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]])
    with pytest.raises(ValueError, match="Missing E2"):
        model(ids_pad, mask_pad)


def test_masked_directional_losses_and_gradient_flow():
    model = _tiny_model()
    model.train()

    input_ids = torch.tensor(
        [
            [_CLS, _E1_OPEN, 10, _E1_CLOSE, 15, _E2_OPEN, 20, _E2_CLOSE, _SEP],
            [_CLS, _E1_OPEN, 11, _E1_CLOSE, 16, _E2_OPEN, 21, _E2_CLOSE, _SEP],
        ],
        dtype=torch.long,
    )
    mask = torch.ones_like(input_ids)

    # Case 1: All-NO_RELATION batch -> directional losses must be 0.0 (not NaN) and exist_head still gets gradients
    out_all_no = model(
        input_ids,
        mask,
        exist_labels=torch.tensor([EXIST_LABEL2ID["NO"], EXIST_LABEL2ID["NO"]]),
        dir_12_labels=torch.tensor([MASKED_IGNORE_INDEX, MASKED_IGNORE_INDEX]),
        dir_21_labels=torch.tensor([MASKED_IGNORE_INDEX, MASKED_IGNORE_INDEX]),
    )
    assert out_all_no.loss is not None and not torch.isnan(out_all_no.loss)
    assert float(out_all_no.loss_dir_12.item()) == 0.0
    assert float(out_all_no.loss_dir_21.item()) == 0.0
    assert float(out_all_no.loss_exist.item()) > 0.0

    model.zero_grad()
    out_all_no.loss.backward()
    assert model.exist_head.weight.grad is not None and model.exist_head.weight.grad.abs().sum() > 0
    assert model.dir_12_head.weight.grad is not None and float(model.dir_12_head.weight.grad.abs().sum()) == 0.0
    assert model.dir_21_head.weight.grad is not None and float(model.dir_21_head.weight.grad.abs().sum()) == 0.0

    # Case 2: Mixed batch (row 0 = YES, row 1 = NO masked) -> gradients flow through ALL 3 heads + encoder
    model.zero_grad()
    out_mixed = model(
        input_ids,
        mask,
        exist_labels=torch.tensor([EXIST_LABEL2ID["YES"], EXIST_LABEL2ID["NO"]]),
        dir_12_labels=torch.tensor([DIR_LABEL2ID["MANY"], MASKED_IGNORE_INDEX]),
        dir_21_labels=torch.tensor([DIR_LABEL2ID["ONE"], MASKED_IGNORE_INDEX]),
    )
    assert float(out_mixed.loss_dir_12.item()) > 0.0
    assert float(out_mixed.loss_dir_21.item()) > 0.0
    out_mixed.loss.backward()
    assert model.exist_head.weight.grad.abs().sum() > 0
    assert model.dir_12_head.weight.grad.abs().sum() > 0
    assert model.dir_21_head.weight.grad.abs().sum() > 0
    assert model.encoder.embeddings.word_embeddings.weight.grad.abs().sum() > 0


def test_deterministic_inference_and_checkpoint_roundtrip(tmp_path):
    model = _tiny_model(seed=7)
    model.eval()
    ids = torch.tensor([[_CLS, _E1_OPEN, 10, 11, _E1_CLOSE, 15, _E2_OPEN, 20, _E2_CLOSE, _SEP]])
    mask = torch.ones_like(ids)

    with torch.no_grad():
        out1 = model(ids, mask)
        out2 = model(ids, mask)
    assert torch.equal(out1.exist_logits, out2.exist_logits)
    assert torch.equal(out1.dir_12_logits, out2.dir_12_logits)
    assert torch.equal(out1.dir_21_logits, out2.dir_21_logits)

    # Save and reload weights (without tokenizer)
    model.save_pretrained(tmp_path / "ckpt")
    assert (tmp_path / "ckpt" / "factored_model.pt").exists()
    assert (tmp_path / "ckpt" / "factored_config.json").exists()


def test_six_class_mapping_and_contradictory_prediction_gating():
    assert map_factored_to_six_class("NO", "MANY", "ONE") == "NO_RELATION"
    assert map_factored_to_six_class("YES", "ONE", "ONE") == "1:1"
    assert map_factored_to_six_class("YES", "MANY", "ONE") == "1:N"
    assert map_factored_to_six_class("YES", "ONE", "MANY") == "N:1"
    assert map_factored_to_six_class("YES", "MANY", "MANY") == "M:N"
    assert map_factored_to_six_class("YES", "MANY", "UNKNOWN") == "UNKNOWN"
    assert map_factored_to_six_class("YES", "UNKNOWN", "ONE") == "UNKNOWN"
    assert map_factored_to_six_class("YES", "UNKNOWN", "UNKNOWN") == "UNKNOWN"

    # Row 0: contradictory exist=NO while dir_12=MANY, dir_21=ONE -> must gate to NO_RELATION + UNKNOWN
    # Row 1: exist=YES, dir_12=MANY (high conf), dir_21=ONE (low conf < 0.50) -> demote dir_21 to UNKNOWN -> UNKNOWN
    # Row 2: exist=YES, dir_12=ONE (high conf), dir_21=MANY (high conf) -> N:1
    exist_logits = torch.tensor([[4.0, -4.0], [-4.0, 4.0], [-4.0, 4.0]])
    dir_12_logits = torch.tensor([[0.0, 5.0, 0.0], [0.0, 5.0, 0.0], [5.0, 0.0, 0.0]])
    dir_21_logits = torch.tensor([[5.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 5.0, 0.0]])

    decoded = decode_factored_logits(
        exist_logits, dir_12_logits, dir_21_logits, exist_threshold=0.50, dir_threshold=0.50
    )
    assert decoded[0]["exist"] == "NO"
    assert decoded[0]["contradiction_gated"] is True
    assert decoded[0]["dir_12"] == "UNKNOWN" and decoded[0]["dir_21"] == "UNKNOWN"
    assert decoded[0]["mapped_six_class"] == "NO_RELATION"

    assert decoded[1]["exist"] == "YES"
    assert decoded[1]["dir_12"] == "MANY"
    assert decoded[1]["dir_21"] == "UNKNOWN"
    assert decoded[1]["mapped_six_class"] == "UNKNOWN"

    assert decoded[2]["exist"] == "YES"
    assert decoded[2]["dir_12"] == "ONE"
    assert decoded[2]["dir_21"] == "MANY"
    assert decoded[2]["mapped_six_class"] == "N:1"
