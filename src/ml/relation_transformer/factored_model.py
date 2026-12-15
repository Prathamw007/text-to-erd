"""Factored DistilBERT Relation & Directional Multiplicity Classifier (P2.2).

Predicts three independent targets from a shared `distilbert-base-uncased`
encoder with entity-aware `[CLS] ⊕ mean([E1]) ⊕ mean([E2])` pooling:

1. `exist`:  {0: "NO", 1: "YES"}
2. `dir_12`: {0: "ONE", 1: "MANY", 2: "UNKNOWN"}  (max E2 per 1 E1)
3. `dir_21`: {0: "ONE", 1: "MANY", 2: "UNKNOWN"}  (max E1 per 1 E2)

Directional cross-entropy losses mask `NO_RELATION` rows (`ignore_index=-100`)
so directional heads are supervised strictly on valid relations.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, DistilBertConfig, DistilBertModel, PreTrainedTokenizerBase

EXIST_LABELS: tuple[str, ...] = ("NO", "YES")
EXIST_LABEL2ID: dict[str, int] = {lbl: i for i, lbl in enumerate(EXIST_LABELS)}
EXIST_ID2LABEL: dict[int, str] = {i: lbl for i, lbl in enumerate(EXIST_LABELS)}

DIR_LABELS: tuple[str, ...] = ("ONE", "MANY", "UNKNOWN")
DIR_LABEL2ID: dict[str, int] = {lbl: i for i, lbl in enumerate(DIR_LABELS)}
DIR_ID2LABEL: dict[int, str] = {i: lbl for i, lbl in enumerate(DIR_LABELS)}

SIX_CLASS_LABELS: tuple[str, ...] = ("NO_RELATION", "1:1", "1:N", "N:1", "M:N", "UNKNOWN")
ENTITY_MARKER_TOKENS: tuple[str, ...] = ("[E1]", "[/E1]", "[E2]", "[/E2]")
MASKED_IGNORE_INDEX: int = -100


@dataclass
class FactoredRelationOutput:
    """Structured output returned by `DistilBertFactoredRelation.forward()`."""

    exist_logits: torch.Tensor
    dir_12_logits: torch.Tensor
    dir_21_logits: torch.Tensor
    loss: torch.Tensor | None = None
    loss_exist: torch.Tensor | None = None
    loss_dir_12: torch.Tensor | None = None
    loss_dir_21: torch.Tensor | None = None


def map_factored_to_six_class(exist: str, dir_12: str, dir_21: str) -> str:
    """Deterministically map `(exist, dir_12, dir_21)` to the 6-class ERD label.

    Enforces existence gating first: whenever `exist == "NO"`, returns
    `"NO_RELATION"` regardless of directional head outputs.
    """
    if exist == "NO":
        return "NO_RELATION"
    if dir_12 == "ONE" and dir_21 == "ONE":
        return "1:1"
    if dir_12 == "MANY" and dir_21 == "ONE":
        return "1:N"
    if dir_12 == "ONE" and dir_21 == "MANY":
        return "N:1"
    if dir_12 == "MANY" and dir_21 == "MANY":
        return "M:N"
    return "UNKNOWN"


def decode_factored_logits(
    exist_logits: torch.Tensor,
    dir_12_logits: torch.Tensor,
    dir_21_logits: torch.Tensor,
    *,
    exist_threshold: float = 0.50,
    dir_threshold: float = 0.50,
) -> list[dict[str, Any]]:
    """Decode batched head logits into structured, contradiction-free predictions."""
    exist_probs = F.softmax(exist_logits, dim=-1).detach().cpu()
    d12_probs = F.softmax(dir_12_logits, dim=-1).detach().cpu()
    d21_probs = F.softmax(dir_21_logits, dim=-1).detach().cpu()

    results: list[dict[str, Any]] = []
    batch_size = exist_probs.shape[0]
    for i in range(batch_size):
        p_yes = float(exist_probs[i, 1].item())
        p_no = float(exist_probs[i, 0].item())
        exist_pred = "YES" if p_yes >= exist_threshold else "NO"

        d12_raw_idx = int(torch.argmax(d12_probs[i]).item())
        d12_raw_lbl = DIR_ID2LABEL[d12_raw_idx]
        d12_raw_conf = float(d12_probs[i, d12_raw_idx].item())
        d12_pred = (
            d12_raw_lbl
            if (d12_raw_lbl == "UNKNOWN" or d12_raw_conf >= dir_threshold)
            else "UNKNOWN"
        )

        d21_raw_idx = int(torch.argmax(d21_probs[i]).item())
        d21_raw_lbl = DIR_ID2LABEL[d21_raw_idx]
        d21_raw_conf = float(d21_probs[i, d21_raw_idx].item())
        d21_pred = (
            d21_raw_lbl
            if (d21_raw_lbl == "UNKNOWN" or d21_raw_conf >= dir_threshold)
            else "UNKNOWN"
        )

        # Track whether existence gate suppressed a non-UNKNOWN directional prediction
        contradiction_gated = exist_pred == "NO" and (
            d12_pred != "UNKNOWN" or d21_pred != "UNKNOWN"
        )
        effective_d12 = "UNKNOWN" if exist_pred == "NO" else d12_pred
        effective_d21 = "UNKNOWN" if exist_pred == "NO" else d21_pred
        mapped = map_factored_to_six_class(exist_pred, effective_d12, effective_d21)

        results.append(
            {
                "exist": exist_pred,
                "exist_probs": {"NO": round(p_no, 6), "YES": round(p_yes, 6)},
                "dir_12": effective_d12,
                "dir_12_raw": d12_pred,
                "dir_12_probs": {
                    lbl: round(float(d12_probs[i, idx].item()), 6)
                    for idx, lbl in enumerate(DIR_LABELS)
                },
                "dir_21": effective_d21,
                "dir_21_raw": d21_pred,
                "dir_21_probs": {
                    lbl: round(float(d21_probs[i, idx].item()), 6)
                    for idx, lbl in enumerate(DIR_LABELS)
                },
                "mapped_six_class": mapped,
                "contradiction_gated": contradiction_gated,
            }
        )
    return results


def _masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    weight: torch.Tensor | None = None,
    ignore_index: int = MASKED_IGNORE_INDEX,
) -> torch.Tensor:
    """Cross-entropy loss that returns a zero graph-connected scalar instead of NaN
    when every element in a batch is masked (`targets == ignore_index`)."""
    valid = targets != ignore_index
    if not bool(valid.any().item()):
        return logits.sum() * 0.0
    return F.cross_entropy(logits, targets, weight=weight, ignore_index=ignore_index)


class DistilBertFactoredRelation(nn.Module):
    """Shared DistilBERT encoder with `[CLS] ⊕ mean([E1]) ⊕ mean([E2])` pooling
    and three independent classification heads (`exist`, `dir_12`, `dir_21`)."""

    def __init__(
        self,
        encoder: DistilBertModel,
        *,
        e1_open_id: int,
        e1_close_id: int,
        e2_open_id: int,
        e2_close_id: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.e1_open_id = int(e1_open_id)
        self.e1_close_id = int(e1_close_id)
        self.e2_open_id = int(e2_open_id)
        self.e2_close_id = int(e2_close_id)
        self.dropout_rate = float(dropout)

        hidden_size = int(encoder.config.dim)
        concat_dim = hidden_size * 3
        self.dropout = nn.Dropout(self.dropout_rate)
        self.exist_head = nn.Linear(concat_dim, len(EXIST_LABELS))
        self.dir_12_head = nn.Linear(concat_dim, len(DIR_LABELS))
        self.dir_21_head = nn.Linear(concat_dim, len(DIR_LABELS))

    @classmethod
    def from_base_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path = "distilbert-base-uncased",
        tokenizer: PreTrainedTokenizerBase | None = None,
        *,
        dropout: float = 0.2,
        local_files_only: bool = True,
    ) -> tuple["DistilBertFactoredRelation", PreTrainedTokenizerBase]:
        """Initialize from a pretrained DistilBERT encoder and resize embeddings
        for the four entity marker tokens."""
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(
                str(pretrained_model_name_or_path),
                local_files_only=local_files_only,
            )
            tokenizer.add_special_tokens(
                {"additional_special_tokens": list(ENTITY_MARKER_TOKENS)}
            )

        encoder = DistilBertModel.from_pretrained(
            str(pretrained_model_name_or_path),
            local_files_only=local_files_only,
        )
        encoder.resize_token_embeddings(len(tokenizer))

        marker_ids = {
            tok: tokenizer.convert_tokens_to_ids(tok) for tok in ENTITY_MARKER_TOKENS
        }
        if any(mid is None or mid < 0 for mid in marker_ids.values()):
            raise ValueError(f"Tokenizer is missing required entity markers: {marker_ids}")

        model = cls(
            encoder,
            e1_open_id=marker_ids["[E1]"],
            e1_close_id=marker_ids["[/E1]"],
            e2_open_id=marker_ids["[E2]"],
            e2_close_id=marker_ids["[/E2]"],
            dropout=dropout,
        )
        return model, tokenizer

    @classmethod
    def from_config(
        cls,
        config: DistilBertConfig,
        *,
        e1_open_id: int,
        e1_close_id: int,
        e2_open_id: int,
        e2_close_id: int,
        dropout: float = 0.2,
    ) -> "DistilBertFactoredRelation":
        """Construct a lightweight/random-init model from a DistilBertConfig (useful for unit tests)."""
        encoder = DistilBertModel(config)
        return cls(
            encoder,
            e1_open_id=e1_open_id,
            e1_close_id=e1_close_id,
            e2_open_id=e2_open_id,
            e2_close_id=e2_close_id,
            dropout=dropout,
        )

    def _pool_entity_span(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        open_id: int,
        close_id: int,
        entity_label: str,
    ) -> torch.Tensor:
        """Mean-pool token hidden states strictly between `open_id` and `close_id`.

        Validates that every sequence in the batch has a well-formed, non-empty
        entity span inside active (non-padded) positions.
        """
        batch_size, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        active = attention_mask.to(dtype=torch.bool)

        open_matches = (input_ids == open_id) & active
        close_matches = (input_ids == close_id) & active

        open_counts = open_matches.sum(dim=1)
        close_counts = close_matches.sum(dim=1)

        if bool((open_counts == 0).any().item()) or bool((close_counts == 0).any().item()):
            bad = [
                b
                for b in range(batch_size)
                if int(open_counts[b].item()) == 0 or int(close_counts[b].item()) == 0
            ]
            raise ValueError(
                f"Missing {entity_label} entity marker token(s) in batch indices {bad}."
            )

        open_pos = open_matches.to(torch.int64).argmax(dim=1)  # [B]
        close_pos = close_matches.to(torch.int64).argmax(dim=1)  # [B]

        if bool((close_pos <= open_pos + 1).any().item()):
            bad = [
                b
                for b in range(batch_size)
                if int(close_pos[b].item()) <= int(open_pos[b].item()) + 1
            ]
            raise ValueError(
                f"Malformed or empty {entity_label} entity marker span in batch indices {bad} "
                f"(open_pos={open_pos.tolist()}, close_pos={close_pos.tolist()})."
            )

        positions = torch.arange(seq_len, device=device).unsqueeze(0)  # [1, L]
        span_mask = (
            (positions > open_pos.unsqueeze(1))
            & (positions < close_pos.unsqueeze(1))
            & active
        )  # [B, L]
        span_counts = span_mask.sum(dim=1, keepdim=True).to(hidden_states.dtype)  # [B, 1]
        weighted = hidden_states * span_mask.unsqueeze(-1).to(hidden_states.dtype)
        return weighted.sum(dim=1) / span_counts.clamp(min=1.0)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        exist_labels: torch.Tensor | None = None,
        dir_12_labels: torch.Tensor | None = None,
        dir_21_labels: torch.Tensor | None = None,
        exist_class_weights: torch.Tensor | None = None,
        dir_class_weights: torch.Tensor | None = None,
    ) -> FactoredRelationOutput:
        enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = enc_out.last_hidden_state  # [B, L, H]

        cls_repr = hidden[:, 0, :]
        e1_repr = self._pool_entity_span(
            hidden, input_ids, attention_mask, self.e1_open_id, self.e1_close_id, "E1"
        )
        e2_repr = self._pool_entity_span(
            hidden, input_ids, attention_mask, self.e2_open_id, self.e2_close_id, "E2"
        )

        fused = self.dropout(torch.cat([cls_repr, e1_repr, e2_repr], dim=-1))
        exist_logits = self.exist_head(fused)
        dir_12_logits = self.dir_12_head(fused)
        dir_21_logits = self.dir_21_head(fused)

        loss = loss_exist = loss_dir_12 = loss_dir_21 = None
        if exist_labels is not None and dir_12_labels is not None and dir_21_labels is not None:
            loss_exist = F.cross_entropy(
                exist_logits, exist_labels, weight=exist_class_weights
            )
            loss_dir_12 = _masked_cross_entropy(
                dir_12_logits, dir_12_labels, weight=dir_class_weights
            )
            loss_dir_21 = _masked_cross_entropy(
                dir_21_logits, dir_21_labels, weight=dir_class_weights
            )
            loss = loss_exist + loss_dir_12 + loss_dir_21

        return FactoredRelationOutput(
            exist_logits=exist_logits,
            dir_12_logits=dir_12_logits,
            dir_21_logits=dir_21_logits,
            loss=loss,
            loss_exist=loss_exist,
            loss_dir_12=loss_dir_12,
            loss_dir_21=loss_dir_21,
        )

    def save_pretrained(
        self,
        save_dir: Path | str,
        tokenizer: PreTrainedTokenizerBase | None = None,
    ) -> None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.encoder.config.save_pretrained(str(out_dir))
        torch.save(self.state_dict(), out_dir / "factored_model.pt")
        meta = {
            "architecture": "DistilBertFactoredRelation",
            "pooling": "cls_concat_e1_mean_e2_mean",
            "e1_open_id": self.e1_open_id,
            "e1_close_id": self.e1_close_id,
            "e2_open_id": self.e2_open_id,
            "e2_close_id": self.e2_close_id,
            "dropout": self.dropout_rate,
            "exist_labels": list(EXIST_LABELS),
            "dir_labels": list(DIR_LABELS),
            "masked_ignore_index": MASKED_IGNORE_INDEX,
        }
        (out_dir / "factored_config.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        if tokenizer is not None:
            tokenizer.save_pretrained(str(out_dir))

    @classmethod
    def from_pretrained(
        cls,
        load_dir: Path | str,
        *,
        map_location: str | torch.device = "cpu",
    ) -> tuple["DistilBertFactoredRelation", PreTrainedTokenizerBase]:
        in_dir = Path(load_dir)
        meta = json.loads((in_dir / "factored_config.json").read_text(encoding="utf-8"))
        enc_cfg = DistilBertConfig.from_pretrained(str(in_dir), local_files_only=True)
        encoder = DistilBertModel(enc_cfg)
        model = cls(
            encoder,
            e1_open_id=meta["e1_open_id"],
            e1_close_id=meta["e1_close_id"],
            e2_open_id=meta["e2_open_id"],
            e2_close_id=meta["e2_close_id"],
            dropout=meta.get("dropout", 0.2),
        )
        state = torch.load(
            in_dir / "factored_model.pt",
            map_location=map_location,
            weights_only=True,
        )
        model.load_state_dict(state)
        tokenizer = AutoTokenizer.from_pretrained(str(in_dir), local_files_only=True)
        return model, tokenizer
