"""End-to-end inference pipeline: Paragraph -> ExtractedFacts -> RelationalSchema -> SQL & Mermaid."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import spacy
from transformers import AutoTokenizer

from src.engine import (
    generate_relational_schema,
    to_conceptual_mermaid_erd,
    to_mermaid_erd,
    to_sql_ddl,
)
from src.engine.directional_lattice import (
    DEFAULT_CARDINALITY_POLICY,
    DEFAULT_FACTORED_DIR_THRESHOLD,
    DEFAULT_FACTORED_EXIST_THRESHOLD,
    DEFAULT_UNCERTAIN_EXIST_BAND,
    VALID_CARDINALITY_POLICIES,
    aggregate_directional_observations,
    decode_factored_logits_np,
    reorient_factored_observation,
    validate_factored_marker_spans_np,
    validate_factored_observation,
)
from src.engine.schema_generator import (
    normalize_table_name,
    reconcile_entity_pair_relationships,
)
from src.inference.coreference import (
    is_pronominal_entity_span,
    resolve_lightweight_coreferences,
)
from src.inference.predicate_orientation import choose_oriented_predicate
from src.inference.semantic_refiner import (
    apply_probability_gated_ner_rules,
    are_syntactically_unrelated_pair,
    filter_and_augment_relationships,
    refine_ner_spans,
)
from src.inference.spacy_utils import span_head_token as _span_head_token
from src.ml.ner.label_alignment import ID2LABEL
from src.ml.relation_transformer.data_preparation import (
    REL_ID2LABEL,
    format_marked_sentence,
)

INFERENCE_BACKEND_ENV_VAR = "TEXT_TO_ERD_INFERENCE_BACKEND"
VALID_INFERENCE_BACKENDS: tuple[str, ...] = ("pytorch", "onnx")
DEFAULT_INFERENCE_BACKEND = "pytorch"

REL_MODEL_ENV_VAR = "TEXT_TO_ERD_REL_MODEL"
REL_MODEL_PRESETS: dict[str, Path] = {
    "wave3": Path("models/relation_distilbert_wave3/best_model"),
    "v2": Path("models/relation_distilbert_v2/best_model"),
    "v3_cand_c": Path("models/relation_distilbert_v3_cand_c/best_model"),
}

NER_MODEL_ENV_VAR = "TEXT_TO_ERD_NER_MODEL"
NER_MODEL_PRESETS: dict[str, Path] = {
    "p3a2": Path("models/exp_ner_p3a2_v1/seed_13/best_model"),
    "wave3": Path("models/ner_distilbert_wave3/best_model"),
}

DEFAULT_NER_MODEL_DIR = Path("models/ner_distilbert_wave3/best_model")
DEFAULT_REL_MODEL_DIR = REL_MODEL_PRESETS["wave3"]
DEFAULT_ONNX_NER_MODEL_DIR = Path("models/onnx/ner_p3a2")
ROLLBACK_ONNX_NER_WAVE3_DIR = Path("models/onnx/ner_wave3")
DEFAULT_ONNX_REL_MODEL_DIR = Path("models/onnx/relation_wave3")
ROLLBACK_ONNX_REL_V2_DIR = Path("models/onnx/relation_v2")

# Factored Model 2 configuration (P2.3 / Option B ONNX; explicitly selectable)
REL_ARCH_ENV_VAR = "TEXT_TO_ERD_REL_ARCH"
VALID_REL_ARCHITECTURES: tuple[str, ...] = ("six_class", "factored")
DEFAULT_REL_ARCHITECTURE = "six_class"
DEFAULT_FACTORED_REL_MODEL_DIR = Path("models/exp_relation_factored_v1/best_model")
DEFAULT_ONNX_FACTORED_REL_MODEL_DIR = Path("models/onnx/relation_factored_stage2")
FACTORED_REL_MODEL_ENV_VAR = "TEXT_TO_ERD_FACTORED_REL_MODEL"

CARDINALITY_POLICY_ENV_VAR = "TEXT_TO_ERD_CARDINALITY_POLICY"
SIX_CLASS_CARDINALITY_POLICY = "six_class_direct"


def resolve_cardinality_policy(cardinality_policy: str | None = None) -> str:
    """Resolve requested factored cardinality policy ('closed_world_many' default vs 'strict' baseline)."""
    if cardinality_policy is not None:
        raw = str(cardinality_policy).strip().lower()
    else:
        raw = os.environ.get(CARDINALITY_POLICY_ENV_VAR, "").strip().lower()

    if not raw:
        return DEFAULT_CARDINALITY_POLICY
    if raw not in VALID_CARDINALITY_POLICIES:
        raise ValueError(
            f"Unsupported {CARDINALITY_POLICY_ENV_VAR} value {raw!r}. "
            f"Valid policies: {list(VALID_CARDINALITY_POLICIES)}."
        )
    return raw


def resolve_effective_cardinality_policy(
    rel_architecture: str,
    cardinality_policy: str | None = None,
    *,
    use_factored_lattice: bool = True,
) -> str:
    """Return the actual active cardinality policy for the selected architecture.

    Prevents silently reporting `closed_world_many` when the six-class Wave 3 model
    is active (which predicts 6-class labels directly without directional lattice
    inference).
    """
    if rel_architecture != "factored" or not use_factored_lattice:
        return SIX_CLASS_CARDINALITY_POLICY
    return resolve_cardinality_policy(cardinality_policy)


def resolve_factored_rel_model_dir(
    inference_backend: str,
    factored_rel_model_dir: str | Path | None = None,
) -> Path:
    """Resolve Factored Model 2 directory (ONNX Stage 2 champion for onnx backend, PyTorch default otherwise)."""
    if factored_rel_model_dir is not None:
        return Path(factored_rel_model_dir)
    raw_env = os.environ.get(FACTORED_REL_MODEL_ENV_VAR, "").strip()
    if raw_env:
        return Path(raw_env)
    if inference_backend == "onnx":
        return DEFAULT_ONNX_FACTORED_REL_MODEL_DIR
    return DEFAULT_FACTORED_REL_MODEL_DIR


def resolve_rel_architecture(
    rel_architecture: str | None = None,
    factored_rel_model_dir: str | Path | None = None,
) -> str:
    """Resolve Model 2 architecture ('six_class' default vs opt-in experimental 'factored')."""
    if rel_architecture is not None:
        raw = str(rel_architecture).strip().lower()
    elif factored_rel_model_dir is not None:
        raw = "factored"
    else:
        raw = os.environ.get(REL_ARCH_ENV_VAR, "").strip().lower()

    if not raw:
        return DEFAULT_REL_ARCHITECTURE
    if raw not in VALID_REL_ARCHITECTURES:
        raise ValueError(
            f"Unsupported {REL_ARCH_ENV_VAR} value {raw!r}. "
            f"Valid architectures: {list(VALID_REL_ARCHITECTURES)}."
        )
    return raw


def resolve_inference_backend(backend: str | None = None) -> str:
    """Resolve active inference runtime from arg, TEXT_TO_ERD_INFERENCE_BACKEND, or default pytorch."""
    if backend is not None:
        raw = str(backend).strip().lower()
    else:
        raw = os.environ.get(INFERENCE_BACKEND_ENV_VAR, "").strip().lower()

    if not raw:
        return DEFAULT_INFERENCE_BACKEND
    if raw not in VALID_INFERENCE_BACKENDS:
        raise ValueError(
            f"Unsupported {INFERENCE_BACKEND_ENV_VAR} value {raw!r}. "
            f"Valid backends: {list(VALID_INFERENCE_BACKENDS)}."
        )
    return raw


def resolve_ner_model_dir(ner_model: str | Path | None = None) -> Path:
    """Resolve Model 1 NER checkpoint path from argument, TEXT_TO_ERD_NER_MODEL env var, or default."""
    if ner_model is not None:
        raw = str(ner_model).strip()
    else:
        raw = os.environ.get(NER_MODEL_ENV_VAR, "").strip()

    if not raw:
        return DEFAULT_NER_MODEL_DIR
    if raw in NER_MODEL_PRESETS:
        return NER_MODEL_PRESETS[raw]
    return Path(raw)


def resolve_rel_model_dir(rel_model: str | Path | None = None) -> Path:
    """Resolve Model 2 checkpoint path from argument, TEXT_TO_ERD_REL_MODEL env var, or default v2."""
    if rel_model is not None:
        raw = str(rel_model).strip()
    else:
        raw = os.environ.get(REL_MODEL_ENV_VAR, "").strip()

    if not raw:
        return DEFAULT_REL_MODEL_DIR
    if raw in REL_MODEL_PRESETS:
        return REL_MODEL_PRESETS[raw]
    return Path(raw)


def resolve_runtime_model_dirs(
    *,
    inference_backend: str | None = None,
    ner_model_dir: Path | str | None = None,
    rel_model_dir: Path | str | None = None,
) -> tuple[str, Path, Path]:
    """Resolve (backend, ner_dir, rel_dir) and validate cross-setting compatibility."""
    backend = resolve_inference_backend(inference_backend)
    resolved_rel_arg = resolve_rel_model_dir(rel_model_dir)
    resolved_ner_arg = resolve_ner_model_dir(ner_model_dir)

    if backend == "pytorch":
        return backend, resolved_ner_arg, resolved_rel_arg

    # ONNX runtime path
    raw_ner_env = (
        str(ner_model_dir).strip()
        if ner_model_dir is not None
        else os.environ.get(NER_MODEL_ENV_VAR, "").strip()
    )
    raw_rel_env = (
        str(rel_model_dir).strip()
        if rel_model_dir is not None
        else os.environ.get(REL_MODEL_ENV_VAR, "").strip()
    )
    if (
        raw_rel_env == "v3_cand_c"
        or resolved_rel_arg == REL_MODEL_PRESETS["v3_cand_c"]
    ):
        raise ValueError(
            "Model 2 Candidate C ('v3_cand_c') has not been exported to ONNX and cannot be "
            f"used with {INFERENCE_BACKEND_ENV_VAR}='onnx'. Select 'v2' (default) for ONNX "
            f"inference, or switch {INFERENCE_BACKEND_ENV_VAR}='pytorch' to run Candidate C."
        )

    if not raw_ner_env or raw_ner_env == "p3a2" or resolved_ner_arg == NER_MODEL_PRESETS["p3a2"]:
        onnx_ner_dir = DEFAULT_ONNX_NER_MODEL_DIR
    elif raw_ner_env == "wave3" or resolved_ner_arg == NER_MODEL_PRESETS["wave3"]:
        onnx_ner_dir = ROLLBACK_ONNX_NER_WAVE3_DIR
    else:
        onnx_ner_dir = resolved_ner_arg
    if not raw_rel_env or raw_rel_env == "wave3" or resolved_rel_arg == REL_MODEL_PRESETS["wave3"]:
        onnx_rel_dir = DEFAULT_ONNX_REL_MODEL_DIR
    elif raw_rel_env == "v2" or resolved_rel_arg == REL_MODEL_PRESETS["v2"]:
        onnx_rel_dir = ROLLBACK_ONNX_REL_V2_DIR
    else:
        onnx_rel_dir = resolved_rel_arg
    return backend, onnx_ner_dir, onnx_rel_dir


def resolve_effective_runtime_config(
    *,
    inference_backend: str | None = None,
    rel_architecture: str | None = None,
    ner_model_dir: Path | str | None = None,
    rel_model_dir: Path | str | None = None,
    factored_rel_model_dir: Path | str | None = None,
    cardinality_policy: str | None = None,
    use_factored_lattice: bool = True,
) -> dict[str, object]:
    """Resolve the exact effective runtime configuration without loading model weights."""
    backend, resolved_ner_dir, resolved_six_rel_dir = resolve_runtime_model_dirs(
        inference_backend=inference_backend,
        ner_model_dir=ner_model_dir,
        rel_model_dir=rel_model_dir,
    )
    arch = resolve_rel_architecture(
        rel_architecture=rel_architecture,
        factored_rel_model_dir=factored_rel_model_dir,
    )
    eff_policy = resolve_effective_cardinality_policy(
        arch,
        cardinality_policy=cardinality_policy,
        use_factored_lattice=use_factored_lattice,
    )
    if arch == "factored":
        resolved_rel_dir = resolve_factored_rel_model_dir(
            backend, factored_rel_model_dir=factored_rel_model_dir
        )
        has_onnx = (resolved_rel_dir / "model.onnx").exists()
        has_pt = (resolved_rel_dir / "factored_model.pt").exists()
        rel_runtime = "onnx" if (backend == "onnx" and (has_onnx or not has_pt)) else "pytorch"
    else:
        resolved_rel_dir = resolved_six_rel_dir
        rel_runtime = backend

    return {
        "inference_backend": backend,
        "rel_architecture": arch,
        "rel_runtime": rel_runtime,
        "cardinality_policy": eff_policy,
        "ner_model_dir": resolved_ner_dir,
        "rel_model_dir": resolved_rel_dir,
    }


def _numpy_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _is_identifier_context(raw_text: str, start_char: int, attr_text: str) -> bool:
    prefix = raw_text[max(0, start_char - 15) : start_char].lower()
    local_prefix = re.split(r"[,;]|\band\b|\bor\b", prefix)[-1]
    lower = attr_text.lower()
    if "unique" in local_prefix:
        return True
    return any(
        lower.endswith(suf) or suf in lower.split()
        for suf in ("id", "code", "sku", "isbn", "doi", "vin", "barcode", "email", "number")
    )


def _flip_cardinality(label: str) -> str:
    """Flip directional cardinality when entity markers are in reverse canonical order."""
    if label == "1:N":
        return "N:1"
    if label == "N:1":
        return "1:N"
    return label


def split_top_level_semicolon_clauses(sentence: dict) -> list[dict]:
    """Split a sentence on top-level semicolons into independent clause segments.

    Ignores semicolons inside double/single quoted strings or nested parentheses,
    square brackets, and curly braces. Preserves original character offsets and
    the parent ``sentence_index`` so evidence offsets remain exact slices of
    ``raw_text`` and cross-sentence aggregation continues to work cleanly.
    """
    text = sentence["text"]
    base_start = int(sentence["start_char"])
    sent_idx = int(sentence["sentence_index"])

    split_positions: list[int] = []
    in_double_quote = False
    in_single_quote = False
    paren_depth = 0
    bracket_depth = 0
    brace_depth = 0
    escaped = False

    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and (in_double_quote or in_single_quote):
            escaped = True
            continue
        if ch == '"' and not in_single_quote:
            in_double_quote = not in_double_quote
            continue
        if ch == "'" and not in_double_quote:
            if in_single_quote:
                in_single_quote = False
            else:
                # Avoid treating apostrophes inside words ("driver's", "students'") as opening quotes
                prev_ch = text[idx - 1] if idx > 0 else ""
                if not prev_ch.isalnum():
                    in_single_quote = True
            continue
        if in_double_quote or in_single_quote:
            continue
        if ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
        elif ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
        elif ch == ";" and paren_depth == 0 and bracket_depth == 0 and brace_depth == 0:
            split_positions.append(idx)

    if not split_positions:
        return [sentence]

    segments: list[dict] = []
    bounds = [0, *[pos + 1 for pos in split_positions]]
    ends = [*split_positions, len(text)]
    for seg_start, seg_end in zip(bounds, ends):
        raw_seg = text[seg_start:seg_end]
        lead_ws = len(raw_seg) - len(raw_seg.lstrip())
        trail_ws = len(raw_seg) - len(raw_seg.rstrip())
        c_start = seg_start + lead_ws
        c_end = seg_end - trail_ws
        if c_end > c_start:
            segments.append(
                {
                    "sentence_index": sent_idx,
                    "text": text[c_start:c_end],
                    "start_char": base_start + c_start,
                    "end_char": base_start + c_end,
                }
            )
    return segments or [sentence]


def _split_sentence_clauses(sentence_text: str, sentence_start: int) -> list[dict]:
    """Split a sentence into clause spans on comma/semicolon boundaries."""
    clauses: list[dict] = []
    start = 0
    for m in re.finditer(r"[,;]", sentence_text):
        end = m.start()
        frag = sentence_text[start:end]
        c_start = start + (len(frag) - len(frag.lstrip()))
        c_end = end - (len(frag) - len(frag.rstrip()))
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
    c_start = start + (len(frag) - len(frag.lstrip()))
    c_end = len(sentence_text) - (len(frag) - len(frag.rstrip()))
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


def _governing_verb(
    tok: spacy.tokens.Token | None,
) -> spacy.tokens.Token | None:
    if tok is None:
        return None
    cur = tok
    seen = {cur.i}
    while cur.pos_ not in ("VERB", "AUX") and cur.head.i not in seen and cur.head != cur:
        cur = cur.head
        seen.add(cur.i)
    return cur if cur.pos_ in ("VERB", "AUX") else None


def _dependency_clause_key(
    ma: dict,
    mb: dict,
    spacy_doc: spacy.tokens.Doc,
    raw_text: str,
) -> tuple | None:
    """Return a hashable clause key if ma and mb are grammatically linked across a comma."""
    left, right = (ma, mb) if ma["start_char"] < mb["start_char"] else (mb, ma)
    between = raw_text[left["end_char"] : right["start_char"]]
    if ";" in between or re.search(r",\s*(?:and|or|but|while|whereas)\b", between, re.I):
        return None

    ha = _span_head_token(ma, spacy_doc)
    hb = _span_head_token(mb, spacy_doc)
    gov_a = _governing_verb(ha)
    gov_b = _governing_verb(hb)

    if gov_a is not None and gov_a == gov_b:
        return ("verb", gov_a.i)

    if gov_b is not None and gov_b.dep_ == "relcl" and ma["start_char"] <= gov_b.head.idx < ma["end_char"]:
        return ("relcl", gov_b.i)
    if gov_a is not None and gov_a.dep_ == "relcl" and mb["start_char"] <= gov_a.head.idx < mb["end_char"]:
        return ("relcl", gov_a.i)

    def _subord_matrix_match(
        sub_gov: spacy.tokens.Token | None,
        subj_tok: spacy.tokens.Token | None,
        subj_gov: spacy.tokens.Token | None,
    ) -> tuple | None:
        if sub_gov is None or subj_tok is None or subj_gov is None:
            return None
        if sub_gov.dep_ not in ("pcomp", "advcl") or subj_tok.dep_ not in ("nsubj", "nsubjpass"):
            return None
        mat = sub_gov.head
        while mat.pos_ not in ("VERB", "AUX") and mat.head != mat:
            mat = mat.head
        if mat == subj_gov:
            return ("subord", sub_gov.i)
        return None

    return _subord_matrix_match(gov_b, ha, gov_a) or _subord_matrix_match(gov_a, hb, gov_b)


def _apply_relation_threshold(label: str, confidence: float, threshold: float) -> str:
    """Downgrade directional/M:N predictions below threshold to UNKNOWN."""
    if label in ("NO_RELATION", "UNKNOWN"):
        return label
    return label if confidence >= threshold else "UNKNOWN"


def _reconcile_clause_predictions(
    clause_preds: list[dict], threshold: float
) -> tuple[str, float, float]:
    """Reconcile canonicalized predictions across distinct clauses conservatively."""
    if not clause_preds:
        return "NO_RELATION", 0.0, 0.0

    # Deduplicate by clause_index so repeated mentions in the same clause never double-count
    by_clause: dict[int, dict] = {}
    for pred in clause_preds:
        ci = pred["clause_index"]
        if ci not in by_clause:
            by_clause[ci] = pred

    deduped = list(by_clause.values())
    supported: list[tuple[int, str, float, float]] = []
    for pred in deduped:
        lbl = _apply_relation_threshold(
            pred["oriented_label"], pred["confidence"], threshold
        )
        if lbl not in ("NO_RELATION", "UNKNOWN"):
            supported.append(
                (
                    pred["clause_index"],
                    lbl,
                    pred["confidence"],
                    pred["existence_confidence"],
                )
            )

    if not supported:
        if all(p["oriented_label"] == "NO_RELATION" for p in deduped):
            best = max(deduped, key=lambda p: p["confidence"])
            return "NO_RELATION", best["confidence"], best["existence_confidence"]
        best = max(deduped, key=lambda p: p["confidence"])
        return "UNKNOWN", best["confidence"], best["existence_confidence"]

    labels_present = {lbl for _, lbl, _, _ in supported}
    distinct_clauses = {ci for ci, _, _, _ in supported}
    max_exist = max(ex for _, _, _, ex in supported)

    if "M:N" in labels_present and "1:1" not in labels_present:
        conf_mn = max(conf for _, lbl, conf, _ in supported if lbl == "M:N")
        return "M:N", conf_mn, max_exist

    if (
        "1:N" in labels_present
        and "N:1" in labels_present
        and "1:1" not in labels_present
        and len(distinct_clauses) >= 2
    ):
        conf_1n = max(conf for _, lbl, conf, _ in supported if lbl == "1:N")
        conf_n1 = max(conf for _, lbl, conf, _ in supported if lbl == "N:1")
        return "M:N", round(min(conf_1n, conf_n1), 4), max_exist

    if len(labels_present) == 1:
        only_lbl = next(iter(labels_present))
        max_conf = max(conf for _, lbl, conf, _ in supported if lbl == only_lbl)
        return only_lbl, max_conf, max_exist

    return "UNKNOWN", round(min(conf for _, _, conf, _ in supported), 4), max_exist


class TextToERDPipeline:
    """Runs local Model 1 (NER) + Model 2 (Relation) + Deterministic Schema Engine."""

    def __init__(
        self,
        ner_model_dir: Path | str | None = None,
        rel_model_dir: str | Path | None = None,
        spacy_model_name: str = "en_core_web_sm",
        rel_confidence_threshold: float = 0.55,
        use_multi_mention_relations: bool = True,
        inference_backend: str | None = None,
        *,
        rel_architecture: str | None = None,
        factored_rel_model_dir: str | Path | None = None,
        use_factored_lattice: bool = True,
        factored_exist_threshold: float = DEFAULT_FACTORED_EXIST_THRESHOLD,
        factored_dir_threshold: float = DEFAULT_FACTORED_DIR_THRESHOLD,
        factored_uncertain_exist_band: tuple[float, float] = DEFAULT_UNCERTAIN_EXIST_BAND,
        cardinality_policy: str | None = None,
        enable_ner_r1: bool = True,
        enable_ner_r2b: bool = True,
        enable_ner_r3: bool = True,
    ) -> None:
        self.enable_ner_r1 = bool(enable_ner_r1)
        self.enable_ner_r2b = bool(enable_ner_r2b)
        self.enable_ner_r3 = bool(enable_ner_r3)
        self._last_ner_rule_diagnostics: list[dict] = []
        self.rel_architecture = resolve_rel_architecture(
            rel_architecture=rel_architecture,
            factored_rel_model_dir=factored_rel_model_dir,
        )
        self.use_factored_lattice = bool(use_factored_lattice)
        self.cardinality_policy = resolve_cardinality_policy(cardinality_policy)
        self.effective_cardinality_policy = resolve_effective_cardinality_policy(
            self.rel_architecture,
            self.cardinality_policy,
            use_factored_lattice=self.use_factored_lattice,
        )
        self.factored_exist_threshold = float(factored_exist_threshold)
        self.factored_dir_threshold = float(factored_dir_threshold)
        self.factored_uncertain_exist_band = (
            float(factored_uncertain_exist_band[0]),
            float(factored_uncertain_exist_band[1]),
        )

        backend, resolved_ner_dir, resolved_rel_dir = resolve_runtime_model_dirs(
            inference_backend=inference_backend,
            ner_model_dir=ner_model_dir,
            rel_model_dir=rel_model_dir,
        )
        self.inference_backend = backend
        self.ner_model_dir = resolved_ner_dir
        self.rel_model_dir = resolved_rel_dir
        self.rel_confidence_threshold = rel_confidence_threshold
        self.use_multi_mention_relations = use_multi_mention_relations
        self.ner_model = None
        self.rel_model = None
        self.ner_ort_session = None
        self.rel_ort_session = None
        self.factored_rel_model = None
        self.factored_rel_ort_session = None
        self.factored_rel_runtime: str | None = None
        self._factored_marker_ids: tuple[int, int, int, int] | None = None
        self.factored_rel_model_dir: Path | None = None
        self._decode_factored_logits = None
        self._factored_device = None

        self._torch = None
        raw_id2label = None
        raw_ner_id2label = None

        if backend == "pytorch":
            import torch
            from transformers import (
                AutoModelForSequenceClassification,
                AutoModelForTokenClassification,
            )

            self._torch = torch
            if not resolved_ner_dir.exists():
                raise FileNotFoundError(
                    f"Model 1 checkpoint not found at {resolved_ner_dir}. "
                    "Please unzip ner_distilbert_smoke_best.zip into models/ner_distilbert_smoke/."
                )

            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.ner_tokenizer = AutoTokenizer.from_pretrained(str(resolved_ner_dir))
            self.ner_model = AutoModelForTokenClassification.from_pretrained(
                str(resolved_ner_dir)
            ).to(self.device)
            self.ner_model.eval()
            raw_ner_id2label = getattr(self.ner_model.config, "id2label", None)

            if self.rel_architecture == "six_class":
                if not resolved_rel_dir.exists() or not (resolved_rel_dir / "config.json").exists():
                    env_val = os.environ.get(REL_MODEL_ENV_VAR, "").strip()
                    hint = f" ({REL_MODEL_ENV_VAR}={env_val!r})" if env_val and rel_model_dir is None else ""
                    raise FileNotFoundError(
                        f"Model 2 checkpoint not found or missing config.json at {resolved_rel_dir}{hint}. "
                        f"Valid presets: {sorted(REL_MODEL_PRESETS)} or a valid checkpoint directory."
                    )

                self.rel_tokenizer = AutoTokenizer.from_pretrained(str(resolved_rel_dir))
                self.rel_model = AutoModelForSequenceClassification.from_pretrained(
                    str(resolved_rel_dir)
                ).to(self.device)
                self.rel_model.eval()
                raw_id2label = getattr(self.rel_model.config, "id2label", None)
        else:
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise RuntimeError(
                    "ONNX Runtime ('onnxruntime') is required when "
                    f"{INFERENCE_BACKEND_ENV_VAR}='onnx'. Automatic fallback to PyTorch is disabled."
                ) from exc

            if not (resolved_ner_dir / "model.onnx").exists() or not (resolved_ner_dir / "config.json").exists():
                raise FileNotFoundError(
                    f"ONNX Model 1 export (model.onnx + config.json) not found at {resolved_ner_dir}. "
                    "Run '.venv/bin/python scripts/export_onnx_models.py' first."
                )

            self.device = "cpu (onnxruntime)"
            self.ner_tokenizer = AutoTokenizer.from_pretrained(str(resolved_ner_dir))

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            sess_opts.inter_op_num_threads = 1
            sess_opts.enable_mem_pattern = True
            sess_opts.enable_cpu_mem_arena = False
            self.ner_ort_session = ort.InferenceSession(
                str(resolved_ner_dir / "model.onnx"),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            ner_config = json.loads((resolved_ner_dir / "config.json").read_text(encoding="utf-8"))
            raw_ner_id2label = ner_config.get("id2label")

            if self.rel_architecture == "six_class":
                if not (resolved_rel_dir / "model.onnx").exists() or not (resolved_rel_dir / "config.json").exists():
                    raise FileNotFoundError(
                        f"ONNX Model 2 export (model.onnx + config.json) not found at {resolved_rel_dir}. "
                        "Run '.venv/bin/python scripts/export_onnx_models.py' first."
                    )
                self.rel_tokenizer = AutoTokenizer.from_pretrained(str(resolved_rel_dir))
                self.rel_ort_session = ort.InferenceSession(
                    str(resolved_rel_dir / "model.onnx"),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                rel_config = json.loads((resolved_rel_dir / "config.json").read_text(encoding="utf-8"))
                raw_id2label = rel_config.get("id2label")

        if self.rel_architecture == "factored":
            resolved_factored_dir = resolve_factored_rel_model_dir(
                backend, factored_rel_model_dir=factored_rel_model_dir
            )
            has_onnx = (resolved_factored_dir / "model.onnx").exists()
            has_pt = (resolved_factored_dir / "factored_model.pt").exists()
            use_factored_onnx = backend == "onnx" and (has_onnx or not has_pt)

            if use_factored_onnx:
                # Production-compatible ONNX Runtime factored Model 2 loader (zero torch imports)
                if (
                    not (resolved_factored_dir / "model.onnx").exists()
                    or not (resolved_factored_dir / "factored_config.json").exists()
                    or not (resolved_factored_dir / "config.json").exists()
                ):
                    raise FileNotFoundError(
                        f"ONNX factored Model 2 export not found or incomplete at "
                        f"{resolved_factored_dir} (expected model.onnx, factored_config.json, and config.json). "
                        "Run '.venv/bin/python scripts/export_factored_relation_onnx.py' first."
                    )
                factored_meta = json.loads(
                    (resolved_factored_dir / "factored_config.json").read_text(encoding="utf-8")
                )
                self._factored_marker_ids = (
                    int(factored_meta["e1_open_id"]),
                    int(factored_meta["e1_close_id"]),
                    int(factored_meta["e2_open_id"]),
                    int(factored_meta["e2_close_id"]),
                )
                self.rel_tokenizer = AutoTokenizer.from_pretrained(str(resolved_factored_dir))
                self.factored_rel_ort_session = ort.InferenceSession(
                    str(resolved_factored_dir / "model.onnx"),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                self.factored_rel_runtime = "onnx"
                self.factored_rel_model_dir = resolved_factored_dir
                self.rel_model_dir = resolved_factored_dir
            else:
                # PyTorch factored Model 2 loader (never imported in ONNX factored mode)
                import torch
                from src.ml.relation_transformer.factored_model import (
                    DistilBertFactoredRelation,
                    decode_factored_logits,
                )

                self._torch = torch
                self._decode_factored_logits = decode_factored_logits
                self._factored_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                if (
                    not resolved_factored_dir.exists()
                    or not (resolved_factored_dir / "factored_config.json").exists()
                    or not (resolved_factored_dir / "factored_model.pt").exists()
                ):
                    raise FileNotFoundError(
                        f"Experimental factored Model 2 checkpoint not found or incomplete at "
                        f"{resolved_factored_dir} (expected factored_config.json and factored_model.pt)."
                    )
                self.factored_rel_model, self.rel_tokenizer = (
                    DistilBertFactoredRelation.from_pretrained(
                        resolved_factored_dir,
                        map_location=str(self._factored_device),
                    )
                )
                self.factored_rel_model.to(self._factored_device)
                self.factored_rel_model.eval()
                self.factored_rel_runtime = "pytorch"
                self.factored_rel_model_dir = resolved_factored_dir
                self.rel_model_dir = resolved_factored_dir

        self.nlp = spacy.load(spacy_model_name)

        if raw_ner_id2label:
            self.ner_id2label: dict[int, str] = {
                int(k): str(v) for k, v in raw_ner_id2label.items()
            }
        else:
            self.ner_id2label = dict(ID2LABEL)

        if raw_id2label:
            self.rel_id2label: dict[int, str] = {
                int(k): str(v) for k, v in raw_id2label.items()
            }
        else:
            self.rel_id2label = dict(REL_ID2LABEL)
        self.no_relation_id: int = next(
            (idx for idx, lbl in self.rel_id2label.items() if lbl == "NO_RELATION"), 0
        )

    def _split_sentences(self, raw_text: str) -> list[dict]:
        doc = self.nlp(raw_text)
        sentences: list[dict] = []
        for idx, sent in enumerate(doc.sents):
            s_text = sent.text.strip()
            if not s_text:
                continue
            start = sent.start_char
            # Adjust for leading whitespace stripped
            lead_ws = len(sent.text) - len(sent.text.lstrip())
            start += lead_ws
            end = start + len(s_text)
            sentences.append(
                {
                    "sentence_index": len(sentences),
                    "text": s_text,
                    "start_char": start,
                    "end_char": end,
                }
            )
        return sentences

    def _sentence_for_offset(self, start_char: int, sentences: list[dict]) -> int:
        for s in sentences:
            if s["start_char"] <= start_char < s["end_char"]:
                return int(s["sentence_index"])
        return max(0, len(sentences) - 1)

    def _predict_ner_probs(self, enc: dict) -> np.ndarray:
        if self.inference_backend == "onnx":
            logits = self.ner_ort_session.run(
                ["logits"],
                {
                    "input_ids": enc["input_ids"].astype(np.int64),
                    "attention_mask": enc["attention_mask"].astype(np.int64),
                },
            )[0][0]
            return _numpy_softmax(logits)

        inputs = {k: v.to(self.device) for k, v in enc.items()}
        with self._torch.no_grad():
            logits = self.ner_model(**inputs).logits[0]
            return self._torch.softmax(logits, dim=-1).cpu().numpy()

    def _predict_ner_spans(
        self,
        raw_text: str,
        spacy_doc: spacy.tokens.Doc | None = None,
    ) -> list[dict]:
        enc = self.ner_tokenizer(
            raw_text,
            return_offsets_mapping=True,
            return_tensors="np" if self.inference_backend == "onnx" else "pt",
            truncation=True,
            max_length=512,
        )
        word_ids = enc.word_ids(batch_index=0)
        offsets = enc.pop("offset_mapping")[0].tolist()
        probs = self._predict_ner_probs(enc)
        pred_ids = np.argmax(probs, axis=-1).tolist()

        # Reconstruct word-level predictions from WordPiece subwords so continuation
        # subwords (same word_id) can never start a separate entity/attribute span.
        words: list[dict] = []
        for idx, (tok_s, tok_e) in enumerate(offsets):
            wid = word_ids[idx]
            if wid is None or (tok_s == 0 and tok_e == 0):
                continue
            p_vec = probs[idx]
            lbl = self.ner_id2label[pred_ids[idx]]
            prob = float(p_vec[pred_ids[idx]])
            if words and words[-1]["word_id"] == wid:
                words[-1]["end_char"] = max(words[-1]["end_char"], tok_e)
                words[-1]["text"] = raw_text[words[-1]["start_char"] : words[-1]["end_char"]]
            else:
                label_probs = {
                    self.ner_id2label[i]: round(float(p_vec[i]), 6)
                    for i in range(len(p_vec))
                }
                words.append(
                    {
                        "word_id": wid,
                        "start_char": tok_s,
                        "end_char": tok_e,
                        "text": raw_text[tok_s:tok_e],
                        "label": lbl,
                        "prob": prob,
                        "raw_label": lbl,
                        "raw_prob": prob,
                        "label_probs": label_probs,
                        "ner_rule_applied": None,
                    }
                )

        if self.enable_ner_r1 or self.enable_ner_r2b or self.enable_ner_r3:
            doc = spacy_doc if spacy_doc is not None else self.nlp(raw_text)
            self._last_ner_rule_diagnostics = apply_probability_gated_ner_rules(
                words,
                doc,
                enable_r1=self.enable_ner_r1,
                enable_r2b=self.enable_ner_r2b,
                enable_r3=self.enable_ner_r3,
            )
        else:
            self._last_ner_rule_diagnostics = []

        spans: list[dict] = []
        cur: dict | None = None

        def flush() -> None:
            nonlocal cur
            if cur is not None:
                s, e = cur["start_char"], cur["end_char"]
                text = raw_text[s:e].strip()
                if text:
                    span_item = {
                        "start_char": s,
                        "end_char": s + len(text),
                        "text": text,
                        "type": cur["type"],
                        "confidence": round(sum(cur["probs"]) / len(cur["probs"]), 4),
                        "raw_label": cur["raw_label"],
                        "raw_confidence": round(sum(cur["raw_probs"]) / len(cur["raw_probs"]), 4),
                        "label_probs": cur["label_probs"],
                    }
                    if cur["ner_rule_applied"]:
                        span_item["ner_rule_applied"] = cur["ner_rule_applied"]
                    spans.append(span_item)
                cur = None

        for w in words:
            lbl = w["label"]
            prob = w["prob"]
            if lbl == "O" or "-" not in lbl:
                flush()
                continue

            prefix, ent_type = lbl.split("-", 1)
            if prefix == "B" or cur is None or cur["type"] != ent_type:
                flush()
                cur = {
                    "start_char": w["start_char"],
                    "end_char": w["end_char"],
                    "type": ent_type,
                    "probs": [prob],
                    "raw_label": w["raw_label"],
                    "raw_probs": [w["raw_prob"]],
                    "label_probs": w["label_probs"],
                    "ner_rule_applied": w["ner_rule_applied"],
                }
            else:
                cur["end_char"] = w["end_char"]
                cur["probs"].append(prob)
                cur["raw_probs"].append(w["raw_prob"])

        flush()
        return spans

    def _attach_attribute(
        self,
        attr_span: dict,
        sent_idx: int,
        entities: list[dict],
        spacy_doc: spacy.tokens.Doc,
    ) -> tuple[str | None, list[str]]:
        """Attach an attribute to an entity in the same sentence without guessing."""
        in_sent: list[tuple[int, str]] = []
        for ent in entities:
            for ev in ent["evidence"]:
                if ev["sentence_index"] == sent_idx:
                    in_sent.append((ev["start_char"], ent["id"]))

        unique_sent_ents = list(dict.fromkeys(eid for _, eid in sorted(in_sent)))
        if len(unique_sent_ents) == 1:
            return unique_sent_ents[0], []
        if len(unique_sent_ents) == 0:
            # No entity in this sentence; check preceding sentence if unambiguous
            prev_ents = [
                ent["id"]
                for ent in entities
                if any(ev["sentence_index"] == sent_idx - 1 for ev in ent["evidence"])
            ]
            if len(prev_ents) == 1:
                return prev_ents[0], []
            return None, prev_ents

        # Multiple entities in the same sentence: try grammatical dependency attachment first.
        dep_owner = self._attach_attribute_by_dependency(
            attr_span, sent_idx, entities, spacy_doc
        )
        if dep_owner is not None:
            return dep_owner, []

        # Fallback: pick nearest preceding entity in the same clause if unambiguous
        attr_s = attr_span["start_char"]
        preceding = [(pos, eid) for pos, eid in in_sent if pos < attr_s]
        if not preceding:
            return None, unique_sent_ents

        # Check if two distinct entities precede the attribute in the same short clause without
        # a clear clause boundary (", each <ent> has" / "where each <ent>").
        nearest_pos, nearest_eid = max(preceding, key=lambda x: x[0])
        clause_text = spacy_doc.text[nearest_pos:attr_s].lower()
        if any(
            cue in clause_text
            for cue in (" has ", " have ", " records ", " includes ", " stores ", " specifies ", " with ")
        ):
            # If another entity is also within 40 chars without a comma/semicolon break, flag ambiguous
            other_close = [
                eid
                for pos, eid in preceding
                if eid != nearest_eid
                and "," not in spacy_doc.text[pos:nearest_pos]
                and ";" not in spacy_doc.text[pos:nearest_pos]
                and (nearest_pos - pos) < 35
            ]
            if other_close:
                cands = list(dict.fromkeys([nearest_eid, *other_close]))
                return None, cands
            return nearest_eid, []

        return None, unique_sent_ents

    def _attach_attribute_by_dependency(
        self,
        attr_span: dict,
        sent_idx: int,
        entities: list[dict],
        spacy_doc: spacy.tokens.Doc,
    ) -> str | None:
        """Resolve unambiguous attribute owner via spaCy dependency relations."""
        ent_tokens: list[tuple[int, int, str]] = []
        for ent in entities:
            for ev in ent["evidence"]:
                if ev["sentence_index"] == sent_idx:
                    ent_tokens.append((ev["start_char"], ev["end_char"], ent["id"]))

        def _entity_for_token(tok: spacy.tokens.Token) -> str | None:
            for s, e, eid in ent_tokens:
                if s <= tok.idx < e:
                    return eid
            return None

        attr_s, attr_e = attr_span["start_char"], attr_span["end_char"]
        attr_toks = [t for t in spacy_doc if attr_s <= t.idx < attr_e]
        if not attr_toks:
            return None

        # Find the head token of the attribute span (usually the last/root noun)
        head_tok = min(
            attr_toks,
            key=lambda t: 0 if t.head not in attr_toks else 1,
        )

        # Walk up noun coordination / apposition / nmod chains inside the attribute phrase
        cur = head_tok
        seen = {cur.i}
        while (
            cur.dep_ in ("conj", "appos", "nmod", "compound")
            and cur.head.pos_ not in ("VERB", "AUX")
            and cur.head.i not in seen
        ):
            cur = cur.head
            seen.add(cur.i)

        # Case 0: Possessive determiner directly modifying the attribute (e.g. "its credit value",
        # "their salaries") when resolved via lightweight coreference.
        poss_eids = list(
            dict.fromkeys(
                eid
                for child in cur.children
                if child.dep_ == "poss"
                if (eid := _entity_for_token(child)) is not None
            )
        )
        if len(poss_eids) == 1:
            return poss_eids[0]

        # Case 1: Noun-phrase prepositional attachment (e.g., "payment with amount", "warehouses, each with a code")
        if cur.dep_ == "pobj" and cur.head.dep_ == "prep":
            prep_tok = cur.head
            prep_head = prep_tok.head
            if prep_head.pos_ == "PRON" and prep_head.text.lower() == "each":
                preceding_ents = [
                    (s, eid)
                    for s, e, eid in ent_tokens
                    if e <= prep_head.idx
                ]
                if preceding_ents:
                    return max(preceding_ents, key=lambda item: item[0])[1]
            if prep_head.pos_ in ("NOUN", "PROPN"):
                owner = _entity_for_token(prep_head)
                if owner is not None:
                    competing_conj = any(
                        (ce := _entity_for_token(conj_tok)) is not None and ce != owner
                        for conj_tok in prep_head.conjuncts
                        if conj_tok.i < prep_tok.i
                    )
                    if not competing_conj:
                        return owner
                    return None

            # Case 1b: spaCy often attaches a post-nominal "with <attrs>" PP to the verb
            # (e.g., "Each department offers multiple courses with a unique course code, title, and credits.").
            # Resolve to the preceding direct object entity only when grammatically and semantically unambiguous.
            if prep_head.pos_ in ("VERB", "AUX") and prep_tok.text.lower() == "with":
                dobj_toks = [
                    child
                    for child in prep_head.children
                    if child.dep_ in ("dobj", "attr") and child.i < prep_tok.i
                ]
                if len(dobj_toks) == 1:
                    dobj_tok = dobj_toks[0]
                    between = spacy_doc.text[dobj_tok.idx : prep_tok.idx]
                    dobj_eid = _entity_for_token(dobj_tok)
                    competing_obj = dobj_eid is not None and any(
                        (ce := _entity_for_token(conj_tok)) is not None and ce != dobj_eid
                        for conj_tok in dobj_tok.conjuncts
                        if conj_tok.i < prep_tok.i
                    )
                    if (
                        dobj_eid is not None
                        and not competing_obj
                        and "," not in between
                        and ";" not in between
                    ):
                        subj_eids = list(
                            dict.fromkeys(
                                eid
                                for child in prep_head.children
                                if child.dep_ in ("nsubj", "nsubjpass")
                                if (eid := _entity_for_token(child)) is not None
                            )
                        )
                        if not subj_eids:
                            return dobj_eid

                        ent_canon = {e["id"]: e["canonical_hint"] for e in entities}
                        dobj_canon = ent_canon.get(dobj_eid, "")
                        subj_canons = {ent_canon.get(eid, "") for eid in subj_eids} - {""}
                        phrase_tokens = {
                            t.lemma_.lower()
                            for t in cur.subtree
                            if t.pos_ in ("NOUN", "PROPN", "ADJ")
                        } | {
                            t.text.lower()
                            for t in cur.subtree
                            if t.pos_ in ("NOUN", "PROPN", "ADJ")
                        }

                        def _matches_canon(canon: str) -> bool:
                            parts = {p for p in canon.split("_") if p}
                            return bool(parts and parts.issubset(phrase_tokens))

                        matches_subj = any(_matches_canon(sc) for sc in subj_canons)
                        matches_dobj = _matches_canon(dobj_canon)
                        dobj_with_attr_verbs = {
                            "offer",
                            "provide",
                            "create",
                            "contain",
                            "include",
                            "produce",
                            "issue",
                            "publish",
                            "store",
                            "record",
                            "manage",
                            "maintain",
                            "define",
                            "specify",
                            "have",
                            "hold",
                        }
                        if not matches_subj and (
                            matches_dobj or prep_head.lemma_.lower() in dobj_with_attr_verbs
                        ):
                            return dobj_eid

        # Case 2: Direct object / attribute of a verb (or coordinated verb conjunct),
        # e.g., "Each ride is assigned to one driver and records a pickup location, dropoff location, and fare."
        verb = None
        if cur.dep_ in ("dobj", "attr", "oprd", "conj") and cur.head.pos_ in ("VERB", "AUX"):
            verb = cur.head

        if verb is not None:
            v_cur = verb
            v_seen = {v_cur.i}
            while True:
                subjs = [
                    child
                    for child in v_cur.children
                    if child.dep_ in ("nsubj", "nsubjpass")
                ]
                subj_eids = list(
                    dict.fromkeys(
                        eid
                        for s_tok in subjs
                        if (eid := _entity_for_token(s_tok)) is not None
                    )
                )
                if len(subj_eids) == 1:
                    return subj_eids[0]
                if len(subj_eids) > 1:
                    return None
                if v_cur.dep_ == "conj" and v_cur.head.pos_ in ("VERB", "AUX") and v_cur.head.i not in v_seen:
                    v_cur = v_cur.head
                    v_seen.add(v_cur.i)
                else:
                    break

        return None

    def _predict_rel_probs(self, marked_text: str) -> np.ndarray:
        enc = self.rel_tokenizer(
            marked_text,
            return_tensors="np" if self.inference_backend == "onnx" else "pt",
            truncation=True,
            max_length=256,
        )
        if self.inference_backend == "onnx":
            logits = self.rel_ort_session.run(
                ["logits"],
                {
                    "input_ids": enc["input_ids"].astype(np.int64),
                    "attention_mask": enc["attention_mask"].astype(np.int64),
                },
            )[0][0]
            return _numpy_softmax(logits)

        inputs = {k: v.to(self.device) for k, v in enc.items()}
        with self._torch.no_grad():
            logits = self.rel_model(**inputs).logits[0]
            return self._torch.softmax(logits, dim=-1).cpu().numpy()

    def _score_marked_sentence_factored(self, marked_text: str) -> dict:
        """Run factored Model 2 (ONNX Runtime or PyTorch) on a marked sentence, retaining all three head distributions."""
        if self.factored_rel_ort_session is not None:
            enc = self.rel_tokenizer(
                marked_text,
                return_tensors="np",
                truncation=True,
                max_length=256,
            )
            input_ids = enc["input_ids"].astype(np.int64)
            attention_mask = enc["attention_mask"].astype(np.int64)
            assert self._factored_marker_ids is not None
            e1_open, e1_close, e2_open, e2_close = self._factored_marker_ids
            validate_factored_marker_spans_np(
                input_ids,
                attention_mask,
                e1_open_id=e1_open,
                e1_close_id=e1_close,
                e2_open_id=e2_open,
                e2_close_id=e2_close,
            )
            exist_logits, dir_12_logits, dir_21_logits = self.factored_rel_ort_session.run(
                ["exist_logits", "dir_12_logits", "dir_21_logits"],
                {"input_ids": input_ids, "attention_mask": attention_mask},
            )
            decoded = decode_factored_logits_np(
                exist_logits,
                dir_12_logits,
                dir_21_logits,
                exist_threshold=self.factored_exist_threshold,
                dir_threshold=self.factored_dir_threshold,
            )
            if not decoded:
                raise ValueError("Factored Model 2 (ONNX) returned an empty prediction batch.")
            return validate_factored_observation(decoded[0])

        if self.factored_rel_model is None or self._decode_factored_logits is None:
            raise RuntimeError("Factored Model 2 is not initialized on this pipeline instance.")
        enc = self.rel_tokenizer(
            marked_text,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        )
        inputs = {k: v.to(self._factored_device) for k, v in enc.items()}
        with self._torch.no_grad():
            out = self.factored_rel_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
        decoded = self._decode_factored_logits(
            out.exist_logits,
            out.dir_12_logits,
            out.dir_21_logits,
            exist_threshold=self.factored_exist_threshold,
            dir_threshold=self.factored_dir_threshold,
        )
        if not decoded:
            raise ValueError("Factored Model 2 returned an empty prediction batch.")
        return validate_factored_observation(decoded[0])

    def _score_marked_sentence(self, marked_text: str) -> tuple[str, float, float]:
        """Run Model 2 on a marked sentence and return (label, confidence, existence_confidence)."""
        if self.rel_architecture == "factored":
            pred = self._score_marked_sentence_factored(marked_text)
            agg = aggregate_directional_observations(
                [pred],
                exist_threshold=self.factored_exist_threshold,
                dir_threshold=self.factored_dir_threshold,
                uncertain_exist_band=self.factored_uncertain_exist_band,
            )
            return agg["cardinality"], agg["cardinality_confidence"], agg["existence_confidence"]

        probs = self._predict_rel_probs(marked_text)
        pred_id = int(np.argmax(probs))
        pred_lbl = self.rel_id2label[pred_id]
        pred_conf = round(float(probs[pred_id]), 4)
        exist_conf = round(1.0 - float(probs[self.no_relation_id]), 4)
        return pred_lbl, pred_conf, exist_conf

    def _predict_pair_multi_mention(
        self,
        sentence: dict,
        clauses: list[dict],
        spacy_doc: spacy.tokens.Doc,
        raw_text: str,
        mentions_a: list[dict],
        mentions_b: list[dict],
        id_a: str,
        *,
        return_candidates: bool = False,
        uncertain_exist_log: list[dict] | None = None,
    ) -> tuple:
        """Evaluate same-clause mention pairs and reconcile conservatively.

        Returns (cardinality, confidence, existence, best_e1, best_e2) and, when
        ``return_candidates`` is True, the per-clause predictions as a 6th item so
        callers can choose a grammatically grounded predicate. In factored mode,
        ``clause_preds`` also carries reoriented factored observations and an
        attached sentence-level lattice/factored summary.
        """
        candidate_pairs: list[tuple[object, dict, dict, dict | None]] = []
        seen_span_pairs: set[tuple[int, int]] = set()
        seen_dep_keys: set[tuple] = set()

        for cl in clauses:
            in_cl_a = [
                m
                for m in mentions_a
                if cl["start_char"] <= m["start_char"] and m["end_char"] <= cl["end_char"]
            ]
            in_cl_b = [
                m
                for m in mentions_b
                if cl["start_char"] <= m["start_char"] and m["end_char"] <= cl["end_char"]
            ]
            if not in_cl_a or not in_cl_b:
                continue
            ma0 = min(in_cl_a, key=lambda m: m["start_char"])
            mb0 = min(in_cl_b, key=lambda m: m["start_char"])
            if are_syntactically_unrelated_pair(ma0, mb0, spacy_doc):
                continue
            span_key = (min(ma0["start_char"], mb0["start_char"]), max(ma0["start_char"], mb0["start_char"]))
            if span_key not in seen_span_pairs:
                seen_span_pairs.add(span_key)
                candidate_pairs.append((cl["clause_index"], ma0, mb0, cl))

        # Bridge parenthetical/relative/subordinate clauses separated by commas
        for ma in sorted(mentions_a, key=lambda m: m["start_char"]):
            for mb in sorted(mentions_b, key=lambda m: m["start_char"]):
                if are_syntactically_unrelated_pair(ma, mb, spacy_doc):
                    continue
                dep_key = _dependency_clause_key(ma, mb, spacy_doc, raw_text)
                if dep_key is not None and dep_key not in seen_dep_keys:
                    seen_dep_keys.add(dep_key)
                    span_key = (min(ma["start_char"], mb["start_char"]), max(ma["start_char"], mb["start_char"]))
                    if span_key not in seen_span_pairs:
                        seen_span_pairs.add(span_key)
                        candidate_pairs.append((dep_key, ma, mb, None))

        # Use isolated clause text when a pair appears in only a single surface clause of a
        # multi-clause sentence (prevents adjacent clauses from biasing chained pairs to N:1);
        # preserve full-sentence text when a pair spans multiple clauses (reciprocal M:N).
        use_isolated_clause = (
            len(candidate_pairs) == 1
            and len(clauses) > 1
            and candidate_pairs[0][3] is not None
        )

        sent_ev = {
            "text": sentence["text"],
            "start_char": sentence["start_char"],
            "end_char": sentence["end_char"],
            "sentence_index": sentence["sentence_index"],
        }
        id_b = mentions_b[0]["entity_id"] if mentions_b else None

        clause_preds: list[dict] = []
        oriented_factored_obs: list[dict] = []
        for clause_key, ma, mb, cl_obj in candidate_pairs:
            if ma["start_char"] < mb["start_char"]:
                c_e1, c_e2, orientation = ma, mb, "forward"
            else:
                c_e1, c_e2, orientation = mb, ma, "reverse"

            if use_isolated_clause and cl_obj is not None:
                marked = format_marked_sentence(
                    sentence_text=cl_obj["text"],
                    sentence_start_char=cl_obj["start_char"],
                    e1_span=c_e1,
                    e2_span=c_e2,
                )
            else:
                marked = format_marked_sentence(
                    sentence_text=sentence["text"],
                    sentence_start_char=sentence["start_char"],
                    e1_span=c_e1,
                    e2_span=c_e2,
                )

            if self.rel_architecture == "factored":
                f_pred = self._score_marked_sentence_factored(marked)
                raw_obs = {
                    **f_pred,
                    "source_entity_id": c_e1["entity_id"],
                    "target_entity_id": c_e2["entity_id"],
                    "clause_index": clause_key,
                    "clause_text": cl_obj["text"] if cl_obj is not None else None,
                    "evidence": sent_ev,
                    "coreference_used": bool(
                        c_e1.get("coreference_role") or c_e2.get("coreference_role")
                    ),
                    "coreference_expressions": [
                        expr
                        for expr in (
                            c_e1.get("coreference_expression"),
                            c_e2.get("coreference_expression"),
                        )
                        if expr
                    ],
                }
                oriented_obs = reorient_factored_observation(
                    raw_obs, canon_src=id_a, canon_tgt=id_b
                )
                single_agg = aggregate_directional_observations(
                    [oriented_obs],
                    canon_src=id_a,
                    canon_tgt=id_b,
                    exist_threshold=self.factored_exist_threshold,
                    dir_threshold=self.factored_dir_threshold,
                    uncertain_exist_band=self.factored_uncertain_exist_band,
                )
                oriented_factored_obs.append(oriented_obs)
                clause_preds.append(
                    {
                        "clause_index": clause_key,
                        "oriented_label": single_agg["cardinality"],
                        "confidence": single_agg["cardinality_confidence"],
                        "existence_confidence": single_agg["existence_confidence"],
                        "e1": c_e1,
                        "e2": c_e2,
                        "factored_obs": oriented_obs,
                    }
                )
            else:
                raw_lbl, raw_conf, exist_conf = self._score_marked_sentence(marked)
                oriented_lbl = (
                    raw_lbl if orientation == "forward" else _flip_cardinality(raw_lbl)
                )
                clause_preds.append(
                    {
                        "clause_index": clause_key,
                        "oriented_label": oriented_lbl,
                        "confidence": raw_conf,
                        "existence_confidence": exist_conf,
                        "e1": c_e1,
                        "e2": c_e2,
                    }
                )

        if self.rel_architecture == "factored":
            if self.use_factored_lattice:
                agg = aggregate_directional_observations(
                    oriented_factored_obs,
                    canon_src=id_a,
                    canon_tgt=id_b,
                    exist_threshold=self.factored_exist_threshold,
                    dir_threshold=self.factored_dir_threshold,
                    uncertain_exist_band=self.factored_uncertain_exist_band,
                )
                card = agg["cardinality"]
                conf = agg["cardinality_confidence"]
                exist = agg["existence_confidence"]
                if card == "NO_RELATION" and agg["existence_uncertain"] and uncertain_exist_log is not None:
                    uncertain_exist_log.append(
                        {
                            "source_entity_id": id_a,
                            "target_entity_id": id_b,
                            "sentence_index": sentence["sentence_index"],
                            "decision": "NO_RELATION",
                            "existence_confidence": exist,
                            "observations": agg["observations"],
                            "evidence": sent_ev,
                            "origin": "sentence_pair",
                        }
                    )
                for cp in clause_preds:
                    cp["_sentence_lattice"] = agg
            else:
                card, conf, exist = _reconcile_clause_predictions(
                    clause_preds, self.factored_dir_threshold
                )
                low_b, high_b = self.factored_uncertain_exist_band
                if (
                    card == "NO_RELATION"
                    and uncertain_exist_log is not None
                    and any(
                        low_b <= float(o["exist_probs"]["YES"]) <= high_b
                        for o in oriented_factored_obs
                    )
                ):
                    uncertain_exist_log.append(
                        {
                            "source_entity_id": id_a,
                            "target_entity_id": id_b,
                            "sentence_index": sentence["sentence_index"],
                            "decision": "NO_RELATION",
                            "existence_confidence": exist,
                            "observations": oriented_factored_obs,
                            "evidence": sent_ev,
                            "origin": "sentence_pair",
                        }
                    )
            active_preds = (
                [p for p in clause_preds if p["oriented_label"] != "NO_RELATION"]
                if card != "NO_RELATION"
                else clause_preds
            ) or clause_preds
            best_pred = max(active_preds, key=lambda p: p["confidence"]) if active_preds else None
        else:
            card, conf, exist = _reconcile_clause_predictions(
                clause_preds, self.rel_confidence_threshold
            )
            best_pred = max(clause_preds, key=lambda p: p["confidence"]) if clause_preds else None

        result = (
            card,
            conf,
            exist,
            best_pred["e1"] if best_pred else None,
            best_pred["e2"] if best_pred else None,
        )
        if return_candidates:
            return (*result, clause_preds)
        return result

    def predict_extracted_facts(
        self,
        raw_text: str,
        *,
        use_multi_mention_relations: bool | None = None,
    ) -> dict:
        """Run Model 1 + Model 2 on raw_text and return ExtractedFacts."""
        raw_text = raw_text.strip()
        if not raw_text:
            raise ValueError("Input paragraph cannot be empty.")

        sentences = self._split_sentences(raw_text)
        spacy_doc = self.nlp(raw_text)
        spans = self._predict_ner_spans(raw_text, spacy_doc=spacy_doc)
        spans, _, _ = refine_ner_spans(
            raw_text,
            spans,
            spacy_doc,
            sentences,
            sentence_for_offset=self._sentence_for_offset,
            normalize_fn=normalize_table_name,
        )

        # Group entity spans by canonical normalized name
        ent_groups: dict[str, list[dict]] = {}
        attr_spans: list[dict] = []
        for sp in spans:
            si = sp.get("sentence_index", self._sentence_for_offset(sp["start_char"], sentences))
            sp["sentence_index"] = si
            if sp["type"] == "ENTITY":
                if is_pronominal_entity_span(sp, spacy_doc):
                    continue
                canon = sp.get("canonical_override") or normalize_table_name(sp["text"])
                ent_groups.setdefault(canon, []).append(sp)
            else:
                attr_spans.append(sp)

        entities: list[dict] = []
        for idx, (canon, group) in enumerate(ent_groups.items(), 1):
            mean_conf = round(sum(g["confidence"] for g in group) / len(group), 4)
            entities.append(
                {
                    "id": f"ent_{idx}",
                    "raw_name": group[0]["text"],
                    "canonical_hint": canon,
                    "confidence": mean_conf,
                    "evidence": [
                        {
                            "text": g["text"],
                            "start_char": g["start_char"],
                            "end_char": g["end_char"],
                            "sentence_index": g["sentence_index"],
                        }
                        for g in group
                    ],
                }
            )

        # Lightweight cross-sentence coreference (P1.4): attach unambiguous
        # pronominal mentions to their canonical entity's evidence list.
        ent_by_id = {e["id"]: e for e in entities}
        for cm in resolve_lightweight_coreferences(raw_text, sentences, entities, spacy_doc):
            target_ent = ent_by_id.get(cm.entity_id)
            if target_ent is not None:
                target_ent["evidence"].append(
                    {
                        "text": cm.text,
                        "start_char": cm.start_char,
                        "end_char": cm.end_char,
                        "sentence_index": cm.sentence_index,
                        "coreference_role": cm.role,
                        "coreference_expression": cm.expression,
                    }
                )

        attributes: list[dict] = []
        ambiguities: list[dict] = []
        amb_counter = 0

        for idx, sp in enumerate(attr_spans, 1):
            attr_id = f"attr_{idx}"
            owner_id, cands = self._attach_attribute(
                sp, sp["sentence_index"], entities, spacy_doc
            )
            attributes.append(
                {
                    "id": attr_id,
                    "raw_name": sp["text"],
                    "entity_id": owner_id,
                    "candidate_entity_ids": cands,
                    "is_identifier_hint": _is_identifier_context(
                        raw_text, sp["start_char"], sp["text"]
                    ),
                    "confidence": sp["confidence"],
                    "evidence": {
                        "text": sp["text"],
                        "start_char": sp["start_char"],
                        "end_char": sp["end_char"],
                        "sentence_index": sp["sentence_index"],
                    },
                }
            )
            if owner_id is None:
                amb_counter += 1
                ambiguities.append(
                    {
                        "id": f"amb_{amb_counter}",
                        "type": "UNATTACHED_ATTRIBUTE",
                        "target_ir_id": attr_id,
                        "message": (
                            f"Could not deterministically assign '{sp['text']}' to a single entity."
                        ),
                        "evidence": {
                            "text": sp["text"],
                            "start_char": sp["start_char"],
                            "end_char": sp["end_char"],
                            "sentence_index": sp["sentence_index"],
                        },
                    }
                )

        # Model 2: within-sentence entity pairs
        multi_mention = (
            self.use_multi_mention_relations
            if use_multi_mention_relations is None
            else use_multi_mention_relations
        )
        is_factored = self.rel_architecture == "factored"
        active_factored_lattice = is_factored and self.use_factored_lattice
        uncertain_exist_log: list[dict] = []

        relationships: list[dict] = []
        rel_counter = 0
        for s in sentences:
            si = s["sentence_index"]
            for seg in split_top_level_semicolon_clauses(s):
                seg_start = seg["start_char"]
                seg_end = seg["end_char"]
                mentions: dict[str, dict] = {}
                all_in_sent: dict[str, list[dict]] = {}
                for ent in entities:
                    for ev in ent["evidence"]:
                        if (
                            ev["sentence_index"] == si
                            and ev.get("coreference_role") != "possessive"
                            and ev["start_char"] >= seg_start
                            and ev["end_char"] <= seg_end
                        ):
                            all_in_sent.setdefault(ent["id"], []).append(
                                {**ev, "entity_id": ent["id"]}
                            )
                            if ent["id"] not in mentions or ev["start_char"] < mentions[ent["id"]]["start_char"]:
                                mentions[ent["id"]] = {**ev, "entity_id": ent["id"]}

                ordered = sorted(mentions.values(), key=lambda m: m["start_char"])
                clauses = _split_sentence_clauses(seg["text"], seg_start) if multi_mention else []
                for i in range(len(ordered)):
                    for j in range(i + 1, len(ordered)):
                        e1, e2 = ordered[i], ordered[j]
                        extra_rel_fields: dict = {}
                        if multi_mention:
                            cardinality, pred_conf, exist_conf, span_e1, span_e2, cand_preds = (
                                self._predict_pair_multi_mention(
                                    seg,
                                    clauses,
                                    spacy_doc,
                                    raw_text,
                                    all_in_sent[e1["entity_id"]],
                                    all_in_sent[e2["entity_id"]],
                                    e1["entity_id"],
                                    return_candidates=True,
                                    uncertain_exist_log=uncertain_exist_log if is_factored else None,
                                )
                            )
                            if cardinality == "NO_RELATION":
                                continue
                            label_e1 = span_e1 or e1
                            label_e2 = span_e2 or e2
                            span_candidates = [
                                (p["e1"], p["e2"], p["confidence"]) for p in cand_preds
                            ] or [(label_e1, label_e2, pred_conf)]
                            if is_factored and cand_preds:
                                if active_factored_lattice and "_sentence_lattice" in cand_preds[0]:
                                    lat = cand_preds[0]["_sentence_lattice"]
                                    extra_rel_fields["directional_lattice"] = lat
                                    if lat.get("has_conflict"):
                                        extra_rel_fields["lattice_conflict"] = lat["conflicts"]
                                    if lat.get("existence_uncertain"):
                                        extra_rel_fields["existence_uncertain"] = True
                                else:
                                    active_cps = [
                                        p for p in cand_preds if p.get("oriented_label") != "NO_RELATION"
                                    ] or cand_preds
                                    best_cp = max(active_cps, key=lambda p: p["confidence"])
                                    if "factored_obs" in best_cp:
                                        extra_rel_fields["factored_prediction"] = best_cp["factored_obs"]
                                        low_b, high_b = self.factored_uncertain_exist_band
                                        if low_b <= float(best_cp["factored_obs"]["exist_probs"]["YES"]) <= high_b:
                                            extra_rel_fields["existence_uncertain"] = True
                        else:
                            marked = format_marked_sentence(
                                sentence_text=seg["text"],
                                sentence_start_char=seg_start,
                                e1_span=e1,
                                e2_span=e2,
                            )
                            if is_factored:
                                sent_ev = {
                                    "text": seg["text"],
                                    "start_char": seg_start,
                                    "end_char": seg_end,
                                    "sentence_index": si,
                                }
                                f_pred = self._score_marked_sentence_factored(marked)
                                obs = {
                                    **f_pred,
                                    "source_entity_id": e1["entity_id"],
                                    "target_entity_id": e2["entity_id"],
                                    "evidence": sent_ev,
                                    "clause_index": 0,
                                    "coreference_used": bool(
                                        e1.get("coreference_role") or e2.get("coreference_role")
                                    ),
                                }
                                agg = aggregate_directional_observations(
                                    [obs],
                                    canon_src=e1["entity_id"],
                                    canon_tgt=e2["entity_id"],
                                    exist_threshold=self.factored_exist_threshold,
                                    dir_threshold=self.factored_dir_threshold,
                                    uncertain_exist_band=self.factored_uncertain_exist_band,
                                )
                                if agg["cardinality"] == "NO_RELATION":
                                    if agg["existence_uncertain"]:
                                        uncertain_exist_log.append(
                                            {
                                                "source_entity_id": e1["entity_id"],
                                                "target_entity_id": e2["entity_id"],
                                                "sentence_index": si,
                                                "decision": "NO_RELATION",
                                                "existence_confidence": agg["existence_confidence"],
                                                "observations": agg["observations"],
                                                "evidence": sent_ev,
                                                "origin": "sentence_pair",
                                            }
                                        )
                                    continue
                                cardinality = agg["cardinality"]
                                pred_conf = agg["cardinality_confidence"]
                                exist_conf = agg["existence_confidence"]
                                if active_factored_lattice:
                                    extra_rel_fields["directional_lattice"] = agg
                                    if agg["has_conflict"]:
                                        extra_rel_fields["lattice_conflict"] = agg["conflicts"]
                                else:
                                    extra_rel_fields["factored_prediction"] = obs
                                if agg["existence_uncertain"]:
                                    extra_rel_fields["existence_uncertain"] = True
                            else:
                                pred_lbl, pred_conf, exist_conf = self._score_marked_sentence(marked)
                                if pred_lbl == "NO_RELATION":
                                    continue
                                cardinality = _apply_relation_threshold(
                                    pred_lbl, pred_conf, self.rel_confidence_threshold
                                )
                            label_e1, label_e2 = e1, e2
                            span_candidates = [(e1, e2, pred_conf)]

                        oriented = choose_oriented_predicate(
                            spacy_doc,
                            raw_text,
                            source_entity_id=e1["entity_id"],
                            span_candidates=span_candidates,
                        )
                        # Raw textual slice between the strongest mention pair, retained only
                        # for the meta-requirement filter ("wants to", "should allow").
                        raw_between = re.sub(
                            r"\s+",
                            " ",
                            raw_text[label_e1["end_char"] : label_e2["start_char"]].strip(),
                        )

                        rel_counter += 1
                        relationships.append(
                            {
                                "id": f"rel_{rel_counter}",
                                "source_entity_id": e1["entity_id"],
                                "target_entity_id": e2["entity_id"],
                                "predicate_text": oriented.forward,
                                "inverse_predicate_text": oriented.inverse,
                                "predicate_orientation": oriented.orientation,
                                "_raw_between_text": raw_between,
                                "cardinality": cardinality,
                                "cardinality_confidence": pred_conf,
                                "existence_confidence": exist_conf,
                                "evidence": {
                                    "text": seg["text"],
                                    "start_char": seg_start,
                                    "end_char": seg_end,
                                    "sentence_index": si,
                                },
                                **extra_rel_fields,
                            }
                        )

        relationships = filter_and_augment_relationships(
            raw_text,
            sentences,
            entities,
            relationships,
            spacy_doc,
            score_marked_fn=self._score_marked_sentence,
            threshold=(
                self.factored_dir_threshold if is_factored else self.rel_confidence_threshold
            ),
            augment_coordinated=multi_mention,
            score_factored_fn=self._score_marked_sentence_factored if is_factored else None,
            use_factored_lattice=active_factored_lattice,
            factored_exist_threshold=self.factored_exist_threshold,
            factored_dir_threshold=self.factored_dir_threshold,
            factored_uncertain_exist_band=self.factored_uncertain_exist_band,
            uncertain_exist_log=uncertain_exist_log if is_factored else None,
        )
        relationships = reconcile_entity_pair_relationships(
            relationships,
            use_factored_lattice=active_factored_lattice,
            exist_threshold=self.factored_exist_threshold,
            dir_threshold=self.factored_dir_threshold,
            uncertain_exist_band=self.factored_uncertain_exist_band,
            cardinality_policy=self.cardinality_policy,
        )
        for idx, rel in enumerate(relationships, start=1):
            rel.pop("_raw_between_text", None)
            rel["id"] = f"rel_{idx}"

        facts: dict = {
            "schema_version": "1.0.0",
            "input": {"raw_text": raw_text, "sentences": sentences},
            "entities": entities,
            "attributes": attributes,
            "relationships": relationships,
            "ambiguities": ambiguities,
        }
        if is_factored:
            facts["factored_diagnostics"] = {
                "rel_architecture": self.rel_architecture,
                "factored_rel_model_dir": str(self.factored_rel_model_dir),
                "use_factored_lattice": self.use_factored_lattice,
                "cardinality_policy": self.cardinality_policy,
                "exist_threshold": self.factored_exist_threshold,
                "dir_threshold": self.factored_dir_threshold,
                "uncertain_exist_band": list(self.factored_uncertain_exist_band),
                "uncertain_existence": uncertain_exist_log,
                "lattice_conflicts": [
                    {
                        "relationship_id": r["id"],
                        "source_entity_id": r["source_entity_id"],
                        "target_entity_id": r["target_entity_id"],
                        "predicate_text": r.get("predicate_text", ""),
                        "conflicts": r["lattice_conflict"],
                    }
                    for r in relationships
                    if r.get("lattice_conflict")
                ],
            }
        return facts

    def run(
        self,
        raw_text: str,
        *,
        use_multi_mention_relations: bool | None = None,
    ) -> dict:
        """Run full pipeline and return ExtractedFacts, RelationalSchema, SQL, and Mermaid."""
        facts = self.predict_extracted_facts(
            raw_text, use_multi_mention_relations=use_multi_mention_relations
        )
        schema = generate_relational_schema(facts)
        sql_ddl = to_sql_ddl(schema)
        mermaid_erd = to_mermaid_erd(schema)
        conceptual_mermaid_erd = to_conceptual_mermaid_erd(schema)
        return {
            "extracted_facts": facts,
            "relational_schema": schema,
            "sql_ddl": sql_ddl,
            "mermaid_erd": mermaid_erd,
            "conceptual_mermaid_erd": conceptual_mermaid_erd,
        }
