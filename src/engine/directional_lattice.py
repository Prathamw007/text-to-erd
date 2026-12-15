"""Conservative Directional Multiplicity Lattice Aggregator (P2.3).

Aggregates factored Model 2 predictions `(exist, dir_12, dir_21)` across clauses
and sentences strictly within the same canonical entity pair and P1.1/P1.2
predicate cluster.

Lattice over directional bounds `{UNKNOWN, ONE, MANY, CONFLICT}`:
  - UNKNOWN ⊔ X       = X          (absence of constraint, not counter-evidence)
  - ONE     ⊔ ONE     = ONE
  - MANY    ⊔ MANY    = MANY
  - ONE     ⊔ MANY    = CONFLICT   (never silently becomes M:N)
  - CONFLICT ⊔ X      = CONFLICT

Conservative schema mapping:
  - If no observation has `exist == "YES"`, maps to `NO_RELATION` (directional
    bounds alone can never fabricate a relationship).
  - If either `dir_12` or `dir_21` is `CONFLICT`, maps to `UNKNOWN` while
    retaining full conflict metadata for diagnostics.
  - Only when both `dir_12` and `dir_21` are resolved in `{ONE, MANY}` does it
    emit a concrete cardinality (`1:1`, `1:N`, `N:1`, `M:N`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

EXIST_VALUES: tuple[str, ...] = ("NO", "YES")
DIR_VALUES: tuple[str, ...] = ("ONE", "MANY", "UNKNOWN")
LATTICE_STATES: tuple[str, ...] = ("UNKNOWN", "ONE", "MANY", "CONFLICT")
VALID_CARDINALITY_POLICIES: tuple[str, ...] = ("strict", "closed_world_many")
DEFAULT_STRICT_CARDINALITY_POLICY: str = "strict"
DEFAULT_CARDINALITY_POLICY: str = "closed_world_many"

DEFAULT_FACTORED_EXIST_THRESHOLD: float = 0.50
DEFAULT_FACTORED_DIR_THRESHOLD: float = 0.55
DEFAULT_UNCERTAIN_EXIST_BAND: tuple[float, float] = (0.15, 0.85)


def _validate_prob_dist(
    probs: Any,
    expected_keys: tuple[str, ...],
    field_name: str,
) -> dict[str, float]:
    """Validate that a head probability distribution dict is well-formed and finite."""
    if not isinstance(probs, dict):
        raise ValueError(f"Malformed factored prediction: {field_name} must be a dict.")
    validated: dict[str, float] = {}
    for key in expected_keys:
        if key not in probs:
            raise ValueError(
                f"Malformed factored prediction: {field_name} missing key {key!r}."
            )
        raw_val = probs[key]
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise ValueError(
                f"Malformed factored prediction: {field_name}[{key!r}] must be numeric, got {raw_val!r}."
            )
        val = float(raw_val)
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError(
                f"Malformed factored prediction: {field_name}[{key!r}]={val} outside [0.0, 1.0]."
            )
        validated[key] = val
    return validated


def validate_factored_observation(obs: Any) -> dict[str, Any]:
    """Validate a factored relation observation dict and return a normalized copy.

    Raises ValueError if required keys, labels, or head probability distributions
    are missing or malformed.
    """
    if not isinstance(obs, dict):
        raise ValueError(f"Malformed factored observation: expected dict, got {type(obs).__name__}.")

    exist = obs.get("exist")
    if exist not in EXIST_VALUES:
        raise ValueError(f"Malformed factored observation: invalid exist={exist!r}.")

    exist_probs = _validate_prob_dist(obs.get("exist_probs"), EXIST_VALUES, "exist_probs")
    dir_12_probs = _validate_prob_dist(obs.get("dir_12_probs"), DIR_VALUES, "dir_12_probs")
    dir_21_probs = _validate_prob_dist(obs.get("dir_21_probs"), DIR_VALUES, "dir_21_probs")

    dir_12 = obs.get("dir_12")
    if dir_12 not in DIR_VALUES:
        raise ValueError(f"Malformed factored observation: invalid dir_12={dir_12!r}.")
    dir_21 = obs.get("dir_21")
    if dir_21 not in DIR_VALUES:
        raise ValueError(f"Malformed factored observation: invalid dir_21={dir_21!r}.")

    dir_12_raw = obs.get("dir_12_raw", dir_12)
    if dir_12_raw not in DIR_VALUES:
        raise ValueError(f"Malformed factored observation: invalid dir_12_raw={dir_12_raw!r}.")
    dir_21_raw = obs.get("dir_21_raw", dir_21)
    if dir_21_raw not in DIR_VALUES:
        raise ValueError(f"Malformed factored observation: invalid dir_21_raw={dir_21_raw!r}.")

    normalized = dict(obs)
    normalized["exist"] = exist
    normalized["exist_probs"] = exist_probs
    normalized["dir_12"] = dir_12
    normalized["dir_12_raw"] = dir_12_raw
    normalized["dir_12_probs"] = dir_12_probs
    normalized["dir_21"] = dir_21
    normalized["dir_21_raw"] = dir_21_raw
    normalized["dir_21_probs"] = dir_21_probs
    return normalized


def reorient_factored_observation(
    obs: dict[str, Any],
    *,
    canon_src: str,
    canon_tgt: str,
) -> dict[str, Any]:
    """Reorient a factored observation to canonical `(canon_src, canon_tgt)` order.

    When the observation's `(source_entity_id, target_entity_id)` matches
    `(canon_tgt, canon_src)`, swaps `dir_12 ↔ dir_21`, `dir_12_raw ↔ dir_21_raw`,
    and `dir_12_probs ↔ dir_21_probs`.
    """
    norm = validate_factored_observation(obs)
    obs_src = norm.get("source_entity_id")
    obs_tgt = norm.get("target_entity_id")

    if obs_src is None or obs_tgt is None:
        raise ValueError(
            "Factored observation must include 'source_entity_id' and 'target_entity_id' for reorientation."
        )

    if (obs_src, obs_tgt) == (canon_src, canon_tgt):
        return {**norm, "reoriented": bool(norm.get("reoriented", False))}

    if (obs_src, obs_tgt) == (canon_tgt, canon_src):
        return {
            **norm,
            "source_entity_id": canon_src,
            "target_entity_id": canon_tgt,
            "dir_12": norm["dir_21"],
            "dir_12_raw": norm["dir_21_raw"],
            "dir_12_probs": dict(norm["dir_21_probs"]),
            "dir_21": norm["dir_12"],
            "dir_21_raw": norm["dir_12_raw"],
            "dir_21_probs": dict(norm["dir_12_probs"]),
            "reoriented": True,
        }

    raise ValueError(
        f"Cannot reorient observation pair ({obs_src!r}, {obs_tgt!r}) "
        f"to canonical pair ({canon_src!r}, {canon_tgt!r})."
    )


def join_directional_states(state_a: str, state_b: str) -> str:
    """Semilattice join over `{UNKNOWN, ONE, MANY, CONFLICT}`."""
    if state_a not in LATTICE_STATES or state_b not in LATTICE_STATES:
        raise ValueError(f"Invalid directional lattice states: {state_a!r}, {state_b!r}.")
    if state_a == "CONFLICT" or state_b == "CONFLICT":
        return "CONFLICT"
    if state_a == "UNKNOWN":
        return state_b
    if state_b == "UNKNOWN":
        return state_a
    if state_a == state_b:
        return state_a
    return "CONFLICT"


def resolve_lattice_cardinality(
    exist: str,
    dir_12: str,
    dir_21: str,
    *,
    policy: str = DEFAULT_STRICT_CARDINALITY_POLICY,
) -> dict[str, Any]:
    """Resolve `(exist, dir_12, dir_21)` lattice states into 6-class ERD cardinality
    with explicit provenance metadata, preserving raw directional states unchanged.

    Supported policies:
      - `"strict"` (comparison baseline):
          - Only fully specified `(ONE|MANY, ONE|MANY)` maps to a concrete cardinality.
          - Any `"UNKNOWN"` or `"CONFLICT"` maps to `"UNKNOWN"`.
      - `"closed_world_many"` (intended product policy):
          - `ONE + ONE -> 1:1` (explicit)
          - `MANY + ONE -> 1:N` (explicit)
          - `ONE + MANY -> N:1` (explicit)
          - `MANY + MANY -> M:N` (explicit)
          - `MANY + UNKNOWN -> 1:N` (inferred_one_sided_many, inferred_inverse_direction="dir_21")
          - `UNKNOWN + MANY -> N:1` (inferred_one_sided_many, inferred_inverse_direction="dir_12")
          - `ONE + UNKNOWN -> UNKNOWN` (unresolved_unknown; never promoted)
          - `UNKNOWN + ONE -> UNKNOWN` (unresolved_unknown; never promoted)
          - `UNKNOWN + UNKNOWN -> UNKNOWN` (unresolved_unknown)
          - Any `CONFLICT -> UNKNOWN` (conflict; never promoted)
    """
    if policy not in VALID_CARDINALITY_POLICIES:
        raise ValueError(
            f"Invalid cardinality policy {policy!r}. "
            f"Valid policies: {list(VALID_CARDINALITY_POLICIES)}."
        )
    if exist == "NO":
        return {
            "cardinality": "NO_RELATION",
            "cardinality_policy": policy,
            "cardinality_resolution": "no_relation",
            "inferred_inverse_direction": None,
            "original_dir_12": dir_12 if dir_12 in LATTICE_STATES else "UNKNOWN",
            "original_dir_21": dir_21 if dir_21 in LATTICE_STATES else "UNKNOWN",
        }
    if exist != "YES":
        raise ValueError(f"Invalid exist state: {exist!r}.")
    if dir_12 not in LATTICE_STATES or dir_21 not in LATTICE_STATES:
        raise ValueError(f"Invalid directional lattice states: {dir_12!r}, {dir_21!r}.")

    base = {
        "cardinality_policy": policy,
        "original_dir_12": dir_12,
        "original_dir_21": dir_21,
    }
    if dir_12 == "CONFLICT" or dir_21 == "CONFLICT":
        return {
            **base,
            "cardinality": "UNKNOWN",
            "cardinality_resolution": "conflict",
            "inferred_inverse_direction": None,
        }
    if dir_12 == "ONE" and dir_21 == "ONE":
        return {
            **base,
            "cardinality": "1:1",
            "cardinality_resolution": "explicit",
            "inferred_inverse_direction": None,
        }
    if dir_12 == "MANY" and dir_21 == "ONE":
        return {
            **base,
            "cardinality": "1:N",
            "cardinality_resolution": "explicit",
            "inferred_inverse_direction": None,
        }
    if dir_12 == "ONE" and dir_21 == "MANY":
        return {
            **base,
            "cardinality": "N:1",
            "cardinality_resolution": "explicit",
            "inferred_inverse_direction": None,
        }
    if dir_12 == "MANY" and dir_21 == "MANY":
        return {
            **base,
            "cardinality": "M:N",
            "cardinality_resolution": "explicit",
            "inferred_inverse_direction": None,
        }

    if policy == "closed_world_many":
        if dir_12 == "MANY" and dir_21 == "UNKNOWN":
            return {
                **base,
                "cardinality": "1:N",
                "cardinality_resolution": "inferred_one_sided_many",
                "inferred_inverse_direction": "dir_21",
            }
        if dir_12 == "UNKNOWN" and dir_21 == "MANY":
            return {
                **base,
                "cardinality": "N:1",
                "cardinality_resolution": "inferred_one_sided_many",
                "inferred_inverse_direction": "dir_12",
            }

    return {
        **base,
        "cardinality": "UNKNOWN",
        "cardinality_resolution": "unresolved_unknown",
        "inferred_inverse_direction": None,
    }


def map_lattice_to_cardinality(
    exist: str,
    dir_12: str,
    dir_21: str,
    *,
    policy: str = DEFAULT_STRICT_CARDINALITY_POLICY,
) -> str:
    """Map `(exist, dir_12, dir_21)` lattice states to 6-class ERD cardinality.

    Defaults to `policy="strict"` for backward compatibility with low-level
    lattice callers; pass `policy="closed_world_many"` for the closed-world
    one-sided MANY inference policy.
    """
    return str(resolve_lattice_cardinality(exist, dir_12, dir_21, policy=policy)["cardinality"])


def _effective_directional_bound(
    probs: dict[str, float],
    dir_threshold: float,
) -> tuple[str, float]:
    """Apply conservative confidence threshold to a directional head distribution.

    Low-confidence predictions (`< dir_threshold`) are treated as `UNKNOWN` so
    they cannot override stronger evidence or fabricate spurious conflicts.
    """
    best_lbl = max(DIR_VALUES, key=lambda lbl: probs[lbl])
    best_prob = float(probs[best_lbl])
    if best_lbl == "UNKNOWN" or best_prob < dir_threshold:
        return "UNKNOWN", float(probs["UNKNOWN"])
    return best_lbl, best_prob


def _observation_dedup_key(obs: dict[str, Any]) -> tuple[Any, ...]:
    ev = obs.get("evidence") or {}
    return (
        obs.get("source_entity_id"),
        obs.get("target_entity_id"),
        int(ev.get("sentence_index", -1)),
        int(ev.get("start_char", -1)),
        int(ev.get("end_char", -1)),
        str(ev.get("text", "")),
        str(obs.get("clause_index", "")),
        obs.get("exist"),
        round(float(obs["exist_probs"]["YES"]), 6),
        round(float(obs["dir_12_probs"]["ONE"]), 6),
        round(float(obs["dir_12_probs"]["MANY"]), 6),
        round(float(obs["dir_21_probs"]["ONE"]), 6),
        round(float(obs["dir_21_probs"]["MANY"]), 6),
    )


def _dedupe_evidence_list(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[int, int, int, str, str]] = set()
    out: list[dict[str, Any]] = []
    for item in items:
        ev = item.get("evidence")
        if not isinstance(ev, dict):
            continue
        key = (
            int(ev.get("sentence_index", -1)),
            int(ev.get("start_char", -1)),
            int(ev.get("end_char", -1)),
            str(ev.get("text", "")),
            str(item.get("clause_index", "")),
        )
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def aggregate_directional_observations(
    observations: list[dict[str, Any]],
    *,
    canon_src: str | None = None,
    canon_tgt: str | None = None,
    exist_threshold: float = DEFAULT_FACTORED_EXIST_THRESHOLD,
    dir_threshold: float = DEFAULT_FACTORED_DIR_THRESHOLD,
    uncertain_exist_band: tuple[float, float] = DEFAULT_UNCERTAIN_EXIST_BAND,
    cardinality_policy: str = DEFAULT_STRICT_CARDINALITY_POLICY,
) -> dict[str, Any]:
    """Aggregate factored observations for ONE canonical entity pair & predicate cluster.

    Returns a rich dict containing:
      - `exist`: `"YES"` or `"NO"`
      - `existence_confidence`: max `P(exist=YES)` across supporting observations
      - `existence_uncertain`: bool if any observation's `P(exist=YES)` fell in `uncertain_exist_band`
      - `dir_12`, `dir_21`: lattice states in `{UNKNOWN, ONE, MANY, CONFLICT}`
      - `dir_12_confidence`, `dir_21_confidence`: float in `[0, 1]`
      - `dir_12_evidence`, `dir_21_evidence`: provenance records supporting each resolved bound
      - `cardinality`: conservative 6-class label (`NO_RELATION` / `1:1` / `1:N` / `N:1` / `M:N` / `UNKNOWN`)
      - `cardinality_confidence`: float in `[0, 1]`
      - `has_conflict`: bool
      - `conflicts`: list of structured conflict details per conflicting direction
      - `observations`: deduplicated, canonically oriented validated observations
      - `suppressed_no_relation_count`: number of `exist == "NO"` observations excluded from bounds
    """
    if cardinality_policy not in VALID_CARDINALITY_POLICIES:
        raise ValueError(
            f"Invalid cardinality_policy {cardinality_policy!r}. "
            f"Valid policies: {list(VALID_CARDINALITY_POLICIES)}."
        )
    if not observations:
        return {
            "exist": "NO",
            "existence_confidence": 0.0,
            "existence_uncertain": False,
            "dir_12": "UNKNOWN",
            "dir_21": "UNKNOWN",
            "dir_12_confidence": 0.0,
            "dir_21_confidence": 0.0,
            "dir_12_evidence": [],
            "dir_21_evidence": [],
            "cardinality": "NO_RELATION",
            "cardinality_confidence": 0.0,
            "cardinality_policy": cardinality_policy,
            "cardinality_resolution": "no_relation",
            "inferred_inverse_direction": None,
            "has_conflict": False,
            "conflicts": [],
            "observations": [],
            "suppressed_no_relation_count": 0,
        }

    # 1. Validate, reorient to canonical pair (when provided), and deduplicate identical observations
    normalized_obs: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    for raw_obs in observations:
        if canon_src is not None and canon_tgt is not None:
            obs = reorient_factored_observation(raw_obs, canon_src=canon_src, canon_tgt=canon_tgt)
        else:
            obs = validate_factored_observation(raw_obs)

        # Re-evaluate existence conservatively using the configured threshold
        p_yes = float(obs["exist_probs"]["YES"])
        effective_exist = "YES" if p_yes >= exist_threshold else "NO"
        obs = {**obs, "exist": effective_exist}

        dedup_key = _observation_dedup_key(obs)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        normalized_obs.append(obs)

    low_band, high_band = uncertain_exist_band
    yes_obs = [o for o in normalized_obs if o["exist"] == "YES"]
    no_obs = [o for o in normalized_obs if o["exist"] == "NO"]

    if not yes_obs:
        best_no = max(no_obs, key=lambda o: o["exist_probs"]["YES"])
        max_p_yes = round(float(best_no["exist_probs"]["YES"]), 4)
        max_p_no = round(max(float(o["exist_probs"]["NO"]) for o in no_obs), 4)
        uncertain = any(low_band <= float(o["exist_probs"]["YES"]) <= high_band for o in no_obs)
        return {
            "exist": "NO",
            "existence_confidence": max_p_yes,
            "existence_uncertain": uncertain,
            "dir_12": "UNKNOWN",
            "dir_21": "UNKNOWN",
            "dir_12_confidence": 0.0,
            "dir_21_confidence": 0.0,
            "dir_12_evidence": [],
            "dir_21_evidence": [],
            "cardinality": "NO_RELATION",
            "cardinality_confidence": max_p_no,
            "cardinality_policy": cardinality_policy,
            "cardinality_resolution": "no_relation",
            "inferred_inverse_direction": None,
            "has_conflict": False,
            "conflicts": [],
            "observations": normalized_obs,
            "suppressed_no_relation_count": len(no_obs),
        }

    # 2. Aggregate each direction independently using ONLY exist=="YES" observations
    def _aggregate_axis(axis: str) -> tuple[str, float, list[dict[str, Any]], dict[str, Any] | None]:
        probs_key = f"{axis}_probs"
        state = "UNKNOWN"
        by_bound: dict[str, list[dict[str, Any]]] = {"ONE": [], "MANY": []}
        unk_probs: list[float] = []

        for obs in yes_obs:
            bound, conf = _effective_directional_bound(obs[probs_key], dir_threshold)
            unk_probs.append(float(obs[probs_key]["UNKNOWN"]))
            if bound in ("ONE", "MANY"):
                state = join_directional_states(state, bound)
                by_bound[bound].append(
                    {
                        "bound": bound,
                        "confidence": round(conf, 4),
                        "probs": dict(obs[probs_key]),
                        "evidence": obs.get("evidence"),
                        "clause_index": obs.get("clause_index"),
                        "predicate_text": obs.get("predicate_text"),
                        "coreference_used": bool(obs.get("coreference_used", False)),
                    }
                )

        if state in ("ONE", "MANY"):
            supporting = _dedupe_evidence_list(by_bound[state])
            best_conf = round(max(item["confidence"] for item in by_bound[state]), 4)
            return state, best_conf, supporting, None

        if state == "CONFLICT":
            one_items = _dedupe_evidence_list(by_bound["ONE"])
            many_items = _dedupe_evidence_list(by_bound["MANY"])
            max_one = round(max(item["confidence"] for item in by_bound["ONE"]), 4)
            max_many = round(max(item["confidence"] for item in by_bound["MANY"]), 4)
            conflict_info = {
                "direction": axis,
                "competing_bounds": ["ONE", "MANY"],
                "max_one_confidence": max_one,
                "max_many_confidence": max_many,
                "one_evidence": one_items,
                "many_evidence": many_items,
            }
            all_ev = _dedupe_evidence_list([*one_items, *many_items])
            return "CONFLICT", round(min(max_one, max_many), 4), all_ev, conflict_info

        # state == "UNKNOWN"
        unk_conf = round(max(unk_probs) if unk_probs else 0.0, 4)
        return "UNKNOWN", unk_conf, [], None

    state_12, conf_12, ev_12, conflict_12 = _aggregate_axis("dir_12")
    state_21, conf_21, ev_21, conflict_21 = _aggregate_axis("dir_21")

    conflicts = [c for c in (conflict_12, conflict_21) if c is not None]
    has_conflict = bool(conflicts)
    resolved = resolve_lattice_cardinality(
        "YES", state_12, state_21, policy=cardinality_policy
    )
    cardinality = resolved["cardinality"]
    cardinality_resolution = resolved["cardinality_resolution"]
    inferred_inverse_direction = resolved["inferred_inverse_direction"]

    if cardinality_resolution == "explicit":
        card_conf = round(min(conf_12, conf_21), 4)
    elif cardinality_resolution == "inferred_one_sided_many":
        card_conf = round(conf_12 if inferred_inverse_direction == "dir_21" else conf_21, 4)
    elif has_conflict:
        card_conf = round(min(c["confidence"] for c in [
            {"confidence": conf_12} if conflict_12 else None,
            {"confidence": conf_21} if conflict_21 else None,
        ] if c is not None), 4)
    else:
        # UNKNOWN without conflict: report confidence of the unknown direction(s)
        unk_confs = []
        if state_12 == "UNKNOWN":
            unk_confs.append(conf_12)
        if state_21 == "UNKNOWN":
            unk_confs.append(conf_21)
        card_conf = round(max(unk_confs) if unk_confs else 0.0, 4)

    exist_conf = round(max(float(o["exist_probs"]["YES"]) for o in yes_obs), 4)
    uncertain = any(low_band <= float(o["exist_probs"]["YES"]) <= high_band for o in normalized_obs)

    return {
        "exist": "YES",
        "existence_confidence": exist_conf,
        "existence_uncertain": uncertain,
        "dir_12": state_12,
        "dir_21": state_21,
        "dir_12_confidence": conf_12,
        "dir_21_confidence": conf_21,
        "dir_12_evidence": ev_12,
        "dir_21_evidence": ev_21,
        "cardinality": cardinality,
        "cardinality_confidence": card_conf,
        "cardinality_policy": cardinality_policy,
        "cardinality_resolution": cardinality_resolution,
        "inferred_inverse_direction": inferred_inverse_direction,
        "has_conflict": has_conflict,
        "conflicts": conflicts,
        "observations": normalized_obs,
        "suppressed_no_relation_count": len(no_obs),
    }


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis (pure NumPy)."""
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def validate_factored_marker_spans_np(
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    *,
    e1_open_id: int,
    e1_close_id: int,
    e2_open_id: int,
    e2_close_id: int,
) -> None:
    """Validate well-formed non-empty [E1]..[/E1] and [E2]..[/E2] spans in pure NumPy.

    Mirrors `DistilBertFactoredRelation._pool_entity_span()` validation before
    running ONNX Runtime inference so malformed inputs fail loudly with ValueError.
    """
    ids = np.asarray(input_ids, dtype=np.int64)
    active = np.asarray(attention_mask, dtype=np.int64) != 0
    if ids.ndim != 2 or active.ndim != 2 or ids.shape != active.shape:
        raise ValueError(
            f"Expected 2D matching input_ids and attention_mask, got {ids.shape} vs {active.shape}."
        )
    batch_size = ids.shape[0]
    for label, open_id, close_id in (
        ("E1", int(e1_open_id), int(e1_close_id)),
        ("E2", int(e2_open_id), int(e2_close_id)),
    ):
        open_matches = (ids == open_id) & active
        close_matches = (ids == close_id) & active
        open_counts = open_matches.sum(axis=1)
        close_counts = close_matches.sum(axis=1)
        if np.any(open_counts == 0) or np.any(close_counts == 0):
            bad = [
                b for b in range(batch_size)
                if int(open_counts[b]) == 0 or int(close_counts[b]) == 0
            ]
            raise ValueError(
                f"Missing {label} entity marker token(s) in batch indices {bad}."
            )
        open_pos = np.argmax(open_matches.astype(np.int64), axis=1)
        close_pos = np.argmax(close_matches.astype(np.int64), axis=1)
        if np.any(close_pos <= open_pos + 1):
            bad = [
                b for b in range(batch_size)
                if int(close_pos[b]) <= int(open_pos[b]) + 1
            ]
            raise ValueError(
                f"Malformed or empty {label} entity marker span in batch indices {bad} "
                f"(open_pos={open_pos.tolist()}, close_pos={close_pos.tolist()})."
            )


def decode_factored_logits_np(
    exist_logits: np.ndarray,
    dir_12_logits: np.ndarray,
    dir_21_logits: np.ndarray,
    *,
    exist_threshold: float = 0.50,
    dir_threshold: float = 0.50,
) -> list[dict[str, Any]]:
    """Pure-NumPy equivalent of `decode_factored_logits()` for ONNX Runtime (zero torch)."""
    exist_probs = _softmax_np(exist_logits)
    d12_probs = _softmax_np(dir_12_logits)
    d21_probs = _softmax_np(dir_21_logits)

    results: list[dict[str, Any]] = []
    batch_size = int(exist_probs.shape[0])
    for i in range(batch_size):
        p_no = float(exist_probs[i, 0])
        p_yes = float(exist_probs[i, 1])
        exist_pred = "YES" if p_yes >= exist_threshold else "NO"

        d12_raw_idx = int(np.argmax(d12_probs[i]))
        d12_raw_lbl = DIR_VALUES[d12_raw_idx]
        d12_raw_conf = float(d12_probs[i, d12_raw_idx])
        d12_pred = (
            d12_raw_lbl
            if (d12_raw_lbl == "UNKNOWN" or d12_raw_conf >= dir_threshold)
            else "UNKNOWN"
        )

        d21_raw_idx = int(np.argmax(d21_probs[i]))
        d21_raw_lbl = DIR_VALUES[d21_raw_idx]
        d21_raw_conf = float(d21_probs[i, d21_raw_idx])
        d21_pred = (
            d21_raw_lbl
            if (d21_raw_lbl == "UNKNOWN" or d21_raw_conf >= dir_threshold)
            else "UNKNOWN"
        )

        contradiction_gated = exist_pred == "NO" and (
            d12_pred != "UNKNOWN" or d21_pred != "UNKNOWN"
        )
        effective_d12 = "UNKNOWN" if exist_pred == "NO" else d12_pred
        effective_d21 = "UNKNOWN" if exist_pred == "NO" else d21_pred
        mapped = map_lattice_to_cardinality(
            exist_pred, effective_d12, effective_d21, policy=DEFAULT_STRICT_CARDINALITY_POLICY
        )

        results.append(
            {
                "exist": exist_pred,
                "exist_probs": {"NO": round(p_no, 6), "YES": round(p_yes, 6)},
                "dir_12": effective_d12,
                "dir_12_raw": d12_pred,
                "dir_12_probs": {
                    lbl: round(float(d12_probs[i, idx]), 6)
                    for idx, lbl in enumerate(DIR_VALUES)
                },
                "dir_21": effective_d21,
                "dir_21_raw": d21_pred,
                "dir_21_probs": {
                    lbl: round(float(d21_probs[i, idx]), 6)
                    for idx, lbl in enumerate(DIR_VALUES)
                },
                "mapped_six_class": mapped,
                "contradiction_gated": contradiction_gated,
            }
        )
    return results
