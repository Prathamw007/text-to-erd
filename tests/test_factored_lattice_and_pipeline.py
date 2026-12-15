"""Focused P2.3 tests for directional lattice aggregation & isolated factored pipeline."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from src.engine.directional_lattice import (
    DEFAULT_FACTORED_DIR_THRESHOLD,
    DEFAULT_FACTORED_EXIST_THRESHOLD,
    LATTICE_STATES,
    aggregate_directional_observations,
    join_directional_states,
    map_lattice_to_cardinality,
    reorient_factored_observation,
    validate_factored_observation,
)
from src.engine.schema_generator import (
    generate_relational_schema,
    reconcile_entity_pair_relationships,
)
from src.engine.validator import validate_extracted_facts, validate_relational_schema
from src.inference.pipeline import (
    DEFAULT_REL_ARCHITECTURE,
    TextToERDPipeline,
    resolve_rel_architecture,
)

FACTORED_CKPT = Path("models/exp_relation_factored_v1/best_model")


def _make_obs(
    src: str = "ent_1",
    tgt: str = "ent_2",
    *,
    p_yes: float = 0.99,
    d12: tuple[float, float, float] = (0.01, 0.01, 0.98),
    d21: tuple[float, float, float] = (0.01, 0.01, 0.98),
    sent_idx: int = 0,
    start: int = 0,
    end: int = 20,
    text: str = "Sentence evidence A.",
    clause_index: object = 0,
    predicate_text: str = "links",
    coreference_used: bool = False,
) -> dict:
    """Helper to construct a valid factored observation with explicit probability distributions."""
    d12_probs = {"ONE": d12[0], "MANY": d12[1], "UNKNOWN": d12[2]}
    d21_probs = {"ONE": d21[0], "MANY": d21[1], "UNKNOWN": d21[2]}
    d12_lbl = max(d12_probs, key=lambda k: d12_probs[k])
    d21_lbl = max(d21_probs, key=lambda k: d21_probs[k])
    exist = "YES" if p_yes >= DEFAULT_FACTORED_EXIST_THRESHOLD else "NO"
    return {
        "source_entity_id": src,
        "target_entity_id": tgt,
        "exist": exist,
        "exist_probs": {"NO": round(1.0 - p_yes, 6), "YES": round(p_yes, 6)},
        "dir_12": "UNKNOWN" if exist == "NO" else d12_lbl,
        "dir_12_raw": d12_lbl,
        "dir_12_probs": d12_probs,
        "dir_21": "UNKNOWN" if exist == "NO" else d21_lbl,
        "dir_21_raw": d21_lbl,
        "dir_21_probs": d21_probs,
        "evidence": {
            "sentence_index": sent_idx,
            "start_char": start,
            "end_char": end,
            "text": text,
        },
        "clause_index": clause_index,
        "predicate_text": predicate_text,
        "coreference_used": coreference_used,
    }


def _make_rel_from_obs(
    obs: dict,
    *,
    rel_id: str = "rel_1",
    predicate_text: str = "links",
    inverse_predicate_text: str | None = None,
    predicate_orientation: str = "direct",
) -> dict:
    agg = aggregate_directional_observations(
        [obs],
        canon_src=obs["source_entity_id"],
        canon_tgt=obs["target_entity_id"],
    )
    rel = {
        "id": rel_id,
        "source_entity_id": obs["source_entity_id"],
        "target_entity_id": obs["target_entity_id"],
        "predicate_text": predicate_text,
        "predicate_orientation": predicate_orientation,
        "cardinality": agg["cardinality"],
        "cardinality_confidence": agg["cardinality_confidence"],
        "existence_confidence": agg["existence_confidence"],
        "evidence": obs["evidence"],
        "directional_lattice": agg,
    }
    if inverse_predicate_text is not None:
        rel["inverse_predicate_text"] = inverse_predicate_text
    return rel


# ---------------------------------------------------------------------------
# 1. All lattice combinations & conservative mapping
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("UNKNOWN", "UNKNOWN", "UNKNOWN"),
        ("UNKNOWN", "ONE", "ONE"),
        ("ONE", "UNKNOWN", "ONE"),
        ("UNKNOWN", "MANY", "MANY"),
        ("MANY", "UNKNOWN", "MANY"),
        ("ONE", "ONE", "ONE"),
        ("MANY", "MANY", "MANY"),
        ("ONE", "MANY", "CONFLICT"),
        ("MANY", "ONE", "CONFLICT"),
        ("CONFLICT", "UNKNOWN", "CONFLICT"),
        ("UNKNOWN", "CONFLICT", "CONFLICT"),
        ("CONFLICT", "ONE", "CONFLICT"),
        ("ONE", "CONFLICT", "CONFLICT"),
        ("CONFLICT", "MANY", "CONFLICT"),
        ("MANY", "CONFLICT", "CONFLICT"),
        ("CONFLICT", "CONFLICT", "CONFLICT"),
    ],
)
def test_join_directional_states_complete_lattice(a: str, b: str, expected: str) -> None:
    assert join_directional_states(a, b) == expected
    # Commutativity check
    assert join_directional_states(b, a) == expected


def test_map_lattice_to_cardinality_all_cases() -> None:
    # NO_RELATION gate always overrides directional states
    for s12 in LATTICE_STATES:
        for s21 in LATTICE_STATES:
            assert map_lattice_to_cardinality("NO", s12, s21) == "NO_RELATION"

    assert map_lattice_to_cardinality("YES", "ONE", "ONE") == "1:1"
    assert map_lattice_to_cardinality("YES", "MANY", "ONE") == "1:N"
    assert map_lattice_to_cardinality("YES", "ONE", "MANY") == "N:1"
    assert map_lattice_to_cardinality("YES", "MANY", "MANY") == "M:N"

    # Any UNKNOWN or CONFLICT maps conservatively to UNKNOWN, never M:N
    for s12, s21 in [
        ("ONE", "UNKNOWN"),
        ("UNKNOWN", "ONE"),
        ("MANY", "UNKNOWN"),
        ("UNKNOWN", "MANY"),
        ("UNKNOWN", "UNKNOWN"),
        ("CONFLICT", "ONE"),
        ("CONFLICT", "MANY"),
        ("CONFLICT", "UNKNOWN"),
        ("ONE", "CONFLICT"),
        ("MANY", "CONFLICT"),
        ("CONFLICT", "CONFLICT"),
    ]:
        assert map_lattice_to_cardinality("YES", s12, s21) == "UNKNOWN"


# ---------------------------------------------------------------------------
# 2. Entity-order reversal
# ---------------------------------------------------------------------------

def test_reorient_factored_observation_swaps_directions_and_probs() -> None:
    obs = _make_obs(
        "ent_2",
        "ent_1",
        d12=(0.02, 0.96, 0.02),  # ent_2 -> ent_1 is MANY
        d21=(0.94, 0.03, 0.03),  # ent_1 -> ent_2 is ONE
    )
    flipped = reorient_factored_observation(obs, canon_src="ent_1", canon_tgt="ent_2")
    assert flipped["source_entity_id"] == "ent_1"
    assert flipped["target_entity_id"] == "ent_2"
    assert flipped["dir_12"] == "ONE"
    assert flipped["dir_21"] == "MANY"
    assert flipped["dir_12_probs"] == obs["dir_21_probs"]
    assert flipped["dir_21_probs"] == obs["dir_12_probs"]
    assert flipped["reoriented"] is True

    # Mismatched entity pair must raise rather than silently merge
    with pytest.raises(ValueError, match="Cannot reorient"):
        reorient_factored_observation(obs, canon_src="ent_1", canon_tgt="ent_3")


# ---------------------------------------------------------------------------
# 3. Cross-clause & cross-sentence aggregation + evidence preservation
# ---------------------------------------------------------------------------

def test_cross_clause_aggregation_merges_opposite_clauses() -> None:
    # Clause 0: A -> B MANY, B -> A UNKNOWN
    c0 = _make_obs(
        "ent_1",
        "ent_2",
        d12=(0.01, 0.97, 0.02),
        d21=(0.02, 0.02, 0.96),
        sent_idx=0,
        clause_index=0,
        text="A customer places many orders, and each order belongs to one customer.",
    )
    # Clause 1 (reversed order B -> A): B -> A ONE, A -> B UNKNOWN
    c1 = _make_obs(
        "ent_2",
        "ent_1",
        d12=(0.95, 0.02, 0.03),
        d21=(0.02, 0.02, 0.96),
        sent_idx=0,
        clause_index=1,
        text="A customer places many orders, and each order belongs to one customer.",
    )
    agg = aggregate_directional_observations([c0, c1], canon_src="ent_1", canon_tgt="ent_2")
    assert agg["dir_12"] == "MANY"
    assert agg["dir_21"] == "ONE"
    assert agg["cardinality"] == "1:N"
    assert agg["has_conflict"] is False
    assert len(agg["dir_12_evidence"]) == 1
    assert len(agg["dir_21_evidence"]) == 1
    assert agg["dir_12_evidence"][0]["clause_index"] == 0
    assert agg["dir_21_evidence"][0]["clause_index"] == 1


def test_cross_sentence_aggregation_reciprocal_mn_and_1to1() -> None:
    # Reciprocal M:N across two sentences with reversed entity order
    s0_mn = _make_obs(
        "ent_1",
        "ent_2",
        d12=(0.01, 0.98, 0.01),
        d21=(0.01, 0.01, 0.98),
        sent_idx=0,
        start=0,
        end=35,
        text="Each watchmaker assembles many timepieces.",
        predicate_text="assembles",
    )
    s1_mn = _make_obs(
        "ent_2",
        "ent_1",
        d12=(0.01, 0.97, 0.02),
        d21=(0.01, 0.01, 0.98),
        sent_idx=1,
        start=36,
        end=80,
        text="Each timepiece is serviced by many watchmakers.",
        predicate_text="is serviced by",
    )
    rels = [
        _make_rel_from_obs(s0_mn, rel_id="rel_1", predicate_text="assembles"),
        _make_rel_from_obs(
            s1_mn,
            rel_id="rel_2",
            predicate_text="is serviced by",
            inverse_predicate_text="services",
        ),
    ]
    reconciled = reconcile_entity_pair_relationships(rels, use_factored_lattice=True)
    assert len(reconciled) == 1
    r = reconciled[0]
    assert r["cardinality"] == "M:N"
    assert r["directional_lattice"]["dir_12"] == "MANY"
    assert r["directional_lattice"]["dir_21"] == "MANY"
    assert len(r["supporting_evidence"]) == 2
    assert len(r["directional_lattice"]["dir_12_evidence"]) == 1
    assert len(r["directional_lattice"]["dir_21_evidence"]) == 1

    # Reciprocal 1:1 across two sentences
    s0_11 = _make_obs(
        "ent_1",
        "ent_2",
        d12=(0.98, 0.01, 0.01),
        d21=(0.01, 0.01, 0.98),
        sent_idx=0,
        start=0,
        end=30,
        text="Each vault has one master key.",
        predicate_text="has",
    )
    s1_11 = _make_obs(
        "ent_2",
        "ent_1",
        d12=(0.97, 0.01, 0.02),
        d21=(0.01, 0.01, 0.98),
        sent_idx=1,
        start=31,
        end=65,
        text="Each master key unlocks one vault.",
        predicate_text="unlocks",
    )
    reconciled_11 = reconcile_entity_pair_relationships(
        [
            _make_rel_from_obs(s0_11, rel_id="rel_1", predicate_text="has"),
            _make_rel_from_obs(s1_11, rel_id="rel_2", predicate_text="unlocks"),
        ],
        use_factored_lattice=True,
    )
    assert len(reconciled_11) == 1
    assert reconciled_11[0]["cardinality"] == "1:1"
    assert reconciled_11[0]["directional_lattice"]["dir_12"] == "ONE"
    assert reconciled_11[0]["directional_lattice"]["dir_21"] == "ONE"


# ---------------------------------------------------------------------------
# 4. Same pair, different predicates (P1.1 preservation)
# ---------------------------------------------------------------------------

def test_same_pair_different_predicates_are_never_merged() -> None:
    # Same direction, distinct predicates ("draws" vs "collects")
    obs_draws = _make_obs(
        "ent_1",
        "ent_2",
        d12=(0.01, 0.98, 0.01),
        d21=(0.97, 0.01, 0.02),
        sent_idx=0,
        text="An illustrator draws many issues, and each issue is drawn by one illustrator.",
        predicate_text="draws",
    )
    obs_collects = _make_obs(
        "ent_1",
        "ent_2",
        d12=(0.01, 0.97, 0.02),
        d21=(0.01, 0.96, 0.03),
        sent_idx=1,
        start=80,
        end=160,
        text="An illustrator collects many issues, and each issue is collected by many illustrators.",
        predicate_text="collects",
    )
    reconciled = reconcile_entity_pair_relationships(
        [
            _make_rel_from_obs(obs_draws, rel_id="rel_1", predicate_text="draws"),
            _make_rel_from_obs(obs_collects, rel_id="rel_2", predicate_text="collects"),
        ],
        use_factored_lattice=True,
    )
    assert len(reconciled) == 2
    by_pred = {r["predicate_text"]: r["cardinality"] for r in reconciled}
    assert by_pred == {"draws": "1:N", "collects": "M:N"}

    # Opposite direction, BOTH already complete with distinct predicates ("creates" vs "audits")
    obs_creates = _make_obs(
        "ent_1",
        "ent_2",
        d12=(0.01, 0.97, 0.02),
        d21=(0.96, 0.02, 0.02),
        sent_idx=0,
        text="A clerk creates many invoices, and each invoice is created by one clerk.",
        predicate_text="creates",
    )
    obs_audits = _make_obs(
        "ent_2",
        "ent_1",
        d12=(0.01, 0.96, 0.03),
        d21=(0.95, 0.02, 0.03),
        sent_idx=1,
        start=75,
        end=150,
        text="An invoice triggers many clerks to audit, and each clerk audits one invoice.",
        predicate_text="audits",
    )
    reconciled_opp = reconcile_entity_pair_relationships(
        [
            _make_rel_from_obs(obs_creates, rel_id="rel_1", predicate_text="creates"),
            _make_rel_from_obs(obs_audits, rel_id="rel_2", predicate_text="audits"),
        ],
        use_factored_lattice=True,
    )
    assert len(reconciled_opp) == 2
    assert {r["predicate_text"] for r in reconciled_opp} == {"creates", "audits"}


# ---------------------------------------------------------------------------
# 5. Duplicate evidence & low-confidence guard
# ---------------------------------------------------------------------------

def test_duplicate_evidence_deduplicated_and_low_conf_does_not_override() -> None:
    strong = _make_obs(
        "ent_1",
        "ent_2",
        d12=(0.01, 0.97, 0.02),  # strong MANY
        d21=(0.96, 0.02, 0.02),  # strong ONE
        sent_idx=0,
        text="Each department offers multiple courses, and each course belongs to one department.",
    )
    duplicate = dict(strong)
    weak_contradictory = _make_obs(
        "ent_1",
        "ent_2",
        d12=(0.51, 0.45, 0.04),  # ONE at 0.51 < 0.55 threshold -> treated as UNKNOWN
        d21=(0.02, 0.02, 0.96),
        sent_idx=1,
        start=90,
        end=140,
        text="Departments coordinate courses.",
    )
    agg = aggregate_directional_observations(
        [strong, duplicate, weak_contradictory],
        canon_src="ent_1",
        canon_tgt="ent_2",
        dir_threshold=0.55,
    )
    assert agg["dir_12"] == "MANY"
    assert agg["dir_21"] == "ONE"
    assert agg["cardinality"] == "1:N"
    assert agg["has_conflict"] is False
    # Duplicate observation removed; only strong + weak remain
    assert len(agg["observations"]) == 2
    assert len(agg["dir_12_evidence"]) == 1


# ---------------------------------------------------------------------------
# 6. Conflict handling (ONE + MANY -> CONFLICT -> UNKNOWN, never M:N)
# ---------------------------------------------------------------------------

def test_conflict_maps_to_unknown_and_retains_diagnostics() -> None:
    obs_one = _make_obs(
        "ent_1",
        "ent_2",
        d12=(0.96, 0.02, 0.02),  # ONE
        d21=(0.02, 0.02, 0.96),  # UNKNOWN
        sent_idx=0,
        start=0,
        end=40,
        text="Each captain commands exactly one vessel.",
        predicate_text="commands",
    )
    obs_many = _make_obs(
        "ent_1",
        "ent_2",
        d12=(0.02, 0.95, 0.03),  # MANY (conflicts with ONE!)
        d21=(0.02, 0.02, 0.96),  # UNKNOWN
        sent_idx=1,
        start=41,
        end=85,
        text="Each captain commands multiple vessels.",
        predicate_text="commands",
    )
    reconciled = reconcile_entity_pair_relationships(
        [
            _make_rel_from_obs(obs_one, rel_id="rel_1", predicate_text="commands"),
            _make_rel_from_obs(obs_many, rel_id="rel_2", predicate_text="commands"),
        ],
        use_factored_lattice=True,
    )
    assert len(reconciled) == 1
    r = reconciled[0]
    assert r["cardinality"] == "UNKNOWN"  # NEVER M:N!
    assert r["directional_lattice"]["dir_12"] == "CONFLICT"
    assert r["directional_lattice"]["has_conflict"] is True
    assert "lattice_conflict" in r
    assert len(r["lattice_conflict"]) == 1
    assert r["lattice_conflict"][0]["direction"] == "dir_12"
    assert r["lattice_conflict"][0]["competing_bounds"] == ["ONE", "MANY"]
    assert len(r["lattice_conflict"][0]["one_evidence"]) == 1
    assert len(r["lattice_conflict"][0]["many_evidence"]) == 1


# ---------------------------------------------------------------------------
# 7. Existence threshold behavior & uncertain existence preservation
# ---------------------------------------------------------------------------

def test_existence_gate_blocks_fabrication_and_tracks_uncertainty() -> None:
    # Confidently NO with strong directional logits: MUST remain NO_RELATION
    conf_no = _make_obs(
        "ent_1",
        "ent_2",
        p_yes=0.04,
        d12=(0.01, 0.98, 0.01),
        d21=(0.98, 0.01, 0.01),
    )
    agg_no = aggregate_directional_observations(
        [conf_no], canon_src="ent_1", canon_tgt="ent_2", exist_threshold=0.50
    )
    assert agg_no["exist"] == "NO"
    assert agg_no["cardinality"] == "NO_RELATION"
    assert agg_no["existence_uncertain"] is False
    assert agg_no["dir_12"] == "UNKNOWN"
    assert agg_no["dir_21"] == "UNKNOWN"

    # Borderline NO (p_yes=0.35 in [0.15, 0.50)): still NO_RELATION, flagged uncertain
    border_no = _make_obs("ent_1", "ent_2", p_yes=0.35, d12=(0.01, 0.95, 0.04))
    agg_border_no = aggregate_directional_observations(
        [border_no], canon_src="ent_1", canon_tgt="ent_2", exist_threshold=0.50
    )
    assert agg_border_no["cardinality"] == "NO_RELATION"
    assert agg_border_no["existence_uncertain"] is True

    # Same observation with configurable lower threshold (0.30) becomes YES
    agg_lower = aggregate_directional_observations(
        [border_no], canon_src="ent_1", canon_tgt="ent_2", exist_threshold=0.30
    )
    assert agg_lower["exist"] == "YES"
    assert agg_lower["cardinality"] == "UNKNOWN"
    assert agg_lower["dir_12"] == "MANY"
    assert agg_lower["existence_uncertain"] is True

    # NO observation mixed with YES observation must NOT pollute directional bounds
    obs_yes = _make_obs(
        "ent_1",
        "ent_2",
        p_yes=0.98,
        d12=(0.96, 0.02, 0.02),  # ONE
        d21=(0.95, 0.02, 0.03),  # ONE
        sent_idx=0,
        text="Each passport belongs to one citizen and vice versa.",
    )
    obs_no_conflicting = _make_obs(
        "ent_1",
        "ent_2",
        p_yes=0.05,
        d12=(0.01, 0.98, 0.01),  # MANY, but exist=NO -> MUST BE IGNORED
        d21=(0.01, 0.98, 0.01),
        sent_idx=1,
        start=60,
        end=110,
        text="Passports and citizens are listed separately.",
    )
    agg_mix = aggregate_directional_observations(
        [obs_yes, obs_no_conflicting], canon_src="ent_1", canon_tgt="ent_2"
    )
    assert agg_mix["cardinality"] == "1:1"
    assert agg_mix["has_conflict"] is False
    assert agg_mix["suppressed_no_relation_count"] == 1


# ---------------------------------------------------------------------------
# 8. Missing and malformed model outputs + isolation defaults
# ---------------------------------------------------------------------------

def test_malformed_model_outputs_raise_clear_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="expected dict"):
        validate_factored_observation("not-a-dict")

    with pytest.raises(ValueError, match="invalid exist"):
        validate_factored_observation({"exist": "MAYBE"})

    with pytest.raises(ValueError, match="exist_probs missing key"):
        validate_factored_observation(
            {
                "exist": "YES",
                "exist_probs": {"YES": 0.9},
                "dir_12": "ONE",
                "dir_21": "ONE",
                "dir_12_probs": {"ONE": 0.9, "MANY": 0.05, "UNKNOWN": 0.05},
                "dir_21_probs": {"ONE": 0.9, "MANY": 0.05, "UNKNOWN": 0.05},
            }
        )

    with pytest.raises(ValueError, match="outside \\[0.0, 1.0\\]"):
        validate_factored_observation(
            {
                "exist": "YES",
                "exist_probs": {"NO": 0.1, "YES": math.nan},
                "dir_12": "ONE",
                "dir_21": "ONE",
                "dir_12_probs": {"ONE": 0.9, "MANY": 0.05, "UNKNOWN": 0.05},
                "dir_21_probs": {"ONE": 0.9, "MANY": 0.05, "UNKNOWN": 0.05},
            }
        )

    with pytest.raises(ValueError, match="Unsupported TEXT_TO_ERD_REL_ARCH"):
        resolve_rel_architecture("nonexistent_arch")

    # Default architecture must remain six_class (production Wave 3)
    assert resolve_rel_architecture() == DEFAULT_REL_ARCHITECTURE == "six_class"

    # Missing factored checkpoint must raise FileNotFoundError
    with pytest.raises(FileNotFoundError, match=r"(ONNX|Experimental) factored Model 2"):
        TextToERDPipeline(
            inference_backend="onnx",
            rel_architecture="factored",
            factored_rel_model_dir=tmp_path / "missing_ckpt",
        )


# ---------------------------------------------------------------------------
# 9. End-to-end factored pipeline integration tests (local checkpoint)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def factored_lattice_pipeline() -> TextToERDPipeline:
    if not FACTORED_CKPT.exists():
        pytest.skip("Experimental factored checkpoint not available locally.")
    return TextToERDPipeline(
        inference_backend="onnx",
        rel_architecture="factored",
        factored_rel_model_dir=FACTORED_CKPT,
        use_factored_lattice=True,
        cardinality_policy="strict",
    )


def _rels_by_pair(res: dict) -> dict[frozenset[str], list[dict]]:
    facts = res["extracted_facts"]
    ents = {e["id"]: e["canonical_hint"] for e in facts["entities"]}
    out: dict[frozenset[str], list[dict]] = {}
    for r in facts["relationships"]:
        key = frozenset((ents[r["source_entity_id"]], ents[r["target_entity_id"]]))
        out.setdefault(key, []).append(
            {
                **r,
                "_src": ents[r["source_entity_id"]],
                "_tgt": ents[r["target_entity_id"]],
            }
        )
    return out


def test_e2e_bg01_reciprocal_mn(factored_lattice_pipeline: TextToERDPipeline) -> None:
    text = (
        "Each watchmaker can assemble multiple timepieces, where each timepiece has a "
        "serial number and caliber name. Each timepiece can also be serviced by multiple watchmakers."
    )
    res = factored_lattice_pipeline.run(text)
    validate_extracted_facts(res["extracted_facts"])
    validate_relational_schema(res["relational_schema"])

    pair_rels = _rels_by_pair(res)[frozenset(("watchmaker", "timepiece"))]
    assert len(pair_rels) == 1
    assert pair_rels[0]["cardinality"] == "M:N"
    assert pair_rels[0]["directional_lattice"]["dir_12"] == "MANY"
    assert pair_rels[0]["directional_lattice"]["dir_21"] == "MANY"
    assert any(t["is_junction"] for t in res["relational_schema"]["tables"])


def test_e2e_bg03_reciprocal_1to1(factored_lattice_pipeline: TextToERDPipeline) -> None:
    text = (
        "Each bullion vault is secured by at most one master key. "
        "Each master key unlocks only one bullion vault."
    )
    res = factored_lattice_pipeline.run(text)
    validate_extracted_facts(res["extracted_facts"])
    validate_relational_schema(res["relational_schema"])

    pair_rels = _rels_by_pair(res)[frozenset(("bullion_vault", "master_key"))]
    assert len(pair_rels) == 1
    assert pair_rels[0]["cardinality"] == "1:1"
    assert pair_rels[0]["directional_lattice"]["dir_12"] == "ONE"
    assert pair_rels[0]["directional_lattice"]["dir_21"] == "ONE"


def test_e2e_bg34_coreference_mn(factored_lattice_pipeline: TextToERDPipeline) -> None:
    text = "A roaster crafts several blends. Each of them can be produced by multiple roasters."
    res = factored_lattice_pipeline.run(text)
    validate_extracted_facts(res["extracted_facts"])
    validate_relational_schema(res["relational_schema"])

    pair_rels = _rels_by_pair(res)[frozenset(("roaster", "blend"))]
    assert len(pair_rels) == 1
    assert pair_rels[0]["cardinality"] == "M:N"
    obs_list = pair_rels[0]["directional_lattice"]["observations"]
    assert any(o.get("coreference_used") for o in obs_list)


def test_e2e_bg35_coreference_1to1(factored_lattice_pipeline: TextToERDPipeline) -> None:
    text = "Each garment uses at most one pattern. Each one is drafted exclusively for a single garment."
    res = factored_lattice_pipeline.run(text)
    validate_extracted_facts(res["extracted_facts"])
    validate_relational_schema(res["relational_schema"])

    pair_rels = _rels_by_pair(res)[frozenset(("garment", "pattern"))]
    assert len(pair_rels) == 1
    assert pair_rels[0]["cardinality"] == "1:1"
    obs_list = pair_rels[0]["directional_lattice"]["observations"]
    assert any(o.get("coreference_used") for o in obs_list)


def test_e2e_one_sided_unknown_and_contradictory_evidence(
    factored_lattice_pipeline: TextToERDPipeline,
) -> None:
    # One-sided multiplicity must remain UNKNOWN (never falsely promoted to 1:N or M:N)
    res_unk = factored_lattice_pipeline.run("Each curator oversees multiple artifacts.")
    validate_extracted_facts(res_unk["extracted_facts"])
    validate_relational_schema(res_unk["relational_schema"])
    pair_unk = _rels_by_pair(res_unk)[frozenset(("curator", "artifact"))]
    assert len(pair_unk) == 1
    assert pair_unk[0]["cardinality"] == "UNKNOWN"
    assert pair_unk[0]["directional_lattice"]["dir_12"] == "MANY"
    assert pair_unk[0]["directional_lattice"]["dir_21"] == "UNKNOWN"

    # Contradictory directional evidence -> CONFLICT -> conservative UNKNOWN with diagnostics
    res_conf = factored_lattice_pipeline.run(
        "Each captain commands exactly one vessel. Each captain commands multiple vessels."
    )
    validate_extracted_facts(res_conf["extracted_facts"])
    validate_relational_schema(res_conf["relational_schema"])
    pair_conf = _rels_by_pair(res_conf)[frozenset(("captain", "vessel"))]
    assert len(pair_conf) == 1
    assert pair_conf[0]["cardinality"] == "UNKNOWN"
    assert pair_conf[0]["directional_lattice"]["has_conflict"] is True
    assert len(res_conf["extracted_facts"]["factored_diagnostics"]["lattice_conflicts"]) == 1


def test_e2e_possessive_exclusion_and_ambiguous_coref_unresolved(
    factored_lattice_pipeline: TextToERDPipeline,
) -> None:
    # Possessive attaches attribute only; never creates spurious relationship
    res_poss = factored_lattice_pipeline.run(
        "A university has multiple departments. Each department tracks its budget."
    )
    validate_extracted_facts(res_poss["extracted_facts"])
    validate_relational_schema(res_poss["relational_schema"])
    facts = res_poss["extracted_facts"]
    ents = {e["id"]: e["canonical_hint"] for e in facts["entities"]}
    # Only university-department relationship exists; no possessive-induced pair
    assert len(facts["relationships"]) == 1
    budget_attrs = [a for a in facts["attributes"] if "budget" in a["raw_name"].lower()]
    assert budget_attrs and ents[budget_attrs[0]["entity_id"]] == "department"

    # Ambiguous plural pronoun ("They") with two plural antecedents must remain unresolved
    res_ambig = factored_lattice_pipeline.run(
        "Managers supervise engineers. They sign reports."
    )
    validate_extracted_facts(res_ambig["extracted_facts"])
    for ent in res_ambig["extracted_facts"]["entities"]:
        for ev in ent["evidence"]:
            assert ev.get("text", "").lower() != "they"
