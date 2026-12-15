"""Tests for the closed_world_many cardinality resolution policy and strict baseline parity."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.engine import (
    generate_relational_schema,
    to_conceptual_mermaid_erd,
    to_mermaid_erd,
    to_sql_ddl,
    validate_extracted_facts,
    validate_relational_schema,
)
from src.engine.directional_lattice import (
    DEFAULT_CARDINALITY_POLICY,
    aggregate_directional_observations,
    map_lattice_to_cardinality,
    resolve_lattice_cardinality,
)
from src.engine.schema_generator import (
    apply_cardinality_overrides,
    reconcile_entity_pair_relationships,
)
from src.inference.pipeline import (
    CARDINALITY_POLICY_ENV_VAR,
    DEFAULT_FACTORED_REL_MODEL_DIR,
    TextToERDPipeline,
    resolve_cardinality_policy,
)

FACTORED_CKPT = Path(DEFAULT_FACTORED_REL_MODEL_DIR)


def _make_obs(
    src: str,
    tgt: str,
    *,
    exist_yes: float = 0.99,
    d12: tuple[float, float, float] = (0.01, 0.01, 0.98),
    d21: tuple[float, float, float] = (0.01, 0.01, 0.98),
    sent_idx: int = 0,
    clause_idx: int = 0,
    text: str = "sample",
) -> dict[str, Any]:
    d12_probs = {"ONE": d12[0], "MANY": d12[1], "UNKNOWN": d12[2]}
    d21_probs = {"ONE": d21[0], "MANY": d21[1], "UNKNOWN": d21[2]}
    d12_lbl = max(d12_probs, key=lambda k: d12_probs[k])
    d21_lbl = max(d21_probs, key=lambda k: d21_probs[k])
    return {
        "source_entity_id": src,
        "target_entity_id": tgt,
        "exist": "YES" if exist_yes >= 0.50 else "NO",
        "exist_probs": {"NO": round(1.0 - exist_yes, 6), "YES": exist_yes},
        "dir_12": d12_lbl,
        "dir_12_raw": d12_lbl,
        "dir_12_probs": d12_probs,
        "dir_21": d21_lbl,
        "dir_21_raw": d21_lbl,
        "dir_21_probs": d21_probs,
        "clause_index": clause_idx,
        "evidence": {
            "sentence_index": sent_idx,
            "start_char": 0,
            "end_char": len(text),
            "text": text,
        },
    }


def _check_sqlite_ddl(ddl: str) -> None:
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(ddl)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. Exhaustive 9-cell mapping + CONFLICT + NO_RELATION under both policies
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "dir_12,dir_21,expected_cw,expected_res,expected_inv,expected_strict",
    [
        ("ONE", "ONE", "1:1", "explicit", None, "1:1"),
        ("MANY", "ONE", "1:N", "explicit", None, "1:N"),
        ("ONE", "MANY", "N:1", "explicit", None, "N:1"),
        ("MANY", "MANY", "M:N", "explicit", None, "M:N"),
        ("MANY", "UNKNOWN", "1:N", "inferred_one_sided_many", "dir_21", "UNKNOWN"),
        ("UNKNOWN", "MANY", "N:1", "inferred_one_sided_many", "dir_12", "UNKNOWN"),
        ("ONE", "UNKNOWN", "UNKNOWN", "unresolved_unknown", None, "UNKNOWN"),
        ("UNKNOWN", "ONE", "UNKNOWN", "unresolved_unknown", None, "UNKNOWN"),
        ("UNKNOWN", "UNKNOWN", "UNKNOWN", "unresolved_unknown", None, "UNKNOWN"),
        ("CONFLICT", "MANY", "UNKNOWN", "conflict", None, "UNKNOWN"),
        ("MANY", "CONFLICT", "UNKNOWN", "conflict", None, "UNKNOWN"),
        ("CONFLICT", "UNKNOWN", "UNKNOWN", "conflict", None, "UNKNOWN"),
    ],
)
def test_all_directional_mappings_closed_world_vs_strict(
    dir_12: str,
    dir_21: str,
    expected_cw: str,
    expected_res: str,
    expected_inv: str | None,
    expected_strict: str,
) -> None:
    cw = resolve_lattice_cardinality("YES", dir_12, dir_21, policy="closed_world_many")
    assert cw["cardinality"] == expected_cw
    assert cw["cardinality_policy"] == "closed_world_many"
    assert cw["cardinality_resolution"] == expected_res
    assert cw["inferred_inverse_direction"] == expected_inv
    assert cw["original_dir_12"] == dir_12
    assert cw["original_dir_21"] == dir_21

    assert map_lattice_to_cardinality("YES", dir_12, dir_21, policy="closed_world_many") == expected_cw
    assert map_lattice_to_cardinality("YES", dir_12, dir_21, policy="strict") == expected_strict
    assert map_lattice_to_cardinality("NO", dir_12, dir_21, policy="closed_world_many") == "NO_RELATION"


def test_policy_resolution_defaults_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(CARDINALITY_POLICY_ENV_VAR, raising=False)
    assert DEFAULT_CARDINALITY_POLICY == "closed_world_many"
    assert resolve_cardinality_policy() == "closed_world_many"
    assert resolve_cardinality_policy("strict") == "strict"

    monkeypatch.setenv(CARDINALITY_POLICY_ENV_VAR, "strict")
    assert resolve_cardinality_policy() == "strict"

    with pytest.raises(ValueError, match="Unsupported"):
        resolve_cardinality_policy("invalid_policy")


# ---------------------------------------------------------------------------
# 2. Raw directional predictions & probabilities remain untouched
# ---------------------------------------------------------------------------

def test_raw_predictions_and_probabilities_preserved_when_inferred() -> None:
    obs = _make_obs(
        "ent_1",
        "ent_2",
        exist_yes=0.998,
        d12=(0.001, 0.997, 0.002),
        d21=(0.002, 0.003, 0.995),
        text="A university has many hostel blocks.",
    )
    agg = aggregate_directional_observations(
        [obs],
        canon_src="ent_1",
        canon_tgt="ent_2",
        cardinality_policy="closed_world_many",
    )
    assert agg["cardinality"] == "1:N"
    assert agg["cardinality_policy"] == "closed_world_many"
    assert agg["cardinality_resolution"] == "inferred_one_sided_many"
    assert agg["inferred_inverse_direction"] == "dir_21"
    # Raw directional bounds and raw probabilities MUST remain intact
    assert agg["dir_12"] == "MANY"
    assert agg["dir_21"] == "UNKNOWN"
    assert agg["dir_12_confidence"] == pytest.approx(0.997, abs=1e-4)
    assert agg["dir_21_confidence"] == pytest.approx(0.995, abs=1e-4)
    assert agg["cardinality_confidence"] == pytest.approx(0.997, abs=1e-4)
    stored_obs = agg["observations"][0]
    assert stored_obs["dir_12_probs"] == {"ONE": 0.001, "MANY": 0.997, "UNKNOWN": 0.002}
    assert stored_obs["dir_21_probs"] == {"ONE": 0.002, "MANY": 0.003, "UNKNOWN": 0.995}
    assert stored_obs["exist_probs"] == {"NO": 0.002, "YES": 0.998}


# ---------------------------------------------------------------------------
# 3. Cross-sentence M:N preservation & Entity-order reversal symmetry
# ---------------------------------------------------------------------------

def test_cross_sentence_mn_not_prematurely_collapsed_under_closed_world() -> None:
    # Sentence 0: A -> B (MANY, UNKNOWN); Sentence 1: B -> A (MANY, UNKNOWN)
    obs0 = _make_obs(
        "ent_1", "ent_2", d12=(0.01, 0.98, 0.01), d21=(0.01, 0.01, 0.98),
        sent_idx=0, text="A student enrolls in many courses.",
    )
    obs1 = _make_obs(
        "ent_2", "ent_1", d12=(0.01, 0.97, 0.02), d21=(0.01, 0.02, 0.97),
        sent_idx=1, text="A course can have many students.",
    )
    raw_rels = [
        {
            "id": "rel_1",
            "source_entity_id": "ent_1",
            "target_entity_id": "ent_2",
            "predicate_text": "enrolls in",
            "cardinality": "UNKNOWN",
            "cardinality_confidence": 0.98,
            "existence_confidence": 0.99,
            "evidence": obs0["evidence"],
            "directional_lattice": aggregate_directional_observations(
                [obs0], canon_src="ent_1", canon_tgt="ent_2", cardinality_policy="strict"
            ),
        },
        {
            "id": "rel_2",
            "source_entity_id": "ent_2",
            "target_entity_id": "ent_1",
            "predicate_text": "has",
            "cardinality": "UNKNOWN",
            "cardinality_confidence": 0.97,
            "existence_confidence": 0.99,
            "evidence": obs1["evidence"],
            "directional_lattice": aggregate_directional_observations(
                [obs1], canon_src="ent_2", canon_tgt="ent_1", cardinality_policy="strict"
            ),
        },
    ]
    reconciled = reconcile_entity_pair_relationships(
        raw_rels,
        use_factored_lattice=True,
        cardinality_policy="closed_world_many",
    )
    assert len(reconciled) == 1
    r = reconciled[0]
    assert r["cardinality"] == "M:N"
    assert r["cardinality_resolution"] == "explicit"
    assert r["inferred_inverse_direction"] is None
    assert r["directional_lattice"]["dir_12"] == "MANY"
    assert r["directional_lattice"]["dir_21"] == "MANY"


def test_entity_order_reversal_produces_equivalent_fk() -> None:
    # Forward: student -> course (MANY, UNKNOWN) => 1:N => FK on course referencing student
    obs_fwd = _make_obs("ent_1", "ent_2", d12=(0.01, 0.98, 0.01), d21=(0.01, 0.01, 0.98))
    rel_fwd = reconcile_entity_pair_relationships(
        [{
            "id": "rel_1",
            "source_entity_id": "ent_1",
            "target_entity_id": "ent_2",
            "predicate_text": "enrolls in",
            "cardinality": "UNKNOWN",
            "cardinality_confidence": 0.98,
            "existence_confidence": 0.99,
            "evidence": obs_fwd["evidence"],
            "directional_lattice": aggregate_directional_observations(
                [obs_fwd], canon_src="ent_1", canon_tgt="ent_2", cardinality_policy="strict"
            ),
        }],
        use_factored_lattice=True,
        cardinality_policy="closed_world_many",
    )[0]
    assert rel_fwd["cardinality"] == "1:N"
    assert rel_fwd["cardinality_resolution"] == "inferred_one_sided_many"
    assert rel_fwd["inferred_inverse_direction"] == "dir_21"

    # Reversed: course -> student (UNKNOWN, MANY) => N:1 => FK on course referencing student
    obs_rev = _make_obs("ent_2", "ent_1", d12=(0.01, 0.01, 0.98), d21=(0.01, 0.98, 0.01))
    rel_rev = reconcile_entity_pair_relationships(
        [{
            "id": "rel_1",
            "source_entity_id": "ent_2",
            "target_entity_id": "ent_1",
            "predicate_text": "taken by",
            "cardinality": "UNKNOWN",
            "cardinality_confidence": 0.98,
            "existence_confidence": 0.99,
            "evidence": obs_rev["evidence"],
            "directional_lattice": aggregate_directional_observations(
                [obs_rev], canon_src="ent_2", canon_tgt="ent_1", cardinality_policy="strict"
            ),
        }],
        use_factored_lattice=True,
        cardinality_policy="closed_world_many",
    )[0]
    assert rel_rev["cardinality"] == "N:1"
    assert rel_rev["cardinality_resolution"] == "inferred_one_sided_many"
    assert rel_rev["inferred_inverse_direction"] == "dir_12"

    def _schema_fks(rel: dict) -> list[tuple[str, str]]:
        facts = {
            "schema_version": "1.0.0",
            "input": {"raw_text": "sample", "sentences": ["sample"]},
            "entities": [
                {"id": "ent_1", "raw_name": "student", "canonical_hint": "student", "confidence": 0.99, "evidence": []},
                {"id": "ent_2", "raw_name": "course", "canonical_hint": "course", "confidence": 0.99, "evidence": []},
            ],
            "attributes": [],
            "relationships": [rel],
            "ambiguities": [],
        }
        sc = generate_relational_schema(facts)
        validate_relational_schema(sc)
        tname = {t["id"]: t["name"] for t in sc["tables"]}
        return [(tname[fk["from_table_id"]], tname[fk["to_table_id"]]) for fk in sc["foreign_keys"]]

    assert _schema_fks(rel_fwd) == [("course", "student")]
    assert _schema_fks(rel_rev) == [("course", "student")]


# ---------------------------------------------------------------------------
# 4. /api/rebuild-schema preserves inferred cardinality unless overridden
# ---------------------------------------------------------------------------

def test_rebuild_schema_preserves_inferred_cardinality_unless_overridden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TEXT_TO_ERD_INTERNAL_SECRET", raising=False)
    s0 = "A university has many hostel blocks."
    s1 = "Hostel blocks link wards."
    raw_text = f"{s0} {s1}"
    obs = _make_obs(
        "ent_1", "ent_2", d12=(0.01, 0.98, 0.01), d21=(0.01, 0.01, 0.98),
        sent_idx=0, text=s0,
    )
    inferred_rel = reconcile_entity_pair_relationships(
        [{
            "id": "rel_1",
            "source_entity_id": "ent_1",
            "target_entity_id": "ent_2",
            "predicate_text": "has",
            "cardinality": "UNKNOWN",
            "cardinality_confidence": 0.98,
            "existence_confidence": 0.99,
            "evidence": obs["evidence"],
            "directional_lattice": aggregate_directional_observations(
                [obs], canon_src="ent_1", canon_tgt="ent_2", cardinality_policy="strict"
            ),
        }],
        use_factored_lattice=True,
        cardinality_policy="closed_world_many",
    )[0]
    unk_rel = {
        "id": "rel_2",
        "source_entity_id": "ent_2",
        "target_entity_id": "ent_3",
        "predicate_text": "links",
        "cardinality": "UNKNOWN",
        "cardinality_confidence": 0.95,
        "existence_confidence": 0.98,
        "cardinality_policy": "closed_world_many",
        "cardinality_resolution": "unresolved_unknown",
        "inferred_inverse_direction": None,
        "evidence": {"sentence_index": 1, "start_char": len(s0) + 1, "end_char": len(raw_text), "text": s1},
    }
    facts = {
        "schema_version": "1.0.0",
        "input": {"raw_text": raw_text, "sentences": [s0, s1]},
        "entities": [
            {"id": "ent_1", "raw_name": "university", "canonical_hint": "university", "confidence": 0.99, "evidence": []},
            {"id": "ent_2", "raw_name": "hostel block", "canonical_hint": "hostel_block", "confidence": 0.99, "evidence": []},
            {"id": "ent_3", "raw_name": "ward", "canonical_hint": "ward", "confidence": 0.99, "evidence": []},
        ],
        "attributes": [],
        "relationships": [inferred_rel, unk_rel],
        "ambiguities": [],
    }

    client = TestClient(app)

    # Override ONLY rel_2 -> rel_1 inferred 1:N must remain intact!
    resp1 = client.post(
        "/api/rebuild-schema",
        json={"extracted_facts": facts, "cardinality_overrides": {"rel_2": "M:N"}},
    )
    assert resp1.status_code == 200
    body1 = resp1.json()
    rels1 = {r["id"]: r for r in body1["extracted_facts"]["relationships"]}
    assert rels1["rel_1"]["cardinality"] == "1:N"
    assert rels1["rel_1"]["cardinality_resolution"] == "inferred_one_sided_many"
    assert rels1["rel_1"]["inferred_inverse_direction"] == "dir_21"
    assert rels1["rel_2"]["cardinality"] == "M:N"
    assert rels1["rel_2"]["cardinality_resolution"] == "user_override"
    rc_by_rel = {rc["source_relationship_id"]: rc for rc in body1["relational_schema"]["relationship_constraints"]}
    assert rc_by_rel["rel_1"]["cardinality"] == "1:N"
    assert rc_by_rel["rel_1"]["cardinality_resolution"] == "inferred_one_sided_many"
    assert rc_by_rel["rel_2"]["cardinality"] == "M:N"
    assert rc_by_rel["rel_2"]["cardinality_resolution"] == "user_override"

    # Explicitly overriding rel_1 from inferred 1:N to M:N must update schema to junction table
    resp2 = client.post(
        "/api/rebuild-schema",
        json={"extracted_facts": facts, "cardinality_overrides": {"rel_1": "M:N"}},
    )
    assert resp2.status_code == 200
    body2 = resp2.json()
    rels2 = {r["id"]: r for r in body2["extracted_facts"]["relationships"]}
    assert rels2["rel_1"]["cardinality"] == "M:N"
    assert rels2["rel_1"]["cardinality_resolution"] == "user_override"
    assert any(t["is_junction"] for t in body2["relational_schema"]["tables"])

    # Explicitly overriding rel_1 to UNKNOWN removes the physical FK
    resp3 = client.post(
        "/api/rebuild-schema",
        json={"extracted_facts": facts, "cardinality_overrides": {"rel_1": "UNKNOWN"}},
    )
    assert resp3.status_code == 200
    body3 = resp3.json()
    assert len(body3["relational_schema"]["foreign_keys"]) == 0
    assert any(u["source_relationship_id"] == "rel_1" for u in body3["relational_schema"]["unresolved_relationships"])


def test_health_endpoint_exposes_cardinality_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.api.main import get_pipeline
    from src.inference.pipeline import INFERENCE_BACKEND_ENV_VAR, REL_ARCH_ENV_VAR

    get_pipeline.cache_clear()
    monkeypatch.setenv(INFERENCE_BACKEND_ENV_VAR, "onnx")
    monkeypatch.delenv(CARDINALITY_POLICY_ENV_VAR, raising=False)
    client = TestClient(app)

    # Wave 3 six-class fallback must NOT silently report closed_world_many
    monkeypatch.delenv(REL_ARCH_ENV_VAR, raising=False)
    r_six = client.get("/api/health")
    assert r_six.status_code == 200
    body_six = r_six.json()
    assert body_six["rel_architecture"] == "six_class"
    assert body_six["cardinality_policy"] == "six_class_direct"
    # `models_loaded` is only reported once model files are present; health must never load them.
    assert body_six.get("models_loaded", False) is False

    # Factored ONNX explicitly selected -> reports closed_world_many (default) and strict
    monkeypatch.setenv(REL_ARCH_ENV_VAR, "factored")
    r = client.get("/api/health")
    assert r.status_code == 200
    body_cw = r.json()
    assert body_cw["rel_architecture"] == "factored"
    assert body_cw["rel_runtime"] == "onnx"
    assert body_cw["cardinality_policy"] == "closed_world_many"
    assert Path(body_cw["rel_model"]) == Path("models/onnx/relation_factored_stage2")
    assert body_cw.get("models_loaded", False) is False

    monkeypatch.setenv(CARDINALITY_POLICY_ENV_VAR, "strict")
    r2 = client.get("/api/health")
    assert r2.status_code == 200
    assert r2.json()["cardinality_policy"] == "strict"


# ---------------------------------------------------------------------------
# 5. End-to-End Factored Pipeline Tests (real local checkpoint)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def closed_world_pipeline() -> TextToERDPipeline:
    if not FACTORED_CKPT.exists():
        pytest.skip("Factored checkpoint not available locally.")
    return TextToERDPipeline(
        inference_backend="onnx",
        rel_architecture="factored",
        factored_rel_model_dir=FACTORED_CKPT,
        use_factored_lattice=True,
        cardinality_policy="closed_world_many",
    )


@pytest.fixture(scope="module")
def strict_pipeline() -> TextToERDPipeline:
    if not FACTORED_CKPT.exists():
        pytest.skip("Factored checkpoint not available locally.")
    return TextToERDPipeline(
        inference_backend="onnx",
        rel_architecture="factored",
        factored_rel_model_dir=FACTORED_CKPT,
        use_factored_lattice=True,
        cardinality_policy="strict",
    )


def _fk_pairs(res: dict) -> set[tuple[str, str]]:
    sc = res["relational_schema"]
    tname = {t["id"]: t["name"] for t in sc["tables"]}
    return {(tname[fk["from_table_id"]], tname[fk["to_table_id"]]) for fk in sc["foreign_keys"]}


def test_e2e_university_hostel_floor_room_person_hierarchy(
    closed_world_pipeline: TextToERDPipeline,
    strict_pipeline: TextToERDPipeline,
) -> None:
    text = (
        "A University has many Hostel Blocks. "
        "A Hostel Blocks can have many floors. "
        "A Floor has many number of rooms. "
        "A room can accomodate a lot of people."
    )
    res_cw = closed_world_pipeline.run(text)
    validate_extracted_facts(res_cw["extracted_facts"])
    validate_relational_schema(res_cw["relational_schema"])
    _check_sqlite_ddl(res_cw["sql_ddl"])

    facts_cw = res_cw["extracted_facts"]
    sc_cw = res_cw["relational_schema"]
    assert facts_cw["factored_diagnostics"]["cardinality_policy"] == "closed_world_many"
    assert len(sc_cw["unresolved_relationships"]) == 0
    assert len(facts_cw["relationships"]) == 4

    for rel in facts_cw["relationships"]:
        assert rel["cardinality"] == "1:N"
        assert rel["cardinality_policy"] == "closed_world_many"
        assert rel["cardinality_resolution"] == "inferred_one_sided_many"
        assert rel["inferred_inverse_direction"] == "dir_21"
        # Raw directional bounds remain MANY + UNKNOWN
        assert rel["directional_lattice"]["dir_12"] == "MANY"
        assert rel["directional_lattice"]["dir_21"] == "UNKNOWN"

    expected_fks = {
        ("hostel_block", "university"),
        ("floor", "hostel_block"),
        ("room", "floor"),
        ("person", "room"),
    }
    assert _fk_pairs(res_cw) == expected_fks
    # Consistent across schema metadata, conceptual ERD, physical ERD, and SQL DDL
    assert len(sc_cw["relationship_constraints"]) == 4
    assert all(rc["cardinality"] == "1:N" and rc["cardinality_resolution"] == "inferred_one_sided_many" for rc in sc_cw["relationship_constraints"])
    for mermaid in (res_cw["mermaid_erd"], res_cw["conceptual_mermaid_erd"]):
        assert "||--o{" in mermaid
        assert "UNRESOLVED_CONCEPTUAL" not in mermaid
    assert "FOREIGN KEY (university_id) REFERENCES university" in res_cw["sql_ddl"]
    assert "FOREIGN KEY (hostel_block_id) REFERENCES hostel_block" in res_cw["sql_ddl"]
    assert "FOREIGN KEY (floor_id) REFERENCES floor" in res_cw["sql_ddl"]
    assert "FOREIGN KEY (room_id) REFERENCES room" in res_cw["sql_ddl"]

    # Strict baseline still produces 4 UNKNOWN conceptual links and 0 FKs
    res_st = strict_pipeline.run(text)
    assert len(res_st["relational_schema"]["foreign_keys"]) == 0
    assert len(res_st["relational_schema"]["unresolved_relationships"]) == 4


def test_e2e_student_course_one_sided_and_two_sided(
    closed_world_pipeline: TextToERDPipeline,
) -> None:
    # One-sided -> inferred 1:N with FK course -> student
    res_one = closed_world_pipeline.run("A student enrolls in many courses.")
    validate_extracted_facts(res_one["extracted_facts"])
    validate_relational_schema(res_one["relational_schema"])
    _check_sqlite_ddl(res_one["sql_ddl"])
    rels_one = res_one["extracted_facts"]["relationships"]
    assert len(rels_one) == 1
    assert rels_one[0]["cardinality"] == "1:N"
    assert rels_one[0]["cardinality_resolution"] == "inferred_one_sided_many"
    assert _fk_pairs(res_one) == {("course", "student")}
    assert not any(t["is_junction"] for t in res_one["relational_schema"]["tables"])

    # Reversed passive voice -> inferred N:1 with EXACT SAME FK course -> student
    res_rev = closed_world_pipeline.run("Many courses are taken by a student.")
    validate_extracted_facts(res_rev["extracted_facts"])
    validate_relational_schema(res_rev["relational_schema"])
    _check_sqlite_ddl(res_rev["sql_ddl"])
    rels_rev = res_rev["extracted_facts"]["relationships"]
    assert len(rels_rev) == 1
    assert rels_rev[0]["cardinality"] == "N:1"
    assert rels_rev[0]["cardinality_resolution"] == "inferred_one_sided_many"
    assert rels_rev[0]["inferred_inverse_direction"] == "dir_12"
    assert _fk_pairs(res_rev) == {("course", "student")}

    # Two-sided cross-sentence -> explicit M:N with junction table!
    res_two = closed_world_pipeline.run(
        "A student enrolls in many courses. A course can have many students."
    )
    validate_extracted_facts(res_two["extracted_facts"])
    validate_relational_schema(res_two["relational_schema"])
    _check_sqlite_ddl(res_two["sql_ddl"])
    rels_two = res_two["extracted_facts"]["relationships"]
    assert len(rels_two) == 1
    assert rels_two[0]["cardinality"] == "M:N"
    assert rels_two[0]["cardinality_resolution"] == "explicit"
    assert rels_two[0]["inferred_inverse_direction"] is None
    assert any(t["is_junction"] for t in res_two["relational_schema"]["tables"])
    assert "}o--o{" in res_two["conceptual_mermaid_erd"]


def test_e2e_one_unknown_and_unknown_unknown_stay_unresolved(
    closed_world_pipeline: TextToERDPipeline,
) -> None:
    # ONE + UNKNOWN must stay UNKNOWN (never promoted to 1:1 or 1:N)
    res_one_unk = closed_world_pipeline.run(
        "Each satellite transmits telemetry to a single ground station."
    )
    validate_extracted_facts(res_one_unk["extracted_facts"])
    validate_relational_schema(res_one_unk["relational_schema"])
    assert len(res_one_unk["relational_schema"]["foreign_keys"]) == 0
    assert len(res_one_unk["relational_schema"]["unresolved_relationships"]) >= 1

    # UNKNOWN + UNKNOWN stays UNKNOWN
    res_unk = closed_world_pipeline.run("A library manages books and members.")
    validate_extracted_facts(res_unk["extracted_facts"])
    validate_relational_schema(res_unk["relational_schema"])
    assert len(res_unk["relational_schema"]["foreign_keys"]) == 0
    assert len(res_unk["relational_schema"]["unresolved_relationships"]) == 2
