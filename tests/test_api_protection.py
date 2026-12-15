"""Tests for FastAPI backend abuse protection, payload hardening, and CPU timing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time
from typing import Any

from fastapi.testclient import TestClient

from src.api import main as api_main
from src.api.main import (
    BACKEND_CPU_MS_HEADER,
    INTERNAL_API_SECRET_ENV_VAR,
    INTERNAL_API_SECRET_HEADER,
    MAX_REQUEST_BODY_BYTES,
    app,
    get_pipeline,
)


def _sample_facts() -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "input": {
            "raw_text": "A library has books.",
            "sentences": [
                {
                    "sentence_index": 0,
                    "text": "A library has books.",
                    "start_char": 0,
                    "end_char": 20,
                }
            ],
        },
        "entities": [
            {
                "id": "ent_1",
                "raw_name": "library",
                "canonical_hint": "library",
                "confidence": 0.95,
                "evidence": [],
            },
            {
                "id": "ent_2",
                "raw_name": "book",
                "canonical_hint": "book",
                "confidence": 0.95,
                "evidence": [],
            },
        ],
        "attributes": [],
        "relationships": [
            {
                "id": "rel_1",
                "source_entity_id": "ent_1",
                "target_entity_id": "ent_2",
                "predicate_text": "has",
                "cardinality": "UNKNOWN",
                "cardinality_confidence": 0.5,
                "existence_confidence": 0.9,
                "evidence": {
                    "text": "A library has books.",
                    "start_char": 0,
                    "end_char": 20,
                    "sentence_index": 0,
                },
            }
        ],
        "ambiguities": [],
    }


def _stub_pipeline_result() -> dict[str, Any]:
    facts = _sample_facts()
    return {
        "extracted_facts": facts,
        "relational_schema": {
            "tables": [],
            "foreign_keys": [],
            "relationship_constraints": [],
            "unresolved_items": [],
            "diagnostics": [],
        },
        "sql_ddl": "CREATE TABLE library (library_id INTEGER PRIMARY KEY);",
        "mermaid_erd": "erDiagram\n    LIBRARY {\n        int library_id PK\n    }",
        "conceptual_mermaid_erd": "erDiagram\n    LIBRARY {\n        int library_id PK\n    }",
    }


def test_direct_unauthenticated_requests_rejected_403_before_model_load(monkeypatch):
    monkeypatch.setenv(INTERNAL_API_SECRET_ENV_VAR, "super-secret-internal-token-123")
    calls = {"pipeline_loaded": 0}

    class _StubPipe:
        def run(self, text: str) -> dict[str, Any]:
            # Burn a tiny amount of real CPU
            sum(i * i for i in range(5000))
            return _stub_pipeline_result()

    def _fake_get_pipeline():
        calls["pipeline_loaded"] += 1
        return _StubPipe()

    monkeypatch.setattr(api_main, "get_pipeline", _fake_get_pipeline)
    client = TestClient(app)

    # Missing header -> 403, pipeline never called
    r_missing = client.post(
        "/api/generate-erd", json={"text": "A library has many books."}
    )
    assert r_missing.status_code == 403
    assert calls["pipeline_loaded"] == 0

    # Wrong secret -> 403, pipeline never called
    r_wrong = client.post(
        "/api/generate-erd",
        headers={INTERNAL_API_SECRET_HEADER: "wrong-secret"},
        json={"text": "A library has many books."},
    )
    assert r_wrong.status_code == 403
    assert calls["pipeline_loaded"] == 0

    # Rebuild without secret -> 403
    r_rb_unauth = client.post(
        "/api/rebuild-schema",
        json={"extracted_facts": _sample_facts(), "cardinality_overrides": {"rel_1": "1:N"}},
    )
    assert r_rb_unauth.status_code == 403

    # Valid secret on generate-erd -> 200 + X-Backend-CPU-Ms header + exact contract
    r_ok = client.post(
        "/api/generate-erd",
        headers={INTERNAL_API_SECRET_HEADER: "super-secret-internal-token-123"},
        json={"text": "A library has many books."},
    )
    assert r_ok.status_code == 200
    assert calls["pipeline_loaded"] == 1
    assert BACKEND_CPU_MS_HEADER in r_ok.headers
    assert int(r_ok.headers[BACKEND_CPU_MS_HEADER]) >= 1
    assert set(r_ok.json().keys()) == {
        "extracted_facts",
        "relational_schema",
        "sql_ddl",
        "mermaid_erd",
        "conceptual_mermaid_erd",
        "unresolved_items",
        "diagnostics",
    }

    # Valid secret on rebuild-schema -> 200 (and no CPU billing header needed)
    r_rb_ok = client.post(
        "/api/rebuild-schema",
        headers={INTERNAL_API_SECRET_HEADER: "super-secret-internal-token-123"},
        json={"extracted_facts": _sample_facts(), "cardinality_overrides": {"rel_1": "1:N"}},
    )
    assert r_rb_ok.status_code == 200
    assert r_rb_ok.json()["unresolved_items"] == []


def test_production_env_fails_closed_when_internal_secret_missing(monkeypatch):
    monkeypatch.delenv(INTERNAL_API_SECRET_ENV_VAR, raising=False)
    monkeypatch.setenv("VERCEL_ENV", "production")
    client = TestClient(app)

    res = client.post("/api/generate-erd", json={"text": "A library has many books."})
    assert res.status_code == 503

    res_rb = client.post(
        "/api/rebuild-schema",
        json={"extracted_facts": _sample_facts(), "cardinality_overrides": {}},
    )
    assert res_rb.status_code == 503


def test_health_endpoint_is_lightweight_and_never_loads_models(monkeypatch):
    get_pipeline.cache_clear()

    def _forbid_init(*args, **kwargs):
        raise AssertionError("GET /api/health must never instantiate TextToERDPipeline!")

    monkeypatch.setattr(api_main, "TextToERDPipeline", _forbid_init)
    client = TestClient(app)

    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] in ("ok", "missing_models")
    if body["status"] == "ok":
        assert body["models_loaded"] is False


def test_oversized_request_body_returns_413(monkeypatch):
    monkeypatch.delenv(INTERNAL_API_SECRET_ENV_VAR, raising=False)
    monkeypatch.delenv("VERCEL_ENV", raising=False)
    client = TestClient(app)

    oversized_payload = '{"text":"' + ("a" * (MAX_REQUEST_BODY_BYTES + 1024)) + '"}'
    res = client.post(
        "/api/generate-erd",
        content=oversized_payload.encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    assert res.status_code == 413
    assert "64 KB" in res.json()["detail"]

    # Also test chunked streaming (no Content-Length header)
    def _chunk_stream():
        chunk = b"a" * 8192
        yield b'{"text":"'
        for _ in range(10):  # > 80 KB
            yield chunk
        yield b'"}'

    res_chunked = client.post(
        "/api/generate-erd",
        content=_chunk_stream(),
        headers={"Content-Type": "application/json"},
    )
    assert res_chunked.status_code == 413


def test_rebuild_schema_rejects_excessive_arrays_and_invalid_overrides(monkeypatch):
    monkeypatch.delenv(INTERNAL_API_SECRET_ENV_VAR, raising=False)
    monkeypatch.delenv("VERCEL_ENV", raising=False)
    client = TestClient(app)

    # Exceeds MAX_REBUILD_ENTITIES (60)
    too_many_entities = _sample_facts()
    too_many_entities["entities"] = [
        {"id": f"ent_{i}", "raw_name": f"e{i}", "canonical_hint": f"e{i}"}
        for i in range(61)
    ]
    r1 = client.post(
        "/api/rebuild-schema",
        json={"extracted_facts": too_many_entities, "cardinality_overrides": {}},
    )
    assert r1.status_code == 422

    # Exceeds MAX_REBUILD_OVERRIDES (150)
    too_many_overrides = {f"rel_{i}": "1:N" for i in range(151)}
    r2 = client.post(
        "/api/rebuild-schema",
        json={"extracted_facts": _sample_facts(), "cardinality_overrides": too_many_overrides},
    )
    assert r2.status_code == 422

    # Non-list relationships
    bad_facts = _sample_facts()
    bad_facts["relationships"] = "not-a-list"
    r3 = client.post(
        "/api/rebuild-schema",
        json={"extracted_facts": bad_facts, "cardinality_overrides": {}},
    )
    assert r3.status_code == 422


def test_concurrent_inference_requests_are_serialized_for_accurate_cpu_attribution(monkeypatch):
    monkeypatch.delenv(INTERNAL_API_SECRET_ENV_VAR, raising=False)
    monkeypatch.delenv("VERCEL_ENV", raising=False)

    overlap_detected = False
    active = 0

    class _CpuBurnPipe:
        def run(self, text: str) -> dict[str, Any]:
            nonlocal overlap_detected, active
            active += 1
            if active > 1:
                overlap_detected = True
            # Perform real CPU work (~15-30 ms)
            acc = 0
            for i in range(180_000):
                acc += i % 7
            time.sleep(0.01)
            active -= 1
            return _stub_pipeline_result()

    monkeypatch.setattr(api_main, "get_pipeline", lambda: _CpuBurnPipe())
    client = TestClient(app)

    def _call():
        return client.post(
            "/api/generate-erd", json={"text": "A university has many departments."}
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        responses = list(pool.map(lambda _: _call(), range(3)))

    assert not overlap_detected, "In-process inference lock must prevent overlapping CPU attribution"
    for r in responses:
        assert r.status_code == 200
        cpu_ms = int(r.headers[BACKEND_CPU_MS_HEADER])
        assert cpu_ms >= 1
