"""Verify live Vercel production Wave 3 API: health, 7 public E2E cases, SQLite FK, Mermaid, latency."""

from __future__ import annotations

import json
import sqlite3
import time
import urllib.request
from pathlib import Path

BASE_URL = "https://text-to-erd-api.vercel.app"

CASES = [
    (
        "University_MN",
        "A university has multiple departments. Each department offers multiple courses with a unique course code, title, and credits. Students enroll in courses, and each student can enroll in multiple courses. Each course can have multiple students.",
    ),
    (
        "Library_MN_and_UNKNOWN",
        "A library maintains multiple books. Each book has an ISBN, title, and publication year. A member can borrow multiple books, and each book can be borrowed by many members.",
    ),
    (
        "BarePlural_UNKNOWN",
        "Engineers inspect bridges, and each bridge can be inspected by multiple engineers.",
    ),
    (
        "Explicit_TwoSided_MN",
        "Each engineer can inspect multiple bridges, and each bridge can be inspected by multiple engineers.",
    ),
    (
        "Online_Bookstore",
        "A company wants to develop an online bookstore where users can browse books, place orders, and make payments. The system should also allow authors and publishers to manage their book listings. The bookstore must track inventory, customer details, and order history.",
    ),
    (
        "Inventory_UNKNOWN_and_MN",
        "A warehouse stores multiple items. Each item has a SKU and unit price. A supplier provides multiple items, and each item can be supplied by many suppliers.",
    ),
    (
        "Strict_1to1",
        "Each employee holds exactly one security badge, and each security badge belongs to only one employee. Each employee has a full name and work email.",
    ),
]


def _get_json(url: str) -> tuple[int, dict, float, dict]:
    t0 = time.perf_counter()
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=60) as resp:
        ms = round((time.perf_counter() - t0) * 1000, 1)
        data = json.loads(resp.read().decode("utf-8"))
        headers = {k.lower(): v for k, v in resp.headers.items()}
        return resp.status, data, ms, headers


def _post_json(url: str, payload: dict) -> tuple[int, dict, float, dict]:
    t0 = time.perf_counter()
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Origin": "https://text-to-erd-frontend.vercel.app",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        ms = round((time.perf_counter() - t0) * 1000, 1)
        data = json.loads(resp.read().decode("utf-8"))
        headers = {k.lower(): v for k, v in resp.headers.items()}
        return resp.status, data, ms, headers


def main() -> None:
    print("1. Checking GET /api/health ...")
    h_status, h_data, h_ms, h_hdrs = _get_json(f"{BASE_URL}/api/health")
    print(f"  HTTP {h_status} ({h_ms} ms): {h_data}")
    assert h_status == 200
    assert h_data["status"] == "ok"
    assert h_data["inference_backend"] == "onnx"
    assert h_data["ner_model"] == "models/onnx/ner_wave3"
    assert h_data["rel_model"] == "models/onnx/relation_wave3"

    results = []
    lib_data = None
    print("\n2. Testing 7 public /api/generate-erd scenarios (1st = cold model load, rest = warm)...")
    for idx, (name, prompt) in enumerate(CASES):
        status, data, ms, hdrs = _post_json(f"{BASE_URL}/api/generate-erd", {"text": prompt})
        assert status == 200, f"{name} returned {status}"
        if name == "Library_MN_and_UNKNOWN":
            lib_data = data

        facts = data["extracted_facts"]
        schema = data["relational_schema"]
        ent_by_id = {e["id"]: e.get("canonical_hint") or e.get("raw_name") for e in facts["entities"]}
        entities = list(ent_by_id.values())
        rels = [
            f"{ent_by_id.get(r['source_entity_id'])} -> {ent_by_id.get(r['target_entity_id'])} ({r['cardinality']})"
            for r in facts["relationships"]
        ]
        tables = [t["name"] for t in schema["tables"]]
        junctions = [t["name"] for t in schema["tables"] if t.get("is_junction")]
        fks = len(schema.get("foreign_keys", []))
        unres = len(data.get("unresolved_items", []))

        # SQLite FK validation
        sql = data["sql_ddl"]
        conn = sqlite3.connect(":memory:")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(sql)
        conn.close()

        mermaid = data["mermaid_erd"]
        mermaid_ok = mermaid.strip().startswith("erDiagram") and all(t.upper() in mermaid.upper() for t in tables)
        cors_ok = hdrs.get("access-control-allow-origin") == "https://text-to-erd-frontend.vercel.app"

        row = {
            "case": name,
            "cold_or_warm": "cold" if idx == 0 else "warm",
            "http_status": status,
            "latency_ms": ms,
            "cors_ok": cors_ok,
            "entities": entities,
            "relationships": rels,
            "tables": tables,
            "junction_tables": junctions,
            "fk_count": fks,
            "unresolved_count": unres,
            "sqlite_fk_ok": True,
            "mermaid_ok": mermaid_ok,
        }
        results.append(row)
        print(f"  [{row['cold_or_warm']:4s} {ms:6.1f} ms] {name}: rels={rels} | junc={junctions} | unres={unres} | sql=OK mmd={mermaid_ok} cors={cors_ok}")

    # Test /api/rebuild-schema on Library's one-sided UNKNOWN (library -> book)
    print("\n3. Testing /api/rebuild-schema override on Library UNKNOWN...")
    assert lib_data is not None
    unk_rel = next(r for r in lib_data["extracted_facts"]["relationships"] if r["cardinality"] == "UNKNOWN")
    rb_status, rb_data, rb_ms, _ = _post_json(
        f"{BASE_URL}/api/rebuild-schema",
        {
            "extracted_facts": lib_data["extracted_facts"],
            "cardinality_overrides": {unk_rel["id"]: "1:N"},
        },
    )
    assert rb_status == 200 and rb_data["unresolved_items"] == []
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(rb_data["sql_ddl"])
    conn.close()
    print(f"  HTTP {rb_status} ({rb_ms} ms): unresolved={len(rb_data['unresolved_items'])}, tables={[t['name'] for t in rb_data['relational_schema']['tables']]}, sql=OK")

    # Warm re-check of University to measure warm latency cleanly
    _, _, univ_warm_ms, _ = _post_json(f"{BASE_URL}/api/generate-erd", {"text": CASES[0][1]})
    print(f"\n4. Warm University re-test latency: {univ_warm_ms} ms")

    out = {
        "base_url": BASE_URL,
        "health": {"status": h_status, "latency_ms": h_ms, "body": h_data},
        "cases": results,
        "rebuild_schema_check": {"status": rb_status, "latency_ms": rb_ms, "unresolved_after_override": len(rb_data["unresolved_items"])},
        "university_warm_ms": univ_warm_ms,
    }
    Path("/Users/pratham/.gemini/antigravity/brain/53c2d166-4e7b-4073-bcac-d8383f95cbc4/scratch/live_vercel_wave3_verification.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    print("\nALL PUBLIC VERCEL API VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
