"""Read-only combined end-to-end validation: Production vs (Exp M1-A seed_7 + Wave 3 M2).

Runs 14 comprehensive end-to-end scenarios without modifying production configuration,
checkpoints, ONNX files, or datasets. Validates entities, attributes, relationships,
PK/FK constraints, junction tables, SQLite FK-enforced execution, and Mermaid syntax.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference.pipeline import TextToERDPipeline

PROD_M1 = ROOT / "models/ner_distilbert_smoke/best_model"
PROD_M2 = ROOT / "models/relation_distilbert_v2/best_model"
EXP_M1 = ROOT / "models/exp_ner_distilbert_curated_v1/seed_7/best_model"
EXP_M1_S42 = ROOT / "models/exp_ner_distilbert_curated_v1/seed_42/best_model"
EXP_M2 = ROOT / "models/exp_relation_wave3_contrastive_v1/best_model"

SCENARIOS: list[tuple[str, str, str]] = [
    (
        "01_University",
        "1:N + M:N junction + 'with' attr ownership",
        "A university has multiple departments. Each department offers multiple courses with a unique course code, title, and credits. Students enroll in courses, and each student can enroll in multiple courses. Each course can have multiple students.",
    ),
    (
        "02_Library",
        "One-sided UNKNOWN + two-sided M:N + attrs",
        "A library maintains multiple books. Each book has an ISBN, title, and publication year. A member can borrow multiple books, and each book can be borrowed by many members.",
    ),
    (
        "03_Hospital",
        "Multi-entity 1:N/N:1 + mediated NO_RELATION",
        "A hospital has multiple departments and employs many doctors. Each doctor belongs to one department. Patients schedule appointments with doctors, and each appointment belongs to one patient and one doctor.",
    ),
    (
        "04_E-Commerce",
        "1:N + M:N junction + unique natural attr",
        "Each customer has a unique email and name. A customer can place multiple orders, and each order belongs to one customer. An order contains multiple products, and each product can appear in many orders.",
    ),
    (
        "05_Inventory",
        "One-sided UNKNOWN + two-sided M:N + attrs",
        "A warehouse stores multiple items. Each item has a SKU and unit price. A supplier provides multiple items, and each item can be supplied by many suppliers.",
    ),
    (
        "06_Airline",
        "1:N + two-sided M:N junction + attrs",
        "An airline operates multiple flights. Each flight has a flight number and departure time. A passenger can book multiple flights, and each flight can carry many passengers.",
    ),
    (
        "07_Online_Bookstore",
        "Prose false-entity filter + UNKNOWN + 0 fabricated FKs",
        "A company wants to develop an online bookstore where users can browse books, place orders, and make payments. The system should also allow authors and publishers to manage their book listings. The bookstore must track inventory, customer details, and order history.",
    ),
    (
        "08_Book_Page_Chain",
        "Comma-spliced multi-clause + false Book->Line prevention",
        "A student has many book. A book has many pages, a page has many lines. A line has many words. A word has only one token.",
    ),
    (
        "09_Explicit_PK_Reconciliation",
        "Explicit student_id PK promotion without duplicate col",
        "A Teacher has multiple Students. A student has multiple subjects. A Student has a name, address, student id. A subject has multiple Chapters. A chapter has multiple pages.",
    ),
    (
        "10_Relative_Clause_1N",
        "Relative clause Strategy E + explicit two-sided 1:N",
        "A company, which operates several offices, employs many workers. Each worker belongs to one company.",
    ),
    (
        "11_NO_RELATION_Control",
        "Unrelated clauses must NOT fabricate budget->vacation",
        "A manager reviews budgets, and another manager approves vacations.",
    ),
    (
        "12_Strict_1to1_Bidirectional",
        "Explicit bidirectional 1:1 + unique FK + attrs",
        "Each employee holds exactly one security badge, and each security badge belongs to only one employee. Each employee has a full name and work email.",
    ),
    (
        "13_Contrastive_BarePlural_UNKNOWN",
        "Wave 3 target: bare plural + passive many MUST stay UNKNOWN",
        "Engineers inspect bridges, and each bridge can be inspected by multiple engineers.",
    ),
    (
        "14_Contrastive_TwoSided_MN",
        "Wave 3 paired contrast: explicit both sides MUST be M:N",
        "Each engineer can inspect multiple bridges, and each bridge can be inspected by multiple engineers.",
    ),
]


def _ckpt_meta(p: Path) -> dict[str, Any]:
    st = p / "model.safetensors"
    cfg = json.loads((p / "config.json").read_text())
    return {
        "path": str(p),
        "safetensors_size_bytes": st.stat().st_size,
        "safetensors_sha256": hashlib.sha256(st.read_bytes()).hexdigest()[:16],
        "model_type": cfg.get("model_type"),
        "vocab_size": cfg.get("vocab_size"),
        "num_labels": len(cfg.get("id2label", {})),
    }


def _validate_mermaid(mermaid: str, table_names: list[str]) -> tuple[bool, list[str]]:
    issues = []
    lines = [l.strip() for l in mermaid.splitlines() if l.strip()]
    if not lines or lines[0] != "erDiagram":
        issues.append("Missing erDiagram header")
    upper_mermaid = mermaid.upper()
    for t in table_names:
        if t.upper() not in upper_mermaid:
            issues.append(f"Table '{t}' missing from Mermaid")
    return len(issues) == 0, issues


def _run_suite(pipeline: TextToERDPipeline, tag: str) -> list[dict[str, Any]]:
    rows = []
    for sid, focus, prompt in SCENARIOS:
        out = pipeline.run(prompt)
        facts = out.get("extracted_facts", {})
        schema = out.get("relational_schema", {})

        ent_by_id = {e["id"]: e.get("canonical_hint") or e.get("raw_name") for e in facts.get("entities", [])}
        entities = [e.get("canonical_hint") or e.get("raw_name") for e in facts.get("entities", [])]
        attributes = [
            f"{a.get('raw_name')}->{ent_by_id.get(a.get('entity_id'), 'UNOWNED')}"
            for a in facts.get("attributes", [])
        ]
        relationships = [
            {
                "pair": f"{ent_by_id.get(r.get('source_entity_id'), '?')} -> {ent_by_id.get(r.get('target_entity_id'), '?')}",
                "cardinality": r.get("cardinality"),
                "conf": round(float(r.get("cardinality_confidence", 0.0)), 4),
            }
            for r in facts.get("relationships", [])
        ]

        tables = schema.get("tables", [])
        table_names = [t["name"] for t in tables]
        junction_tables = [t["name"] for t in tables if t.get("is_junction")]
        pks = {t["name"]: t.get("primary_key", []) for t in tables}
        dup_cols = []
        for t in tables:
            col_names = [c["name"] for c in t.get("columns", [])]
            if len(col_names) != len(set(col_names)):
                dup_cols.append(t["name"])
            for cn in col_names:
                if cn.endswith("_id_2"):
                    dup_cols.append(f"{t['name']}.{cn}")

        fks = [
            f"{fk.get('from_table_id')}.{fk.get('from_column_id')} -> {fk.get('to_table_id')}.{fk.get('to_column_id')}"
            for fk in schema.get("foreign_keys", [])
        ]
        unresolved = [
            f"{u.get('code') or u.get('type')}: {u.get('message') or u.get('item')}"
            for u in schema.get("unresolved_items", [])
        ]

        sql = out.get("sql_ddl", "")
        sql_ok = bool(sql.strip())
        sql_err = None if sql_ok else "Empty SQL DDL"
        if sql_ok:
            try:
                conn = sqlite3.connect(":memory:")
                conn.execute("PRAGMA foreign_keys = ON;")
                conn.executescript(sql)
                conn.close()
            except Exception as exc:
                sql_ok = False
                sql_err = str(exc)

        mermaid = out.get("mermaid_erd", "")
        mermaid_ok, mermaid_issues = _validate_mermaid(mermaid, table_names)

        rows.append({
            "pipeline": tag,
            "scenario": sid,
            "focus": focus,
            "entities": entities,
            "attributes": attributes,
            "relationships": relationships,
            "tables": table_names,
            "junction_tables": junction_tables,
            "pks": pks,
            "fks": fks,
            "dup_col_flags": dup_cols,
            "unresolved_count": len(unresolved),
            "unresolved_items": unresolved,
            "sqlite_fk_exec_ok": sql_ok,
            "sqlite_error": sql_err,
            "mermaid_ok": mermaid_ok,
            "mermaid_issues": mermaid_issues,
        })
    return rows


def main() -> None:
    print("Loading Production pipeline...")
    prod_pipe = TextToERDPipeline(ner_model_dir=PROD_M1, rel_model_dir=PROD_M2)
    print("Loading Combined Experimental pipeline (Exp M1-A seed_7 + Wave 3 M2)...")
    exp_pipe = TextToERDPipeline(ner_model_dir=EXP_M1, rel_model_dir=EXP_M2)

    prod_res = _run_suite(prod_pipe, "production")
    exp_res = _run_suite(exp_pipe, "experimental_m1_seed7_m2_wave3")

    # Quick diagnostic on Online_Bookstore raw NER spans for Prod M1 vs Exp M1 seed_7 vs Exp M1 seed_42
    bookstore_prompt = next(p for sid, _, p in SCENARIOS if sid == "07_Online_Bookstore")
    exp_s42_pipe = TextToERDPipeline(ner_model_dir=EXP_M1_S42, rel_model_dir=EXP_M2)
    bookstore_diag = {}
    for label, pipe in (("prod_m1", prod_pipe), ("exp_m1_seed7", exp_pipe), ("exp_m1_seed42", exp_s42_pipe)):
        raw_spans = pipe._predict_ner_spans(bookstore_prompt)
        out = pipe.run(bookstore_prompt)
        ent_by_id = {e["id"]: e.get("canonical_hint") or e.get("raw_name") for e in out["extracted_facts"]["entities"]}
        rels = [
            f"{ent_by_id.get(r['source_entity_id'])}->{ent_by_id.get(r['target_entity_id'])} ({r['cardinality']})"
            for r in out["extracted_facts"]["relationships"]
        ]
        bookstore_diag[label] = {
            "raw_ner_spans": [(s.get("text"), s.get("label") or s.get("entity_type") or s.get("type"), round(float(s.get("confidence", 0.0)), 3)) for s in raw_spans],
            "final_entities": list(ent_by_id.values()),
            "final_rels": rels,
        }

    report = {
        "checkpoints": {
            "production_m1": _ckpt_meta(PROD_M1),
            "production_m2": _ckpt_meta(PROD_M2),
            "experimental_m1_seed7": _ckpt_meta(EXP_M1),
            "experimental_m2_wave3": _ckpt_meta(EXP_M2),
        },
        "production": prod_res,
        "experimental": exp_res,
        "bookstore_ner_diagnostic": bookstore_diag,
    }
    out_json = Path("/Users/pratham/.gemini/antigravity/brain/53c2d166-4e7b-4073-bcac-d8383f95cbc4/scratch/combined_m1_m2_wave3.json")
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved combined validation JSON to {out_json}\n")

    for p, e in zip(prod_res, exp_res):
        p_rels = [f"{r['pair']} ({r['cardinality']})" for r in p["relationships"]]
        e_rels = [f"{r['pair']} ({r['cardinality']})" for r in e["relationships"]]
        print(f"=== {p['scenario']} ===")
        print(f"  PROD: ent={p['entities']} | attr={p['attributes']} | rels={p_rels} | junc={p['junction_tables']} | dup={p['dup_col_flags']} | sql={p['sqlite_fk_exec_ok']} mmd={p['mermaid_ok']}")
        print(f"  EXP : ent={e['entities']} | attr={e['attributes']} | rels={e_rels} | junc={e['junction_tables']} | dup={e['dup_col_flags']} | sql={e['sqlite_fk_exec_ok']} mmd={e['mermaid_ok']}")

    print("\n=== BOOKSTORE RAW NER DIAGNOSTIC ===")
    for k, v in bookstore_diag.items():
        print(f"  {k}:")
        print(f"    raw_ner_spans={v['raw_ner_spans']}")
        print(f"    final_entities={v['final_entities']}")
        print(f"    final_rels={v['final_rels']}")


if __name__ == "__main__":
    main()
