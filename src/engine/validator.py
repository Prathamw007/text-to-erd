"""Stage 1 (ExtractedFacts) and Stage 2 (RelationalSchema) contract validators."""

from __future__ import annotations

VALID_CARDINALITIES = {"1:1", "1:N", "N:1", "M:N", "UNKNOWN"}


def _check_evidence(ev: dict, raw_text: str, num_sentences: int, label: str) -> None:
    s = int(ev["start_char"])
    e = int(ev["end_char"])
    si = int(ev["sentence_index"])
    if not (0 <= s < e <= len(raw_text)):
        raise ValueError(f"{label}: invalid offsets ({s}, {e}) for text len {len(raw_text)}")
    if raw_text[s:e] != ev["text"]:
        raise ValueError(f"{label}: text mismatch {raw_text[s:e]!r} != {ev['text']!r}")
    if not (0 <= si < num_sentences):
        raise ValueError(f"{label}: invalid sentence_index {si}")


def _check_prob(val: object, label: str) -> None:
    if val is None:
        return
    num = float(val)
    if not (0.0 <= num <= 1.0):
        raise ValueError(f"{label}: probability {num} out of [0.0, 1.0]")


def validate_extracted_facts(facts: dict) -> None:
    """Validate Stage 1 ExtractedFacts against docs/schema-contract.md rules."""
    raw = facts["input"]["raw_text"]
    sents = facts["input"]["sentences"]
    num_sents = len(sents)

    ent_ids = {e["id"] for e in facts["entities"]}
    attr_ids = {a["id"] for a in facts["attributes"]}

    for ent in facts["entities"]:
        _check_prob(ent.get("confidence"), f"entity {ent['id']}")
        for ev in ent["evidence"]:
            _check_evidence(ev, raw, num_sents, f"entity {ent['id']}")

    unattached_attrs: set[str] = set()
    for attr in facts["attributes"]:
        _check_prob(attr.get("confidence"), f"attribute {attr['id']}")
        _check_evidence(attr["evidence"], raw, num_sents, f"attribute {attr['id']}")
        eid = attr.get("entity_id")
        if eid is not None:
            if eid not in ent_ids:
                raise ValueError(f"attribute {attr['id']}: unknown entity_id {eid!r}")
        else:
            unattached_attrs.add(attr["id"])
        for cid in attr.get("candidate_entity_ids", []):
            if cid not in ent_ids:
                raise ValueError(f"attribute {attr['id']}: unknown candidate_entity_id {cid!r}")

    for rel in facts.get("relationships", []):
        if rel["source_entity_id"] not in ent_ids:
            raise ValueError(f"rel {rel['id']}: unknown source_entity_id")
        if rel["target_entity_id"] not in ent_ids:
            raise ValueError(f"rel {rel['id']}: unknown target_entity_id")
        if rel["cardinality"] not in VALID_CARDINALITIES:
            raise ValueError(f"rel {rel['id']}: invalid cardinality {rel['cardinality']!r}")
        _check_prob(rel.get("cardinality_confidence"), f"rel {rel['id']}")
        _check_prob(rel.get("existence_confidence"), f"rel {rel['id']}")
        if rel.get("evidence"):
            _check_evidence(rel["evidence"], raw, num_sents, f"rel {rel['id']}")

    ambs = facts.get("ambiguities", [])
    unattached_amb_targets = {
        a["target_ir_id"] for a in ambs if a.get("type") == "UNATTACHED_ATTRIBUTE"
    }
    missing = unattached_attrs - unattached_amb_targets
    if missing:
        raise ValueError(f"Unattached attributes missing UNATTACHED_ATTRIBUTE ambiguity: {sorted(missing)}")

    for amb in ambs:
        if amb["target_ir_id"] not in (ent_ids | attr_ids):
            raise ValueError(f"ambiguity {amb['id']}: unknown target_ir_id {amb['target_ir_id']!r}")
        if amb.get("evidence"):
            _check_evidence(amb["evidence"], raw, num_sents, f"ambiguity {amb['id']}")


def validate_relational_schema(schema: dict) -> None:
    """Validate Stage 2 RelationalSchema invariants."""
    tables = schema["tables"]
    table_map = {t["id"]: t for t in tables}
    table_names = [t["name"] for t in tables]
    if len(set(table_names)) != len(table_names):
        raise ValueError(f"Duplicate table names in schema: {table_names}")

    col_to_table: dict[str, str] = {}
    col_map: dict[str, dict] = {}
    for tbl in tables:
        if len(tbl["primary_key"]) < 1:
            raise ValueError(f"Table {tbl['id']} has empty primary_key")
        col_names = [c["name"] for c in tbl["columns"]]
        if len(set(col_names)) != len(col_names):
            raise ValueError(f"Table {tbl['id']} has duplicate column names: {col_names}")

        tbl_col_ids = {c["id"] for c in tbl["columns"]}
        for pk_id in tbl["primary_key"]:
            if pk_id not in tbl_col_ids:
                raise ValueError(f"Table {tbl['id']}: PK {pk_id} not in columns")

        for col in tbl["columns"]:
            col_to_table[col["id"]] = tbl["id"]
            col_map[col["id"]] = col
            if col["id"] in tbl["primary_key"]:
                if not col["is_primary_key"] or col["nullable"]:
                    raise ValueError(f"PK column {col['id']} must be is_primary_key=True and nullable=False")
            if col["decision_source"] == "ml_attribute" and not col.get("source_attribute_id"):
                raise ValueError(f"Column {col['id']} has ml_attribute source without source_attribute_id")
            if col["decision_source"] in {"rule_synthesized_pk", "rule_synthesized_fk"} and col.get("source_attribute_id") is not None:
                raise ValueError(f"Synthesized column {col['id']} must have source_attribute_id=None")

    fks_by_from_table: dict[str, list[dict]] = {}
    for fk in schema["foreign_keys"]:
        ft, fc = fk["from_table_id"], fk["from_column_id"]
        tt, tc = fk["to_table_id"], fk["to_column_id"]
        if ft not in table_map or tt not in table_map:
            raise ValueError(f"FK {fk['id']} references unknown table")
        if col_to_table.get(fc) != ft or col_to_table.get(tc) != tt:
            raise ValueError(f"FK {fk['id']} column/table mismatch")
        if not (col_map[tc]["is_primary_key"] or col_map[tc]["unique"]):
            raise ValueError(f"FK {fk['id']} target {tc} is not PK or unique")
        fks_by_from_table.setdefault(ft, []).append(fk)

    for tbl in tables:
        if tbl["is_junction"]:
            if len(tbl["primary_key"]) < 2:
                raise ValueError(f"Junction table {tbl['id']} must have composite PK (>=2 cols)")
            j_fks = fks_by_from_table.get(tbl["id"], [])
            # A self-referential M:N (employee mentors employee) legitimately
            # points both FKs at one parent table, through distinct columns.
            fk_columns = {fk["from_column_id"] for fk in j_fks}
            if len(j_fks) < 2 or len(fk_columns) < 2:
                raise ValueError(f"Junction table {tbl['id']} must reference its parent table(s) through >=2 distinct FK columns")

    for urel in schema.get("unresolved_relationships", []):
        if urel["source_table_id"] not in table_map or urel["target_table_id"] not in table_map:
            raise ValueError(f"Unresolved conceptual relationship {urel['id']} references unknown table")
        if urel.get("cardinality") != "UNKNOWN":
            raise ValueError(f"Unresolved conceptual relationship {urel['id']} must have cardinality='UNKNOWN'")
