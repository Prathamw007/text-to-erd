"""Deterministic ExtractedFacts -> RelationalSchema generation engine."""

from __future__ import annotations

import re

from .validator import validate_extracted_facts, validate_relational_schema

_IRREGULAR_SINGULARS: dict[str, str] = {
    "statuses": "status",
    "branches": "branch",
    "batches": "batch",
    "classes": "class",
    "addresses": "address",
    "courses": "course",
    "houses": "house",
    "warehouses": "warehouse",
    "policies": "policy",
    "libraries": "library",
    "companies": "company",
    "facilities": "facility",
    "categories": "category",
    "deliveries": "delivery",
    "activities": "activity",
    "properties": "property",
    "copies": "copy",
    "entries": "entry",
    "securities": "security",
    "beneficiaries": "beneficiary",
    "diagnoses": "diagnosis",
    "quizzes": "quiz",
    "boxes": "box",
    "taxes": "tax",
    "buses": "bus",
}


def to_snake_case(text: str) -> str:
    """Convert a phrase (including hyphens/CamelCase) to clean snake_case."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text.strip())
    s = re.sub(r"[^\w]+", "_", s.lower())
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "item"


def singularize_token(token: str) -> str:
    """Deterministically singularize a snake_case token."""
    if token in _IRREGULAR_SINGULARS:
        return _IRREGULAR_SINGULARS[token]
    if len(token) > 3 and token.endswith("ies") and token[-4] not in "aeiou":
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith(("ches", "shes", "sses", "xes", "zes")):
        return token[:-2]
    if len(token) > 2 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def normalize_table_name(raw_name: str, canonical_hint: str | None = None) -> str:
    """Normalize an entity name to singular snake_case."""
    base = to_snake_case(canonical_hint or raw_name)
    parts = base.split("_")
    parts[-1] = singularize_token(parts[-1])
    return "_".join(parts)


def infer_sql_type(col_name: str, is_identifier_hint: bool = False) -> tuple[str, str]:
    """Deterministically infer (sql_type, type_decision_source) from column name."""
    name = col_name.lower()

    if any(k in name for k in ("timestamp", "_at")) or name == "created_date":
        return "TIMESTAMP", "rule_name_heuristic"
    if name.endswith("_date") or "date_" in name or "deadline" in name:
        return "DATE", "rule_name_heuristic"
    if name.endswith("_time") or "time_" in name or name == "recorded_time":
        return "TIME", "rule_name_heuristic"
    if name.startswith(("is_", "has_")) or name.endswith("_flag"):
        return "BOOLEAN", "rule_name_heuristic"
    if any(
        k in name
        for k in (
            "price",
            "amount",
            "balance",
            "fee",
            "cost",
            "rate",
            "salary",
            "revenue",
            "deductible",
            "copay",
            "limit",
            "weight",
            "percentage",
            "value",
            "deposit",
            "rent",
        )
    ):
        return "DECIMAL(10,2)", "rule_name_heuristic"
    if any(
        k in name
        for k in (
            "count",
            "credits",
            "quantity",
            "capacity",
            "year",
            "century",
            "floor",
            "duration",
            "age",
            "hours",
            "score",
            "rating",
            "size",
            "mileage",
            "stock",
            "threshold",
            "seats",
        )
    ):
        return "INT", "rule_name_heuristic"
    if any(k in name for k in ("notes", "description", "comment", "bio", "summary")):
        return "TEXT", "rule_name_heuristic"
    if any(k in name for k in ("code", "sku", "isbn", "doi", "vin", "barcode", "slug", "license")):
        return "VARCHAR(50)", "rule_name_heuristic"
    if (
        is_identifier_hint
        or name == "name"
        or any(
            k in name
            for k in (
                "email",
                "url",
                "name",
                "title",
                "address",
                "city",
                "location",
                "type",
                "status",
                "tier",
                "grade",
                "number",
                "phone",
                "id",
            )
        )
    ):
        return "VARCHAR(255)", "rule_name_heuristic"

    return "VARCHAR(255)", "default_fallback"


def generate_relational_schema(facts: dict) -> dict:
    """Convert validated ExtractedFacts into a deterministic RelationalSchema."""
    validate_extracted_facts(facts)

    tables: list[dict] = []
    foreign_keys: list[dict] = []
    relationship_constraints: list[dict] = []
    unresolved_items: list[dict] = []
    diagnostics: list[dict] = []

    ent_to_table_id: dict[str, str] = {}
    table_by_id: dict[str, dict] = {}
    used_table_names: set[str] = set()
    diag_counter = 0
    unres_counter = 0

    def add_diag(severity: str, code: str, target_id: str, message: str) -> None:
        nonlocal diag_counter
        diag_counter += 1
        diagnostics.append(
            {
                "id": f"diag_{diag_counter}",
                "severity": severity,
                "code": code,
                "target_schema_id": target_id,
                "message": message,
            }
        )

    def add_unresolved(
        source_ir_id: str, reason: str, suggested_options: list[str], message: str
    ) -> None:
        nonlocal unres_counter
        unres_counter += 1
        unresolved_items.append(
            {
                "id": f"unres_{unres_counter}",
                "source_ir_id": source_ir_id,
                "reason": reason,
                "suggested_options": suggested_options,
                "message": message,
            }
        )

    # 1. Create entity tables + promote explicit `<table_name>_id` or synthesize surrogate PKs
    promoted_attr_ids: set[str] = set()
    for ent in facts["entities"]:
        base_name = normalize_table_name(ent["raw_name"], ent.get("canonical_hint"))
        tbl_name = base_name
        suffix = 2
        while tbl_name in used_table_names:
            tbl_name = f"{base_name}_{suffix}"
            suffix += 1
        used_table_names.add(tbl_name)

        tbl_id = f"tbl_{tbl_name}"
        pk_name = f"{tbl_name}_id"
        pk_col_id = f"col_{tbl_name}_{pk_name}"
        explicit_pk_attr = next(
            (
                attr
                for attr in facts["attributes"]
                if attr.get("entity_id") == ent["id"]
                and to_snake_case(attr["raw_name"]) == pk_name
            ),
            None,
        )
        if explicit_pk_attr is not None:
            promoted_attr_ids.add(explicit_pk_attr["id"])
            sql_type, type_src = infer_sql_type(pk_name, is_identifier_hint=True)
            pk_col = {
                "id": pk_col_id,
                "name": pk_name,
                "data_type": sql_type,
                "type_decision_source": type_src,
                "nullable": False,
                "unique": True,
                "is_primary_key": True,
                "is_foreign_key": False,
                "decision_source": "ml_attribute",
                "source_attribute_id": explicit_pk_attr["id"],
            }
        else:
            pk_col = {
                "id": pk_col_id,
                "name": pk_name,
                "data_type": "INT",
                "type_decision_source": "rule_surrogate_pk",
                "nullable": False,
                "unique": True,
                "is_primary_key": True,
                "is_foreign_key": False,
                "decision_source": "rule_synthesized_pk",
                "source_attribute_id": None,
            }
        tbl = {
            "id": tbl_id,
            "name": tbl_name,
            "is_junction": False,
            "decision_source": "ml_entity",
            "source_entity_id": ent["id"],
            "source_relationship_id": None,
            "columns": [pk_col],
            "primary_key": [pk_col_id],
        }
        tables.append(tbl)
        table_by_id[tbl_id] = tbl
        ent_to_table_id[ent["id"]] = tbl_id
        if explicit_pk_attr is not None:
            add_diag(
                "INFO",
                "EXPLICIT_PK_PROMOTED",
                tbl_id,
                f"Promoted explicit identifier attribute '{pk_name}' as primary key for table '{tbl_name}'.",
            )
        else:
            add_diag(
                "INFO",
                "SURROGATE_PK_SYNTHESIZED",
                tbl_id,
                f"Synthesized surrogate primary key '{pk_name}' for table '{tbl_name}'.",
            )

    # 2. Place attached attributes; route ambiguous attributes to unresolved_items
    for attr in facts["attributes"]:
        if attr["id"] in promoted_attr_ids:
            continue
        eid = attr.get("entity_id")
        if eid is None:
            cand_tbls = [
                ent_to_table_id[cid]
                for cid in attr.get("candidate_entity_ids", [])
                if cid in ent_to_table_id
            ]
            add_unresolved(
                source_ir_id=attr["id"],
                reason="AMBIGUOUS_ATTRIBUTE_OWNER",
                suggested_options=cand_tbls,
                message=(
                    f"Attribute '{to_snake_case(attr['raw_name'])}' could not be deterministically "
                    f"assigned; candidate tables: {cand_tbls}."
                ),
            )
            add_diag(
                "WARNING",
                "AMBIGUOUS_ATTRIBUTE_SKIPPED",
                attr["id"],
                f"Skipped auto-placing ambiguous attribute '{attr['raw_name']}'; surfaced in unresolved_items.",
            )
            continue

        tbl_id = ent_to_table_id[eid]
        tbl = table_by_id[tbl_id]
        col_base = to_snake_case(attr["raw_name"])
        existing_names = {c["name"] for c in tbl["columns"]}
        col_name = col_base
        c_suf = 2
        while col_name in existing_names:
            col_name = f"{col_base}_{c_suf}"
            c_suf += 1

        is_id_hint = bool(attr.get("is_identifier_hint", False))
        sql_type, type_src = infer_sql_type(col_name, is_identifier_hint=is_id_hint)
        col_id = f"col_{tbl['name']}_{col_name}"
        tbl["columns"].append(
            {
                "id": col_id,
                "name": col_name,
                "data_type": sql_type,
                "type_decision_source": type_src,
                "nullable": not is_id_hint,
                "unique": is_id_hint,
                "is_primary_key": False,
                "is_foreign_key": False,
                "decision_source": "ml_attribute",
                "source_attribute_id": attr["id"],
            }
        )
        if type_src == "default_fallback":
            add_diag(
                "INFO",
                "TYPE_FALLBACK_VARCHAR",
                col_id,
                f"No heuristic matched '{col_name}'; defaulted to VARCHAR(255).",
            )

    # 3. Resolve relationships (1:1, 1:N, N:1, M:N, UNKNOWN)
    fk_counter = 0
    rc_counter = 0

    def add_fk_column(
        child_tbl: dict,
        parent_tbl: dict,
        unique_fk: bool,
        is_pk: bool,
        on_delete: str,
        rel_id: str,
    ) -> dict:
        nonlocal fk_counter
        parent_pk_id = parent_tbl["primary_key"][0]
        parent_pk_col = next(c for c in parent_tbl["columns"] if c["id"] == parent_pk_id)

        fk_base = parent_pk_col["name"]
        existing = {c["name"] for c in child_tbl["columns"]}
        fk_name = fk_base
        suf = 2
        while fk_name in existing:
            fk_name = f"{fk_base}_{suf}"
            suf += 1

        fk_col_id = f"col_{child_tbl['name']}_{fk_name}"
        child_tbl["columns"].append(
            {
                "id": fk_col_id,
                "name": fk_name,
                "data_type": parent_pk_col["data_type"],
                "type_decision_source": "rule_fk_match",
                "nullable": False,
                "unique": unique_fk,
                "is_primary_key": is_pk,
                "is_foreign_key": True,
                "decision_source": "rule_synthesized_fk",
                "source_attribute_id": None,
            }
        )
        if is_pk:
            child_tbl["primary_key"].append(fk_col_id)

        fk_counter += 1
        fk_obj = {
            "id": f"fk_{fk_counter}",
            "from_table_id": child_tbl["id"],
            "from_column_id": fk_col_id,
            "to_table_id": parent_tbl["id"],
            "to_column_id": parent_pk_id,
            "on_delete": on_delete,
            "source_relationship_id": rel_id,
        }
        foreign_keys.append(fk_obj)
        add_diag(
            "INFO",
            "FK_SYNTHESIZED",
            fk_obj["id"],
            f"Added foreign key '{child_tbl['name']}.{fk_name}' -> '{parent_tbl['name']}.{parent_pk_col['name']}'.",
        )
        return fk_obj

    for rel in facts.get("relationships", []):
        card = rel["cardinality"]
        src_tbl = table_by_id[ent_to_table_id[rel["source_entity_id"]]]
        tgt_tbl = table_by_id[ent_to_table_id[rel["target_entity_id"]]]
        label = rel.get("predicate_text") or "relates to"

        if card == "UNKNOWN":
            add_unresolved(
                source_ir_id=rel["id"],
                reason="UNKNOWN_CARDINALITY",
                suggested_options=["1:1", "1:N", "N:1", "M:N"],
                message=(
                    f"Cardinality between '{src_tbl['name']}' and '{tgt_tbl['name']}' "
                    f"('{label}') is UNKNOWN; no FK or junction table invented."
                ),
            )
            add_diag(
                "WARNING",
                "UNKNOWN_CARDINALITY_SKIPPED",
                rel["id"],
                f"Skipped relationship '{rel['id']}' due to UNKNOWN cardinality.",
            )
            continue

        rc_counter += 1
        rc_id = f"rc_{rc_counter}"

        if card == "1:1":
            fk = add_fk_column(
                child_tbl=tgt_tbl,
                parent_tbl=src_tbl,
                unique_fk=True,
                is_pk=False,
                on_delete="RESTRICT",
                rel_id=rel["id"],
            )
            relationship_constraints.append(
                {
                    "id": rc_id,
                    "source_table_id": src_tbl["id"],
                    "target_table_id": tgt_tbl["id"],
                    "cardinality": "1:1",
                    "label": label,
                    "implementation": "unique_fk",
                    "junction_table_id": None,
                    "foreign_key_ids": [fk["id"]],
                    "source_relationship_id": rel["id"],
                }
            )
        elif card == "1:N":
            fk = add_fk_column(
                child_tbl=tgt_tbl,
                parent_tbl=src_tbl,
                unique_fk=False,
                is_pk=False,
                on_delete="RESTRICT",
                rel_id=rel["id"],
            )
            relationship_constraints.append(
                {
                    "id": rc_id,
                    "source_table_id": src_tbl["id"],
                    "target_table_id": tgt_tbl["id"],
                    "cardinality": "1:N",
                    "label": label,
                    "implementation": "fk_on_target",
                    "junction_table_id": None,
                    "foreign_key_ids": [fk["id"]],
                    "source_relationship_id": rel["id"],
                }
            )
        elif card == "N:1":
            fk = add_fk_column(
                child_tbl=src_tbl,
                parent_tbl=tgt_tbl,
                unique_fk=False,
                is_pk=False,
                on_delete="RESTRICT",
                rel_id=rel["id"],
            )
            relationship_constraints.append(
                {
                    "id": rc_id,
                    "source_table_id": src_tbl["id"],
                    "target_table_id": tgt_tbl["id"],
                    "cardinality": "N:1",
                    "label": label,
                    "implementation": "fk_on_source",
                    "junction_table_id": None,
                    "foreign_key_ids": [fk["id"]],
                    "source_relationship_id": rel["id"],
                }
            )
        elif card == "M:N":
            j_base = f"{src_tbl['name']}_{tgt_tbl['name']}"
            j_name = j_base
            j_suf = 2
            while j_name in used_table_names:
                j_name = f"{j_base}_{j_suf}"
                j_suf += 1
            used_table_names.add(j_name)

            j_id = f"tbl_{j_name}"
            j_tbl = {
                "id": j_id,
                "name": j_name,
                "is_junction": True,
                "decision_source": "rule_junction_table",
                "source_entity_id": None,
                "source_relationship_id": rel["id"],
                "columns": [],
                "primary_key": [],
            }
            tables.append(j_tbl)
            table_by_id[j_id] = j_tbl

            fk1 = add_fk_column(
                child_tbl=j_tbl,
                parent_tbl=src_tbl,
                unique_fk=False,
                is_pk=True,
                on_delete="CASCADE",
                rel_id=rel["id"],
            )
            fk2 = add_fk_column(
                child_tbl=j_tbl,
                parent_tbl=tgt_tbl,
                unique_fk=False,
                is_pk=True,
                on_delete="CASCADE",
                rel_id=rel["id"],
            )
            add_diag(
                "INFO",
                "JUNCTION_TABLE_CREATED",
                j_id,
                f"Resolved M:N relationship '{rel['id']}' ({src_tbl['name']} <-> {tgt_tbl['name']}) by creating junction table '{j_name}'.",
            )
            relationship_constraints.append(
                {
                    "id": rc_id,
                    "source_table_id": src_tbl["id"],
                    "target_table_id": tgt_tbl["id"],
                    "cardinality": "M:N",
                    "label": label,
                    "implementation": "junction_table",
                    "junction_table_id": j_id,
                    "foreign_key_ids": [fk1["id"], fk2["id"]],
                    "source_relationship_id": rel["id"],
                }
            )

    schema = {
        "schema_version": facts.get("schema_version", "1.0.0"),
        "tables": tables,
        "foreign_keys": foreign_keys,
        "relationship_constraints": relationship_constraints,
        "unresolved_items": unresolved_items,
        "diagnostics": diagnostics,
    }
    validate_relational_schema(schema)
    return schema
