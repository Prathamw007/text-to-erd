"""SQL DDL and Mermaid erDiagram serializers for RelationalSchema."""

from __future__ import annotations

import re

_SQL_RESERVED = {
    "all", "alter", "and", "as", "asc", "between", "by", "case", "check",
    "column", "constraint", "create", "cross", "current_date", "current_time",
    "date", "default", "delete", "desc", "distinct", "drop", "else", "end",
    "exists", "false", "for", "foreign", "from", "full", "group", "having",
    "in", "index", "inner", "insert", "into", "is", "join", "key", "left",
    "like", "limit", "not", "null", "on", "or", "order", "outer", "primary",
    "references", "right", "select", "set", "table", "then", "time", "to",
    "transaction", "true", "union", "unique", "update", "user", "using",
    "values", "when", "where", "with",
    # Remaining PostgreSQL reserved keywords (a table named `grant` or
    # `window` is otherwise emitted unquoted and the DDL fails to parse).
    "analyse", "analyze", "any", "array", "asymmetric", "authorization",
    "binary", "both", "cast", "collate", "collation", "concurrently",
    "current_catalog", "current_role", "current_schema", "current_timestamp",
    "current_user", "deferrable", "do", "except", "fetch", "freeze", "grant",
    "ilike", "initially", "intersect", "isnull", "lateral", "leading",
    "localtime", "localtimestamp", "natural", "notnull", "offset", "only",
    "overlaps", "placing", "returning", "session_user", "similar", "some",
    "symmetric", "system_user", "tablesample", "trailing", "variadic",
    "verbose", "window",
}


def _q(ident: str) -> str:
    """Quote SQL reserved keywords cleanly using ANSI double quotes."""
    return f'"{ident}"' if ident.lower() in _SQL_RESERVED else ident


def to_sql_ddl(schema: dict) -> str:
    """Serialize RelationalSchema into standard ANSI/PostgreSQL CREATE TABLE DDL."""
    table_by_id = {t["id"]: t for t in schema["tables"]}
    col_by_id = {
        c["id"]: c for t in schema["tables"] for c in t["columns"]
    }
    fks_by_table: dict[str, list[dict]] = {}
    for fk in schema.get("foreign_keys", []):
        fks_by_table.setdefault(fk["from_table_id"], []).append(fk)

    statements: list[str] = []
    for tbl in schema["tables"]:
        lines: list[str] = [f"CREATE TABLE {_q(tbl['name'])} ("]
        body: list[str] = []
        single_pk = len(tbl["primary_key"]) == 1

        for col in tbl["columns"]:
            parts = [f"    {_q(col['name'])} {col['data_type']}"]
            if single_pk and col["is_primary_key"]:
                parts.append("PRIMARY KEY")
            else:
                if not col["nullable"]:
                    parts.append("NOT NULL")
                if col["unique"] and not col["is_primary_key"]:
                    parts.append("UNIQUE")
            body.append(" ".join(parts))

        if not single_pk:
            pk_names = ", ".join(_q(col_by_id[cid]["name"]) for cid in tbl["primary_key"])
            body.append(f"    PRIMARY KEY ({pk_names})")

        for fk in fks_by_table.get(tbl["id"], []):
            fc_name = _q(col_by_id[fk["from_column_id"]]["name"])
            tt_name = _q(table_by_id[fk["to_table_id"]]["name"])
            tc_name = _q(col_by_id[fk["to_column_id"]]["name"])
            body.append(
                f"    FOREIGN KEY ({fc_name}) REFERENCES {tt_name}({tc_name}) ON DELETE {fk['on_delete']}"
            )

        lines.append(",\n".join(body))
        lines.append(");")
        statements.append("\n".join(lines))

    return "\n\n".join(statements)


def _mermaid_type(sql_type: str) -> str:
    """Strip parentheses/commas from SQL types for valid Mermaid erDiagram syntax."""
    return re.sub(r"\([^)]*\)", "", sql_type).strip()


def to_mermaid_erd(schema: dict) -> str:
    """Serialize RelationalSchema into Mermaid erDiagram syntax."""
    table_by_id = {t["id"]: t for t in schema["tables"]}
    lines: list[str] = ["erDiagram"]

    for tbl in schema["tables"]:
        ename = tbl["name"].upper()
        lines.append(f"    {ename} {{")
        for col in tbl["columns"]:
            mtype = _mermaid_type(col["data_type"])
            flags: list[str] = []
            if col["is_primary_key"]:
                flags.append("PK")
            if col["is_foreign_key"]:
                flags.append("FK")
            flag_str = f" {','.join(flags)}" if flags else ""
            lines.append(f"        {mtype} {col['name']}{flag_str}")
        lines.append("    }")

    for rc in schema.get("relationship_constraints", []):
        src = table_by_id[rc["source_table_id"]]["name"].upper()
        tgt = table_by_id[rc["target_table_id"]]["name"].upper()
        lbl = rc.get("label", "relates to").replace('"', "'")
        card = rc["cardinality"]
        impl = rc["implementation"]

        if impl == "junction_table" and rc.get("junction_table_id"):
            jname = table_by_id[rc["junction_table_id"]]["name"].upper()
            lines.append(f'    {src} ||--o{{ {jname} : "{lbl}"')
            lines.append(f'    {tgt} ||--o{{ {jname} : "{lbl}"')
        elif card == "1:1":
            lines.append(f'    {src} ||--|| {tgt} : "{lbl}"')
        elif card == "1:N":
            lines.append(f'    {src} ||--o{{ {tgt} : "{lbl}"')
        elif card == "N:1":
            lines.append(f'    {src} }}o--|| {tgt} : "{lbl}"')
        else:
            lines.append(f'    {src} }}o--o{{ {tgt} : "{lbl}"')

    # Document unresolved conceptual relationships as non-cardinality Mermaid comments
    # (Mermaid erDiagram syntax cannot draw an edge without inventing crow's-foot
    # multiplicity; the frontend SVG overlay renders these as dashed conceptual lines).
    for urel in schema.get("unresolved_relationships", []):
        src = table_by_id[urel["source_table_id"]]["name"].upper()
        tgt = table_by_id[urel["target_table_id"]]["name"].upper()
        lbl = str(urel.get("label") or "relates to").replace('"', "'")
        lines.append(f'    %% UNRESOLVED_CONCEPTUAL: {src} -- "{lbl} [UNKNOWN]" -- {tgt}')

    return "\n".join(lines)


def to_conceptual_mermaid_erd(schema: dict) -> str:
    """Serialize RelationalSchema into a conceptual Mermaid erDiagram.

    Shows only domain entities (omitting synthesized SQL junction tables and
    synthesized foreign-key columns) and renders M:N relationships directly
    between the two participating entities (`SRC }o--o{ TGT : "<label> (M:N)"`).
    Unresolved UNKNOWN relationships are documented via comments and rendered
    as dashed non-cardinality conceptual links by the frontend SVG overlay.
    """
    table_by_id = {t["id"]: t for t in schema["tables"]}
    lines: list[str] = ["erDiagram"]

    for tbl in schema["tables"]:
        if tbl.get("is_junction"):
            continue
        ename = tbl["name"].upper()
        lines.append(f"    {ename} {{")
        for col in tbl["columns"]:
            if col.get("is_foreign_key") and col.get("decision_source") == "rule_synthesized_fk":
                continue
            mtype = _mermaid_type(col["data_type"])
            flags: list[str] = []
            if col["is_primary_key"]:
                flags.append("PK")
            elif col["is_foreign_key"]:
                flags.append("FK")
            flag_str = f" {','.join(flags)}" if flags else ""
            lines.append(f"        {mtype} {col['name']}{flag_str}")
        lines.append("    }")

    for rc in schema.get("relationship_constraints", []):
        src = table_by_id[rc["source_table_id"]]["name"].upper()
        tgt = table_by_id[rc["target_table_id"]]["name"].upper()
        lbl = rc.get("label", "relates to").replace('"', "'")
        card = rc["cardinality"]

        if card == "1:1":
            lines.append(f'    {src} ||--|| {tgt} : "{lbl} (1:1)"')
        elif card == "1:N":
            lines.append(f'    {src} ||--o{{ {tgt} : "{lbl} (1:N)"')
        elif card == "N:1":
            lines.append(f'    {src} }}o--|| {tgt} : "{lbl} (N:1)"')
        elif card == "M:N":
            lines.append(f'    {src} }}o--o{{ {tgt} : "{lbl} (M:N)"')
        else:
            lines.append(f'    {src} }}o--o{{ {tgt} : "{lbl}"')

    for urel in schema.get("unresolved_relationships", []):
        src = table_by_id[urel["source_table_id"]]["name"].upper()
        tgt = table_by_id[urel["target_table_id"]]["name"].upper()
        lbl = str(urel.get("label") or "relates to").replace('"', "'")
        lines.append(f'    %% UNRESOLVED_CONCEPTUAL: {src} -- "{lbl} [UNKNOWN]" -- {tgt}')

    return "\n".join(lines)
