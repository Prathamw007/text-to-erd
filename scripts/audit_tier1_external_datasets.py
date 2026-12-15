#!/usr/bin/env python3
"""Stage 1 Offline Audit for Tier 1 External Text-to-ER / Text-to-UML Candidates.

Reads ONLY from `data/external_candidates/tier1_staging/` and existing local datasets (read-only).
Writes ONLY to `data/external_candidates/tier1_staging/`:
  - `tier1_audit_results.json`
  - `tier1_usable_candidates.jsonl`
  - `tier1_questionable_review_queue.jsonl`

Does NOT modify any existing training/validation/test datasets, benchmarks, models, or training scripts.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

csv.field_size_limit(10_000_000)

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "data" / "external_candidates" / "tier1_staging"

PERMISSIVE_LICENSES = {"cc-by-4.0", "apache-2.0", "mit", "bsd-3-clause", "bsd-2-clause", "cc0-1.0"}

SURROGATE_ATTR_PAT = re.compile(
    r"^(id|[a-z0-9_]+_id|[a-z0-9]+id|pk|fk|created_at|updated_at|deleted_at|created_by|updated_by)$",
    re.I,
)
GENERIC_PLACEHOLDER_PAT = re.compile(r"^(ent\d+|table_\d+|entity\d+|field_\d+|attr_\d+|node\d+|foo|bar|baz)$", re.I)
CARDINALITY_CUE_PAT = re.compile(
    r"\b(one|single|only one|at most one|exactly one|each|every|many|multiple|several|"
    r"zero or more|one or more|at least one|at most \d+|at least \d+|two|three|four|"
    r"between \d+ and \d+|optional|mandatory|1:1|1:n|n:1|m:n|one-to-one|one-to-many|many-to-many)\b",
    re.I,
)
TERSE_COMMAND_PREFIX_PAT = re.compile(
    r"^(draw|create|generate|design|make|build|write|show|illustrate|visualize|model|produce|provide|construct|diagram)\b",
    re.I,
)
CHATBOT_META_PAT = re.compile(
    r"(certainly[,!]|here['’]s a possible|submit a request|dear \[|subject:\s*request|"
    r"could you please provide me with a (?:plant)?uml|plantuml diagram|plantuml script|plantuml code|"
    r"uml class diagram that represents|stereotype\s+\"|\bhide circle\b)",
    re.I,
)
OOP_CODE_SIGNAL_PAT = re.compile(
    r"\b(interface\s+\w+|abstract\s+method|getter|setter|constructor|class\s+\w+\s+implements\s+\w+|"
    r"skinparam|monochrome|phpcr|jackalope|java\.util|public\s+void|private\s+static|def\s+__init__)\b",
    re.I,
)


def norm_text(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"\[/?e[12]\]", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def split_camel(name: str) -> str:
    s = re.sub(r"[_\-]+", " ", name or "")
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def simple_singular(word: str) -> str:
    w = word.lower().strip()
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ses", "xes", "zes", "ches", "shes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def norm_identifier(name: str) -> str:
    parts = [simple_singular(p) for p in re.findall(r"[a-z0-9]+", split_camel(name))]
    return "_".join(p for p in parts if p)


def word_ngrams(text: str, n: int = 3) -> set[tuple[str, ...]]:
    toks = norm_text(text).split()
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def jaccard(a: set[Any], b: set[Any]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def sentence_norms(text: str) -> set[str]:
    out: set[str] = set()
    for sent in re.split(r"(?<=[.!?])\s+|\n+", text or ""):
        ns = norm_text(sent)
        if len(ns.split()) >= 6:
            out.add(ns)
    return out


def is_term_grounded_in_text(term: str, text_norm: str, text_tokens_sing: set[str]) -> tuple[bool, str]:
    """Check strictly whether an entity/attribute identifier appears in the text.

    Returns (grounded, match_type). Never infers ungrounded terms as grounded.
    """
    phrase = split_camel(term)
    words = [w for w in re.findall(r"[a-z0-9]+", phrase) if w]
    if not words:
        return False, "empty"

    # Exact phrase match (singular or plural)
    joined = " ".join(words)
    if re.search(rf"\b{re.escape(joined)}s?\b", text_norm):
        return True, "exact_phrase"

    # Singularized phrase match
    sing_words = [simple_singular(w) for w in words]
    sing_joined = " ".join(sing_words)
    if re.search(rf"\b{re.escape(sing_joined)}(s|es)?\b", text_norm):
        return True, "singular_phrase"

    # Single-word singular token match
    if len(sing_words) == 1 and sing_words[0] in text_tokens_sing:
        return True, "single_token_morph"

    # Multi-word: ALL content words appear as tokens in text (partial/compositional match -> still flag as compositional)
    content = [w for w in sing_words if len(w) > 2]
    if len(content) >= 2 and all(w in text_tokens_sing for w in content):
        return True, "all_words_present"

    return False, "ungrounded"


# ---------------------------------------------------------------------------
# Load ALL existing local datasets for exhaustive deduplication
# ---------------------------------------------------------------------------
def load_local_corpus() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def add_doc(source: str, doc_id: str, text: str, is_benchmark: bool = False) -> None:
        nt = norm_text(text)
        if not nt or len(nt.split()) < 4:
            return
        records.append(
            {
                "source": source,
                "doc_id": doc_id,
                "is_benchmark": is_benchmark,
                "norm": nt,
                "ngrams": word_ngrams(nt, 3),
                "sents": sentence_norms(text),
            }
        )

    # 1. Frozen Bench-Gen v1 (CRITICAL zero-leakage target)
    bg_path = ROOT / "data" / "benchmarks" / "bench_gen_v1.json"
    if bg_path.exists():
        bg = json.loads(bg_path.read_text(encoding="utf-8"))
        items = bg.get("examples") if isinstance(bg, dict) else bg
        for idx, ex in enumerate(items or []):
            add_doc(
                "BENCH_GEN_V1",
                str(ex.get("id") or f"bg_{idx}"),
                str(ex.get("text") or ex.get("input") or ex.get("description") or ""),
                is_benchmark=True,
            )

    # 2. All processed JSONL files (NER + Relation)
    processed_roots = [
        ROOT / "data" / "processed" / "semantic_ner_v3_curated",
        ROOT / "data" / "processed" / "ner_expansion_p3a_2",
        ROOT / "data" / "processed" / "ner",
        ROOT / "data" / "processed" / "semantic_ner_v1",
        ROOT / "data" / "processed" / "semantic_ner_v2",
        ROOT / "data" / "processed" / "semantic_ner_v3",
        ROOT / "data" / "processed" / "relation_factored_v1",
        ROOT / "data" / "processed" / "semantic_relation_wave3_contrastive",
        ROOT / "data" / "processed" / "relation_transformer_v2",
        ROOT / "data" / "processed" / "relation_transformer_v3_clean",
        ROOT / "data" / "processed" / "semantic_relation_v3_curated",
    ]
    for pr in processed_roots:
        if not pr.exists():
            continue
        for fp in sorted(pr.glob("*.jsonl")):
            if "audit" in fp.name or "provenance" in fp.name:
                continue
            for i, line in enumerate(fp.read_text(encoding="utf-8", errors="replace").splitlines()):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                txt = obj.get("text") or obj.get("sentence") or obj.get("marked_text") or obj.get("input") or ""
                add_doc(f"local:{pr.name}/{fp.name}", str(obj.get("id") or obj.get("doc_id") or i), str(txt))

    # 3. Annotation JSONL / CSV files
    ann_dir = ROOT / "data" / "annotation"
    for fp in sorted(ann_dir.glob("*.jsonl")):
        for i, line in enumerate(fp.read_text(encoding="utf-8", errors="replace").splitlines()):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            txt = obj.get("text") or obj.get("sentence") or obj.get("input") or ""
            add_doc(f"local:annotation/{fp.name}", str(obj.get("id") or i), str(txt))

    for csv_name in ["manual_review_batch_001.csv", "manual_review_batch_002.csv"]:
        fp = ann_dir / csv_name
        if fp.exists():
            with fp.open("r", encoding="utf-8", errors="replace") as f:
                for i, row in enumerate(csv.DictReader(f)):
                    txt = row.get("sentence") or row.get("text") or row.get("marked_text") or ""
                    add_doc(f"local:annotation/{csv_name}", str(row.get("id") or i), txt)

    # 4. Existing external candidates (ER2Text, Mendeley, RE24)
    ext_dir = ROOT / "data" / "external_candidates"
    for fp in sorted(ext_dir.glob("*.jsonl")):
        for i, line in enumerate(fp.read_text(encoding="utf-8", errors="replace").splitlines()):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            txt = obj.get("text") or obj.get("sentence") or obj.get("description") or ""
            add_doc(f"local:external_candidates/{fp.name}", str(obj.get("id") or i), str(txt))

    # 5. Raw local datasets (ER2Text, Material-RE24, Mendeley User Stories)
    for fp in sorted((ROOT / "data" / "raw" / "ER2Text").rglob("description.txt")):
        add_doc(f"local:raw/ER2Text/{fp.parent.name}", fp.parent.name, fp.read_text(encoding="utf-8", errors="replace"))
    for fp in sorted((ROOT / "data" / "raw" / "Material-RE24-main").rglob("*.txt")):
        if "User Stories" in str(fp):
            add_doc(f"local:raw/Material-RE24/{fp.stem}", fp.stem, fp.read_text(encoding="utf-8", errors="replace"))
    mendeley_us = ROOT / "data" / "raw" / "Experimental Material - From User Stories to Domain Models Recommending Relationships between Entities" / "User Stories"
    if mendeley_us.exists():
        for fp in sorted(mendeley_us.glob("*.txt")):
            add_doc(f"local:raw/Mendeley/{fp.stem}", fp.stem, fp.read_text(encoding="utf-8", errors="replace"))

    # Deduplicate local index by exact norm text (keep benchmark flag if any match is benchmark)
    dedup: dict[str, dict[str, Any]] = {}
    for rec in records:
        k = rec["norm"]
        if k not in dedup:
            dedup[k] = rec
        else:
            if rec["is_benchmark"]:
                dedup[k]["is_benchmark"] = True
                dedup[k]["source"] = rec["source"]
                dedup[k]["doc_id"] = rec["doc_id"]
    return list(dedup.values())


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------
def _crowsfoot_side(sym: str) -> str | None:
    s = sym.strip()
    if s in {"||", "|o", "o|", "1", "0..1", "1..1"}:
        return "ONE"
    if s in {"}o", "o{", "}|", "|{", "}..", "..{", "*", "0..*", "1..*", "n", "m"}:
        return "MANY"
    return None


def _combine_dirs(dir_ab: str | None, dir_ba: str | None) -> str:
    # dir_ab = how many B per 1 A; dir_ba = how many A per 1 B
    if dir_ab == "ONE" and dir_ba == "ONE":
        return "1:1"
    if dir_ab == "MANY" and dir_ba == "ONE":
        return "1:N"
    if dir_ab == "ONE" and dir_ba == "MANY":
        return "N:1"
    if dir_ab == "MANY" and dir_ba == "MANY":
        return "M:N"
    return "UNKNOWN"


def parse_mermaid_or_pintora_er(code: str) -> dict[str, Any]:
    """Parse genuine Mermaid or Pintora erDiagram block."""
    raw = code or ""
    # Strip markdown fences if present
    m_fence = re.search(r"```(?:mermaid|pintora)?\s*(.*?)```", raw, re.S | re.I)
    if m_fence:
        raw = m_fence.group(1)

    lines = [l.rstrip() for l in raw.splitlines()]
    # Find erDiagram header
    er_start = None
    for idx, l in enumerate(lines):
        if re.match(r"^\s*erDiagram\b", l, re.I):
            er_start = idx
            break
    if er_start is None:
        return {"is_er": False, "parse_ok": False, "reason": "not_erDiagram"}

    body_lines = lines[er_start + 1 :]
    entities: dict[str, dict[str, Any]] = {}
    relationships: list[dict[str, Any]] = []
    excluded_constructs: list[str] = []
    cur_ent: str | None = None

    rel_pat = re.compile(
        r'^\s*"?([A-Za-z0-9_\-\s]+?)"?\s+'
        r'([\|\}o]{2})\s*(?:--|\.\.)\s*([\|\{o]{2})\s+'
        r'"?([A-Za-z0-9_\-\s]+?)"?\s*:\s*(.*)$'
    )
    ent_open_pat = re.compile(r'^\s*"?([A-Za-z0-9_\-]+)"?\s*\{\s*$')
    attr_pat = re.compile(r"^\s*([A-Za-z0-9_\[\]\(\),]+)\s+([A-Za-z0-9_\-]+)(?:\s+(PK|FK|UK))?(?:\s+\"([^\"]*)\")?.*$")

    for l in body_lines:
        s = l.strip()
        if not s or s.startswith("%%") or s.lower().startswith("title:"):
            continue
        if cur_ent is not None:
            if s == "}":
                cur_ent = None
                continue
            ma = attr_pat.match(s)
            if ma:
                atype, aname, key_tag = ma.group(1), ma.group(2), (ma.group(3) or "").upper()
                is_surrogate = bool(key_tag in {"PK", "FK"} or SURROGATE_ATTR_PAT.match(aname))
                entities[cur_ent]["raw_attributes"].append(
                    {"name": aname, "type": atype, "key": key_tag or None, "is_surrogate": is_surrogate}
                )
                if not is_surrogate:
                    entities[cur_ent]["domain_attributes"].append(aname)
            continue

        mo = ent_open_pat.match(s)
        if mo:
            ename = mo.group(1).strip()
            cur_ent = ename
            entities.setdefault(ename, {"raw_attributes": [], "domain_attributes": []})
            continue

        mr = rel_pat.match(s)
        if mr:
            e1, left_sym, right_sym, e2, label = (
                mr.group(1).strip(),
                mr.group(2),
                mr.group(3),
                mr.group(4).strip(),
                mr.group(5).strip().strip('"'),
            )
            entities.setdefault(e1, {"raw_attributes": [], "domain_attributes": []})
            entities.setdefault(e2, {"raw_attributes": [], "domain_attributes": []})
            # In Mermaid `A left--right B`, left sits near A (cardinality of A per B = dir_ba),
            # right sits near B (cardinality of B per A = dir_ab).
            dir_ba = _crowsfoot_side(left_sym)
            dir_ab = _crowsfoot_side(right_sym)
            card = _combine_dirs(dir_ab, dir_ba)
            relationships.append(
                {
                    "source": e1,
                    "target": e2,
                    "predicate": label,
                    "raw_left_mult": left_sym,
                    "raw_right_mult": right_sym,
                    "dir_ab": dir_ab or "UNKNOWN",
                    "dir_ba": dir_ba or "UNKNOWN",
                    "cardinality": card,
                    "uml_kind": "er_association",
                }
            )
            continue

    placeholder_hits = [e for e in entities if GENERIC_PLACEHOLDER_PAT.match(e)]
    placeholder_attrs = [
        a["name"]
        for ed in entities.values()
        for a in ed["raw_attributes"]
        if GENERIC_PLACEHOLDER_PAT.match(a["name"])
    ]
    if placeholder_hits or placeholder_attrs:
        excluded_constructs.append(f"placeholder_identifiers:{len(placeholder_hits)+len(placeholder_attrs)}")

    return {
        "is_er": True,
        "parse_ok": len(entities) >= 1,
        "entities": entities,
        "relationships": relationships,
        "excluded_constructs": excluded_constructs,
        "has_placeholder_identifiers": bool(placeholder_hits or placeholder_attrs),
        "uml_stats": {
            "excluded_methods": 0,
            "excluded_inheritance": 0,
            "excluded_enums": 0,
            "excluded_interfaces": 0,
            "abstract_classes": 0,
            "excluded_dotted_or_assoc_class": 0,
        },
    }


def _parse_uml_mult(mult_str: str | None) -> str | None:
    if not mult_str:
        return None
    m = mult_str.strip().strip('"').strip("'").lower()
    if not m:
        return None
    # Handle ranges like 0..1, 1..1, 0..*, 1..*, 2..*, 0..2, 1..n, *, n, 1, 2
    if m in {"1", "0..1", "1..1", "0,1", "1..1"}:
        return "ONE"
    if "*" in m or "n" in m or "m" in m:
        return "MANY"
    mr = re.match(r"^(\d+)\s*\.\.\s*(\d+)$", m)
    if mr:
        hi = int(mr.group(2))
        return "ONE" if hi <= 1 else "MANY"
    if re.match(r"^\d+$", m):
        val = int(m)
        return "ONE" if val <= 1 else "MANY"
    return None


def parse_plantuml_class_diagram(code: str) -> dict[str, Any]:
    """Parse genuine PlantUML class/entity diagram and cleanly isolate/exclude non-ER UML constructs."""
    raw = code or ""
    m_uml = re.search(r"@startuml(.*?)@enduml", raw, re.S | re.I)
    if m_uml:
        raw = m_uml.group(1)

    lines = [l.rstrip() for l in raw.splitlines()]
    # Reject sequence/activity/state/usecase diagrams
    joined_low = raw.lower()
    if re.search(r"^\s*(participant|actor|autonumber|activate|deactivate)\b", joined_low, re.M) and not re.search(
        r"^\s*(abstract\s+)?(class|entity)\s+", joined_low, re.M
    ):
        return {"is_er": False, "parse_ok": False, "reason": "not_class_diagram"}

    entities: dict[str, dict[str, Any]] = {}
    abstract_classes: set[str] = set()
    enums: set[str] = set()
    interfaces: set[str] = set()
    relationships: list[dict[str, Any]] = []
    uml_stats = {
        "excluded_methods": 0,
        "excluded_inheritance": 0,
        "excluded_enums": 0,
        "excluded_interfaces": 0,
        "abstract_classes": 0,
        "excluded_dotted_or_assoc_class": 0,
        "excluded_nary_diamonds": 0,
    }
    excluded_constructs: list[str] = []

    block_kind: str | None = None
    block_name: str | None = None
    brace_depth = 0

    decl_pat = re.compile(
        r'^\s*(abstract\s+class|class|entity|enum|interface)\s+"?([A-Za-z0-9_\s\-]+?)"?'
        r'(?:\s+as\s+([A-Za-z0-9_]+))?(?:\s*<<[^>]+>>)?\s*(\{)?\s*(\})?\s*$',
        re.I,
    )
    assoc_class_pat = re.compile(r"^\s*\(\s*\w+\s*,\s*\w+\s*\)\s*\.\.\s*\w+")
    # General binary UML relation line:
    # E1 ["m1"] <arrow> ["m2"] E2 [: label]
    uml_rel_pat = re.compile(
        r'^\s*"?([A-Za-z0-9_]+)"?\s+'
        r'(?:"([^"]*)"\s*)?'
        r'(<\|--|--\|>|<\|\.\.|\.\.\|>|<\|-|-\|>|\*-->|<\--\*|\*--|--\*|\*-|-\*|\*->|<-\*|o-->|<--o|o--|--o|o-|-o|-->|<--|<->|--|-|\.\.>|\.\.)'
        r'(?:\s*"([^"]*)")?\s+'
        r'"?([A-Za-z0-9_]+)"?'
        r'(?:\s*:\s*(.*))?$'
    )
    # Also support tight syntax with no spaces around connector, e.g. Airline "0..1"-"0..*" Employee
    uml_rel_tight_pat = re.compile(
        r'^\s*"?([A-Za-z0-9_]+)"?\s*'
        r'(?:"([^"]*)")?\s*'
        r'(<\|--|--\|>|<\|\.\.|\.\.\|>|<\|-|-\|>|\*-->|<--\*|\*--|--\*|\*-|-\*|\*->|<-\*|o-->|<--o|o--|--o|o-|-o|-->|<--|<->|--|-|\.\.>|\.\.)'
        r'\s*(?:"([^"]*)")?\s*'
        r'"?([A-Za-z0-9_]+)"?'
        r'(?:\s*:\s*(.*))?$'
    )

    alias_map: dict[str, str] = {}

    for raw_l in lines:
        s = raw_l.strip()
        if not s or s.startswith("'") or s.startswith("//") or s.startswith("/*"):
            continue
        if re.match(r"^(skinparam|hide|show|title|package|namespace|note|together|left to right|top to bottom)\b", s, re.I):
            if s.endswith("{") and block_kind is None:
                # package block — ignore wrapper braces
                continue
            continue

        if block_kind is not None:
            if s == "}":
                block_kind = None
                block_name = None
                continue
            if s.startswith("--") or s.startswith("=="):
                continue
            if block_kind in {"enum", "interface"}:
                continue
            # Inside class / abstract class / entity
            if "(" in s and ")" in s:
                uml_stats["excluded_methods"] += 1
                continue
            # Strip visibility / static / stereotypes
            clean = re.sub(r"^[+\-#~]\s*", "", s)
            clean = re.sub(r"\{[^}]*\}", "", clean).strip()
            clean = re.sub(r"<<[^>]*>>", "", clean).strip()
            clean = re.sub(r"=\s*.*$", "", clean).strip()
            if not clean:
                continue
            # Handle `Type Name` or `Name : Type` or `Name`
            if ":" in clean:
                aname = clean.split(":", 1)[0].strip()
                atype = clean.split(":", 1)[1].strip()
            else:
                parts = clean.split()
                if len(parts) >= 2:
                    atype = parts[0]
                    aname = parts[-1]
                else:
                    atype = ""
                    aname = parts[0]
            aname = re.sub(r"[^A-Za-z0-9_]", "", aname)
            if aname and block_name in entities:
                is_surrogate = bool(SURROGATE_ATTR_PAT.match(aname))
                entities[block_name]["raw_attributes"].append(
                    {"name": aname, "type": atype, "key": None, "is_surrogate": is_surrogate}
                )
                if not is_surrogate:
                    entities[block_name]["domain_attributes"].append(aname)
            continue

        if s == "}":
            continue

        md = decl_pat.match(s)
        if md:
            kind = re.sub(r"\s+", " ", md.group(1).lower())
            cname = md.group(2).strip()
            alias = md.group(3)
            has_open = bool(md.group(4))
            has_close = bool(md.group(5))
            if alias:
                alias_map[alias] = cname
            if kind == "enum":
                enums.add(cname)
                uml_stats["excluded_enums"] += 1
            elif kind == "interface":
                interfaces.add(cname)
                uml_stats["excluded_interfaces"] += 1
            else:
                if kind == "abstract class":
                    abstract_classes.add(cname)
                    uml_stats["abstract_classes"] += 1
                entities.setdefault(
                    cname,
                    {"raw_attributes": [], "domain_attributes": [], "is_abstract": kind == "abstract class"},
                )
            if has_open and not has_close:
                block_kind = kind
                block_name = cname
            continue

        if assoc_class_pat.match(s):
            uml_stats["excluded_dotted_or_assoc_class"] += 1
            excluded_constructs.append(f"assoc_class:{s[:60]}")
            continue

        # Check explicit Java/PlantUML class inheritance declarations (not relationship labels like `: implements`)
        if re.match(r"^\s*(?:abstract\s+)?class\s+\w+\s+(?:extends|implements)\s+\w+", s, re.I):
            uml_stats["excluded_inheritance"] += 1
            continue

        mr = uml_rel_pat.match(s) or uml_rel_tight_pat.match(s)
        if mr:
            e1_raw, m1, arrow, m2, e2_raw, label = (
                mr.group(1),
                mr.group(2),
                mr.group(3),
                mr.group(4),
                mr.group(5),
                (mr.group(6) or "").strip(),
            )
            e1 = alias_map.get(e1_raw, e1_raw)
            e2 = alias_map.get(e2_raw, e2_raw)
            # Exclude PlantUML n-ary association diamond nodes
            if e1.lower() == "diamond" or e2.lower() == "diamond":
                uml_stats["excluded_nary_diamonds"] += 1
                continue
            # Filter out inheritance & realization
            if "<|" in arrow or "|>" in arrow:
                uml_stats["excluded_inheritance"] += 1
                continue
            # Filter out dotted dependencies without multiplicities
            if arrow in {"..", "..>"}:
                uml_stats["excluded_dotted_or_assoc_class"] += 1
                continue
            # Skip relationships referencing excluded enums/interfaces
            if e1 in enums or e2 in enums or e1 in interfaces or e2 in interfaces:
                uml_stats["excluded_dotted_or_assoc_class"] += 1
                continue
            entities.setdefault(e1, {"raw_attributes": [], "domain_attributes": [], "is_abstract": False})
            entities.setdefault(e2, {"raw_attributes": [], "domain_attributes": [], "is_abstract": False})
            # UML end-multiplicity semantics: `E1 "m1" -- "m2" E2`:
            # m2 sits near E2 = how many E2 per E1 (dir_ab); m1 sits near E1 = how many E1 per E2 (dir_ba).
            dir_ab = _parse_uml_mult(m2)
            dir_ba = _parse_uml_mult(m1)
            card = _combine_dirs(dir_ab, dir_ba)
            uml_kind = (
                "composition"
                if "*" in arrow
                else ("aggregation" if "o" in arrow else "association")
            )
            # Clean directional marker arrows in label like `<` or `>`
            clean_label = re.sub(r"^\s*[<>]\s*|\s*[<>]\s*$", "", label).strip()
            relationships.append(
                {
                    "source": e1,
                    "target": e2,
                    "predicate": clean_label,
                    "raw_left_mult": m1,
                    "raw_right_mult": m2,
                    "dir_ab": dir_ab or "UNKNOWN",
                    "dir_ba": dir_ba or "UNKNOWN",
                    "cardinality": card,
                    "uml_kind": uml_kind,
                }
            )

    if uml_stats["excluded_inheritance"]:
        excluded_constructs.append(f"inheritance:{uml_stats['excluded_inheritance']}")
    if uml_stats["excluded_methods"]:
        excluded_constructs.append(f"methods:{uml_stats['excluded_methods']}")
    if uml_stats["excluded_enums"]:
        excluded_constructs.append(f"enums:{uml_stats['excluded_enums']}")
    if uml_stats["excluded_interfaces"]:
        excluded_constructs.append(f"interfaces:{uml_stats['excluded_interfaces']}")
    if uml_stats["abstract_classes"]:
        excluded_constructs.append(f"abstract_classes:{uml_stats['abstract_classes']}")
    if uml_stats["excluded_dotted_or_assoc_class"]:
        excluded_constructs.append(f"dotted_or_assoc_class:{uml_stats['excluded_dotted_or_assoc_class']}")
    if uml_stats["excluded_nary_diamonds"]:
        excluded_constructs.append(f"nary_diamonds:{uml_stats['excluded_nary_diamonds']}")

    return {
        "is_er": len(entities) >= 1,
        "parse_ok": len(entities) >= 1,
        "entities": entities,
        "relationships": relationships,
        "excluded_constructs": excluded_constructs,
        "has_placeholder_identifiers": any(GENERIC_PLACEHOLDER_PAT.match(e) for e in entities),
        "uml_stats": uml_stats,
    }


# ---------------------------------------------------------------------------
# Record loaders for each Tier 1 staged source
# ---------------------------------------------------------------------------
def load_tier1_records() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (source_inventory, candidate_records)."""
    inventory: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []

    # 1. Zenodo 19599470 (Text2UML Golden UML Dataset — CC-BY-4.0)
    z_dir = STAGING / "zenodo_19599470_text2uml" / "extracted_dataset_uml" / "dataset_uml"
    z_scens = sorted([p for p in z_dir.iterdir() if p.is_dir()]) if z_dir.exists() else []
    inventory.append(
        {
            "source_id": "zenodo_19599470_text2uml",
            "name": "Text2UML Golden UML Dataset (Calamo, Mecella, Snoeck)",
            "url": "https://zenodo.org/records/19599470",
            "doi": "10.5281/zenodo.19599470",
            "license": "CC-BY-4.0",
            "redistribution": "Permitted with attribution (open access CC-BY-4.0)",
            "format": "Directory of Markdown descriptions + PlantUML (.txt) + metadata.txt",
            "total_records": len(z_scens),
            "provenance": "human_authored_academic",
            "is_synthetic_or_llm": False,
            "notes": "Original plantuml.txt used (plantuml_adjusted.txt corrupts <|-- inheritance into fake 0..*--0..* associations). Companion GitHub IlKaiser/text2uml (GPL-3.0) mirrors the same 45 scenarios; Complexity-Levels Zenodo archive contains 18 LLM-rewritten complexity paraphrases of these same 45 specs.",
        }
    )
    for sp in z_scens:
        desc = (sp / "description.md").read_text(encoding="utf-8", errors="replace").strip() if (sp / "description.md").exists() else ""
        puml = (sp / "plantuml.txt").read_text(encoding="utf-8", errors="replace").strip() if (sp / "plantuml.txt").exists() else ""
        meta_txt = (sp / "metadata.txt").read_text(encoding="utf-8", errors="replace").strip() if (sp / "metadata.txt").exists() else ""
        meta_kv: dict[str, str] = {}
        for line in meta_txt.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta_kv[k.strip().lower()] = v.strip()
        all_records.append(
            {
                "record_id": f"zenodo19599470::{sp.name}",
                "source_id": "zenodo_19599470_text2uml",
                "scenario_name": sp.name,
                "license": "cc-by-4.0",
                "is_synthetic_or_llm": False,
                "provenance": f"human_authored_academic ({meta_kv.get('source', 'unknown')})",
                "domain": meta_kv.get("domain", ""),
                "language": meta_kv.get("language", "English"),
                "text": desc,
                "target_code": puml,
                "parser_kind": "plantuml",
            }
        )

    # 2. GitHub IlKaiser/text2uml (mirror of Zenodo 19599470, GPL-3.0)
    inventory.append(
        {
            "source_id": "github_IlKaiser__text2uml",
            "name": "IlKaiser/text2uml (GitHub companion repository)",
            "url": "https://github.com/IlKaiser/text2uml",
            "license": "GPL-3.0",
            "redistribution": "Copyleft GPL-3.0 (prefer Zenodo 19599470 CC-BY-4.0 for the exact same 45 golden specs)",
            "format": "GitHub repository (45 scenario folders in dataset/, identical scenario set to Zenodo 19599470)",
            "total_records": 45,
            "provenance": "human_authored_academic_mirror",
            "is_synthetic_or_llm": False,
            "notes": "Verified via github_tree.json: exact same 45 scenario folders as Zenodo 19599470. Not double-counted; use Zenodo 19599470 CC-BY-4.0 copy instead.",
        }
    )

    # 3. HuggingFace LaserOverrider/text2uml (Apache-2.0)
    lo_path = STAGING / "hf_LaserOverrider__text2uml" / "fetched_rows.jsonl"
    lo_rows = [json.loads(l) for l in lo_path.read_text(encoding="utf-8").splitlines() if l.strip()] if lo_path.exists() else []
    inventory.append(
        {
            "source_id": "hf_LaserOverrider__text2uml",
            "name": "LaserOverrider/text2uml",
            "url": "https://huggingface.co/datasets/LaserOverrider/text2uml",
            "license": "Apache-2.0",
            "redistribution": "Permitted (Apache-2.0)",
            "format": "Parquet / JSONL (name, instruction, input, output PlantUML)",
            "total_records": len(lo_rows),
            "provenance": "human_authored_academic_merode",
            "is_synthetic_or_llm": False,
            "notes": "27 conceptual modeling specs (KU Leuven / MERODE style) with PlantUML classes and explicit multiplicities, no attributes. Overlaps partially with Zenodo 19599470 (exact overlap computed below).",
        }
    )
    for r in lo_rows:
        all_records.append(
            {
                "record_id": f"laseroverrider::{r.get('name') or r.get('_row_idx')}",
                "source_id": "hf_LaserOverrider__text2uml",
                "scenario_name": str(r.get("name") or ""),
                "license": "apache-2.0",
                "is_synthetic_or_llm": False,
                "provenance": "human_authored_academic_merode",
                "domain": "",
                "language": "English",
                "text": str(r.get("input") or "").strip(),
                "target_code": str(r.get("output") or "").strip(),
                "parser_kind": "plantuml",
            }
        )

    # 4. Celiadraw/text-to-mermaid
    c1_path = STAGING / "hf_Celiadraw__text-to-mermaid" / "raw" / "true_clean.csv"
    with c1_path.open("r", encoding="utf-8", errors="replace") as f:
        c1_rows = list(csv.DictReader(f))
    c1_er = [(i, r) for i, r in enumerate(c1_rows) if "erdiagram" in (r.get("output") or "").lower()]
    inventory.append(
        {
            "source_id": "hf_Celiadraw__text-to-mermaid",
            "name": "Celiadraw/text-to-mermaid",
            "url": "https://huggingface.co/datasets/Celiadraw/text-to-mermaid",
            "license": "UNSPECIFIED",
            "redistribution": "UNCLEAR — no license declared in HF card or repository",
            "format": "CSV (prompt, output Mermaid)",
            "total_records": len(c1_rows),
            "er_subset_count": len(c1_er),
            "provenance": "synthetic_llm",
            "is_synthetic_or_llm": True,
            "notes": f"Mixed diagram corpus ({len(c1_rows)} total; {len(c1_er)} contain erDiagram). Terse synthetic prompts ('Draw an ERD for X. Include entities like...') where attributes and cardinalities in output are LLM-invented.",
        }
    )
    for i, r in c1_er:
        all_records.append(
            {
                "record_id": f"celiadraw1::row_{i}",
                "source_id": "hf_Celiadraw__text-to-mermaid",
                "scenario_name": f"row_{i}",
                "license": "unspecified",
                "is_synthetic_or_llm": True,
                "provenance": "synthetic_llm",
                "domain": "",
                "language": "English",
                "text": str(r.get("prompt") or "").strip(),
                "target_code": str(r.get("output") or "").strip(),
                "parser_kind": "mermaid",
            }
        )

    # 5. Celiadraw/text-to-mermaid-2
    c2_path = STAGING / "hf_Celiadraw__text-to-mermaid-2" / "raw" / "new_dataset_format_clean.csv"
    with c2_path.open("r", encoding="utf-8", errors="replace") as f:
        c2_rows = list(csv.DictReader(f))
    c2_er = [(i, r) for i, r in enumerate(c2_rows) if "erdiagram" in (r.get("output") or "").lower()]
    inventory.append(
        {
            "source_id": "hf_Celiadraw__text-to-mermaid-2",
            "name": "Celiadraw/text-to-mermaid-2",
            "url": "https://huggingface.co/datasets/Celiadraw/text-to-mermaid-2",
            "license": "UNSPECIFIED",
            "redistribution": "UNCLEAR — no license declared in HF card or repository",
            "format": "CSV (prompt, output Mermaid)",
            "total_records": len(c2_rows),
            "er_subset_count": len(c2_er),
            "provenance": "synthetic_llm",
            "is_synthetic_or_llm": True,
            "notes": f"Mixed diagram corpus ({len(c2_rows)} total; {len(c2_er)} contain erDiagram). Very short 1-sentence synthetic prompts (median 14 words) with ungrounded attributes & cardinalities.",
        }
    )
    for i, r in c2_er:
        all_records.append(
            {
                "record_id": f"celiadraw2::row_{i}",
                "source_id": "hf_Celiadraw__text-to-mermaid-2",
                "scenario_name": f"row_{i}",
                "license": "unspecified",
                "is_synthetic_or_llm": True,
                "provenance": "synthetic_llm",
                "domain": "",
                "language": "English",
                "text": str(r.get("prompt") or "").strip(),
                "target_code": str(r.get("output") or "").strip(),
                "parser_kind": "mermaid",
            }
        )

    # 6. huytd189/pintora-instruct
    pi_path = STAGING / "hf_huytd189__pintora-instruct" / "raw" / "data.csv"
    with pi_path.open("r", encoding="utf-8", errors="replace") as f:
        pi_rows = list(csv.DictReader(f))
    pi_er = [(i, r) for i, r in enumerate(pi_rows) if "erdiagram" in (r.get("code") or "").lower()]
    inventory.append(
        {
            "source_id": "hf_huytd189__pintora-instruct",
            "name": "huytd189/pintora-instruct",
            "url": "https://huggingface.co/datasets/huytd189/pintora-instruct",
            "license": "MIT",
            "redistribution": "Permitted (MIT)",
            "format": "CSV (instruction, code Pintora, output image path)",
            "total_records": len(pi_rows),
            "er_subset_count": len(pi_er),
            "provenance": "synthetic_random_template",
            "is_synthetic_or_llm": True,
            "notes": f"Mixed Pintora diagrams ({len(pi_rows)} total; {len(pi_er)} erDiagram). Generic 5-13 word prompts ('Design an Entity Relationship diagram') paired with randomly generated Ent0/TABLE_0 or nonsensical schemas.",
        }
    )
    for i, r in pi_er:
        all_records.append(
            {
                "record_id": f"pintora_inst::row_{i}",
                "source_id": "hf_huytd189__pintora-instruct",
                "scenario_name": f"row_{i}",
                "license": "mit",
                "is_synthetic_or_llm": True,
                "provenance": "synthetic_random_template",
                "domain": "",
                "language": "English",
                "text": str(r.get("instruction") or "").strip(),
                "target_code": str(r.get("code") or "").strip(),
                "parser_kind": "mermaid",
            }
        )

    # 7. huytd189/pintora-edit-instruct
    pe_path = STAGING / "hf_huytd189__pintora-edit-instruct" / "raw" / "data.csv"
    with pe_path.open("r", encoding="utf-8", errors="replace") as f:
        pe_rows = list(csv.DictReader(f))
    pe_er = [(i, r) for i, r in enumerate(pe_rows) if "erdiagram" in (r.get("output") or "").lower()]
    inventory.append(
        {
            "source_id": "hf_huytd189__pintora-edit-instruct",
            "name": "huytd189/pintora-edit-instruct",
            "url": "https://huggingface.co/datasets/huytd189/pintora-edit-instruct",
            "license": "MIT",
            "redistribution": "Permitted (MIT)",
            "format": "CSV (instruction, input diagram, output diagram)",
            "total_records": len(pe_rows),
            "er_subset_count": len(pe_er),
            "provenance": "synthetic_diagram_edit",
            "is_synthetic_or_llm": True,
            "notes": "Diagram-editing delta instructions ('Add timestamps and soft delete to this ER diagram'), not natural-language system descriptions.",
        }
    )
    for i, r in pe_er:
        all_records.append(
            {
                "record_id": f"pintora_edit::row_{i}",
                "source_id": "hf_huytd189__pintora-edit-instruct",
                "scenario_name": f"row_{i}",
                "license": "mit",
                "is_synthetic_or_llm": True,
                "provenance": "synthetic_diagram_edit",
                "domain": "",
                "language": "English",
                "text": str(r.get("instruction") or "").strip(),
                "target_code": str(r.get("output") or "").strip(),
                "parser_kind": "edit_rejected",
            }
        )

    # 8. martincousseau/mermaid-persona-queries
    mp_path = STAGING / "hf_martincousseau__mermaid-persona-queries" / "raw" / "train.jsonl"
    mp_rows = [json.loads(l) for l in mp_path.read_text(encoding="utf-8").splitlines() if l.strip()] if mp_path.exists() else []
    inventory.append(
        {
            "source_id": "hf_martincousseau__mermaid-persona-queries",
            "name": "martincousseau/mermaid-persona-queries",
            "url": "https://huggingface.co/datasets/martincousseau/mermaid-persona-queries",
            "license": "CC-BY-4.0",
            "redistribution": "Permitted with attribution (CC-BY-4.0)",
            "format": "JSONL (id, query, persona_id, persona_name, persona_style — NO target diagrams)",
            "total_records": len(mp_rows),
            "er_subset_count": 0,
            "provenance": "synthetic_prompt_only",
            "is_synthetic_or_llm": True,
            "notes": "Prompt-only LLM evaluation queries (50 queries + 5 persona definitions); contains ZERO ground-truth ER diagrams or annotations.",
        }
    )

    # 9. ibivibiv/plantuml-training
    pu_path = STAGING / "hf_ibivibiv__plantuml-training" / "fetched_rows.jsonl"
    pu_rows = [json.loads(l) for l in pu_path.read_text(encoding="utf-8").splitlines() if l.strip()] if pu_path.exists() else []
    pu_cls = []
    for i, r in enumerate(pu_rows):
        txt = str(r.get("text") or "")
        if "Output:" in txt and re.search(r"\b(class|entity)\s+[A-Za-z0-9_]+", txt.split("Output:", 1)[1]):
            pu_cls.append((i, r))
    inventory.append(
        {
            "source_id": "hf_ibivibiv__plantuml-training",
            "name": "ibivibiv/plantuml-training",
            "url": "https://huggingface.co/datasets/ibivibiv/plantuml-training",
            "license": "UNSPECIFIED",
            "redistribution": "UNCLEAR — no license declared in HF card or repository",
            "format": "Parquet / JSONL (single 'text' column: 'Instruction: ... Output: @startuml...')",
            "total_records": len(pu_rows),
            "er_subset_count": len(pu_cls),
            "provenance": "synthetic_llm_backtranslated",
            "is_synthetic_or_llm": True,
            "notes": f"Mixed PlantUML ({len(pu_rows)} total; {len(pu_cls)} contain class/entity blocks). Prompts are LLM-backtranslated chatbot replies ('Certainly! Here is a possible written request...'), mostly software OOP APIs/interfaces.",
        }
    )
    for i, r in pu_cls:
        full = str(r.get("text") or "")
        inst_part, out_part = full.split("Output:", 1)
        inst_part = re.sub(r"^\s*Instruction:\s*", "", inst_part, flags=re.I).strip()
        all_records.append(
            {
                "record_id": f"plantuml_train::row_{i}",
                "source_id": "hf_ibivibiv__plantuml-training",
                "scenario_name": f"row_{i}",
                "license": "unspecified",
                "is_synthetic_or_llm": True,
                "provenance": "synthetic_llm_backtranslated",
                "domain": "",
                "language": "English",
                "text": inst_part,
                "target_code": out_part.strip(),
                "parser_kind": "plantuml",
            }
        )

    # 10. Zenodo 14793041 (Python-UML) & 14045263 (Java-UML)
    inventory.append(
        {
            "source_id": "zenodo_14793041_python_uml",
            "name": "Python-UML class diagram (Zenodo 14793041)",
            "url": "https://zenodo.org/records/14793041",
            "license": "CC-BY-4.0",
            "redistribution": "Permitted with attribution (CC-BY-4.0)",
            "format": "Plain text (Python source code -> UML class lists)",
            "total_records": 1,
            "er_subset_count": 0,
            "provenance": "code_to_uml_synthetic",
            "is_synthetic_or_llm": True,
            "notes": "Code-to-UML corpus with obfuscated Python code (e.g., class fgfgfdg, def gfgdf); ZERO natural-language system descriptions. Rejected.",
        }
    )
    inventory.append(
        {
            "source_id": "zenodo_14045263_java_uml",
            "name": "Java-UML class diagram (Zenodo 14045263)",
            "url": "https://zenodo.org/records/14045263",
            "license": "CC-BY-4.0",
            "redistribution": "Permitted with attribution (CC-BY-4.0)",
            "format": "Plain text (Java source code -> UML class lists)",
            "total_records": 1,
            "er_subset_count": 0,
            "provenance": "code_to_uml_synthetic",
            "is_synthetic_or_llm": True,
            "notes": "Code-to-UML corpus with obfuscated Java code (e.g., class PUUlCcOlkIv); ZERO natural-language system descriptions. Rejected.",
        }
    )

    return inventory, all_records


# ---------------------------------------------------------------------------
# Main Audit Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    print("Loading ALL existing local datasets + Bench-Gen v1 for deduplication ...")
    local_docs = load_local_corpus()
    local_exact = {d["norm"]: d for d in local_docs}
    local_sents: dict[str, dict[str, Any]] = {}
    for d in local_docs:
        for s in d["sents"]:
            if s not in local_sents or d["is_benchmark"]:
                local_sents[s] = d
    print(f"  Indexed {len(local_docs)} unique local texts ({sum(1 for d in local_docs if d['is_benchmark'])} Bench-Gen v1).")

    inventory, records = load_tier1_records()
    print(f"Loaded {len(records)} extracted ER/UML candidate records across {len(inventory)} inventoried sources.")

    audited: list[dict[str, Any]] = []

    # Step 1: Parse + text-grounding + local deduplication
    for rec in records:
        text = rec["text"]
        text_norm = norm_text(text)
        text_tokens = text_norm.split()
        text_tokens_sing = {simple_singular(t) for t in text_tokens}
        word_count = len(text_tokens)
        sents = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(norm_text(s).split()) >= 4]
        sent_count = len(sents)

        if rec["parser_kind"] == "edit_rejected":
            parsed = {"is_er": False, "parse_ok": False, "reason": "diagram_edit_task", "entities": {}, "relationships": [], "excluded_constructs": [], "has_placeholder_identifiers": False, "uml_stats": {}}
        elif rec["parser_kind"] == "mermaid":
            parsed = parse_mermaid_or_pintora_er(rec["target_code"])
        else:
            parsed = parse_plantuml_class_diagram(rec["target_code"])

        # Text-groundedness audit (NEVER silently infer ungrounded spans!)
        ent_names = list((parsed.get("entities") or {}).keys())
        grounded_ents: list[dict[str, str]] = []
        ungrounded_ents: list[str] = []
        for e in ent_names:
            ok, mtype = is_term_grounded_in_text(e, text_norm, text_tokens_sing)
            if ok:
                grounded_ents.append({"entity": e, "match_type": mtype})
            else:
                ungrounded_ents.append(e)

        grounded_attrs: list[dict[str, str]] = []
        ungrounded_attrs: list[dict[str, str]] = []
        for ename, edata in (parsed.get("entities") or {}).items():
            for a in edata.get("domain_attributes") or []:
                ok, mtype = is_term_grounded_in_text(a, text_norm, text_tokens_sing)
                if ok:
                    grounded_attrs.append({"entity": ename, "attribute": a, "match_type": mtype})
                else:
                    ungrounded_attrs.append({"entity": ename, "attribute": a})

        rels = parsed.get("relationships") or []
        explicit_card_rels = [r for r in rels if r["cardinality"] in {"1:1", "1:N", "N:1", "M:N"}]
        has_card_cues = bool(CARDINALITY_CUE_PAT.search(text))
        is_terse_command = bool(TERSE_COMMAND_PREFIX_PAT.match(text.strip())) and word_count <= 45 and sent_count <= 3
        is_chatbot_meta = bool(CHATBOT_META_PAT.search(text))
        is_oop_code = bool(OOP_CODE_SIGNAL_PAT.search(text + "\n" + rec["target_code"]))

        # Deduplication vs ALL local datasets & Bench-Gen v1
        cand_ngrams = word_ngrams(text_norm, 3)
        cand_sents = sentence_norms(text)
        local_match: dict[str, Any] | None = None
        if text_norm in local_exact:
            d = local_exact[text_norm]
            local_match = {"match_kind": "exact_text", "score": 1.0, "source": d["source"], "doc_id": d["doc_id"], "is_benchmark": d["is_benchmark"]}
        else:
            # Check sentence overlap first (fast)
            for s in cand_sents:
                if s in local_sents:
                    d = local_sents[s]
                    local_match = {"match_kind": "exact_sentence_overlap", "score": 1.0, "source": d["source"], "doc_id": d["doc_id"], "is_benchmark": d["is_benchmark"]}
                    if d["is_benchmark"]:
                        break
            # Check 3-gram Jaccard near-duplicate against ALL local docs
            best_j = 0.0
            best_d: dict[str, Any] | None = None
            for d in local_docs:
                j = jaccard(cand_ngrams, d["ngrams"])
                if j > best_j:
                    best_j = j
                    best_d = d
            if best_d and best_j >= 0.25:
                if local_match is None or (best_d["is_benchmark"] and not local_match["is_benchmark"]):
                    local_match = {
                        "match_kind": "near_duplicate_3gram",
                        "score": round(best_j, 4),
                        "source": best_d["source"],
                        "doc_id": best_d["doc_id"],
                        "is_benchmark": best_d["is_benchmark"],
                    }

        norm_ent_set = {norm_identifier(e) for e in ent_names if norm_identifier(e)}
        ent_ground_ratio = len(grounded_ents) / len(ent_names) if ent_names else 0.0
        total_domain_attrs = len(grounded_attrs) + len(ungrounded_attrs)
        attr_ground_ratio = len(grounded_attrs) / total_domain_attrs if total_domain_attrs else 1.0

        audited.append(
            {
                "record_id": rec["record_id"],
                "source_id": rec["source_id"],
                "scenario_name": rec["scenario_name"],
                "license": rec["license"],
                "is_synthetic_or_llm": rec["is_synthetic_or_llm"],
                "provenance": rec["provenance"],
                "domain": rec["domain"],
                "language": rec["language"],
                "word_count": word_count,
                "sent_count": sent_count,
                "text": text,
                "text_norm": text_norm,
                "ngrams": cand_ngrams,
                "norm_ent_set": norm_ent_set,
                "parse_ok": bool(parsed.get("parse_ok")),
                "is_er": bool(parsed.get("is_er")),
                "entity_count": len(ent_names),
                "entities": ent_names,
                "grounded_entities": grounded_ents,
                "ungrounded_entities": ungrounded_ents,
                "entity_grounding_ratio": round(ent_ground_ratio, 4),
                "domain_attr_count": total_domain_attrs,
                "grounded_attributes": grounded_attrs,
                "ungrounded_attributes": ungrounded_attrs,
                "attr_grounding_ratio": round(attr_ground_ratio, 4),
                "relationship_count": len(rels),
                "explicit_cardinality_count": len(explicit_card_rels),
                "relationships": rels,
                "excluded_constructs": parsed.get("excluded_constructs") or [],
                "uml_stats": parsed.get("uml_stats") or {},
                "has_placeholder_identifiers": bool(parsed.get("has_placeholder_identifiers")),
                "has_cardinality_cues_in_text": has_card_cues,
                "is_terse_command": is_terse_command,
                "is_chatbot_meta": is_chatbot_meta,
                "is_oop_code": is_oop_code,
                "local_dedup_match": local_match,
            }
        )

    # Step 2: Cross-candidate deduplication & Schema-Family clustering (Union-Find)
    # Only cluster genuine non-placeholder records (focus on Zenodo + LaserOverrider + substantive ERs)
    n = len(audited)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    def _stem(s: str) -> str:
        s = re.sub(r"[^a-z0-9]", "", (s or "").lower())
        for suf in ("complex", "simplified", "basic", "mpc", "kul", "tuw", "museum", "system", "management"):
            if s.endswith(suf) and len(s) > len(suf) + 3:
                s = s[: -len(suf)]
        return s

    exact_text_first: dict[str, int] = {}
    cross_dups: dict[int, dict[str, Any]] = {}

    # Track exact duplicates across all records
    for i, a in enumerate(audited):
        tn = a["text_norm"]
        if tn in exact_text_first:
            j = exact_text_first[tn]
            union(i, j)
            cross_dups[i] = {"dup_of": audited[j]["record_id"], "kind": "exact_text", "score": 1.0}
        else:
            exact_text_first[tn] = i

    # Pairwise similarity & schema-family grouping on human/academic + non-terse records, plus intra-source Celiadraw dedup
    # First: compare all human-authored records (Zenodo 45 + LaserOverrider 27 = 72 -> super fast 72*72)
    human_idxs = [i for i, a in enumerate(audited) if not a["is_synthetic_or_llm"]]
    for p_i in range(len(human_idxs)):
        i = human_idxs[p_i]
        ai = audited[i]
        for p_j in range(p_i + 1, len(human_idxs)):
            j = human_idxs[p_j]
            aj = audited[j]
            tj = jaccard(ai["ngrams"], aj["ngrams"])
            ej = jaccard(ai["norm_ent_set"], aj["norm_ent_set"])
            shared_e = len(ai["norm_ent_set"] & aj["norm_ent_set"])
            stem_match = bool(_stem(ai["scenario_name"]) and _stem(ai["scenario_name"]) == _stem(aj["scenario_name"]))
            # Also check substring scenario match (e.g. Alpha_Insurance_Basic vs AlphaInsurance)
            s1 = re.sub(r"[^a-z0-9]", "", ai["scenario_name"].lower())
            s2 = re.sub(r"[^a-z0-9]", "", aj["scenario_name"].lower())
            substr_match = bool(len(min(s1, s2, key=len)) >= 6 and (s1 in s2 or s2 in s1))
            if tj >= 0.25 or (ej >= 0.55 and shared_e >= 3) or stem_match or substr_match:
                union(i, j)
                if tj >= 0.65 and j not in cross_dups:
                    cross_dups[j] = {
                        "dup_of": ai["record_id"],
                        "kind": "near_duplicate_text",
                        "score": round(tj, 4),
                    }
                elif (tj >= 0.25 or stem_match or substr_match or (ej >= 0.55 and shared_e >= 3)) and j not in cross_dups:
                    cross_dups[j] = {
                        "dup_of": ai["record_id"],
                        "kind": "same_schema_family_variant",
                        "score": round(max(tj, ej), 4),
                    }

    # Also cluster Celiadraw-1/2 by identical entity-set signature so we report exact schema diversity
    ent_sig_first: dict[tuple[str, ...], int] = {}
    for i, a in enumerate(audited):
        if a["is_synthetic_or_llm"] and len(a["norm_ent_set"]) >= 2:
            sig = tuple(sorted(a["norm_ent_set"]))
            if sig in ent_sig_first:
                union(i, ent_sig_first[sig])
            else:
                ent_sig_first[sig] = i

    # Assign deterministic schema_family_id
    root_to_fam: dict[int, str] = {}
    fam_members: dict[str, list[str]] = defaultdict(list)
    for i, a in enumerate(audited):
        r = find(i)
        if r not in root_to_fam:
            root_to_fam[r] = f"FAM_{len(root_to_fam)+1:04d}"
        fid = root_to_fam[r]
        a["schema_family_id"] = fid
        a["cross_dedup_match"] = cross_dups.get(i)
        fam_members[fid].append(a["record_id"])

    # Step 3: Three-way Triage Classification
    #   - verified_usable
    #   - potentially_usable_needs_review
    #   - rejected
    for a in audited:
        reject_reasons: list[str] = []
        review_flags: list[str] = []

        # Hard reject conditions
        if not a["is_er"] or not a["parse_ok"]:
            reject_reasons.append("not_parseable_er_or_class_diagram")
        if a["source_id"] == "hf_huytd189__pintora-edit-instruct":
            reject_reasons.append("diagram_edit_task_not_text_to_er")
        if a["has_placeholder_identifiers"]:
            reject_reasons.append("random_placeholder_identifiers")
        if a["entity_count"] < 2 or a["relationship_count"] < 1:
            reject_reasons.append("insufficient_schema_structure_lt2_entities_or_0_rels")
        if a["is_terse_command"]:
            reject_reasons.append("terse_diagram_prompt_not_system_description")
        if a["is_chatbot_meta"]:
            reject_reasons.append("llm_backtranslated_chatbot_meta_prompt")
        if a["is_oop_code"]:
            reject_reasons.append("software_oop_code_or_interface_hierarchy")
        if a["word_count"] < 18:
            reject_reasons.append("too_short_lt18_words")
        if a["local_dedup_match"]:
            lm = a["local_dedup_match"]
            if lm["is_benchmark"]:
                reject_reasons.append(f"bench_gen_v1_leakage:{lm['doc_id']}({lm['score']})")
            elif lm["match_kind"] == "exact_text" or lm["score"] >= 0.65:
                reject_reasons.append(f"duplicate_of_local_data:{lm['source']}({lm['score']})")
            else:
                review_flags.append(f"near_duplicate_local:{lm['source']}({lm['score']})")
        if a["cross_dedup_match"] and a["cross_dedup_match"]["kind"] in {"exact_text", "near_duplicate_text"}:
            reject_reasons.append(f"cross_source_duplicate:{a['cross_dedup_match']['dup_of']}({a['cross_dedup_match']['score']})")

        # For synthetic LLM Mermaid datasets: reject if attributes OR cardinalities are hallucinated/ungrounded
        if a["is_synthetic_or_llm"] and not reject_reasons:
            if a["domain_attr_count"] > 0 and a["attr_grounding_ratio"] < 0.50:
                reject_reasons.append("hallucinated_ungrounded_attributes")
            if a["explicit_cardinality_count"] > 0 and not a["has_cardinality_cues_in_text"]:
                reject_reasons.append("hallucinated_ungrounded_cardinalities")

        # Review flags (prevent premature auto-verification!)
        if a["license"] not in PERMISSIVE_LICENSES:
            review_flags.append(f"license_requires_review:{a['license']}")
        if a["is_synthetic_or_llm"]:
            review_flags.append("synthetic_or_llm_generated_text")
        if a["cross_dedup_match"] and a["cross_dedup_match"]["kind"] == "same_schema_family_variant":
            review_flags.append(f"same_schema_family_as:{a['cross_dedup_match']['dup_of']}")
        if a["ungrounded_entities"]:
            review_flags.append(f"ungrounded_entities:{len(a['ungrounded_entities'])}/{a['entity_count']}")
        if a["ungrounded_attributes"]:
            review_flags.append(f"ungrounded_attributes:{len(a['ungrounded_attributes'])}/{a['domain_attr_count']}")
        us = a["uml_stats"]
        if us.get("excluded_inheritance"):
            review_flags.append(f"uml_inheritance_excluded:{us['excluded_inheritance']}")
        if us.get("abstract_classes"):
            review_flags.append(f"uml_abstract_classes:{us['abstract_classes']}")
        if us.get("excluded_methods"):
            review_flags.append(f"uml_methods_excluded:{us['excluded_methods']}")
        if us.get("excluded_enums"):
            review_flags.append(f"uml_enums_excluded:{us['excluded_enums']}")
        if us.get("excluded_dotted_or_assoc_class"):
            review_flags.append(f"uml_dotted_or_assoc_class_excluded:{us['excluded_dotted_or_assoc_class']}")
        if us.get("excluded_nary_diamonds"):
            review_flags.append(f"uml_nary_diamonds_excluded:{us['excluded_nary_diamonds']}")
        if a["explicit_cardinality_count"] > 0 and not a["has_cardinality_cues_in_text"]:
            review_flags.append("cardinality_text_grounding_uncertain")

        if reject_reasons:
            a["triage_status"] = "rejected"
        elif (
            a["license"] in PERMISSIVE_LICENSES
            and not a["is_synthetic_or_llm"]
            and not a["ungrounded_entities"]
            and not a["ungrounded_attributes"]
            and not a["excluded_constructs"]
            and not (a["cross_dedup_match"] and a["cross_dedup_match"]["kind"] == "same_schema_family_variant")
        ):
            a["triage_status"] = "verified_usable"
        else:
            a["triage_status"] = "potentially_usable_needs_review"

        a["reject_reasons"] = reject_reasons
        a["review_flags"] = review_flags

    # Build aggregate stats per source & overall
    per_source: dict[str, dict[str, Any]] = {}
    for inv in inventory:
        sid = inv["source_id"]
        sub = [a for a in audited if a["source_id"] == sid]
        triage_counts = Counter(a["triage_status"] for a in sub)
        reject_counter = Counter(r.split(":")[0] for a in sub for r in a["reject_reasons"])
        review_counter = Counter(f.split(":")[0] for a in sub for f in a["review_flags"])
        usable_sub = [a for a in sub if a["triage_status"] != "rejected"]
        card_dist = Counter(r["cardinality"] for a in usable_sub for r in a["relationships"])
        per_source[sid] = {
            **inv,
            "audited_er_or_class_records": len(sub),
            "verified_usable": triage_counts["verified_usable"],
            "potentially_usable_needs_review": triage_counts["potentially_usable_needs_review"],
            "rejected_in_er_subset": triage_counts["rejected"],
            "top_reject_reasons": reject_counter.most_common(8),
            "top_review_flags": review_counter.most_common(8),
            "usable_entities_total": sum(a["entity_count"] for a in usable_sub),
            "usable_entities_grounded": sum(len(a["grounded_entities"]) for a in usable_sub),
            "usable_domain_attrs_total": sum(a["domain_attr_count"] for a in usable_sub),
            "usable_domain_attrs_grounded": sum(len(a["grounded_attributes"]) for a in usable_sub),
            "usable_relationships_total": sum(a["relationship_count"] for a in usable_sub),
            "usable_cardinality_distribution": dict(card_dist),
            "unique_schema_families_in_usable": len({a["schema_family_id"] for a in usable_sub}),
        }

    # Overall usable breakdown (verified + needs_review)
    verified = [a for a in audited if a["triage_status"] == "verified_usable"]
    needs_review = [a for a in audited if a["triage_status"] == "potentially_usable_needs_review"]
    rejected = [a for a in audited if a["triage_status"] == "rejected"]

    def _agg_ann(items: list[dict[str, Any]]) -> dict[str, Any]:
        c_dist = Counter(r["cardinality"] for a in items for r in a["relationships"])
        return {
            "records": len(items),
            "unique_schema_families": len({a["schema_family_id"] for a in items}),
            "entities_total": sum(a["entity_count"] for a in items),
            "entities_grounded": sum(len(a["grounded_entities"]) for a in items),
            "entities_ungrounded": sum(len(a["ungrounded_entities"]) for a in items),
            "domain_attrs_total": sum(a["domain_attr_count"] for a in items),
            "domain_attrs_grounded": sum(len(a["grounded_attributes"]) for a in items),
            "domain_attrs_ungrounded": sum(len(a["ungrounded_attributes"]) for a in items),
            "relationships_total": sum(a["relationship_count"] for a in items),
            "explicit_cardinality_relationships": sum(a["explicit_cardinality_count"] for a in items),
            "cardinality_distribution": dict(c_dist),
            "uml_excluded_inheritance": sum(a["uml_stats"].get("excluded_inheritance", 0) for a in items),
            "uml_excluded_methods": sum(a["uml_stats"].get("excluded_methods", 0) for a in items),
            "uml_excluded_enums": sum(a["uml_stats"].get("excluded_enums", 0) for a in items),
            "uml_abstract_classes": sum(a["uml_stats"].get("abstract_classes", 0) for a in items),
            "uml_excluded_dotted_or_assoc_class": sum(a["uml_stats"].get("excluded_dotted_or_assoc_class", 0) for a in items),
            "uml_excluded_nary_diamonds": sum(a["uml_stats"].get("excluded_nary_diamonds", 0) for a in items),
        }

    # Deduplication summary
    local_hits = [a for a in audited if a["local_dedup_match"]]
    bench_hits = [a for a in local_hits if a["local_dedup_match"]["is_benchmark"]]
    cross_hits = [a for a in audited if a["cross_dedup_match"]]

    # Schema-family clusters with >= 2 members among human-authored sources
    human_fams = defaultdict(list)
    for a in audited:
        if not a["is_synthetic_or_llm"]:
            human_fams[a["schema_family_id"]].append(
                {
                    "record_id": a["record_id"],
                    "source_id": a["source_id"],
                    "scenario_name": a["scenario_name"],
                    "triage_status": a["triage_status"],
                    "cross_dedup_match": a["cross_dedup_match"],
                }
            )
    multi_member_human_families = {fid: mems for fid, mems in human_fams.items() if len(mems) >= 2}

    summary = {
        "local_dedup_index_size": len(local_docs),
        "bench_gen_v1_indexed": sum(1 for d in local_docs if d["is_benchmark"]),
        "total_inventoried_sources": len(inventory),
        "total_raw_records_across_sources": sum(inv["total_records"] for inv in inventory),
        "total_er_or_class_records_audited": len(audited),
        "triage_totals": {
            "verified_usable": len(verified),
            "potentially_usable_needs_review": len(needs_review),
            "rejected": len(rejected),
        },
        "annotation_breakdown": {
            "verified_usable": _agg_ann(verified),
            "potentially_usable_needs_review": _agg_ann(needs_review),
            "combined_usable_and_review": _agg_ann(verified + needs_review),
        },
        "deduplication_summary": {
            "local_corpus_overlap_hits": len(local_hits),
            "bench_gen_v1_overlap_hits": len(bench_hits),
            "bench_gen_v1_overlap_details": [
                {"record_id": a["record_id"], "match": a["local_dedup_match"]} for a in bench_hits
            ],
            "local_overlap_details": [
                {"record_id": a["record_id"], "match": a["local_dedup_match"]} for a in local_hits[:30]
            ],
            "cross_tier1_overlap_hits": len(cross_hits),
            "multi_member_human_schema_families": multi_member_human_families,
        },
        "per_source": per_source,
    }

    # Write outputs (strip non-serializable sets first)
    def _clean_rec(a: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in a.items() if k not in {"ngrams", "norm_ent_set", "text_norm"}}

    (STAGING / "tier1_audit_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    usable_out = [_clean_rec(a) for a in verified + needs_review]
    (STAGING / "tier1_usable_candidates.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in usable_out) + ("\n" if usable_out else ""),
        encoding="utf-8",
    )

    review_out = [_clean_rec(a) for a in needs_review]
    (STAGING / "tier1_questionable_review_queue.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in review_out) + ("\n" if review_out else ""),
        encoding="utf-8",
    )

    print("\n=== STAGE 1 TIER 1 AUDIT SUMMARY ===")
    print(f"Verified usable:                 {len(verified)}")
    print(f"Potentially usable needs review: {len(needs_review)}")
    print(f"Rejected (from ER/class subset): {len(rejected)}")
    print(f"Bench-Gen v1 overlap hits:       {len(bench_hits)}")
    print(f"Local corpus overlap hits:       {len(local_hits)}")
    print(f"Multi-member human families:     {len(multi_member_human_families)}")
    for sid, ps in per_source.items():
        print(
            f"  {sid:42s} total={ps['total_records']:5d} er/cls={ps['audited_er_or_class_records']:4d} "
            f"verified={ps['verified_usable']:3d} review={ps['potentially_usable_needs_review']:3d} rej={ps['rejected_in_er_subset']:4d}"
        )


if __name__ == "__main__":
    main()
