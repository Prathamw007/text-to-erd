#!/usr/bin/env python3
"""Stage 2 Extraction & Alignment Audit for Approved Tier 1 Sources.

Sources (approved by user after Stage 1 audit):
  - Zenodo 19599470 (Text2UML Golden UML Dataset, CC-BY-4.0, 45 specs; original plantuml.txt only)
  - Hugging Face LaserOverrider/text2uml (Apache-2.0, 15 non-duplicate specs)

Produces isolated Stage 2 alignment candidates & audit reports under:
  `data/external_candidates/stage2_curation/`

Does NOT modify any existing training, validation, test, benchmark, or model files.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_tier1_external_datasets import (
    parse_plantuml_class_diagram,
    simple_singular,
    split_camel,
)
from scripts.prepare_factored_relation_dataset import (
    extract_directional_evidence,
    map_factored_to_six_class,
)
from src.engine.schema_generator import singularize_token

STAGING = ROOT / "data" / "external_candidates" / "tier1_staging"
OUT_DIR = ROOT / "data" / "external_candidates" / "stage2_curation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Meta-instruction / FSM / homework sentences that are NOT conceptual ER specifications
NON_ER_SENT_PAT = re.compile(
    r"(\bmodel the following situation\b|\busing a uml\b|\bclass diagram\b|\badd a new fsm\b|"
    r"\bfinite state machine\b|\bcode generation\b|\bfrozen state\b|\bmodel the behavior\b|"
    r"\bexercise\b|\btask \d+\b|\bfigure \d+\b|\bdraw a\b|\bcreate a uml\b|\bstate diagram\b|"
    r"\baccording to the rules described below\b|\bsee below\b|\bhint:\b|\bnote:\b)",
    re.I,
)

# Common generic English words that must NEVER be auto-tagged as standalone ATTR unless in an explicit attribute context
GENERIC_ATTR_STOP = {
    "type", "status", "state", "kind", "data", "info", "information", "value", "item",
    "content", "detail", "details", "text", "note", "notes", "part", "list", "set",
    "group", "level", "order", "form", "way", "case", "time", "point", "line", "side",
    "end", "start", "open", "close", "active", "valid", "available", "free", "full",
    "new", "old", "first", "last", "next", "current", "total", "count", "max", "min",
    "high", "low", "left", "right", "up", "down", "top", "bottom",
}

# Explicit attribute-context indicators around a generic word (e.g. "its type", "date of", "has a status")
ATTR_CONTEXT_BEFORE_PAT = re.compile(
    r"\b(has|have|with|their|its|unique|stored|recorded|tracked|identified by|noted|contains?|includes?|given by|consists of|as well as|and|,)\s+(?:a\s+|an\s+|the\s+|its\s+|their\s+)?$",
    re.I,
)


def _load_approved_tier1() -> list[dict[str, Any]]:
    path = STAGING / "tier1_usable_candidates.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _load_raw_plantuml(rec: dict[str, Any]) -> str:
    sid = rec["source_id"]
    name = rec["scenario_name"]
    if sid == "zenodo_19599470_text2uml":
        p = STAGING / "zenodo_19599470_text2uml" / "extracted_dataset_uml" / "dataset_uml" / name / "plantuml.txt"
        return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
    if sid == "hf_LaserOverrider__text2uml":
        lo_path = STAGING / "hf_LaserOverrider__text2uml" / "fetched_rows.jsonl"
        for line in lo_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if str(obj.get("name") or "") == name:
                return str(obj.get("output") or "")
    return ""


def _phrase_regex(phrase: str) -> re.Pattern[str] | None:
    toks = [t for t in re.findall(r"[a-z0-9]+", split_camel(phrase)) if t]
    if not toks:
        return None
    parts: list[str] = []
    for idx, t in enumerate(toks):
        s = singularize_token(t)
        # Allow plural inflection on the last word (or any noun word)
        if idx == len(toks) - 1:
            if s.endswith("y") and len(s) > 2 and s[-2] not in "aeiou":
                parts.append(f"(?:{re.escape(s)}|{re.escape(s[:-1])}ies|{re.escape(s)}s)")
            elif s.endswith(("s", "x", "z", "ch", "sh")):
                parts.append(f"(?:{re.escape(s)}|{re.escape(s)}es)")
            else:
                parts.append(f"(?:{re.escape(s)}(?:es|s)?|{re.escape(t)})")
        else:
            parts.append(f"(?:{re.escape(s)}s?|{re.escape(t)})")
    return re.compile(r"(?<!\w)" + r"[\s\-]+".join(parts) + r"(?!\w)", re.I)


def _split_sentences(text: str) -> list[str]:
    # Clean markdown headings/bullets slightly while preserving prose
    cleaned = re.sub(r"^\s*#{1,6}\s+.*$", "", text, flags=re.M)
    cleaned = re.sub(r"\r\n?", "\n", cleaned)
    sents: list[str] = []
    for para in re.split(r"\n\s*\n+", cleaned):
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])", para):
            s = s.strip()
            if len(s.split()) >= 5:
                sents.append(s)
    return sents


def _split_paragraphs(text: str) -> list[str]:
    cleaned = re.sub(r"^\s*#{1,6}\s+.*$", "", text, flags=re.M)
    cleaned = re.sub(r"\r\n?", "\n", cleaned)
    blocks: list[str] = []
    for para in re.split(r"\n\s*\n+", cleaned):
        # Drop meta-instruction / FSM sentences from inside the paragraph
        raw_sents = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])", re.sub(r"\s+", " ", para).strip())
        good_sents = [s.strip() for s in raw_sents if len(s.split()) >= 5 and not NON_ER_SENT_PAT.search(s)]
        if not good_sents:
            continue
        # Chunk long paragraphs into 2-5 sentence blocks (~35-140 words) so DistilBERT token budget & prose style match real inputs
        cur: list[str] = []
        cur_w = 0
        for s in good_sents:
            sw = len(s.split())
            if cur and (cur_w + sw > 135 or len(cur) >= 5):
                blocks.append(" ".join(cur))
                cur = [s]
                cur_w = sw
            else:
                cur.append(s)
                cur_w += sw
        if cur:
            blocks.append(" ".join(cur))
    return blocks


def _build_full_uml_adjacency(puml_code: str, entities: list[str]) -> dict[str, set[str]]:
    """Build FULL undirected adjacency across ALL UML links (including inheritance, dotted,
    composition, aggregation, association) so negative-pair mining NEVER picks a 1-hop or 2-hop
    reified/inherited pair as NO_RELATION!"""
    adj: dict[str, set[str]] = defaultdict(set)
    ent_set = set(entities)
    # Match any two entity names appearing on the same non-declaration line
    for raw_l in (puml_code or "").splitlines():
        s = raw_l.strip()
        if not s or s.startswith("'") or re.match(r"^(abstract\s+)?(class|enum|interface)\b", s, re.I):
            continue
        if any(tok in s for tok in ("--", "..", "<-", "->", "<|", "|>", "-")):
            found = [e for e in ent_set if re.search(rf"(?<!\w){re.escape(e)}(?!\w)", s)]
            if len(found) >= 2:
                for i in range(len(found)):
                    for j in range(i + 1, len(found)):
                        adj[found[i]].add(found[j])
                        adj[found[j]].add(found[i])
    return adj


def _graph_distance(adj: dict[str, set[str]], src: str, dst: str, max_d: int = 4) -> int:
    if src == dst:
        return 0
    visited = {src}
    frontier = {src}
    for d in range(1, max_d + 1):
        nxt: set[str] = set()
        for node in frontier:
            for nb in adj.get(node, ()):
                if nb == dst:
                    return d
                if nb not in visited:
                    visited.add(nb)
                    nxt.add(nb)
        if not nxt:
            break
        frontier = nxt
    return 99


def _find_non_overlapping_spans(
    text: str,
    entity_names: list[str],
    attr_names: list[str],
) -> list[dict[str, Any]]:
    """Locate strict verbatim ENTITY and ATTR character spans with longest-first conflict resolution."""
    candidates: list[tuple[int, int, str, str, int]] = []  # (start, end, label, canon, priority)

    # Entities first (higher priority on exact tie; longer span always wins!)
    for ename in entity_names:
        pat = _phrase_regex(ename)
        if not pat:
            continue
        for m in pat.finditer(text):
            candidates.append((m.start(), m.end(), "ENTITY", ename, 2))

    # Attributes (be strict on generic single-word attributes)
    for aname in attr_names:
        phrase = split_camel(aname)
        toks = phrase.split()
        if not toks or len(phrase) <= 2:
            continue
        pat = _phrase_regex(aname)
        if not pat:
            continue
        is_generic = len(toks) == 1 and toks[0] in GENERIC_ATTR_STOP
        for m in pat.finditer(text):
            if is_generic:
                before = text[max(0, m.start() - 45) : m.start()]
                if not ATTR_CONTEXT_BEFORE_PAT.search(before):
                    continue
            candidates.append((m.start(), m.end(), "ATTR", aname, 1))

    # Sort longest span first, then higher priority (ENTITY over ATTR), then left-to-right
    candidates.sort(key=lambda x: (-(x[1] - x[0]), -x[4], x[0]))

    chosen: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []
    for s, e, label, canon, _ in candidates:
        if any(not (e <= os or s >= oe) for os, oe in occupied):
            continue
        occupied.append((s, e))
        chosen.append(
            {
                "start": s,
                "end": e,
                "label": label,
                "surface": text[s:e],
                "canonical": canon,
            }
        )
    chosen.sort(key=lambda x: x["start"])
    return chosen


def _mark_pair_in_sentence(sent: str, span1: tuple[int, int], span2: tuple[int, int]) -> str:
    s1, e1 = span1
    s2, e2 = span2
    if s1 < s2:
        return (
            sent[:s1]
            + f"[E1]{sent[s1:e1]}[/E1]"
            + sent[e1:s2]
            + f"[E2]{sent[s2:e2]}[/E2]"
            + sent[e2:]
        )
    return (
        sent[:s2]
        + f"[E2]{sent[s2:e2]}[/E2]"
        + sent[e2:s1]
        + f"[E1]{sent[s1:e1]}[/E1]"
        + sent[e1:]
    )


def main() -> None:
    approved = _load_approved_tier1()
    print(f"Processing {len(approved)} approved Tier 1 records ...")

    m1_blocks: list[dict[str, Any]] = []
    m2_pairs: list[dict[str, Any]] = []
    m2_conflicts: list[dict[str, Any]] = []

    for rec in approved:
        rid = rec["record_id"]
        sid = rec["source_id"]
        fam = rec["schema_family_id"]
        puml = _load_raw_plantuml(rec)
        parsed = parse_plantuml_class_diagram(puml)
        entities_dict = parsed.get("entities") or {}
        concrete_entities = [e for e, d in entities_dict.items() if not d.get("is_abstract")]
        all_entities = list(entities_dict.keys())
        domain_attrs = sorted(
            {a for d in entities_dict.values() for a in (d.get("domain_attributes") or [])}
        )
        # Also collect explicitly mentioned surrogate IDs only if diagram has domain attrs
        full_adj = _build_full_uml_adjacency(puml, all_entities)

        # Build lookup of direct binary relationships from plantuml.txt
        direct_rels: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for rel in parsed.get("relationships") or []:
            src, tgt = rel["source"], rel["target"]
            direct_rels[(src, tgt)].append(
                {
                    "dir_12": rel["dir_ab"],
                    "dir_21": rel["dir_ba"],
                    "cardinality": rel["cardinality"],
                    "predicate": rel.get("predicate", ""),
                    "uml_kind": rel.get("uml_kind", "association"),
                }
            )
            direct_rels[(tgt, src)].append(
                {
                    "dir_12": rel["dir_ba"],
                    "dir_21": rel["dir_ab"],
                    "cardinality": map_factored_to_six_class("YES", rel["dir_ba"], rel["dir_ab"]),
                    "predicate": rel.get("predicate", ""),
                    "uml_kind": rel.get("uml_kind", "association"),
                }
            )

        # ------------------------------------------------------------------
        # STREAM A: Model 1 NER Candidate Blocks (Zenodo 19599470 ONLY!)
        # Exclude LaserOverrider because its diagrams intentionally omit ALL attributes.
        # ------------------------------------------------------------------
        if sid == "zenodo_19599470_text2uml":
            blocks = _split_paragraphs(rec["text"])
            for bidx, block in enumerate(blocks):
                spans = _find_non_overlapping_spans(block, all_entities, domain_attrs)
                ent_spans = [sp for sp in spans if sp["label"] == "ENTITY"]
                attr_spans = [sp for sp in spans if sp["label"] == "ATTR"]
                uniq_ents = {sp["canonical"] for sp in ent_spans}
                uniq_attrs = {sp["canonical"] for sp in attr_spans}
                wcount = len(block.split())
                # Quality flags for M1 NER block
                flags: list[str] = []
                if rec["ungrounded_entities"]:
                    flags.append(f"doc_has_ungrounded_entities:{len(rec['ungrounded_entities'])}")
                if rec["ungrounded_attributes"]:
                    flags.append(f"doc_has_ungrounded_attrs:{len(rec['ungrounded_attributes'])}")
                if parsed["uml_stats"].get("excluded_inheritance"):
                    flags.append(f"doc_has_inheritance:{parsed['uml_stats']['excluded_inheritance']}")
                if parsed["uml_stats"].get("excluded_enums"):
                    flags.append(f"doc_has_enums:{parsed['uml_stats']['excluded_enums']}")
                if len(uniq_ents) < 2:
                    flags.append("lt2_distinct_entities_in_block")
                if len(uniq_attrs) == 0:
                    flags.append("zero_attrs_in_block")
                if wcount < 20:
                    flags.append("short_block_lt20w")

                # Classify block tier
                if len(uniq_ents) >= 2 and len(uniq_attrs) >= 1 and wcount >= 25:
                    tier = "clean_candidate" if not rec["ungrounded_entities"] else "review_candidate"
                elif len(uniq_ents) >= 2 and wcount >= 25:
                    tier = "entities_only_review"
                else:
                    tier = "skip"

                if tier != "skip":
                    m1_blocks.append(
                        {
                            "block_id": f"st2_ner_{rec['scenario_name'].lower()}_b{bidx:02d}",
                            "record_id": rid,
                            "source_id": sid,
                            "license": rec["license"],
                            "schema_family_id": fam,
                            "domain": rec.get("domain") or rec["scenario_name"].lower(),
                            "tier": tier,
                            "word_count": wcount,
                            "raw_text": block,
                            "spans": spans,
                            "entity_span_count": len(ent_spans),
                            "attr_span_count": len(attr_spans),
                            "distinct_entities": sorted(uniq_ents),
                            "distinct_attrs": sorted(uniq_attrs),
                            "flags": flags,
                        }
                    )

        # ------------------------------------------------------------------
        # STREAM B: Model 2 Factored Relation Sentence Pairs (Zenodo + LaserOverrider)
        # ------------------------------------------------------------------
        sents = _split_sentences(rec["text"])
        seen_pair_keys: set[tuple[int, str, str]] = set()
        for sidx, sent in enumerate(sents):
            if NON_ER_SENT_PAT.search(sent):
                continue
            if len(sent.split()) > 65:
                continue  # skip ultra-long run-on sentences

            # Find all verbatim concrete entity mentions in this sentence (longest-first non-overlapping)
            ent_spans = _find_non_overlapping_spans(sent, concrete_entities, [])
            # Group mentions by canonical entity
            by_ent: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for sp in ent_spans:
                by_ent[sp["canonical"]].append(sp)
            present_ents = sorted(by_ent.keys())
            if len(present_ents) < 2:
                continue

            for i in range(len(present_ents)):
                for j in range(i + 1, len(present_ents)):
                    e1, e2 = present_ents[i], present_ents[j]
                    # Pick the closest pair of mentions of e1 and e2 in the sentence
                    best_dist = 10**9
                    best_m1, best_m2 = by_ent[e1][0], by_ent[e2][0]
                    for m1 in by_ent[e1]:
                        for m2 in by_ent[e2]:
                            d = abs(m1["start"] - m2["start"])
                            if d < best_dist:
                                best_dist = d
                                best_m1, best_m2 = m1, m2
                    # Order E1 before E2 in the original canonical pair
                    if best_m1["start"] > best_m2["start"]:
                        e1, e2 = e2, e1
                        best_m1, best_m2 = best_m2, best_m1

                    pkey = (sidx, e1, e2)
                    if pkey in seen_pair_keys:
                        continue
                    seen_pair_keys.add(pkey)

                    marked = _mark_pair_in_sentence(
                        sent,
                        (best_m1["start"], best_m1["end"]),
                        (best_m2["start"], best_m2["end"]),
                    )

                    # Case 1: Direct binary relationship in plantuml.txt -> exist = YES
                    if (e1, e2) in direct_rels:
                        rel_opts = direct_rels[(e1, e2)]
                        # If multiple distinct UML edges exist between same pair (e.g. Source/Destination), keep only if directional bounds agree
                        uml_d12_set = {r["dir_12"] for r in rel_opts}
                        uml_d21_set = {r["dir_21"] for r in rel_opts}
                        uml_d12 = next(iter(uml_d12_set)) if len(uml_d12_set) == 1 else "AMBIGUOUS"
                        uml_d21 = next(iter(uml_d21_set)) if len(uml_d21_set) == 1 else "AMBIGUOUS"

                        text_d12, text_d21 = extract_directional_evidence(marked)

                        # Cross-verify each direction STRICTLY against BOTH sentence text and gold UML!
                        conflict_reasons: list[str] = []

                        def _resolve_dir(t_dir: str, u_dir: str, side: str) -> str:
                            if t_dir == "CONFLICT":
                                conflict_reasons.append(f"{side}:text_internal_conflict")
                                return "CONFLICT"
                            if t_dir == "UNKNOWN":
                                # NEVER invent diagram-assumed cardinality when sentence does not state it!
                                return "UNKNOWN"
                            if u_dir in {"UNKNOWN", "AMBIGUOUS"}:
                                # UML omitted multiplicity, but text stated it -> flag for review rather than silently trust
                                conflict_reasons.append(f"{side}:uml_{u_dir.lower()}_vs_text_{t_dir}")
                                return "REVIEW"
                            if t_dir == u_dir:
                                return t_dir
                            conflict_reasons.append(f"{side}:text_{t_dir}_vs_uml_{u_dir}")
                            return "CONFLICT"

                        final_d12 = _resolve_dir(text_d12, uml_d12, "dir_12")
                        final_d21 = _resolve_dir(text_d21, uml_d21, "dir_21")

                        if conflict_reasons or "CONFLICT" in (final_d12, final_d21) or "REVIEW" in (final_d12, final_d21):
                            m2_conflicts.append(
                                {
                                    "pair_id": f"st2_rel_{rec['scenario_name'].lower()}_s{sidx:02d}_{e1}_{e2}",
                                    "record_id": rid,
                                    "schema_family_id": fam,
                                    "marked_text": marked,
                                    "source_entity": e1,
                                    "target_entity": e2,
                                    "text_dirs": [text_d12, text_d21],
                                    "uml_dirs": [uml_d12, uml_d21],
                                    "conflict_reasons": conflict_reasons,
                                }
                            )
                            continue

                        rule = (
                            "tier1_text_and_uml_verified_both"
                            if final_d12 != "UNKNOWN" and final_d21 != "UNKNOWN"
                            else (
                                "tier1_text_and_uml_verified_one_sided"
                                if (final_d12 != "UNKNOWN") ^ (final_d21 != "UNKNOWN")
                                else "tier1_text_unquantified_unknown"
                            )
                        )
                        m2_pairs.append(
                            {
                                "pair_id": f"st2_rel_{rec['scenario_name'].lower()}_s{sidx:02d}_{e1}_{e2}",
                                "record_id": rid,
                                "source_id": sid,
                                "license": rec["license"],
                                "schema_family_id": fam,
                                "domain": rec.get("domain") or rec["scenario_name"].lower(),
                                "sentence_index": sidx,
                                "source_entity_name": split_camel(e1).replace(" ", "_"),
                                "target_entity_name": split_camel(e2).replace(" ", "_"),
                                "marked_text": marked,
                                "exist": "YES",
                                "dir_12": final_d12,
                                "dir_21": final_d21,
                                "mapped_six_class": map_factored_to_six_class("YES", final_d12, final_d21),
                                "uml_dirs": [uml_d12, uml_d21],
                                "conversion_rule": rule,
                                "graph_distance": 1,
                            }
                        )
                    else:
                        # Case 2: Candidate negative pair (exist = NO) ONLY if graph distance >= 3
                        # (strictly avoids 2-hop MERODE reified classes like Department-Assignment-Employee
                        # and avoids inheritance parent-child/sibling edges!)
                        gdist = _graph_distance(full_adj, e1, e2, max_d=4)
                        if gdist >= 3:
                            m2_pairs.append(
                                {
                                    "pair_id": f"st2_rel_{rec['scenario_name'].lower()}_s{sidx:02d}_{e1}_{e2}_neg",
                                    "record_id": rid,
                                    "source_id": sid,
                                    "license": rec["license"],
                                    "schema_family_id": fam,
                                    "domain": rec.get("domain") or rec["scenario_name"].lower(),
                                    "sentence_index": sidx,
                                    "source_entity_name": split_camel(e1).replace(" ", "_"),
                                    "target_entity_name": split_camel(e2).replace(" ", "_"),
                                    "marked_text": marked,
                                    "exist": "NO",
                                    "dir_12": "UNKNOWN",
                                    "dir_21": "UNKNOWN",
                                    "mapped_six_class": "NO_RELATION",
                                    "uml_dirs": ["NONE", "NONE"],
                                    "conversion_rule": f"tier1_distant_graph_negative_d{gdist}",
                                    "graph_distance": gdist,
                                }
                            )

    # Write Stage 2 candidate & conflict files
    (OUT_DIR / "stage2_m1_ner_candidates.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in m1_blocks) + ("\n" if m1_blocks else ""),
        encoding="utf-8",
    )
    (OUT_DIR / "stage2_m2_factored_candidates.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in m2_pairs) + ("\n" if m2_pairs else ""),
        encoding="utf-8",
    )
    (OUT_DIR / "stage2_m2_conflicts_quarantined.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in m2_conflicts) + ("\n" if m2_conflicts else ""),
        encoding="utf-8",
    )

    m1_tiers = Counter(b["tier"] for b in m1_blocks)
    m2_rules = Counter(p["conversion_rule"] for p in m2_pairs)
    m2_exist = Counter(p["exist"] for p in m2_pairs)
    m2_six = Counter(p["mapped_six_class"] for p in m2_pairs)
    m2_d12 = Counter(p["dir_12"] for p in m2_pairs if p["exist"] == "YES")
    m2_d21 = Counter(p["dir_21"] for p in m2_pairs if p["exist"] == "YES")

    summary = {
        "m1_ner_blocks_total": len(m1_blocks),
        "m1_ner_by_tier": dict(m1_tiers),
        "m1_ner_unique_families": len({b["schema_family_id"] for b in m1_blocks}),
        "m1_ner_total_entity_spans": sum(b["entity_span_count"] for b in m1_blocks),
        "m1_ner_total_attr_spans": sum(b["attr_span_count"] for b in m1_blocks),
        "m2_factored_pairs_total": len(m2_pairs),
        "m2_factored_unique_families": len({p["schema_family_id"] for p in m2_pairs}),
        "m2_factored_by_exist": dict(m2_exist),
        "m2_factored_by_rule": dict(m2_rules),
        "m2_factored_by_six_class": dict(m2_six),
        "m2_factored_pos_dir12": dict(m2_d12),
        "m2_factored_pos_dir21": dict(m2_d21),
        "m2_conflicts_quarantined": len(m2_conflicts),
    }
    (OUT_DIR / "stage2_extraction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
