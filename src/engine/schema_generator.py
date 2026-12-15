"""Deterministic ExtractedFacts -> RelationalSchema generation engine."""

from __future__ import annotations

import copy
import functools
import re

from .directional_lattice import (
    DEFAULT_FACTORED_DIR_THRESHOLD,
    DEFAULT_FACTORED_EXIST_THRESHOLD,
    DEFAULT_STRICT_CARDINALITY_POLICY,
    DEFAULT_UNCERTAIN_EXIST_BAND,
    aggregate_directional_observations,
)
from .validator import validate_extracted_facts, validate_relational_schema

# Domain / plurale-tantum / singular-acronym terms whose trailing -s must not
# be stripped or converted to an unnatural classical singular in table names.
_INVARIANT_TABLE_NOUNS: frozenset[str] = frozenset(
    {
        "data",
        "media",
        "news",
        "species",
        "series",
        "customs",
        "headquarters",
        "premises",
        "goods",
        "savings",
        "earnings",
        "belongings",
        "proceedings",
        "clothes",
        "means",
        "glasses",
        "sms",
        "gps",
        "aws",
        "ios",
        "os",
        "dns",
        "tls",
        "https",
        "saas",
        "paas",
        "iaas",
    }
)

_ACRONYM_SINGULAR_RE = re.compile(r"^[A-Z]{2,}$")
_ACRONYM_PLURAL_RE = re.compile(r"^[A-Z]{2,}s$")


@functools.lru_cache(maxsize=1)
def _get_spacy_noun_lemmatizer_tables() -> (
    tuple[frozenset[str], dict[str, list[str]], tuple[tuple[str, str], ...]] | None
):
    """Lazy-load spaCy's English noun lexicon, exception table, and rules.

    Excludes all neural pipeline components so loading is lightweight and never
    runs at module import time (preserving lightweight /api/health startup).
    """
    try:
        import spacy

        nlp = spacy.load(
            "en_core_web_sm",
            exclude=[
                "tok2vec",
                "tagger",
                "parser",
                "attribute_ruler",
                "ner",
                "senter",
            ],
        )
        lem = nlp.get_pipe("lemmatizer")
        noun_index = frozenset(lem.lookups.get_table("lemma_index")["noun"])
        noun_exc = lem.lookups.get_table("lemma_exc")["noun"]
        noun_rules = tuple(
            (str(old), str(new)) for old, new in lem.lookups.get_table("lemma_rules")["noun"]
        )
        return noun_index, noun_exc, noun_rules
    except Exception:
        return None


_GENERIC_PREDICATE_TOKENS: set[str] = {
    "a",
    "also",
    "an",
    "and",
    "are",
    "as",
    "associated",
    "at",
    "be",
    "belong",
    "belongs",
    "by",
    "can",
    "contain",
    "contains",
    "each",
    "every",
    "exactly",
    "for",
    "from",
    "had",
    "has",
    "have",
    "in",
    "include",
    "includes",
    "is",
    "just",
    "many",
    "may",
    "more",
    "most",
    "multiple",
    "must",
    "of",
    "on",
    "one",
    "only",
    "or",
    "relate",
    "relates",
    "separately",
    "several",
    "single",
    "the",
    "to",
    "was",
    "were",
    "will",
    "with",
}


def _flip_cardinality(label: str) -> str:
    if label == "1:N":
        return "N:1"
    if label == "N:1":
        return "1:N"
    return label


_PREDICATE_SYNONYMS: dict[str, str] = {
    "purchase": "buy",
    "purchases": "buy",
    "purchased": "buy",
    "buys": "buy",
    "bought": "buy",
    "reserve": "book",
    "reserves": "book",
    "reserved": "book",
    "books": "book",
    "booked": "book",
    "drawn": "draw",
    "written": "write",
    "built": "build",
    "made": "make",
    "sold": "sell",
    "held": "hold",
    "taken": "take",
    "given": "give",
    "sent": "send",
    "kept": "keep",
    "led": "lead",
    "taught": "teach",
    "paid": "pay",
}


def _normalize_predicate_token(word: str) -> str:
    if word in _PREDICATE_SYNONYMS:
        return _PREDICATE_SYNONYMS[word]
    if len(word) > 4 and word.endswith("ies"):
        stem = word[:-3] + "y"
    elif len(word) > 4 and word.endswith("ied"):
        stem = word[:-3] + "y"
    elif len(word) > 5 and word.endswith("ed"):
        stem = (
            word[:-1]
            if word.endswith(("ated", "ided", "oved", "aced", "aged", "ized", "ured"))
            else word[:-2]
        )
    elif len(word) > 4 and word.endswith("es") and word[:-2].endswith(("ch", "sh", "s", "x", "z")):
        stem = word[:-2]
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        stem = word[:-1]
    else:
        stem = word
    return _PREDICATE_SYNONYMS.get(stem, stem)


def _specific_predicate_tokens(predicate_text: str) -> tuple[str, ...]:
    raw = (predicate_text or "").strip().lower()
    if (
        not raw
        or raw.startswith((",", ";"))
        or re.match(r"^(?:who|which|that)\b", raw)
        or re.search(r"\b(?:and|or|but|while|whereas)$", raw)
    ):
        return ()
    words = re.findall(r"[a-z0-9]+", raw)
    out: list[str] = []
    for w in words:
        if w in _GENERIC_PREDICATE_TOKENS:
            continue
        norm = _normalize_predicate_token(w)
        if norm and norm not in _GENERIC_PREDICATE_TOKENS and norm not in out:
            out.append(norm)
    return tuple(out)


def _merge_supporting_evidence(rels: list[dict], primary_rel: dict) -> list[dict]:
    """Collect deduplicated evidence dicts across all reconciled mentions."""
    seen: set[tuple[int, int, int, str]] = set()
    merged: list[dict] = []
    ordered = [primary_rel, *[r for r in rels if r is not primary_rel]]
    for r in ordered:
        evs: list[dict] = []
        if isinstance(r.get("evidence"), dict):
            evs.append(r["evidence"])
        if isinstance(r.get("supporting_evidence"), list):
            evs.extend(ev for ev in r["supporting_evidence"] if isinstance(ev, dict))
        for ev in evs:
            key = (
                int(ev.get("sentence_index", -1)),
                int(ev.get("start_char", -1)),
                int(ev.get("end_char", -1)),
                str(ev.get("text", "")),
            )
            if key not in seen:
                seen.add(key)
                merged.append(ev)
    return merged


_PREDICATE_ORIENTATION_RANK: dict[str, int] = {
    "direct": 0,
    "inverted": 1,
    "fallback": 2,
}

_PASSIVE_PREDICATE_RE = re.compile(
    r"^(?:is|are|was|were)\s+(?:not\s+)?[a-z]+(?:\s+[a-z]+)*\s+by$|"
    r"^(?:is|are|was|were)\s+(?:not\s+)?[a-z]+(?:ed|en|wn|nt|ld|id|ht|pt|lt)\b"
)


def _is_passive_predicate(predicate_text: str) -> bool:
    return bool(_PASSIVE_PREDICATE_RE.match((predicate_text or "").strip().lower()))


def _cluster_predicate_tokens(rel: dict) -> set[str]:
    """Specific predicate tokens for clustering, including any non-generic
    grammatical inverse so active/passive mentions of the same verb merge
    reliably across sentences."""
    toks = set(_specific_predicate_tokens(rel.get("predicate_text", "")))
    inv = rel.get("inverse_predicate_text")
    if isinstance(inv, str) and inv.strip():
        toks |= set(_specific_predicate_tokens(inv))
    return toks


def _canon_predicate_rank(rel: dict) -> tuple[int, int, int, int, float]:
    pred = rel.get("predicate_text", "")
    is_generic = 0 if _specific_predicate_tokens(pred) else 1
    orient = _PREDICATE_ORIENTATION_RANK.get(rel.get("predicate_orientation", "direct"), 0)
    passive = 1 if _is_passive_predicate(pred) else 0
    not_mn = 0 if rel.get("cardinality") == "M:N" else 1
    neg_conf = -float(rel.get("cardinality_confidence", 0.0))
    return (is_generic, orient, passive, not_mn, neg_conf)


def _partition_pair_into_predicate_clusters(
    group: list[dict],
    *,
    use_factored_lattice: bool = False,
) -> list[list[dict]]:
    """Partition mentions of the same entity pair into logical association clusters.

    Genuinely distinct domain predicates (e.g. 'creates' vs 'reviews', 'draws' vs
    'collects', 'principal' vs 'performs in') stay in separate clusters so they are
    not silently collapsed merely because they share entity IDs. Generic mentions
    (e.g. 'has', 'belongs to', 'can have multiple') merge into the matching specific
    cluster rather than creating duplicate edges.
    """
    if len(group) <= 1:
        return [group]

    specific_clusters: list[dict] = []
    generic_items: list[dict] = []

    for rel in group:
        toks = _cluster_predicate_tokens(rel)
        if not toks:
            generic_items.append(rel)
            continue
        matched = None
        for cl in specific_clusters:
            if cl["tokens"] & toks:
                matched = cl
                break
        if matched is not None:
            matched["items"].append(rel)
            matched["tokens"] |= toks
        else:
            specific_clusters.append({"tokens": set(toks), "items": [rel]})

    if len(specific_clusters) <= 1:
        return [group]

    for g_rel in generic_items:
        g_dir = (g_rel["source_entity_id"], g_rel["target_entity_id"])
        target_cl = next(
            (
                cl
                for cl in specific_clusters
                if any(
                    (r["source_entity_id"], r["target_entity_id"]) == g_dir
                    for r in cl["items"]
                )
            ),
            specific_clusters[0],
        )
        target_cl["items"].append(g_rel)

    cluster_dirs = [
        {(r["source_entity_id"], r["target_entity_id"]) for r in cl["items"]}
        for cl in specific_clusters
    ]
    has_shared_direction = any(
        bool(cluster_dirs[i] & cluster_dirs[j])
        for i in range(len(cluster_dirs))
        for j in range(i + 1, len(cluster_dirs))
    )
    has_complete_symmetric = any(
        r["cardinality"] in ("M:N", "1:1")
        for cl in specific_clusters
        for r in cl["items"]
    )
    has_all_complete_specific = use_factored_lattice and all(
        any(r["cardinality"] in ("1:1", "1:N", "N:1", "M:N") for r in cl["items"])
        for cl in specific_clusters
    )

    if has_shared_direction or has_complete_symmetric or has_all_complete_specific:
        return [cl["items"] for cl in specific_clusters]

    return [group]


def _reconcile_single_cluster_factored(
    cluster: list[dict],
    *,
    exist_threshold: float = DEFAULT_FACTORED_EXIST_THRESHOLD,
    dir_threshold: float = DEFAULT_FACTORED_DIR_THRESHOLD,
    uncertain_exist_band: tuple[float, float] = DEFAULT_UNCERTAIN_EXIST_BAND,
    cardinality_policy: str = DEFAULT_STRICT_CARDINALITY_POLICY,
) -> dict:
    """Reconcile factored mentions in one predicate cluster via the directional lattice.

    Always aggregates raw cross-sentence directional bounds FIRST, then applies
    `cardinality_policy` only to the final aggregated `(dir_12, dir_21)` state so
    cross-sentence M:N is never prematurely collapsed into 1:N or N:1.
    """
    canon_rel = min(cluster, key=_canon_predicate_rank)
    canon_src = canon_rel["source_entity_id"]
    canon_tgt = canon_rel["target_entity_id"]
    canon_pred = canon_rel.get("predicate_text", "")
    canon_inv = canon_rel.get("inverse_predicate_text")
    canon_orient = canon_rel.get("predicate_orientation")
    supporting_evidence = _merge_supporting_evidence(cluster, canon_rel)

    all_obs: list[dict] = []
    for rel in cluster:
        lat = rel.get("directional_lattice")
        if isinstance(lat, dict) and isinstance(lat.get("observations"), list):
            for obs in lat["observations"]:
                all_obs.append(
                    {
                        **obs,
                        "source_entity_id": obs.get("source_entity_id", rel["source_entity_id"]),
                        "target_entity_id": obs.get("target_entity_id", rel["target_entity_id"]),
                        "evidence": obs.get("evidence") or rel.get("evidence"),
                        "predicate_text": obs.get("predicate_text") or rel.get("predicate_text", ""),
                    }
                )

    agg = aggregate_directional_observations(
        all_obs,
        canon_src=canon_src,
        canon_tgt=canon_tgt,
        exist_threshold=exist_threshold,
        dir_threshold=dir_threshold,
        uncertain_exist_band=uncertain_exist_band,
        cardinality_policy=cardinality_policy,
    )

    out = {
        **canon_rel,
        "source_entity_id": canon_src,
        "target_entity_id": canon_tgt,
        "predicate_text": canon_pred or canon_rel.get("predicate_text", ""),
        "cardinality": agg["cardinality"],
        "cardinality_confidence": agg["cardinality_confidence"],
        "existence_confidence": agg["existence_confidence"],
        "cardinality_policy": agg["cardinality_policy"],
        "cardinality_resolution": agg["cardinality_resolution"],
        "inferred_inverse_direction": agg["inferred_inverse_direction"],
        "directional_lattice": agg,
    }
    if canon_inv is not None:
        out["inverse_predicate_text"] = canon_inv
    else:
        out.pop("inverse_predicate_text", None)
    if canon_orient is not None:
        out["predicate_orientation"] = canon_orient
    else:
        out.pop("predicate_orientation", None)
    if len(supporting_evidence) > 1:
        out["supporting_evidence"] = supporting_evidence
    if agg["has_conflict"]:
        out["lattice_conflict"] = agg["conflicts"]
    else:
        out.pop("lattice_conflict", None)
    if agg["existence_uncertain"]:
        out["existence_uncertain"] = True
    else:
        out.pop("existence_uncertain", None)
    return out


def _reconcile_single_cluster(
    cluster: list[dict],
    *,
    use_factored_lattice: bool = False,
    exist_threshold: float = DEFAULT_FACTORED_EXIST_THRESHOLD,
    dir_threshold: float = DEFAULT_FACTORED_DIR_THRESHOLD,
    uncertain_exist_band: tuple[float, float] = DEFAULT_UNCERTAIN_EXIST_BAND,
    cardinality_policy: str = DEFAULT_STRICT_CARDINALITY_POLICY,
) -> dict:
    """Reconcile mentions belonging to one logical association cluster."""
    if (
        use_factored_lattice
        and cluster
        and all(isinstance(r.get("directional_lattice"), dict) for r in cluster)
    ):
        return _reconcile_single_cluster_factored(
            cluster,
            exist_threshold=exist_threshold,
            dir_threshold=dir_threshold,
            uncertain_exist_band=uncertain_exist_band,
            cardinality_policy=cardinality_policy,
        )

    if len(cluster) == 1:
        return cluster[0]

    canon_rel = min(cluster, key=_canon_predicate_rank)

    canon_src = canon_rel["source_entity_id"]
    canon_tgt = canon_rel["target_entity_id"]
    canon_pred = canon_rel.get("predicate_text", "")
    canon_inv = canon_rel.get("inverse_predicate_text")
    canon_orient = canon_rel.get("predicate_orientation")

    oriented_items: list[tuple[dict, str]] = []
    for r in cluster:
        oriented = (
            r["cardinality"]
            if r["source_entity_id"] == canon_src
            else _flip_cardinality(r["cardinality"])
        )
        oriented_items.append((r, oriented))

    supported = [
        (r, lbl)
        for r, lbl in oriented_items
        if lbl not in ("NO_RELATION", "UNKNOWN")
    ]
    labels_present = {lbl for _, lbl in supported}
    supporting_evidence = _merge_supporting_evidence(cluster, canon_rel)

    def _build(
        base: dict,
        cardinality: str,
        confidence: float | None = None,
        exist_conf: float | None = None,
    ) -> dict:
        out = {
            **base,
            "source_entity_id": canon_src,
            "target_entity_id": canon_tgt,
            "predicate_text": canon_pred or base.get("predicate_text", ""),
            "cardinality": cardinality,
        }
        if canon_inv is not None:
            out["inverse_predicate_text"] = canon_inv
        else:
            out.pop("inverse_predicate_text", None)
        if canon_orient is not None:
            out["predicate_orientation"] = canon_orient
        else:
            out.pop("predicate_orientation", None)
        if confidence is not None:
            out["cardinality_confidence"] = confidence
        if exist_conf is not None:
            out["existence_confidence"] = exist_conf
        if len(supporting_evidence) > 1:
            out["supporting_evidence"] = supporting_evidence
        return out

    if not supported:
        best = max(cluster, key=lambda r: r.get("cardinality_confidence", 0.0))
        return _build(best, "UNKNOWN")

    max_exist = max(r.get("existence_confidence", 0.0) for r, _ in supported)

    if "M:N" in labels_present and "1:1" not in labels_present:
        best_mn = max(
            (r for r, lbl in supported if lbl == "M:N"),
            key=lambda r: r.get("cardinality_confidence", 0.0),
        )
        return _build(best_mn, "M:N", exist_conf=max_exist)

    if (
        "1:N" in labels_present
        and "N:1" in labels_present
        and "1:1" not in labels_present
    ):
        raw_forward_1n = [
            r
            for r, _ in supported
            if r["source_entity_id"] == canon_src and r["cardinality"] == "1:N"
        ]
        raw_reverse_1n = [
            r
            for r, _ in supported
            if r["source_entity_id"] == canon_tgt and r["cardinality"] == "1:N"
        ]
        if raw_forward_1n and raw_reverse_1n:
            conf_f = max(r.get("cardinality_confidence", 0.0) for r in raw_forward_1n)
            conf_r = max(r.get("cardinality_confidence", 0.0) for r in raw_reverse_1n)
            return _build(
                canon_rel,
                "M:N",
                confidence=round(min(conf_f, conf_r), 4),
                exist_conf=max_exist,
            )
        min_conf = min(r.get("cardinality_confidence", 0.0) for r, _ in supported)
        return _build(
            canon_rel,
            "UNKNOWN",
            confidence=round(min_conf, 4),
            exist_conf=max_exist,
        )

    if len(labels_present) == 1:
        only_lbl = next(iter(labels_present))
        best_item = max(
            (r for r, _ in supported),
            key=lambda r: r.get("cardinality_confidence", 0.0),
        )
        return _build(best_item, only_lbl, exist_conf=max_exist)

    min_conf = min(r.get("cardinality_confidence", 0.0) for r, _ in supported)
    return _build(
        canon_rel,
        "UNKNOWN",
        confidence=round(min_conf, 4),
        exist_conf=max_exist,
    )


def reconcile_entity_pair_relationships(
    relationships: list[dict],
    *,
    use_factored_lattice: bool = False,
    exist_threshold: float = DEFAULT_FACTORED_EXIST_THRESHOLD,
    dir_threshold: float = DEFAULT_FACTORED_DIR_THRESHOLD,
    uncertain_exist_band: tuple[float, float] = DEFAULT_UNCERTAIN_EXIST_BAND,
    cardinality_policy: str = DEFAULT_STRICT_CARDINALITY_POLICY,
) -> list[dict]:
    """Reconcile multiple mentions of the same entity pair across sentences.

    Preserves genuinely distinct domain associations (even when they have different
    cardinalities or UNKNOWN), prevents contradictory directional predictions from
    silently synthesizing M:N, and preserves canonical predicates and evidence.

    When `use_factored_lattice=True` and cluster mentions carry `directional_lattice`
    metadata from the experimental factored Model 2 path, merges directional bounds
    via the `{UNKNOWN, ONE, MANY, CONFLICT}` lattice strictly within each canonical
    pair + predicate cluster, and then applies `cardinality_policy` to the final
    aggregated directional state.
    """
    if not relationships:
        return []
    if len(relationships) == 1 and not use_factored_lattice:
        return list(relationships)

    groups: dict[tuple[str, str], list[dict]] = {}
    for rel in relationships:
        pair_key = tuple(sorted((rel["source_entity_id"], rel["target_entity_id"])))
        groups.setdefault(pair_key, []).append(rel)

    reconciled: list[dict] = []
    for group in groups.values():
        for cluster in _partition_pair_into_predicate_clusters(
            group, use_factored_lattice=use_factored_lattice
        ):
            reconciled.append(
                _reconcile_single_cluster(
                    cluster,
                    use_factored_lattice=use_factored_lattice,
                    exist_threshold=exist_threshold,
                    dir_threshold=dir_threshold,
                    uncertain_exist_band=uncertain_exist_band,
                    cardinality_policy=cardinality_policy,
                )
            )

    return reconciled


VALID_OVERRIDE_CARDINALITIES: set[str] = {"1:1", "1:N", "N:1", "M:N", "UNKNOWN"}


def apply_cardinality_overrides(
    facts: dict,
    cardinality_overrides: dict[str, str] | None = None,
) -> dict:
    """Return a deep copy of ExtractedFacts with user cardinality overrides applied.

    Supports matching by relationship id (preferred) or canonical entity-pair key
    (`min_ent::max_ent`). Preserves `original_cardinality` so model output remains
    distinguishable from user-confirmed cardinalities and can be reset to UNKNOWN.
    """
    updated = copy.deepcopy(facts)
    if not cardinality_overrides:
        return updated

    for rel in updated.get("relationships", []):
        rel_id = rel.get("id", "")
        src = rel.get("source_entity_id", "")
        tgt = rel.get("target_entity_id", "")
        pair_key = f"{min(src, tgt)}::{max(src, tgt)}"

        override = cardinality_overrides.get(rel_id)
        if override is None:
            override = cardinality_overrides.get(pair_key)
        if override is None:
            continue

        if override not in VALID_OVERRIDE_CARDINALITIES:
            raise ValueError(
                f"Invalid cardinality override {override!r} for relationship {rel_id!r}."
            )

        if "original_cardinality" not in rel:
            rel["original_cardinality"] = rel["cardinality"]
        if "original_cardinality_resolution" not in rel and "cardinality_resolution" in rel:
            rel["original_cardinality_resolution"] = rel["cardinality_resolution"]

        if override == "UNKNOWN" and rel.get("original_cardinality", "UNKNOWN") == "UNKNOWN":
            rel["cardinality"] = "UNKNOWN"
            rel["decision_source"] = "model"
            if "original_cardinality_resolution" in rel:
                rel["cardinality_resolution"] = rel["original_cardinality_resolution"]
        else:
            rel["cardinality"] = override
            rel["decision_source"] = "user_clarified"
            rel["cardinality_resolution"] = "user_override"
            if "inferred_inverse_direction" in rel:
                rel["inferred_inverse_direction"] = None

    return updated


def to_snake_case(text: str) -> str:
    """Convert a phrase (including hyphens/CamelCase) to clean snake_case."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text.strip())
    s = re.sub(r"[^\w]+", "_", s.lower())
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "item"


def singularize_token(token: str) -> str:
    """Deterministically singularize a lowercase snake_case noun token using
    spaCy's English noun lemmatizer tables with clean OOV suffix fallbacks."""
    if not token or len(token) <= 2:
        return token
    if token in _INVARIANT_TABLE_NOUNS:
        return token
    # WordNet indexes "people" as a standalone singular noun ("a people"), so
    # handle this single suppletive English plural explicitly.
    if token == "people":
        return "person"

    tables = _get_spacy_noun_lemmatizer_tables()
    if tables is not None:
        noun_index, noun_exc, noun_rules = tables

        exc = noun_exc.get(token)
        if exc:
            if token in exc:
                return token
            for cand in exc:
                if "_" not in cand:
                    return cand
            return exc[0]

        # Protect valid singular nouns ending in -ss, -us, -is, or -ics
        # before applying productive plural-stripping rules.
        if token.endswith(("ss", "us")) and token in noun_index:
            return token
        if token.endswith("is") and token in noun_index and token[:-1] not in noun_index:
            return token
        if token.endswith("ics") and token != "metrics" and (
            token in noun_index or token[:-1] not in noun_index
        ):
            return token

        # Check -sses -> -ss before -s -> '' so "masses" -> "mass" (not "masse").
        if len(token) > 4 and token.endswith("sses") and token[:-2] in noun_index:
            return token[:-2]

        for old, new in noun_rules:
            if token.endswith(old) and len(token) > len(old):
                cand = token[: -len(old)] + new
                if cand in noun_index:
                    return cand

        # Token is already a valid English singular noun in spaCy's lexicon.
        if token in noun_index:
            return token

    # Out-of-vocabulary fallback for domain neologisms / compounds not in lexicon.
    if token.endswith("ics") and len(token) > 4:
        return token
    if len(token) > 3 and token.endswith("ies") and token[-4] not in "aeiou":
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith(("ches", "shes", "sses", "xes", "zes")):
        return token[:-2]
    if len(token) > 2 and token.endswith("s"):
        if token.endswith(("ss", "is")):
            return token
        if token.endswith("us"):
            # Allow OOV consonant-cluster acronym plurals (e.g. skus -> sku, gpus -> gpu)
            stem_prefix = token[:-2]
            if len(token) <= 5 and stem_prefix and not any(ch in "aeiou" for ch in stem_prefix):
                return token[:-1]
            return token
        return token[:-1]
    return token


def normalize_table_name(raw_name: str, canonical_hint: str | None = None) -> str:
    """Normalize an entity name to singular snake_case.

    Preserves all-caps singular acronyms (e.g. AWS, SMS, GPS) and cleanly
    singularizes pluralized acronyms (e.g. APIs -> api, SKUs -> sku) before
    delegating general noun singularization to spaCy lemmatizer tables.
    """
    source = (canonical_hint or raw_name or "").strip()
    base = to_snake_case(source)
    parts = base.split("_")
    raw_words = re.findall(r"[A-Za-z0-9]+", source)
    last_raw = raw_words[-1] if raw_words else ""
    if _ACRONYM_SINGULAR_RE.match(last_raw):
        return "_".join(parts)
    if _ACRONYM_PLURAL_RE.match(last_raw):
        parts[-1] = last_raw[:-1].lower()
        return "_".join(parts)
    parts[-1] = singularize_token(parts[-1])
    return "_".join(parts)


# Short keywords that commonly appear inside unrelated words (e.g. "age" in
# "manager"/"message"/"language", "rate" in "corporate", "fee" in "coffee",
# "count" in "account", "date" in "candidate", "rating" in "operating")
# only match a whole name token.
_EXACT_TOKEN_TYPE_KEYWORDS: frozenset[str] = frozenset(
    {"age", "at", "bio", "cost", "count", "date", "doi", "fee", "rate", "rating", "rent", "sku", "time", "vin"}
)


def _name_has_keyword(tokens: list[str], keywords: tuple[str, ...]) -> bool:
    """Whether any snake_case token of a column name matches one of `keywords`.

    A token matches a keyword exactly or as a simple plural (`prices`, `fees`).
    Longer keywords also match as the suffix of a compound token
    (`username` -> name, `zipcode` -> code, `unitprice` -> price).
    """
    for kw in keywords:
        for tok in tokens:
            if tok in (kw, f"{kw}s", f"{kw}es"):
                return True
            if kw not in _EXACT_TOKEN_TYPE_KEYWORDS and tok.endswith((kw, f"{kw}s")):
                return True
    return False


def infer_sql_type(col_name: str, is_identifier_hint: bool = False) -> tuple[str, str]:
    """Deterministically infer (sql_type, type_decision_source) from column name.

    Keywords are matched against whole snake_case tokens rather than raw
    substrings, so `manager_name` is not typed INT because it contains "age".
    """
    name = col_name.lower()
    tokens = [t for t in name.split("_") if t]

    def has(*keywords: str) -> bool:
        return _name_has_keyword(tokens, keywords)

    if has("timestamp") or (len(tokens) > 1 and tokens[-1] == "at") or name == "created_date":
        return "TIMESTAMP", "rule_name_heuristic"
    if has("date", "deadline"):
        return "DATE", "rule_name_heuristic"
    if has("time") or name == "recorded_time":
        return "TIME", "rule_name_heuristic"
    if name.startswith(("is_", "has_")) or name.endswith("_flag"):
        return "BOOLEAN", "rule_name_heuristic"
    if has(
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
    ):
        return "DECIMAL(10,2)", "rule_name_heuristic"
    if name.startswith(("num_", "number_of_", "no_of_")) or has(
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
    ):
        return "INT", "rule_name_heuristic"
    if has("notes", "description", "comment", "bio", "summary"):
        return "TEXT", "rule_name_heuristic"
    if has("code", "sku", "isbn", "doi", "vin", "barcode", "slug", "license"):
        return "VARCHAR(50)", "rule_name_heuristic"
    if (
        is_identifier_hint
        or name == "name"
        or has(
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
    ):
        return "VARCHAR(255)", "rule_name_heuristic"

    return "VARCHAR(255)", "default_fallback"


def generate_relational_schema(facts: dict) -> dict:
    """Convert validated ExtractedFacts into a deterministic RelationalSchema."""
    validate_extracted_facts(facts)

    tables: list[dict] = []
    foreign_keys: list[dict] = []
    relationship_constraints: list[dict] = []
    unresolved_relationships: list[dict] = []
    unresolved_items: list[dict] = []
    diagnostics: list[dict] = []

    ent_to_table_id: dict[str, str] = {}
    table_by_id: dict[str, dict] = {}
    used_table_names: set[str] = set()
    used_col_ids: set[str] = set()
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

    def new_col_id(tbl_name: str, col_name: str) -> str:
        # `col_{table}_{column}` is ambiguous across tables (table `order` +
        # column `item_status` vs table `order_item` + column `status`), so
        # suffix the rare colliding id to keep column ids globally unique.
        base = f"col_{tbl_name}_{col_name}"
        col_id = base
        n = 2
        while col_id in used_col_ids:
            col_id = f"{base}_{n}"
            n += 1
        used_col_ids.add(col_id)
        return col_id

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
        pk_col_id = new_col_id(tbl_name, pk_name)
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
        col_id = new_col_id(tbl["name"], col_name)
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
        # A self-referential FK (employee.manager -> employee) must be nullable,
        # otherwise the first row can never be inserted.
        is_self_reference = child_tbl["id"] == parent_tbl["id"]
        parent_pk_id = parent_tbl["primary_key"][0]
        parent_pk_col = next(c for c in parent_tbl["columns"] if c["id"] == parent_pk_id)

        fk_base = parent_pk_col["name"]
        existing = {c["name"] for c in child_tbl["columns"]}
        fk_name = fk_base
        suf = 2
        while fk_name in existing:
            fk_name = f"{fk_base}_{suf}"
            suf += 1

        fk_col_id = new_col_id(child_tbl["name"], fk_name)
        child_tbl["columns"].append(
            {
                "id": fk_col_id,
                "name": fk_name,
                "data_type": parent_pk_col["data_type"],
                "type_decision_source": "rule_fk_match",
                "nullable": is_self_reference and not is_pk,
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

    for rel in reconcile_entity_pair_relationships(facts.get("relationships", [])):
        card = rel["cardinality"]
        src_tbl = table_by_id[ent_to_table_id[rel["source_entity_id"]]]
        tgt_tbl = table_by_id[ent_to_table_id[rel["target_entity_id"]]]
        label = rel.get("predicate_text") or "relates to"

        if card == "UNKNOWN":
            unresolved_relationships.append(
                {
                    "id": f"urel_{len(unresolved_relationships) + 1}",
                    "source_table_id": src_tbl["id"],
                    "target_table_id": tgt_tbl["id"],
                    "source_table_name": src_tbl["name"],
                    "target_table_name": tgt_tbl["name"],
                    "cardinality": "UNKNOWN",
                    "label": label,
                    "implementation": "conceptual_unresolved",
                    "source_relationship_id": rel["id"],
                }
            )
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
                f"Preserved relationship '{rel['id']}' as conceptual unresolved link; skipped physical FK/junction due to UNKNOWN cardinality.",
            )
            continue

        rc_counter += 1
        rc_id = f"rc_{rc_counter}"
        rc_provenance: dict = {}
        if rel.get("cardinality_policy") is not None:
            rc_provenance["cardinality_policy"] = rel["cardinality_policy"]
        if rel.get("cardinality_resolution") is not None:
            rc_provenance["cardinality_resolution"] = rel["cardinality_resolution"]
        if "inferred_inverse_direction" in rel:
            rc_provenance["inferred_inverse_direction"] = rel["inferred_inverse_direction"]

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
                    **rc_provenance,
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
                    **rc_provenance,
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
                    **rc_provenance,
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
                    **rc_provenance,
                }
            )

    schema = {
        "schema_version": facts.get("schema_version", "1.0.0"),
        "tables": tables,
        "foreign_keys": foreign_keys,
        "relationship_constraints": relationship_constraints,
        "unresolved_relationships": unresolved_relationships,
        "unresolved_items": unresolved_items,
        "diagnostics": diagnostics,
    }
    validate_relational_schema(schema)
    return schema
