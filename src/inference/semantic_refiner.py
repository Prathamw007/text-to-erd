"""Generalizable semantic refinement for NER spans, attribute ownership, and relationships.

Uses spaCy syntactic dependencies, lexical/grammatical role signals, and contextual
noun-phrase patterns (rather than domain-specific entity blacklists) to separate
managed domain entities from software/application context, adjectival modifiers,
transactional entity objects, and tracked meta-summary phrases.
"""

from __future__ import annotations

import re
from typing import Callable

import spacy

from src.engine.directional_lattice import (
    DEFAULT_FACTORED_DIR_THRESHOLD,
    DEFAULT_FACTORED_EXIST_THRESHOLD,
    DEFAULT_UNCERTAIN_EXIST_BAND,
    aggregate_directional_observations,
)
from src.inference.predicate_orientation import OrientedPredicate, extract_oriented_predicate
from src.inference.spacy_utils import (
    span_head_token as _span_head_token,
    span_tokens as _tokens_for_span,
)

# Software/application container head nouns that typically denote the system being built
# rather than a stored domain table (unless countered by plural/attributed domain evidence).
_META_SOFTWARE_HEADS = frozenset(
    {
        "system",
        "application",
        "app",
        "platform",
        "software",
        "website",
        "portal",
        "solution",
        "tool",
        "interface",
        "dashboard",
        "engine",
        "tracker",
    }
)

# Verbs indicating a requester wants/builds/launches software rather than participating
# in a stored business relationship.
_REQUIREMENT_DESIRE_VERBS = frozenset(
    {"want", "need", "plan", "intend", "wish", "aim", "seek", "desire"}
)
_SOFTWARE_CREATION_VERBS = frozenset(
    {"develop", "build", "create", "launch", "design", "implement", "deploy", "construct"}
)
_PERMISSION_MODAL_VERBS = frozenset({"allow", "enable", "let", "permit", "help", "support"})
_META_TRACKING_VERBS = frozenset({"track", "maintain", "log", "monitor", "manage", "store", "record"})

# Summary/collection suffixes that signal a meta-reference (e.g., "customer details",
# "order history", "patient records") when governed by a suppressed contextual container,
# or an alias onto an existing entity (e.g., "book listings" -> Book).
_META_SUMMARY_SUFFIXES = frozenset(
    {
        "detail",
        "details",
        "history",
        "histories",
        "record",
        "records",
        "info",
        "information",
        "summary",
        "summaries",
        "data",
        "log",
        "logs",
    }
)
_META_ENTITY_ALIAS_SUFFIXES = frozenset(
    {"listing", "listings", "record", "records", "entry", "entries"}
)

# Contextual-container tracking terms without an entity prefix that should not become
# orphan attributes when the sentence's container subject is suppressed.
_CONTAINER_TRACKING_TERMS = frozenset({"inventory", "attendance", "analytics", "metrics", "reports"})

# Transactional event/record nouns that Model 1 may misclassify as ATTR when paired
# with a transactional creation/action verb (e.g., "place orders", "make payments").
_TRANSACTIONAL_NOUNS = frozenset(
    {
        "order",
        "payment",
        "booking",
        "reservation",
        "appointment",
        "invoice",
        "claim",
        "request",
        "ticket",
        "shipment",
        "transaction",
        "review",
        "enrollment",
        "registration",
        "subscription",
    }
)
_TRANSACTIONAL_ACTION_VERBS = frozenset(
    {
        "place",
        "make",
        "submit",
        "create",
        "book",
        "schedule",
        "reserve",
        "issue",
        "file",
        "generate",
        "process",
        "complete",
        "approve",
        "cancel",
        "pay",
        "write",
        "post",
        "register",
    }
)

# Verbs expressing genuine attribute possession rather than contextual software tracking.
_ATTRIBUTE_POSSESSION_VERBS = frozenset({"have", "include", "contain", "record", "store", "specify", "hold"})

# Determiners/adjectives indicating plural or per-instance domain entities.
_DOMAIN_QUANTIFIERS = frozenset(
    {"each", "every", "multiple", "many", "several", "various", "independent", "different", "individual"}
)

_META_REL_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:wants?|needs?|plans?|intends?|wishes?|aims?|seeks?)\s+to\b|"
    r"(?:should|must|can|could|would)?\s*(?:also\s+)?(?:allow|enable|permit)s?\b|"
    r"(?:must|should)\s+(?:track|maintain|log)\b"
    r")",
    re.I,
)


def _np_head(tok: spacy.tokens.Token) -> spacy.tokens.Token:
    cur = tok
    seen = {cur.i}
    while cur.dep_ == "compound" and cur.head.pos_ in ("NOUN", "PROPN") and cur.head.i not in seen:
        cur = cur.head
        seen.add(cur.i)
    return cur


_TEMPORAL_ADVERBIAL_NOUNS = frozenset(
    {"day", "week", "month", "year", "hour", "minute", "second", "time", "today", "night"}
)

_IDIOMATIC_PREP_OBJECTS = frozenset(
    {
        ("for", "sale"),
        ("for", "rent"),
        ("for", "hire"),
        ("in", "stock"),
        ("on", "time"),
        ("at", "once"),
    }
)

# Closed-class nominal determiners/quantifiers that signal a following single-word
# high-confidence ENTITY span is nominal even when spaCy mis-tags a homograph or
# rare noun (e.g., "one pump", "each luthier") as VERB.
_NOMINAL_PRECEDING_DETS = frozenset(
    {
        "a",
        "an",
        "the",
        "each",
        "every",
        "one",
        "single",
        "multiple",
        "many",
        "several",
        "this",
        "that",
        "these",
        "those",
        "some",
        "any",
    }
)
_CONFIRMED_ENTITY_POS_GUARD_MIN_CONF: float = 0.75


def _has_confirmed_entity_pos_guard(
    span: dict,
    toks: list[spacy.tokens.Token],
    spacy_doc: spacy.tokens.Doc,
    confirmed_entity_canons: set[str] | None,
    normalize_fn: Callable[[str], str] | None,
) -> bool:
    """Protect confident single-token ENTITY mentions from spaCy VERB/ADJ POS mis-tagging.

    Preserves suppression of genuine verb and modifier false positives (multi-token
    verb spans, tokens with verbal auxiliaries, pre-nominal `amod` modifiers such as
    'online'/'digital', past participles without document-level entity confirmation,
    and low-confidence predictions).
    """
    if span.get("type") != "ENTITY" or len(toks) != 1:
        return False
    if float(span.get("confidence", 0.0)) < _CONFIRMED_ENTITY_POS_GUARD_MIN_CONF:
        return False
    tok = toks[0]
    if tok.pos_ not in ("VERB", "ADJ"):
        return False
    if tok.dep_ == "amod":
        return False
    if any(c.dep_ in ("aux", "auxpass") for c in tok.children):
        return False

    # 1. Exact canonical entity already confirmed as a nominal ENTITY in this document
    if confirmed_entity_canons and normalize_fn is not None:
        canon = normalize_fn(span["text"])
        if canon and canon in confirmed_entity_canons:
            return True

    # 2. Immediately preceded by a nominal determiner/quantifier (excluding VBD/VBN
    #    participles and bare adjectives without document-level confirmation)
    if tok.pos_ == "VERB" and tok.tag_ not in ("VBD", "VBN") and tok.i > 0:
        prev = spacy_doc[tok.i - 1]
        if prev.text.lower() in _NOMINAL_PRECEDING_DETS:
            return True

    return False


def _is_modifier_only_span(
    span: dict,
    spacy_doc: spacy.tokens.Doc,
    *,
    confirmed_entity_canons: set[str] | None = None,
    normalize_fn: Callable[[str], str] | None = None,
) -> bool:
    """Return True when the predicted span is purely a modifier, verb, fragment, or temporal adverbial."""
    text = span["text"].strip()
    if len(text) <= 1:
        return True
    toks = _tokens_for_span(span, spacy_doc)
    if not toks:
        return False
    # Suppress verb-only spans accidentally tagged by NER (e.g., "presented" ENTITY, "pay" with verbal child),
    # without suppressing bare nominalized ATTRs like "fare" or "token", or confirmed ENTITY homographs/rare nouns.
    if all(
        t.pos_ in ("VERB", "AUX", "PART")
        and t.dep_ not in ("dobj", "pobj", "nsubj", "nsubjpass", "attr")
        and not (t.dep_ == "conj" and t.head.pos_ in ("NOUN", "PROPN"))
        for t in toks
    ):
        if _has_confirmed_entity_pos_guard(
            span, toks, spacy_doc, confirmed_entity_canons, normalize_fn
        ):
            return False
        if span.get("type") == "ENTITY" or any(
            c.dep_ in ("dobj", "advmod", "prep", "aux", "xcomp", "ccomp")
            for t in toks
            for c in t.children
        ):
            return True
    # Suppress bare temporal adverbials ("every day", "each year")
    if len(toks) == 1 and toks[0].dep_ == "npadvmod" and toks[0].lemma_.lower() in _TEMPORAL_ADVERBIAL_NOUNS:
        return True
    # Suppress idiomatic fixed prepositional phrases ("for sale", "in stock")
    if (
        len(toks) == 1
        and toks[0].dep_ == "pobj"
        and toks[0].head.dep_ == "prep"
        and (toks[0].head.text.lower(), toks[0].lemma_.lower()) in _IDIOMATIC_PREP_OBJECTS
    ):
        return True
    if any(t.pos_ in ("NOUN", "PROPN") or t.dep_ in ("dobj", "pobj", "nsubj", "nsubjpass", "attr") for t in toks):
        return False
    head = _span_head_token(span, spacy_doc)
    if head is None:
        return False
    if _has_confirmed_entity_pos_guard(
        span, toks, spacy_doc, confirmed_entity_canons, normalize_fn
    ):
        return False
    return all(t.pos_ in ("ADJ", "DET", "ADV", "NUM", "PART") for t in toks) and (
        head.dep_ in ("amod", "det", "advmod", "nummod") or head.head not in toks
    )


def _has_meta_summary_head(np_tok: spacy.tokens.Token) -> bool:
    head = _np_head(np_tok)
    if head.lemma_.lower() in _META_SUMMARY_SUFFIXES or head.text.lower() in _META_SUMMARY_SUFFIXES:
        return True
    return False


def _clause_object_heads(verb_tok: spacy.tokens.Token) -> list[spacy.tokens.Token]:
    objs: list[spacy.tokens.Token] = []
    for child in verb_tok.children:
        if child.dep_ in ("dobj", "attr", "oprd"):
            objs.append(child)
            for conj in child.conjuncts:
                objs.append(conj)
    return objs


def _span_contextual_signals(
    head_tok: spacy.tokens.Token,
    spacy_doc: spacy.tokens.Doc,
    normalize_fn: Callable[[str], str],
    canon: str,
) -> tuple[bool, bool]:
    """Return (is_contextual_role, has_domain_entity_evidence) for one entity mention."""
    np_head = _np_head(head_tok)
    np_lemma = np_head.lemma_.lower()
    raw_head_lemma = head_tok.lemma_.lower()

    is_contextual = False
    is_domain = False

    # 1. Intrinsic software-meta head (either itself or its compound NP head, e.g., "appointment management system")
    if np_lemma in _META_SOFTWARE_HEADS or raw_head_lemma in _META_SOFTWARE_HEADS:
        is_contextual = True

    # 2. Quantifier / plural domain-instance cues around this NP
    subtree_mods = [t for t in np_head.lefts if t.dep_ in ("det", "amod", "nummod")]
    has_quantifier = any(t.text.lower() in _DOMAIN_QUANTIFIERS for t in subtree_mods)
    is_plural_noun = np_head.tag_ in ("NNS", "NNPS") or head_tok.tag_ in ("NNS", "NNPS")
    if has_quantifier and np_lemma not in _META_SOFTWARE_HEADS:
        is_domain = True

    # 3. Inspect governing verb predicates where this token (or its NP head) participates
    target = np_head if np_head != head_tok and head_tok.dep_ == "compound" else head_tok
    parent_verb = target.head if target.head.pos_ in ("VERB", "AUX") else None

    if target.dep_ in ("nsubj", "nsubjpass") and parent_verb is not None:
        v_lemma = parent_verb.lemma_.lower()
        xcomps = [c for c in parent_verb.children if c.dep_ in ("xcomp", "ccomp")]

        # A. Software requester ("A company wants to develop an online bookstore..." or
        #    "A software company wants an internal issue tracker" / "wants a member portal to track...")
        if v_lemma in _REQUIREMENT_DESIRE_VERBS and (
            any(xc.lemma_.lower() in _SOFTWARE_CREATION_VERBS for xc in xcomps)
            or any(_np_head(o).lemma_.lower() in _META_SOFTWARE_HEADS for o in _clause_object_heads(parent_verb))
        ):
            is_contextual = True
        elif v_lemma in _SOFTWARE_CREATION_VERBS and any(
            _np_head(o).lemma_.lower() in _META_SOFTWARE_HEADS
            or any(c.dep_ == "relcl" and c.lemma_.lower() != "be" for c in _np_head(o).children)
            for o in _clause_object_heads(parent_verb)
        ):
            is_contextual = True

        # B. Permission / software-enabling modal ("The system should allow authors to...")
        elif v_lemma in _PERMISSION_MODAL_VERBS and xcomps:
            is_contextual = True

        # C. Generic maintenance/tracking of summary phrases ("must track inventory, customer details...")
        elif v_lemma in _META_TRACKING_VERBS:
            objs = _clause_object_heads(parent_verb)
            has_modal_aux = any(c.dep_ == "aux" and c.text.lower() in ("must", "should") for c in parent_verb.children)
            all_meta_objs = bool(objs) and all(
                _has_meta_summary_head(o)
                or o.lemma_.lower() in _CONTAINER_TRACKING_TERMS
                or o.text.lower() in _CONTAINER_TRACKING_TERMS
                or _np_head(o).lemma_.lower() in ("payment", "profile")
                for o in objs
            )
            if has_modal_aux and all_meta_objs and v_lemma != "have":
                is_contextual = True
            elif objs and any(
                any(m.text.lower() in _DOMAIN_QUANTIFIERS for m in _np_head(o).lefts)
                for o in objs
            ):
                # e.g., "An online marketplace manages multiple independent bookstores."
                is_domain = True

        # D. Direct genuine domain relationship or attribute possession
        elif v_lemma not in _REQUIREMENT_DESIRE_VERBS and v_lemma not in _SOFTWARE_CREATION_VERBS:
            if v_lemma in _ATTRIBUTE_POSSESSION_VERBS or v_lemma not in _PERMISSION_MODAL_VERBS:
                objs = _clause_object_heads(parent_verb)
                pobjs = [
                    gc
                    for c in parent_verb.children
                    if c.dep_ == "prep"
                    for gc in c.children
                    if gc.dep_ == "pobj"
                ]
                if objs or pobjs or v_lemma not in _META_TRACKING_VERBS:
                    if np_lemma not in _META_SOFTWARE_HEADS:
                        is_domain = True

    elif target.dep_ in ("dobj", "attr", "pobj") and parent_verb is not None:
        v_lemma = parent_verb.lemma_.lower()
        # Created software container object ("wants to develop an online bookstore")
        if target.dep_ in ("dobj", "attr") and v_lemma in _SOFTWARE_CREATION_VERBS:
            # Check if parent verb is subordinate to a desire verb OR object has a software/where clause
            has_desire_head = (
                parent_verb.dep_ in ("xcomp", "ccomp")
                and parent_verb.head.lemma_.lower() in _REQUIREMENT_DESIRE_VERBS
            )
            has_where_relcl = any(
                c.dep_ == "relcl"
                and any(gc.text.lower() == "where" and gc.dep_ == "advmod" for gc in c.children)
                for c in np_head.children
            )
            if has_desire_head or has_where_relcl or np_lemma in _META_SOFTWARE_HEADS:
                is_contextual = True
        else:
            # Prepositional domain role (e.g., "for multiple companies", "from these bookstores")
            prep_verb = target.head.head if target.dep_ == "pobj" and target.head.dep_ == "prep" else parent_verb
            if target.dep_ == "pobj" and target.head.dep_ == "prep" and target.head.head.pos_ in ("NOUN", "PROPN"):
                if has_quantifier or is_plural_noun:
                    if np_lemma not in _META_SOFTWARE_HEADS:
                        is_domain = True
            elif prep_verb is not None and prep_verb.pos_ in ("VERB", "AUX"):
                pv_lemma = prep_verb.lemma_.lower()
                if pv_lemma not in _REQUIREMENT_DESIRE_VERBS and pv_lemma not in _SOFTWARE_CREATION_VERBS:
                    if np_lemma not in _META_SOFTWARE_HEADS:
                        is_domain = True

    elif target.dep_ == "pobj" and target.head.dep_ == "prep":
        if has_quantifier and np_lemma not in _META_SOFTWARE_HEADS:
            is_domain = True
        prep_tok = target.head
        prep_head = prep_tok.head
        if prep_head.pos_ in ("VERB", "AUX"):
            pv_lemma = prep_head.lemma_.lower()
            if pv_lemma not in _REQUIREMENT_DESIRE_VERBS and pv_lemma not in _SOFTWARE_CREATION_VERBS:
                if np_lemma not in _META_SOFTWARE_HEADS:
                    is_domain = True

    # Explicit "for <multiple> <entities>" modifying a noun ("profiles for multiple companies")
    if target.dep_ == "pobj" and target.head.dep_ == "prep" and target.head.head.pos_ in ("NOUN", "PROPN"):
        if has_quantifier and np_lemma not in _META_SOFTWARE_HEADS:
            is_domain = True

    # Coordinated domain sibling check (e.g., "employees and managers" where partner has domain role)
    if target.dep_ == "conj" and target.head.pos_ in ("NOUN", "PROPN") and np_lemma not in _META_SOFTWARE_HEADS:
        head_ctx, head_dom = _span_contextual_signals(target.head, spacy_doc, normalize_fn, canon)
        if head_dom and not head_ctx:
            is_domain = True

    return is_contextual, is_domain


def _promote_transactional_and_coordinated_spans(
    raw_text: str,
    spans: list[dict],
    spacy_doc: spacy.tokens.Doc,
    sentences: list[dict],
    sentence_for_offset: Callable[[int, list[dict]], int],
) -> list[dict]:
    """Promote transactional ATTRs (place orders, make payments) and missed domain conjuncts."""
    updated: list[dict] = []
    occupied_ranges: list[tuple[int, int]] = []

    for sp in spans:
        sp_copy = dict(sp)
        toks = _tokens_for_span(sp_copy, spacy_doc)
        # Trim accidental leading VERB tokens merged onto an ATTR object span (e.g., "check schedules" -> "schedules")
        # without touching gerund/participle modifiers like "opening hours".
        if (
            sp_copy["type"] == "ATTR"
            and len(toks) >= 2
            and toks[0].pos_ in ("VERB", "AUX")
            and toks[0].tag_ != "VBG"
            and toks[0].dep_ in ("ROOT", "conj", "xcomp", "ccomp", "relcl")
            and any(t.pos_ in ("NOUN", "PROPN") for t in toks[1:])
        ):
            new_start = toks[1].idx
            new_text = raw_text[new_start : sp_copy["end_char"]].strip()
            if new_text:
                sp_copy["start_char"] = new_start
                sp_copy["end_char"] = new_start + len(new_text)
                sp_copy["text"] = new_text
                toks = _tokens_for_span(sp_copy, spacy_doc)

        head = _span_head_token(sp_copy, spacy_doc)
        if sp_copy["type"] == "ATTR" and head is not None:
            head_lemma = head.lemma_.lower()
            gov_verb = head.head if head.dep_ in ("dobj", "attr") and head.head.pos_ in ("VERB", "AUX") else None
            # Handle spaCy mis-tagging imperative/conj verbs as compound nouns (e.g., "place orders")
            prev_tok = spacy_doc[toks[0].i - 1] if toks and toks[0].i > 0 else None
            left_action = prev_tok is not None and prev_tok.lemma_.lower() in _TRANSACTIONAL_ACTION_VERBS
            has_action_verb = gov_verb is not None and gov_verb.lemma_.lower() in _TRANSACTIONAL_ACTION_VERBS
            if head_lemma in _TRANSACTIONAL_NOUNS and (has_action_verb or left_action):
                sp_copy["type"] = "ENTITY"
        updated.append(sp_copy)
        occupied_ranges.append((sp_copy["start_char"], sp_copy["end_char"]))

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied_ranges)

    # Check 1: Missed transactional dobj noun phrases on transactional action verbs
    # (e.g., "submit leave requests" if NER missed "leave requests")
    for tok in spacy_doc:
        if tok.dep_ == "dobj" and tok.head.pos_ in ("VERB", "AUX"):
            if tok.head.lemma_.lower() not in _TRANSACTIONAL_ACTION_VERBS:
                continue
            if tok.lemma_.lower() not in _TRANSACTIONAL_NOUNS:
                continue
            compounds = [c for c in tok.lefts if c.dep_ == "compound" and c.pos_ in ("NOUN", "PROPN")]
            phrase_toks = sorted([*compounds, tok], key=lambda t: t.idx)
            s_char = phrase_toks[0].idx
            e_char = phrase_toks[-1].idx + len(phrase_toks[-1].text)
            if not _overlaps(s_char, e_char):
                text = raw_text[s_char:e_char].strip()
                if text:
                    updated.append(
                        {
                            "start_char": s_char,
                            "end_char": s_char + len(text),
                            "text": text,
                            "type": "ENTITY",
                            "confidence": 0.85,
                            "sentence_index": sentence_for_offset(s_char, sentences),
                        }
                    )
                    occupied_ranges.append((s_char, s_char + len(text)))

    # Check 2: Coordinated noun conjuncts of kept ENTITY spans ("authors and publishers",
    # "employees and managers") that share a verb subject/object slot cleanly
    entity_spans = [s for s in updated if s["type"] == "ENTITY"]
    for esp in entity_spans:
        head = _span_head_token(esp, spacy_doc)
        if head is None:
            continue
        for conj in head.conjuncts:
            if conj.pos_ not in ("NOUN", "PROPN"):
                continue
            if conj.lemma_.lower() in _META_SOFTWARE_HEADS:
                continue
            # Require identical grammatical role via shared head (e.g., both subjects of same verb)
            if head.dep_ not in ("nsubj", "nsubjpass"):
                continue
            compounds = [c for c in conj.lefts if c.dep_ == "compound" and c.pos_ in ("NOUN", "PROPN")]
            phrase_toks = sorted([*compounds, conj], key=lambda t: t.idx)
            s_char = phrase_toks[0].idx
            e_char = phrase_toks[-1].idx + len(phrase_toks[-1].text)
            if not _overlaps(s_char, e_char):
                text = raw_text[s_char:e_char].strip()
                if text:
                    updated.append(
                        {
                            "start_char": s_char,
                            "end_char": s_char + len(text),
                            "text": text,
                            "type": "ENTITY",
                            "confidence": 0.82,
                            "sentence_index": sentence_for_offset(s_char, sentences),
                        }
                    )
                    occupied_ranges.append((s_char, s_char + len(text)))

    updated.sort(key=lambda s: s["start_char"])
    return updated


def refine_ner_spans(
    raw_text: str,
    spans: list[dict],
    spacy_doc: spacy.tokens.Doc,
    sentences: list[dict],
    *,
    sentence_for_offset: Callable[[int, list[dict]], int],
    normalize_fn: Callable[[str], str],
) -> tuple[list[dict], dict[str, str], set[int]]:
    """Refine Model 1 NER spans to remove modifiers & contextual containers and promote transactional nouns.

    Returns:
        - refined spans list (with resolved ``canonical_override`` optionally set on aliased entity spans)
        - suppressed_concepts: dict mapping canonical concept -> reason string (for auditability)
        - suppressed_container_sentences: set of sentence_index values whose contextual subject was suppressed
    """
    # 1. Remove pure modifier spans (e.g., "online", "digital", "mobile")
    #    First collect canonical entity forms confirmed with nominal POS/dependency
    #    elsewhere in the document so spaCy VERB mis-tags on homograph/rare nouns
    #    (e.g., "one pump", "each luthier") are not erroneously discarded.
    confirmed_entity_canons: set[str] = set()
    for sp in spans:
        if sp.get("type") != "ENTITY":
            continue
        if not _is_modifier_only_span(sp, spacy_doc):
            canon = normalize_fn(sp["text"])
            if canon:
                confirmed_entity_canons.add(canon)

    non_modifier: list[dict] = []
    for sp in spans:
        sp_copy = dict(sp)
        if "sentence_index" not in sp_copy:
            sp_copy["sentence_index"] = sentence_for_offset(sp_copy["start_char"], sentences)
        if _is_modifier_only_span(
            sp_copy,
            spacy_doc,
            confirmed_entity_canons=confirmed_entity_canons,
            normalize_fn=normalize_fn,
        ):
            continue
        non_modifier.append(sp_copy)

    # 2. Promote transactional object ATTRs and missed coordinated entity conjuncts
    promoted = _promote_transactional_and_coordinated_spans(
        raw_text, non_modifier, spacy_doc, sentences, sentence_for_offset
    )

    # 3. Collapse "<existing_entity> + (listing|record|entry)" entity spans onto existing base entity
    base_canons = {
        normalize_fn(s["text"])
        for s in promoted
        if s["type"] == "ENTITY"
    }
    for sp in promoted:
        if sp["type"] != "ENTITY":
            continue
        head = _span_head_token(sp, spacy_doc)
        if head is None:
            continue
        head_lemma = head.lemma_.lower()
        if head_lemma in _META_ENTITY_ALIAS_SUFFIXES or head.text.lower() in _META_ENTITY_ALIAS_SUFFIXES:
            toks = _tokens_for_span(sp, spacy_doc)
            if len(toks) >= 2:
                prefix_text = raw_text[toks[0].idx : toks[-2].idx + len(toks[-2].text)].strip()
                prefix_canon = normalize_fn(prefix_text)
                if prefix_canon and prefix_canon in base_canons:
                    sp["canonical_override"] = prefix_canon

    # 3b. Unify modified duplicate entity aliases onto an already-present bare head entity
    #     (e.g., "enrolled student" -> "student", "delivery driver" -> "driver",
    #     "food order" -> "order", "customer account" -> "account", "group class" -> "class")
    #     when there is no sibling subtype conflict (*_head only appears once).
    entity_canons = {
        sp.get("canonical_override") or normalize_fn(sp["text"])
        for sp in promoted
        if sp["type"] == "ENTITY"
    }
    compounds_by_tail: dict[str, set[str]] = {}
    for c in entity_canons:
        parts = c.split("_")
        if len(parts) == 2 and parts[1] in entity_canons:
            compounds_by_tail.setdefault(parts[1], set()).add(c)

    for sp in promoted:
        if sp["type"] != "ENTITY" or sp.get("canonical_override"):
            continue
        c = normalize_fn(sp["text"])
        parts = c.split("_")
        if len(parts) != 2:
            continue
        tail = parts[1]
        if tail not in entity_canons:
            continue
        toks = _tokens_for_span(sp, spacy_doc)
        first_is_adj_part = bool(toks) and (toks[0].pos_ == "ADJ" or toks[0].tag_ in ("VBN", "VBG"))
        if first_is_adj_part or len(compounds_by_tail.get(tail, set())) == 1:
            sp["canonical_override"] = tail

    # 4. Evaluate contextual vs. genuine domain signals per candidate entity concept
    concept_spans: dict[str, list[dict]] = {}
    for sp in promoted:
        if sp["type"] == "ENTITY":
            canon = sp.get("canonical_override") or normalize_fn(sp["text"])
            concept_spans.setdefault(canon, []).append(sp)

    suppressed_concepts: dict[str, str] = {}
    suppressed_container_sentences: set[int] = set()
    suppressed_subj_tok_ids: set[int] = set()
    kept_entity_sentences: set[int] = set()

    for canon, grp in concept_spans.items():
        any_contextual = False
        any_domain = False
        for sp in grp:
            head = _span_head_token(sp, spacy_doc)
            if head is None:
                continue
            ctx, dom = _span_contextual_signals(head, spacy_doc, normalize_fn, canon)
            any_contextual = any_contextual or ctx
            any_domain = any_domain or dom

        if any_contextual and not any_domain:
            suppressed_concepts[canon] = "contextual_or_software_container"
            for sp in grp:
                head = _span_head_token(sp, spacy_doc)
                if head is not None and _np_head(head).dep_ in ("nsubj", "nsubjpass"):
                    suppressed_container_sentences.add(sp["sentence_index"])
                    suppressed_subj_tok_ids.add(_np_head(head).i)
        else:
            for sp in grp:
                if not sp.get("canonical_override"):
                    kept_entity_sentences.add(sp["sentence_index"])

    def _governing_verb_for_attr(tok: spacy.tokens.Token | None) -> spacy.tokens.Token | None:
        if tok is None:
            return None
        cur = tok
        seen = {cur.i}
        while cur.pos_ not in ("VERB", "AUX") and cur.head.i not in seen and cur.head != cur:
            cur = cur.head
            seen.add(cur.i)
        return cur if cur.pos_ in ("VERB", "AUX") else None

    # 5. Filter suppressed entity spans and clean tracked meta-summary / container-only attributes
    refined: list[dict] = []
    for sp in promoted:
        if sp["type"] == "ENTITY":
            canon = sp.get("canonical_override") or normalize_fn(sp["text"])
            if canon in suppressed_concepts:
                continue
            refined.append(sp)
            continue

        # ATTR span filtering:
        si = sp["sentence_index"]
        head = _span_head_token(sp, spacy_doc)
        is_meta_summary = head is not None and _has_meta_summary_head(head)
        is_container_track = sp["text"].strip().lower() in _CONTAINER_TRACKING_TERMS
        gov = _governing_verb_for_attr(head)
        gov_has_suppressed_subj = gov is not None and any(
            c.dep_ in ("nsubj", "nsubjpass") and c.i in suppressed_subj_tok_ids
            for c in gov.children
        )

        # Drop tracked meta-summary / container-only attributes governed by a suppressed
        # contextual container verb (e.g., "The company must track attendance, salary payments...")
        if gov_has_suppressed_subj and gov is not None and gov.lemma_.lower() in _META_TRACKING_VERBS:
            continue
        if si in suppressed_container_sentences and si not in kept_entity_sentences:
            if is_meta_summary or is_container_track or (
                gov is not None and gov.lemma_.lower() in _META_TRACKING_VERBS
            ):
                continue
        elif is_meta_summary and gov is not None and gov.lemma_.lower() in _META_TRACKING_VERBS:
            has_modal = any(c.dep_ == "aux" and c.text.lower() in ("must", "should") for c in gov.children)
            if has_modal:
                continue

        refined.append(sp)

    return refined, suppressed_concepts, suppressed_container_sentences


def are_syntactically_unrelated_pair(
    ma: dict,
    mb: dict,
    spacy_doc: spacy.tokens.Doc,
) -> bool:
    """Return True when two mentions in the same sentence are coordinated siblings or
    disjoint coordinated-VP complements rather than directly related entities.

    Examples suppressed:
      - Coordinated noun siblings: "One hospital can have many doctors and many departments." -> (doctors, departments)
      - Coordinated subjects: "allow employees and managers to..." -> (employees, managers)
      - Disjoint coordinated-VP complements: "Every ride is accepted by a single driver and uses one vehicle." -> (driver, vehicle)
      - Disjoint coordinated-VP objects: "A patient visits a clinic and can receive many prescriptions." -> (clinic, prescriptions)
    """
    ha = _span_head_token(ma, spacy_doc)
    hb = _span_head_token(mb, spacy_doc)
    if ha is None or hb is None or ha.i == hb.i:
        return False

    # 1. Coordinated noun siblings sharing one syntactic slot
    if hb in ha.conjuncts or ha in hb.conjuncts:
        return True

    # 2. Disjoint coordinated-VP complements (neither token is a subject)
    if ha.dep_ not in ("nsubj", "nsubjpass") and hb.dep_ not in ("nsubj", "nsubjpass"):
        def _gov_verb(tok: spacy.tokens.Token) -> spacy.tokens.Token | None:
            cur = tok
            seen = {cur.i}
            while cur.pos_ not in ("VERB", "AUX") and cur.head.i not in seen and cur.head != cur:
                cur = cur.head
                seen.add(cur.i)
            return cur if cur.pos_ in ("VERB", "AUX") else None

        va = _gov_verb(ha)
        vb = _gov_verb(hb)
        if va is not None and vb is not None and va.i != vb.i:
            if vb in va.conjuncts or va in vb.conjuncts:
                return True

    return False


def filter_and_augment_relationships(
    raw_text: str,
    sentences: list[dict],
    entities: list[dict],
    relationships: list[dict],
    spacy_doc: spacy.tokens.Doc,
    *,
    score_marked_fn: Callable[[str], tuple[str, float, float]],
    threshold: float,
    augment_coordinated: bool = True,
    score_factored_fn: Callable[[str], dict] | None = None,
    use_factored_lattice: bool = False,
    factored_exist_threshold: float = DEFAULT_FACTORED_EXIST_THRESHOLD,
    factored_dir_threshold: float = DEFAULT_FACTORED_DIR_THRESHOLD,
    factored_uncertain_exist_band: tuple[float, float] = DEFAULT_UNCERTAIN_EXIST_BAND,
    uncertain_exist_log: list[dict] | None = None,
) -> list[dict]:
    """Filter meta-requirement pseudo-relations and recover coordinated VP / subject relations via Model 2."""
    ent_by_id = {e["id"]: e for e in entities}

    # Map every entity evidence span index -> entity id for fast dependency matching
    span_lookup: list[tuple[int, int, str]] = []
    for ent in entities:
        for ev in ent["evidence"]:
            if ev.get("coreference_role") == "possessive":
                continue
            span_lookup.append((ev["start_char"], ev["end_char"], ent["id"]))

    def _eid_for_tok(tok: spacy.tokens.Token) -> str | None:
        for s, e, eid in span_lookup:
            if s <= tok.idx < e:
                return eid
        return None

    def _ev_for_eid_in_sent(eid: str, sent_idx: int) -> dict | None:
        ent = ent_by_id.get(eid)
        if not ent:
            return None
        for ev in ent["evidence"]:
            if ev["sentence_index"] == sent_idx and ev.get("coreference_role") != "possessive":
                return ev
        return None

    # 1. Filter out relationships whose predicate text is clearly a software/requirement meta predicate
    filtered: list[dict] = []
    existing_pairs: set[frozenset[str]] = set()
    for rel in relationships:
        # Prefer the raw textual slice (keeps modal/desire wording such as "wants to")
        # over the cleaned, syntax-oriented predicate label.
        pred = (rel.get("_raw_between_text") or rel.get("predicate_text") or "").strip()
        if _META_REL_PREFIX_RE.match(pred):
            continue
        filtered.append(rel)
        existing_pairs.add(frozenset((rel["source_entity_id"], rel["target_entity_id"])))

    if not augment_coordinated:
        return filtered

    # 2. Recover syntactically linked domain pairs separated by commas in coordinated VPs or coordinated subjects:
    #    - Shared-subject coordinated VP: "users can browse books, place orders, and make payments"
    #      ("users" nsubj of "browse" -> conj verb "place" -> dobj "orders"; conj verb "make" -> dobj "payments")
    #    - Coordinated-subject sharing verb+object: "authors and publishers to manage their book listings"
    #      ("authors" nsubj -> conj "publishers" -> verb "manage" -> dobj "book listings")
    rel_counter = len(filtered)

    def _add_recovered_pair(
        subj_eid: str,
        obj_eid: str,
        verb_tok: spacy.tokens.Token,
        sent: dict,
        subj_ev: dict,
        obj_ev: dict,
        prep_text: str = "",
    ) -> None:
        nonlocal rel_counter
        if subj_eid == obj_eid:
            return
        pair_key = frozenset((subj_eid, obj_eid))
        if pair_key in existing_pairs:
            return
        v_lemma = verb_tok.lemma_.lower()
        if v_lemma in _REQUIREMENT_DESIRE_VERBS or v_lemma in _SOFTWARE_CREATION_VERBS or v_lemma in _PERMISSION_MODAL_VERBS:
            return

        # Synthesize a minimal clean grammatical clause in natural Subject-Verb-Object order
        # and run the real Model 2 classifier on it (preserving the 0.55 threshold).
        subj_txt = subj_ev["text"]
        obj_txt = obj_ev["text"]
        aux_toks = [
            c.text
            for c in verb_tok.children
            if c.dep_ in ("aux", "auxpass") and c.text.lower() not in ("to",)
        ]
        # Inherit modal aux from coordinated root verb when conj verb omits it ("users can browse ..., place orders")
        if not aux_toks and verb_tok.dep_ == "conj" and verb_tok.head.pos_ in ("VERB", "AUX"):
            aux_toks = [
                c.text
                for c in verb_tok.head.children
                if c.dep_ in ("aux", "auxpass") and c.text.lower() not in ("to",)
            ]
        verb_parts = [*aux_toks, verb_tok.text]
        if prep_text:
            verb_parts.append(prep_text)
        verb_phrase = " ".join(verb_parts).strip()
        clean_marked = f"[E1]{subj_txt}[/E1] {verb_phrase} [E2]{obj_txt}[/E2]."
        sent_ev = {
            "text": sent["text"],
            "start_char": sent["start_char"],
            "end_char": sent["end_char"],
            "sentence_index": sent["sentence_index"],
        }
        extra_rel_fields: dict = {}
        if score_factored_fn is not None:
            f_pred = score_factored_fn(clean_marked)
            obs = {
                **f_pred,
                "source_entity_id": subj_eid,
                "target_entity_id": obj_eid,
                "evidence": sent_ev,
                "clause_index": "recovered_coord",
                "coreference_used": bool(
                    subj_ev.get("coreference_role") or obj_ev.get("coreference_role")
                ),
            }
            agg = aggregate_directional_observations(
                [obs],
                canon_src=subj_eid,
                canon_tgt=obj_eid,
                exist_threshold=factored_exist_threshold,
                dir_threshold=factored_dir_threshold,
                uncertain_exist_band=factored_uncertain_exist_band,
            )
            if agg["cardinality"] == "NO_RELATION":
                if agg["existence_uncertain"] and uncertain_exist_log is not None:
                    uncertain_exist_log.append(
                        {
                            "source_entity_id": subj_eid,
                            "target_entity_id": obj_eid,
                            "sentence_index": sent["sentence_index"],
                            "decision": "NO_RELATION",
                            "exist_probs": obs["exist_probs"],
                            "dir_12_probs": obs["dir_12_probs"],
                            "dir_21_probs": obs["dir_21_probs"],
                            "evidence": sent_ev,
                            "origin": "recovered_coord",
                        }
                    )
                return
            cardinality = agg["cardinality"]
            pred_conf = agg["cardinality_confidence"]
            exist_conf = agg["existence_confidence"]
            if use_factored_lattice:
                extra_rel_fields["directional_lattice"] = agg
                if agg["has_conflict"]:
                    extra_rel_fields["lattice_conflict"] = agg["conflicts"]
            else:
                extra_rel_fields["factored_prediction"] = obs
            if agg["existence_uncertain"]:
                extra_rel_fields["existence_uncertain"] = True
        else:
            pred_lbl, pred_conf, exist_conf = score_marked_fn(clean_marked)
            if pred_lbl == "NO_RELATION":
                return
            cardinality = pred_lbl if (pred_lbl == "UNKNOWN" or pred_conf >= threshold) else "UNKNOWN"
        oriented = extract_oriented_predicate(spacy_doc, raw_text, subj_ev, obj_ev)
        if oriented.orientation == "fallback":
            oriented = OrientedPredicate(
                " ".join(verb_phrase.split()[:4]) or verb_tok.text, "relates to", "fallback"
            )
        rel_counter += 1
        filtered.append(
            {
                "id": f"rel_{rel_counter}",
                "source_entity_id": subj_eid,
                "target_entity_id": obj_eid,
                "predicate_text": oriented.forward,
                "inverse_predicate_text": oriented.inverse,
                "predicate_orientation": oriented.orientation,
                "cardinality": cardinality,
                "cardinality_confidence": pred_conf,
                "existence_confidence": exist_conf,
                "evidence": sent_ev,
                **extra_rel_fields,
            }
        )
        existing_pairs.add(pair_key)

    for s in sentences:
        si = s["sentence_index"]
        sent_toks = [t for t in spacy_doc if s["start_char"] <= t.idx < s["end_char"]]

        # Collect active non-suppressed subject groups in this sentence ordered left-to-right
        active_subj_groups: list[tuple[int, list[spacy.tokens.Token]]] = []
        for tok in sent_toks:
            if tok.pos_ not in ("VERB", "AUX"):
                continue
            v_lemma = tok.lemma_.lower()
            if v_lemma in _REQUIREMENT_DESIRE_VERBS or v_lemma in _SOFTWARE_CREATION_VERBS or v_lemma in _PERMISSION_MODAL_VERBS:
                continue
            direct_subjs = [c for c in tok.children if c.dep_ in ("nsubj", "nsubjpass")]
            kept_subjs = [st for st in direct_subjs if _eid_for_tok(st) is not None]
            if kept_subjs:
                expanded: list[spacy.tokens.Token] = []
                for st in kept_subjs:
                    expanded.append(st)
                    expanded.extend(st.conjuncts)
                active_subj_groups.append((tok.i, expanded))

        for tok in sent_toks:
            # Handle spaCy parsing coordinated "place orders" as NOUN compound + conj(books)
            if tok.lemma_.lower() in _TRANSACTIONAL_ACTION_VERBS and tok.dep_ == "compound" and tok.head.dep_ == "conj":
                obj_tok = tok.head
                o_eid = _eid_for_tok(obj_tok)
                o_ev = _ev_for_eid_in_sent(o_eid, si) if o_eid else None
                if o_eid and o_ev:
                    prior = [grp for v_idx, grp in active_subj_groups if v_idx < tok.i]
                    if prior:
                        for st in prior[-1]:
                            s_eid = _eid_for_tok(st)
                            s_ev = _ev_for_eid_in_sent(s_eid, si) if s_eid else None
                            if s_eid and s_ev:
                                _add_recovered_pair(s_eid, o_eid, tok, s, s_ev, o_ev)
                continue

            if tok.pos_ not in ("VERB", "AUX"):
                continue
            # Collect direct objects, or intransitive prepositional complements ("departs from an airport")
            obj_specs: list[tuple[spacy.tokens.Token, str]] = [
                (c, "") for c in tok.children if c.dep_ in ("dobj", "attr")
            ]
            if not obj_specs:
                for prep_c in tok.children:
                    if prep_c.dep_ == "prep":
                        for pobj in prep_c.children:
                            if pobj.dep_ == "pobj":
                                obj_specs.append((pobj, prep_c.text))
            if not obj_specs:
                continue

            # Resolve subject(s) governing this verb (walk up through conj chains, or inherit
            # the preceding active domain subject inside the same subordinate/permission clause)
            root_v = tok
            seen_v = {root_v.i}
            subjs = [c for c in root_v.children if c.dep_ in ("nsubj", "nsubjpass")]
            while (
                (not subjs or all(_eid_for_tok(st) is None for st in subjs))
                and root_v.dep_ == "conj"
                and root_v.head.pos_ in ("VERB", "AUX")
                and root_v.head.i not in seen_v
            ):
                root_v = root_v.head
                seen_v.add(root_v.i)
                subjs = [c for c in root_v.children if c.dep_ in ("nsubj", "nsubjpass")]

            kept_subjs = [st for st in subjs if _eid_for_tok(st) is not None]
            if not kept_subjs and tok.dep_ == "conj":
                prior = [grp for v_idx, grp in active_subj_groups if v_idx < tok.i]
                if prior:
                    all_subjs = prior[-1]
                else:
                    continue
            else:
                if not kept_subjs:
                    continue
                all_subjs = []
                for st in kept_subjs:
                    # Never bridge a direct nsubj separated from this verb by a coordinated clause break
                    # when the verb already sits after a comma coordinator (e.g., "budgets, and another manager approves vacations").
                    if st.idx < tok.idx:
                        between_st = raw_text[st.idx + len(st.text) : tok.idx]
                        if ";" in between_st or re.search(r",\s*(?:and|or|but|while|whereas)\b", between_st, re.I):
                            continue
                    all_subjs.append(st)
                    all_subjs.extend(st.conjuncts)

            for st in all_subjs:
                s_eid = _eid_for_tok(st)
                if s_eid is None:
                    continue
                s_ev = _ev_for_eid_in_sent(s_eid, si)
                if s_ev is None:
                    continue
                for ot, prep_txt in obj_specs:
                    for cand_ot in [ot, *ot.conjuncts]:
                        # Do not bridge across "place orders" compound nouns as bare conj of sibling dobj
                        if cand_ot != ot and any(
                            c.dep_ == "compound" and c.lemma_.lower() in _TRANSACTIONAL_ACTION_VERBS
                            for c in cand_ot.lefts
                        ):
                            continue
                        o_eid = _eid_for_tok(cand_ot)
                        if o_eid is None:
                            continue
                        o_ev = _ev_for_eid_in_sent(o_eid, si)
                        if o_ev is None:
                            continue
                        _add_recovered_pair(s_eid, o_eid, tok, s, s_ev, o_ev, prep_text=prep_txt)

    return filtered


# Probability-gated general NER post-processing thresholds (validated on Bench-Gen v1 + P3A.2)
R1_MIN_ENTITY_PROB = 0.20
R1_MAX_ATTR_PROB = 0.80
R2B_MIN_B_ENTITY_PROB = 0.30
R3_MIN_ATTR_PROB = 0.25


def apply_probability_gated_ner_rules(
    words: list[dict],
    spacy_doc: spacy.tokens.Doc,
    *,
    enable_r1: bool = True,
    enable_r2b: bool = True,
    enable_r3: bool = True,
) -> list[dict]:
    """Apply independently toggleable, probability-gated general NER rules (R1, R2b, R3).

    Operates on word-level NER predictions (identical for PyTorch and ONNX).
    Preserves `raw_label`, `raw_prob`, and full `label_probs` on every word dict
    for diagnostics and returns a list of applied rule records.
    """
    diagnostics: list[dict] = []
    if not words or not (enable_r1 or enable_r2b or enable_r3):
        return diagnostics

    def _spacy_tok_at(start_char: int) -> spacy.tokens.Token | None:
        for t in spacy_doc:
            if t.idx == start_char or (t.idx <= start_char < t.idx + len(t.text)):
                return t
        return None

    def _prob_components(w: dict) -> tuple[float, float, float, float, float, float]:
        lp = w.get("label_probs") or {}
        p_o = float(lp.get("O", 0.0))
        p_b_ent = float(lp.get("B-ENTITY", 0.0))
        p_i_ent = float(lp.get("I-ENTITY", 0.0))
        p_b_attr = float(lp.get("B-ATTR", 0.0))
        p_i_attr = float(lp.get("I-ATTR", 0.0))
        return p_o, p_b_ent, p_b_ent + p_i_ent, p_b_attr, p_b_attr + p_i_attr, p_i_ent

    def _record(w: dict, rule_name: str, new_label: str, new_prob: float) -> None:
        raw_lbl = w.get("raw_label", w["label"])
        w["label"] = new_label
        w["prob"] = new_prob
        w["ner_rule_applied"] = rule_name
        diagnostics.append(
            {
                "rule": rule_name,
                "text": w.get("text", spacy_doc.text[w["start_char"] : w["end_char"]]),
                "start_char": w["start_char"],
                "end_char": w["end_char"],
                "raw_label": raw_lbl,
                "new_label": new_label,
                "raw_prob": round(float(w.get("raw_prob", w["prob"])), 6),
                "new_prob": round(float(new_prob), 6),
                "label_probs": dict(w.get("label_probs") or {}),
            }
        )

    # R2b: BIO-split ENTITY rescue for active nsubj of a verb taking an ENTITY object
    if enable_r2b:
        ent_tok_indices: set[int] = set()
        for w in words:
            if str(w["label"]).endswith("-ENTITY"):
                t = _spacy_tok_at(w["start_char"])
                if t is not None:
                    ent_tok_indices.add(t.i)

        for w in words:
            if w["label"] != "O":
                continue
            p_o, p_b_ent, p_ent, _, _, _ = _prob_components(w)
            if not (p_ent > p_o and p_b_ent >= R2B_MIN_B_ENTITY_PROB):
                continue
            tok = _spacy_tok_at(w["start_char"])
            if tok is None or tok.pos_ not in ("NOUN", "PROPN"):
                continue
            if tok.lemma_.lower() in _META_SOFTWARE_HEADS:
                continue
            if tok.dep_ == "nsubj" and tok.head.pos_ == "VERB":
                verb = tok.head
                has_ent_obj = any(
                    c.i in ent_tok_indices or any(cj.i in ent_tok_indices for cj in c.conjuncts)
                    for c in verb.children
                    if c.dep_ in ("dobj", "pobj", "attr")
                )
                if has_ent_obj:
                    _record(w, "R2B_BIO_SPLIT_SUBJECT", "B-ENTITY", p_ent)

    # R1: Uncertain coordinated bare plural NNS objects of lemma "have"
    if enable_r1:
        for w in words:
            if w["label"] != "B-ATTR":
                continue
            _, _, p_ent, p_b_attr, _, _ = _prob_components(w)
            if not (p_ent >= R1_MIN_ENTITY_PROB and p_b_attr < R1_MAX_ATTR_PROB):
                continue
            tok = _spacy_tok_at(w["start_char"])
            if tok is None or tok.tag_ != "NNS":
                continue
            is_have_obj = (tok.dep_ == "dobj" and tok.head.lemma_.lower() == "have") or (
                tok.dep_ == "conj"
                and tok.head.dep_ == "dobj"
                and tok.head.head.lemma_.lower() == "have"
                and tok.head.tag_ == "NNS"
            )
            has_plural_coord = (
                (tok.dep_ == "dobj" and any(c.tag_ == "NNS" for c in tok.conjuncts))
                or (tok.dep_ == "conj" and tok.head.tag_ == "NNS")
            )
            has_det = any(c.dep_ == "det" for c in tok.children)
            if is_have_obj and has_plural_coord and not has_det:
                _record(w, "R1_COORDINATED_PLURAL_HAVE", "B-ENTITY", p_ent)

    # R3: Possessive-pronoun singular NN direct object of an ENTITY subject
    if enable_r3:
        ent_tok_indices = set()
        for w in words:
            if str(w["label"]).endswith("-ENTITY"):
                t = _spacy_tok_at(w["start_char"])
                if t is not None:
                    ent_tok_indices.add(t.i)

        for w in words:
            if w["label"] != "O":
                continue
            _, _, p_ent, _, p_attr, _ = _prob_components(w)
            if not (p_attr >= R3_MIN_ATTR_PROB and p_attr > p_ent):
                continue
            tok = _spacy_tok_at(w["start_char"])
            if tok is None or tok.tag_ != "NN":
                continue
            has_poss = any(c.dep_ == "poss" and c.pos_ == "PRON" for c in tok.children)
            if not has_poss or tok.dep_ != "dobj" or tok.head.pos_ != "VERB":
                continue
            verb = tok.head
            subj_is_ent = any(
                c.i in ent_tok_indices for c in verb.children if c.dep_ == "nsubj"
            )
            if subj_is_ent:
                _record(w, "R3_POSSESSIVE_ATTR", "B-ATTR", p_attr)

    return diagnostics
