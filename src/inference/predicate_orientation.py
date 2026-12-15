"""Syntax-driven relationship predicate extraction oriented from source to target.

The previous implementation sliced the raw characters between the two entity
mentions in textual order. That produced labels that (a) read backwards when the
relationship's source entity appeared *after* the target in the chosen clause,
(b) dragged in cardinality words ("many", "exactly one", "at most"), and (c)
returned clause fragments (", where each barrel").

This module instead analyses the spaCy dependency parse:

1. Locate the verb that links the two entity mentions (handling conjoined verbs
   with a shared subject, relative clauses and reduced participial clauses).
2. Determine which entity is the grammatical subject (active or passive).
3. Build a compact verb phrase from the subject's perspective using only the
   verb, its particles, passive auxiliary and the prepositions / non-entity
   nouns on the dependency path to the other entity. Determiners, numerals,
   quantifiers, adverbs and modal auxiliaries are excluded, so cardinality words
   never enter the label.
4. Render the label from source to target. When the source is the grammatical
   subject the phrase is used directly; otherwise a general morphological
   inversion is applied (passive <-> active for agent / direct-object
   relations). Relations that cannot be grammatically inverted (prepositional
   objects such as "belongs to", "is installed in") fall back to the neutral
   ERD inverse label "has" and are marked as not directly grounded, so
   reconciliation can prefer a directly grounded mention when one exists.

No domain vocabulary is used. The only lexical tables are closed-class English
grammar (quantifiers, relative pronouns) and irregular past participles needed
for general passive formation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import spacy

from src.inference.spacy_utils import (
    span_head_token as _span_head,
    span_tokens as _span_tokens,
)

_SUBJ_DEPS = {"nsubj", "csubj"}
_PASS_SUBJ_DEPS = {"nsubjpass", "csubjpass"}
_REL_PRONOUNS = {"who", "whom", "which", "that", "whose"}

# Closed-class quantity nouns that may appear on a dependency path
# ("bakes lots of pastries", "manages a number of clubs").
_QUANTITY_NOUNS = {
    "lot", "lots", "number", "numbers", "plenty", "dozen", "dozens", "couple",
    "handful", "variety", "range", "set", "group", "majority", "minimum",
    "maximum", "total", "multitude", "series", "collection", "array",
}

# Closed-class cardinality / quantifier / connective words removed from the
# raw-text fallback label.
_FALLBACK_DROP = {
    "a", "an", "the", "each", "every", "any", "all", "both", "many", "multiple",
    "several", "numerous", "various", "some", "few", "one", "single", "only",
    "exactly", "most", "least", "just", "lots", "lot", "of", "more", "than",
    "no", "zero", "optionally", "exclusively", "also", "who", "which", "that",
    "where", "while", "whereas", "and", "or", "but", "can", "may", "must",
    "might", "could", "should", "will", "would", "shall", "up", "to",
}
_NUMERIC_RE = re.compile(r"^\d+$")

# Irregular past participles (general English morphology, used for passive
# inversion only). Mirrors the irregular forms already normalised by
# schema_generator._PREDICATE_SYNONYMS so P1.1 clustering stays consistent.
_IRREGULAR_PARTICIPLES = {
    "draw": "drawn", "write": "written", "build": "built", "make": "made",
    "sell": "sold", "hold": "held", "take": "taken", "give": "given",
    "send": "sent", "keep": "kept", "lead": "led", "teach": "taught",
    "pay": "paid", "buy": "bought", "bring": "brought", "find": "found",
    "get": "gotten", "know": "known", "see": "seen", "run": "run",
    "own": "owned", "drive": "driven", "ride": "ridden", "choose": "chosen",
    "speak": "spoken", "break": "broken", "steal": "stolen", "wear": "worn",
    "tell": "told", "feed": "fed", "read": "read", "put": "put", "set": "set",
    "cut": "cut", "lend": "lent", "spend": "spent", "win": "won",
    "grow": "grown", "throw": "thrown", "show": "shown", "fly": "flown",
    "begin": "begun", "sing": "sung", "eat": "eaten", "do": "done",
    "have": "had", "think": "thought", "seek": "sought", "fight": "fought",
    "catch": "caught", "hang": "hung", "dig": "dug", "lose": "lost",
    "meet": "met", "sit": "sat", "stand": "stood", "understand": "understood",
    "oversee": "overseen", "undertake": "undertaken", "withdraw": "withdrawn",
}

GENERIC_INVERSE_LABEL = "has"

# Light possession / assignment verbs where a pre-nominal role modifier on the
# direct object (e.g., "has one principal musician", "has a lead engineer",
# "has a billing address") carries the actual distinguishing relationship role.
_LIGHT_ROLE_VERBS: frozenset[str] = frozenset(
    {
        "have",
        "include",
        "contain",
        "feature",
        "hold",
        "designate",
        "appoint",
        "assign",
        "name",
    }
)

# Closed-class relational role qualifiers (organizational, hierarchy, or
# functional role modifiers). Descriptive domain adjectives ("academic",
# "custom", "active", "new") are intentionally excluded.
_ROLE_MODIFIERS: frozenset[str] = frozenset(
    {
        "principal",
        "lead",
        "leading",
        "chief",
        "head",
        "primary",
        "secondary",
        "main",
        "senior",
        "junior",
        "assistant",
        "associate",
        "deputy",
        "acting",
        "interim",
        "managing",
        "executive",
        "backup",
        "alternate",
        "supervising",
        "designated",
        "assigned",
        "dedicated",
        "owning",
        "sponsoring",
        "mentoring",
        "advising",
        "coordinating",
        "default",
        "fallback",
        "preferred",
        "favorite",
        "billing",
        "shipping",
        "emergency",
        "parent",
        "child",
    }
)


@dataclass(frozen=True)
class OrientedPredicate:
    """Predicate labels for a (source, target) relationship.

    ``forward`` reads source -> target, ``inverse`` reads target -> source.
    ``orientation`` is ``"direct"`` when ``forward`` is grounded directly in the
    text (source is the grammatical subject), ``"inverted"`` when ``forward``
    was derived by grammatical inversion (``inverse`` is then the grounded
    form), and ``"fallback"`` when no dependency analysis was possible.
    """

    forward: str
    inverse: str
    orientation: str

    @property
    def forward_is_grounded(self) -> bool:
        return self.orientation == "direct"


# ---------------------------------------------------------------------------
# Morphology helpers (general English rules)
# ---------------------------------------------------------------------------


def third_person_singular(lemma: str) -> str:
    l = lemma.lower()
    if l == "be":
        return "is"
    if l == "have":
        return "has"
    if l in ("do", "go"):
        return l + "es"
    if re.search(r"(s|sh|ch|x|z)$", l):
        return l + "es"
    if re.search(r"[^aeiou]y$", l):
        return l[:-1] + "ies"
    return l + "s"


def past_participle(lemma: str) -> str:
    l = lemma.lower()
    if l in _IRREGULAR_PARTICIPLES:
        return _IRREGULAR_PARTICIPLES[l]
    if l.endswith("e"):
        return l + "d"
    if re.search(r"[^aeiou]y$", l):
        return l[:-1] + "ied"
    # Single-syllable consonant-vowel-consonant verbs double the final consonant
    if re.fullmatch(r"[^aeiou]*[aeiou][bdgklmnprt]", l):
        return l + l[-1] + "ed"
    return l + "ed"


# ---------------------------------------------------------------------------
# Dependency helpers
# ---------------------------------------------------------------------------


def _chain(tok: spacy.tokens.Token) -> list[spacy.tokens.Token]:
    out = [tok]
    while out[-1].head.i != out[-1].i:
        out.append(out[-1].head)
    return out


_NOMINAL_DEPS = {
    "dobj", "pobj", "nsubj", "nsubjpass", "attr", "appos", "compound",
    "amod", "dative", "npadvmod", "poss",
}


def _is_verb(tok: spacy.tokens.Token) -> bool:
    """Clause-heading verb (ignores tokens mis-tagged VERB in nominal positions)."""
    return tok.pos_ in ("VERB", "AUX") and tok.dep_ not in _NOMINAL_DEPS


def _has_own_subject(verb: spacy.tokens.Token) -> bool:
    return any(c.dep_ in _SUBJ_DEPS | _PASS_SUBJ_DEPS for c in verb.children)


def _is_passive(verb: spacy.tokens.Token) -> bool:
    if any(c.dep_ in ("auxpass",) or c.dep_ in _PASS_SUBJ_DEPS for c in verb.children):
        return True
    # Reduced participial clause ("a barrel identified by ...")
    return verb.dep_ == "acl" and verb.tag_ == "VBN"


def _child_on_chain(chain: list[spacy.tokens.Token], anchor: spacy.tokens.Token) -> spacy.tokens.Token | None:
    for idx, t in enumerate(chain):
        if t.i == anchor.i:
            return chain[idx - 1] if idx > 0 else None
    return None


def _role(dep: str) -> str:
    if dep in _SUBJ_DEPS or dep in _PASS_SUBJ_DEPS:
        return "subj"
    if dep == "agent":
        return "agent"
    if dep == "dobj":
        return "dobj"
    return "obl"


def _first_verb(chain: list[spacy.tokens.Token], stop: spacy.tokens.Token) -> spacy.tokens.Token | None:
    for t in chain[1:]:
        if _is_verb(t):
            return t
        if t.i == stop.i:
            break
    return None


# ---------------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------------


@dataclass
class _Analysis:
    verb: spacy.tokens.Token | None  # None for noun-preposition chains
    subj_is_source: bool
    obj_role: str  # role of the non-subject entity w.r.t. verb
    path: list[spacy.tokens.Token]  # tokens between verb and object head
    passive: bool


def _analyse(
    src_head: spacy.tokens.Token,
    tgt_head: spacy.tokens.Token,
    excluded: set[int],
) -> _Analysis | None:
    chain_s = _chain(src_head)
    chain_t = _chain(tgt_head)
    ids_t = {t.i for t in chain_t}
    lca = next((t for t in chain_s if t.i in ids_t), None)
    if lca is None:
        return None

    def _path_between(obj_chain: list[spacy.tokens.Token], verb: spacy.tokens.Token) -> list[spacy.tokens.Token]:
        # Object head first, then every token strictly between it and the verb
        out: list[spacy.tokens.Token] = []
        for t in obj_chain:
            if t.i == verb.i:
                break
            out.append(t)
        return out

    # Case B/C: one entity governs the other (relative clause, participle, noun chain)
    if lca.i in (src_head.i, tgt_head.i):
        gov_is_source = lca.i == src_head.i
        dep_chain = chain_t if gov_is_source else chain_s
        verb = None
        for t in dep_chain[1:]:
            if t.i == lca.i:
                break
            if _is_verb(t):
                verb = t
                break
        if verb is None:
            # Noun-preposition chain ("principal of ensemble"): governor reads first
            path = _path_between(dep_chain, lca)
            if not any(t.pos_ == "ADP" for t in path):
                return None
            return _Analysis(None, gov_is_source, "obl", path, False)
        if verb.dep_ not in ("relcl", "acl"):
            return None
        child = _child_on_chain(dep_chain, verb)
        dep_role = _role(child.dep_) if child is not None else "obl"
        rel_pron = next(
            (c for c in verb.children if c.lower_ in _REL_PRONOUNS or c.tag_ in ("WDT", "WP")),
            None,
        )
        if verb.dep_ == "relcl":
            gov_role = _role(rel_pron.dep_) if rel_pron is not None else "dobj"
        else:  # acl: participle modifies governor noun
            gov_role = "subj" if verb.tag_ in ("VBN", "VBG") else "obl"
        if gov_role == "subj" and dep_role != "subj":
            path = _path_between(dep_chain, verb)
            return _Analysis(verb, gov_is_source, _refine_obj_role(dep_role, path, excluded), path, _is_passive(verb))
        if dep_role == "subj" and gov_role != "subj":
            return _Analysis(verb, not gov_is_source, gov_role, [], _is_passive(verb))
        return None

    # Case A: both entities hang below a common ancestor
    if not _is_verb(lca):
        return None
    v_s = _first_verb(chain_s, lca) or lca
    v_t = _first_verb(chain_t, lca) or lca

    def _entity_role(chain: list[spacy.tokens.Token], verb: spacy.tokens.Token) -> str:
        child = _child_on_chain(chain, verb)
        return _role(child.dep_) if child is not None else "obl"

    if v_s.i == v_t.i:
        verb = v_s
        r_s = _entity_role(chain_s, verb)
        r_t = _entity_role(chain_t, verb)
    else:
        # One entity is the subject of the higher verb, the other depends on a
        # conjoined / complement verb that shares (inherits) that subject.
        if v_s.i == lca.i and v_t.i != lca.i:
            nested, nested_chain, upper_chain = v_t, chain_t, chain_s
            nested_is_target = True
        elif v_t.i == lca.i and v_s.i != lca.i:
            nested, nested_chain, upper_chain = v_s, chain_s, chain_t
            nested_is_target = False
        else:
            return None
        link = _child_on_chain(nested_chain, lca)
        if link is None or link.dep_ not in ("conj", "xcomp") or _has_own_subject(nested):
            return None
        if _entity_role(upper_chain, lca) != "subj":
            return None
        verb = nested
        nested_role = _entity_role(nested_chain, nested)
        if nested_is_target:
            r_s, r_t = "subj", nested_role
        else:
            r_s, r_t = nested_role, "subj"

    if r_s == "subj" and r_t != "subj":
        obj_chain, subj_is_source, obj_role = chain_t, True, r_t
    elif r_t == "subj" and r_s != "subj":
        obj_chain, subj_is_source, obj_role = chain_s, False, r_s
    else:
        return None
    path = _path_between(obj_chain, verb)
    return _Analysis(verb, subj_is_source, _refine_obj_role(obj_role, path, excluded), path, _is_passive(verb))


def _is_quantifier_prep(t: spacy.tokens.Token) -> bool:
    """True when an ADP/prep token introduces a multi-word quantifier phrase
    ('at most', 'at least', 'up to', 'between 2 and 8') rather than a real
    prepositional predicate."""
    low = t.lower_
    nxt = t.doc[t.i + 1] if t.i + 1 < len(t.doc) else None
    if low == "at" and nxt is not None and nxt.lower_ in ("most", "least"):
        return True
    if low == "up" and nxt is not None and nxt.lower_ == "to":
        return True
    if low == "between" and nxt is not None and (nxt.pos_ == "NUM" or _NUMERIC_RE.match(nxt.text)):
        return True
    return False


def _bare_preceding_prep(t: spacy.tokens.Token, excluded: set[int]) -> spacy.tokens.Token | None:
    """When spaCy attaches a quantifier 'at' ('displayed in at most one gallery')
    as the prep owning the pobj, recover the stranded real preposition ('in')
    immediately before it on the same head."""
    if t.i <= 0:
        return None
    prev = t.doc[t.i - 1]
    if (
        prev.pos_ == "ADP"
        and prev.head.i == t.head.i
        and prev.i not in excluded
        and not _is_quantifier_prep(prev)
        and not any(c.dep_ == "pobj" for c in prev.children)
    ):
        return prev
    return None


def _refine_obj_role(role: str, path: list[spacy.tokens.Token], excluded: set[int]) -> str:
    """Direct object / agent only when the entity itself fills that slot."""
    if role == "dobj" and len(path) > 1:
        return "obl"
    if role == "agent" and len(path) != 2:
        return "obl"
    # "commands at most one yacht": spaCy attaches 'at' as prep under the verb,
    # making the direct object look like an oblique pobj. Treat it as dobj
    # unless a real stranded preposition precedes it ("displayed in at most one").
    if (
        role == "obl"
        and len(path) == 2
        and _is_quantifier_prep(path[1])
        and _bare_preceding_prep(path[1], excluded) is None
    ):
        return "dobj"
    return role


def _is_quantity_noun(t: spacy.tokens.Token) -> bool:
    return t.lower_ in _QUANTITY_NOUNS or t.lemma_.lower() in _QUANTITY_NOUNS


def _path_words(path: list[spacy.tokens.Token], excluded: set[int]) -> list[spacy.tokens.Token]:
    """Keep prepositions and content nouns on the verb->object path.

    Drops quantity nouns together with their linking preposition ("lots of"),
    coordinated sibling nouns ("bonsai trees and [pruning sessions]") and
    anything inside an entity span.
    """
    keep: list[spacy.tokens.Token] = []
    for k, t in enumerate(path):
        if t.i in excluded:
            continue
        below = path[k - 1] if k > 0 else None
        if t.pos_ == "ADP" or t.dep_ in ("prep", "agent"):
            if _is_quantity_noun(t.head):
                continue
            if _is_quantifier_prep(t):
                stranded = _bare_preceding_prep(t, excluded)
                if stranded is not None:
                    keep.append(stranded)
                continue
            keep.append(t)
            continue
        if below is not None and below.dep_ == "conj":
            continue
        nominal = t.pos_ in ("NOUN", "PROPN") or (t.pos_ == "VERB" and t.dep_ in ("dobj", "pobj", "attr"))
        if nominal and not _is_quantity_noun(t):
            keep.append(t)
    return keep


def _extract_object_role_modifier(obj_head: spacy.tokens.Token) -> spacy.tokens.Token | None:
    """Return a meaningful pre-nominal role modifier on ``obj_head``, if present."""
    for child in sorted(obj_head.lefts, key=lambda t: t.i):
        if child.dep_ not in ("amod", "compound"):
            continue
        low = child.lower_
        lem = child.lemma_.lower()
        if low == obj_head.lower_:
            continue
        if low in _ROLE_MODIFIERS or lem in _ROLE_MODIFIERS:
            return child
    return None


def _verb_phrase(an: _Analysis, excluded: set[int]) -> tuple[str, str]:
    """Return (subject-perspective phrase, inverse phrase or '')."""
    path_toks = _path_words(an.path, excluded)
    if an.verb is None:
        words = [t.lower_ for t in sorted(path_toks, key=lambda t: t.i)]
        return " ".join(words), ""

    v = an.verb
    neg = any(c.dep_ == "neg" for c in v.children)
    prts = [c for c in v.children if c.dep_ == "prt"]
    extra: list[spacy.tokens.Token] = []
    # "holds wine from <vintage>": prepositional object attached to the verb
    # alongside a non-entity direct object -> keep the object noun.
    if an.path and an.path[-1].pos_ == "ADP" and an.path[-1].head.i == v.i:
        extra = [
            c
            for c in v.children
            if c.dep_ == "dobj" and c.i not in excluded and c.i < an.path[-1].i and not _is_quantity_noun(c)
        ]
        # "acts as lead for <project>": sibling role phrase `as <role_noun>` on the verb
        path_ids = {t.i for t in path_toks}
        for c in v.children:
            if c.dep_ == "prep" and c.lower_ == "as" and c.i not in path_ids and c.i < an.path[-1].i:
                role_pobjs = [
                    p
                    for p in c.children
                    if p.dep_ == "pobj" and p.i not in excluded and p.pos_ in ("NOUN", "PROPN")
                ]
                if role_pobjs:
                    extra.extend([c, role_pobjs[0]])

    role_mod: spacy.tokens.Token | None = None
    if (
        not an.passive
        and an.obj_role == "dobj"
        and v.lemma_.lower() in _LIGHT_ROLE_VERBS
        and an.path
    ):
        role_mod = _extract_object_role_modifier(an.path[0])

    tail = sorted([*prts, *extra, *path_toks], key=lambda t: t.i)
    tail_words = [t.lower_ for t in tail]
    if role_mod is not None and role_mod.lower_ not in tail_words:
        tail_words.append(role_mod.lower_)

    if an.passive:
        head_words = ["is", "not", v.lower_] if neg else ["is", v.lower_]
    elif v.tag_ == "VBZ" or v.tag_ == "VBD":
        head_words = ["does", "not", v.lemma_.lower()] if neg else [v.lower_]
    else:
        head_words = ["does", "not", v.lemma_.lower()] if neg else [third_person_singular(v.lemma_)]
    subj_phrase = " ".join(head_words + tail_words)

    inverse = ""
    if not neg:
        prt_words = [t.lower_ for t in sorted(prts, key=lambda t: t.i)]
        if an.passive and an.obj_role == "agent":
            non_agent = [t.lower_ for t in tail if t.dep_ != "agent" and t not in prts]
            inverse = " ".join([third_person_singular(v.lemma_), *prt_words, *non_agent])
        elif not an.passive and an.obj_role == "dobj":
            if role_mod is not None:
                inverse = f"is {role_mod.lower_} of"
            else:
                inverse = " ".join(["is", past_participle(v.lemma_), *prt_words, "by"])
    return subj_phrase.strip(), inverse.strip()


def clean_fallback_predicate(between_text: str) -> str:
    """Clean a raw between-mentions slice: drop punctuation, quantifiers and connectives."""
    words = re.findall(r"[A-Za-z0-9']+", between_text or "")
    kept = [w.lower() for w in words if w.lower() not in _FALLBACK_DROP and not _NUMERIC_RE.match(w)]
    return " ".join(kept[:4])


_ORIENTATION_RANK = {"direct": 0, "inverted": 1, "fallback": 2}


def choose_oriented_predicate(
    doc: spacy.tokens.Doc,
    raw_text: str,
    *,
    source_entity_id: str,
    span_candidates: list[tuple[dict, dict, float]],
) -> OrientedPredicate:
    """Pick the best grounded predicate across candidate mention pairs.

    Each candidate is a (span_a, span_b, confidence) tuple in any textual order;
    spans carry ``entity_id`` so they are re-oriented to source -> target here.
    Preference: a mention where the source is the grammatical subject
    ("direct"), then a grammatically inverted mention, then the raw fallback;
    ties are broken by model confidence.
    """
    best: tuple[int, float, OrientedPredicate] | None = None
    for span_a, span_b, conf in span_candidates:
        if span_a is None or span_b is None:
            continue
        if span_a.get("entity_id") == source_entity_id:
            src, tgt = span_a, span_b
        elif span_b.get("entity_id") == source_entity_id:
            src, tgt = span_b, span_a
        else:
            src, tgt = span_a, span_b
        pred = extract_oriented_predicate(doc, raw_text, src, tgt)
        key = (_ORIENTATION_RANK[pred.orientation], -float(conf or 0.0))
        if best is None or key < best[:2]:
            best = (*key, pred)
    if best is None:
        return OrientedPredicate("relates to", "relates to", "fallback")
    return best[2]


def extract_oriented_predicate(
    doc: spacy.tokens.Doc,
    raw_text: str,
    source_span: dict,
    target_span: dict,
) -> OrientedPredicate:
    """Return predicate labels for source -> target grounded in the dependency parse."""
    src_head = _span_head(source_span, doc)
    tgt_head = _span_head(target_span, doc)
    excluded = {t.i for t in _span_tokens(source_span, doc)} | {t.i for t in _span_tokens(target_span, doc)}

    if src_head is not None and tgt_head is not None and src_head.i != tgt_head.i:
        an = _analyse(src_head, tgt_head, excluded)
        if an is not None:
            subj_phrase, inv_phrase = _verb_phrase(an, excluded)
            if subj_phrase:
                if an.subj_is_source:
                    return OrientedPredicate(subj_phrase, inv_phrase or GENERIC_INVERSE_LABEL, "direct")
                return OrientedPredicate(inv_phrase or GENERIC_INVERSE_LABEL, subj_phrase, "inverted")

    # Fallback: raw slice between mentions, only usable when source precedes target
    if source_span["end_char"] <= target_span["start_char"]:
        cleaned = clean_fallback_predicate(raw_text[source_span["end_char"] : target_span["start_char"]])
        return OrientedPredicate(cleaned or "relates to", "relates to", "fallback")
    cleaned = clean_fallback_predicate(raw_text[target_span["end_char"] : source_span["start_char"]])
    return OrientedPredicate("relates to", cleaned or "relates to", "fallback")
