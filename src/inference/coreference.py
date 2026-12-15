"""Lightweight, high-precision cross-sentence coreference resolution (P1.4).

Resolves simple, unambiguous third-person pronominal references across adjacent
sentences (`it`, `they`, `them`, `each of them`, `each one`, `its`, `their`)
using grammatical number agreement, non-reflexive clause binding (Condition B),
and animate/inanimate compatibility for neuter `it`/`its`.

Design principles:
- Never extract pronouns as database entities.
- Never guess when multiple antecedents remain plausible (preserve ambiguity).
- Only resolve across immediately adjacent sentences (`si - 1 -> si`) so
  intervening unrelated sentences break reference chains cleanly.
- Preserve exact original character spans and text on the canonical entity's
  `evidence` list for full traceability.
- Possessive determiners (`its`, `their`) participate in attribute ownership
  only and never trigger Model 2 relationship pair generation.
"""

from __future__ import annotations

from dataclasses import dataclass

import spacy

from src.inference.spacy_utils import span_head_token as _span_head_token

_BARE_PRONOUN_TEXTS: frozenset[str] = frozenset(
    {
        "it",
        "its",
        "itself",
        "they",
        "them",
        "their",
        "theirs",
        "themselves",
        "he",
        "him",
        "his",
        "himself",
        "she",
        "her",
        "hers",
        "herself",
        "we",
        "us",
        "our",
        "ours",
        "you",
        "your",
        "yours",
        "this",
        "that",
        "these",
        "those",
        "who",
        "whom",
        "whose",
        "which",
        "each",
        "each one",
        "every one",
        "each of them",
        "all of them",
        "both of them",
        "any of them",
        "none of them",
        "some of them",
        "many of them",
        "several of them",
    }
)

_PARTITIVE_QUANTIFIERS: frozenset[str] = frozenset(
    {"each", "every", "all", "both", "any", "none", "some", "many", "several"}
)

_EACH_ONE_DETS: frozenset[str] = frozenset(
    {"each", "every", "any", "either", "neither", "another", "this", "that"}
)

_PLURAL_QUANTIFIERS: frozenset[str] = frozenset(
    {"multiple", "several", "many", "numerous", "various", "few", "both", "all", "lots"}
)

# Common human/animate role head nouns used strictly as a negative filter for
# neuter "it"/"its" when multiple singular candidates remain in the previous
# sentence. Any noun outside this set is treated as potentially inanimate, so
# two inanimate entities remain ambiguous rather than guessed.
_HUMAN_ROLE_HEADS: frozenset[str] = frozenset(
    {
        "actor",
        "administrator",
        "advisor",
        "agent",
        "alumnus",
        "analyst",
        "architect",
        "artist",
        "astronomer",
        "athlete",
        "attorney",
        "author",
        "baker",
        "beekeeper",
        "binder",
        "botanist",
        "brewer",
        "broker",
        "buyer",
        "captain",
        "chef",
        "child",
        "clerk",
        "client",
        "coach",
        "collector",
        "conductor",
        "consultant",
        "contractor",
        "coordinator",
        "cultivator",
        "curator",
        "customer",
        "designer",
        "developer",
        "director",
        "dispatcher",
        "diver",
        "doctor",
        "driver",
        "editor",
        "employee",
        "engineer",
        "examiner",
        "gardener",
        "glassblower",
        "grower",
        "guest",
        "guide",
        "host",
        "illustrator",
        "instructor",
        "intern",
        "judge",
        "lawyer",
        "librarian",
        "man",
        "manager",
        "member",
        "mentor",
        "musician",
        "nurse",
        "officer",
        "operator",
        "owner",
        "parent",
        "passenger",
        "patient",
        "patron",
        "person",
        "pharmacist",
        "philatelist",
        "pilot",
        "planner",
        "player",
        "potter",
        "printmaker",
        "professor",
        "ranger",
        "reader",
        "researcher",
        "roaster",
        "sailor",
        "scientist",
        "seller",
        "singer",
        "skipper",
        "specialist",
        "speleologist",
        "staff",
        "student",
        "supervisor",
        "surveyor",
        "teacher",
        "technician",
        "tenant",
        "trainer",
        "user",
        "visitor",
        "watchmaker",
        "weaver",
        "woman",
        "worker",
        "writer",
    }
)


@dataclass(frozen=True)
class CoreferenceMention:
    """A high-confidence resolved pronominal mention linked to a canonical entity."""

    entity_id: str
    text: str
    start_char: int
    end_char: int
    sentence_index: int
    role: str  # "nominal" or "possessive"
    expression: str  # e.g. "each of them", "each one", "they", "it", "its", "their"
    antecedent_text: str


@dataclass
class _CandidateAntecedent:
    entity_id: str
    canonical_hint: str
    sample_text: str
    is_singular: bool
    is_plural: bool
    is_human: bool
    has_distributive_det: bool = False
    is_coordinated_group: bool = False


def is_pronominal_entity_span(span: dict, spacy_doc: spacy.tokens.Doc) -> bool:
    """Return True if an NER ENTITY span is a standalone pronoun or pronominal
    anaphor (e.g. 'it', 'them', 'they', 'each one', or 'one' in 'Each one')
    that must never become a database table."""
    if span.get("type") != "ENTITY":
        return False
    low = " ".join((span.get("text") or "").strip().lower().split())
    if not low:
        return False
    if low in _BARE_PRONOUN_TEXTS:
        return True

    toks = [t for t in spacy_doc if span["start_char"] <= t.idx < span["end_char"]]
    if not toks:
        return False

    # Reject pure pronoun / determiner spans
    if all(t.pos_ in ("PRON", "DET") for t in toks):
        return True

    # Handle "one" in "Each one ..." where spaCy may tag "one" as NOUN or NUM
    if low == "one" and len(toks) == 1:
        tok = toks[0]
        if tok.pos_ in ("PRON", "NUM"):
            return True
        if tok.i > 0 and spacy_doc[tok.i - 1].lower_ in _EACH_ONE_DETS:
            return True

    return False


def _mention_is_plural(head: spacy.tokens.Token | None) -> bool:
    if head is None:
        return False
    if head.tag_ in ("NNS", "NNPS"):
        return True
    for child in head.children:
        if child.lower_ in _PLURAL_QUANTIFIERS:
            return True
        if child.dep_ == "nummod" and child.text.isdigit() and int(child.text) > 1:
            return True
    return False


def _governing_clause_verb(tok: spacy.tokens.Token) -> spacy.tokens.Token | None:
    cur = tok
    seen = {cur.i}
    while cur.head.i != cur.i and cur.head.i not in seen:
        cur = cur.head
        seen.add(cur.i)
        if cur.pos_ in ("VERB", "AUX") and cur.dep_ not in ("aux", "auxpass"):
            return cur
    return None


def _is_pleonastic_it(tok: spacy.tokens.Token) -> bool:
    """Detect expletive/pleonastic 'it' ('It is required that...', 'It takes...')."""
    if tok.dep_ == "expl":
        return True
    head = tok.head
    if head.lemma_.lower() == "be":
        for child in head.children:
            if child.dep_ in ("ccomp", "xcomp", "csubj"):
                return True
            if child.dep_ == "acomp":
                for sub in child.subtree:
                    if sub.dep_ in ("mark", "aux") and sub.lower_ in ("to", "that"):
                        return True
    return False


def _is_human_role(canonical_hint: str) -> bool:
    head = (canonical_hint or "").split("_")[-1].lower()
    return head in _HUMAN_ROLE_HEADS


def _extract_sentence_anaphors(sent: dict, spacy_doc: spacy.tokens.Doc) -> list[dict]:
    """Find third-person pronominal anaphors in a sentence."""
    sent_toks = [
        t for t in spacy_doc if sent["start_char"] <= t.idx < sent["end_char"]
    ]
    if not sent_toks:
        return []

    anaphors: list[dict] = []
    consumed: set[int] = set()

    for idx, tok in enumerate(sent_toks):
        if tok.i in consumed:
            continue
        low = tok.lower_

        # 1. Quantified partitive: "each of them", "all of them", etc.
        if (
            low in _PARTITIVE_QUANTIFIERS
            and idx + 2 < len(sent_toks)
            and sent_toks[idx + 1].lower_ == "of"
            and sent_toks[idx + 2].lower_ == "them"
        ):
            them_tok = sent_toks[idx + 2]
            consumed.update({tok.i, sent_toks[idx + 1].i, them_tok.i})
            anaphors.append(
                {
                    "anchor_tok": them_tok,
                    "clause_tok": tok,
                    "kind": "partitive_plural",
                    "role": "nominal",
                    "expression": f"{low} of them",
                }
            )
            continue

        # 2. Quantified pronominal: "each one", "every one" (not "each one room")
        if (
            low in ("each", "every")
            and idx + 1 < len(sent_toks)
            and sent_toks[idx + 1].lower_ == "one"
        ):
            one_tok = sent_toks[idx + 1]
            # Exclude numeral modifiers of an explicit following noun ("each one room")
            if one_tok.dep_ != "nummod" and one_tok.head.pos_ not in ("NOUN", "PROPN"):
                consumed.update({tok.i, one_tok.i})
                anaphors.append(
                    {
                        "anchor_tok": one_tok,
                        "clause_tok": one_tok,
                        "kind": "each_one",
                        "role": "nominal",
                        "expression": f"{low} one",
                    }
                )
                continue

        # 3. Personal plural pronouns: "they", "them"
        if low in ("they", "them") and tok.pos_ == "PRON":
            consumed.add(tok.i)
            anaphors.append(
                {
                    "anchor_tok": tok,
                    "clause_tok": tok,
                    "kind": "plural_pron",
                    "role": "nominal",
                    "expression": low,
                }
            )
            continue

        # 4. Personal singular neuter pronoun: "it" (skip expletives)
        if low == "it" and tok.pos_ == "PRON":
            if _is_pleonastic_it(tok):
                consumed.add(tok.i)
                continue
            consumed.add(tok.i)
            anaphors.append(
                {
                    "anchor_tok": tok,
                    "clause_tok": tok,
                    "kind": "singular_neuter",
                    "role": "nominal",
                    "expression": "it",
                }
            )
            continue

        # 5. Possessive determiners: "its", "their" (attribute attachment only)
        if low in ("its", "their") and (tok.tag_ == "PRP$" or tok.dep_ == "poss"):
            consumed.add(tok.i)
            anaphors.append(
                {
                    "anchor_tok": tok,
                    "clause_tok": tok,
                    "kind": "poss_singular_neuter" if low == "its" else "poss_plural",
                    "role": "possessive",
                    "expression": low,
                }
            )

    return anaphors


def _mention_has_distributive_det(head: spacy.tokens.Token | None) -> bool:
    if head is None:
        return False
    return any(
        child.dep_ == "det" and child.lower_ in ("each", "every", "any")
        for child in head.children
    )


def _has_own_subject(verb: spacy.tokens.Token) -> bool:
    return any(
        c.dep_ in ("nsubj", "nsubjpass", "csubj", "csubjpass")
        for c in verb.children
    )


def _verb_is_shared_subj_conj(
    anaphor_verb: spacy.tokens.Token | None,
    ev_verb: spacy.tokens.Token | None,
) -> bool:
    """True when `anaphor_verb` is a coordinated VP conjunct sharing `ev_verb`'s
    subject (e.g. 'Each doctor treats patients and logs their notes')."""
    if anaphor_verb is None or ev_verb is None or anaphor_verb.i == ev_verb.i:
        return False
    cur = anaphor_verb
    seen = {cur.i}
    while cur.dep_ == "conj" and not _has_own_subject(cur) and cur.head.i not in seen:
        cur = cur.head
        seen.add(cur.i)
        if cur.i == ev_verb.i:
            return True
    return False


def _verb_is_prior_coord_clause(
    anaphor_verb: spacy.tokens.Token | None,
    ev_verb: spacy.tokens.Token | None,
) -> bool:
    """True when `anaphor_verb` is a coordinated clause with its own subject
    whose head is `ev_verb` (e.g. 'Each department has a code, and it offers courses')."""
    if anaphor_verb is None or ev_verb is None or anaphor_verb.i == ev_verb.i:
        return False
    if anaphor_verb.dep_ == "conj" and _has_own_subject(anaphor_verb):
        cur = anaphor_verb
        seen = {cur.i}
        while cur.dep_ == "conj" and cur.head.i not in seen:
            cur = cur.head
            seen.add(cur.i)
            if cur.i == ev_verb.i:
                return True
    return False


def _mention_is_subject_of(
    head: spacy.tokens.Token | None,
    verb: spacy.tokens.Token | None,
) -> bool:
    if head is None or verb is None:
        return False
    cur = head
    seen = {cur.i}
    while cur.head.i != cur.i and cur.head.i not in seen:
        if cur.head.i == verb.i:
            return cur.dep_ in ("nsubj", "nsubjpass", "csubj", "csubjpass")
        cur = cur.head
        seen.add(cur.i)
    return False


def _build_candidates_from_mentions(
    mentions_by_ent: dict[str, tuple[dict, list[dict]]],
    spacy_doc: spacy.tokens.Doc,
) -> list[_CandidateAntecedent]:
    out: list[_CandidateAntecedent] = []
    # Identify explicit entity heads linked via coordination ("a patient and a nurse")
    head_by_ent: dict[str, list[spacy.tokens.Token]] = {}
    for eid, (_, evs) in mentions_by_ent.items():
        heads = []
        for ev in evs:
            h = _span_head_token(ev, spacy_doc)
            if h is not None:
                heads.append(h)
        head_by_ent[eid] = heads

    all_head_ids = {h.i for hs in head_by_ent.values() for h in hs}

    for eid, (ent, evs) in mentions_by_ent.items():
        is_plural = False
        is_singular = False
        has_dist_det = False
        is_coord_group = False
        for h in head_by_ent[eid]:
            if _mention_is_plural(h):
                is_plural = True
            else:
                is_singular = True
            if _mention_has_distributive_det(h):
                has_dist_det = True
            if any(c.i in all_head_ids and c.i != h.i for c in h.conjuncts):
                is_coord_group = True
        if not head_by_ent[eid]:
            is_singular = True
        canon = ent.get("canonical_hint", "")
        out.append(
            _CandidateAntecedent(
                entity_id=eid,
                canonical_hint=canon,
                sample_text=evs[-1]["text"],
                is_singular=is_singular,
                is_plural=is_plural,
                is_human=_is_human_role(canon),
                has_distributive_det=has_dist_det,
                is_coordinated_group=is_coord_group,
            )
        )
    return out


def _filter_candidates_for_anaphor(
    cands: list[_CandidateAntecedent],
    kind: str,
    *,
    allow_distributive_plural_fallback: bool,
) -> list[_CandidateAntecedent]:
    """Apply grammatical number agreement and neuter/inanimate compatibility."""
    if not cands:
        return []

    filtered = list(cands)
    if kind in ("singular_neuter", "poss_singular_neuter"):
        filtered = [c for c in filtered if c.is_singular]
    elif kind in ("partitive_plural", "plural_pron", "poss_plural"):
        plural_cands = [c for c in filtered if c.is_plural]
        if plural_cands:
            filtered = plural_cands
        elif any(c.is_coordinated_group for c in filtered):
            # A coordinated pair of singular entities ("a patient and a nurse")
            # forms an ambiguous local plural referent; keep them so ambiguity is preserved.
            filtered = [c for c in filtered if c.is_coordinated_group]
        elif allow_distributive_plural_fallback:
            filtered = list(filtered)
        else:
            filtered = []
    elif kind == "each_one":
        if len(filtered) > 1:
            plural_cands = [c for c in filtered if c.is_plural]
            if len(plural_cands) == 1:
                filtered = plural_cands
            else:
                filtered = []

    if kind in ("singular_neuter", "poss_singular_neuter"):
        filtered = [c for c in filtered if not c.is_human]

    return filtered


def _classify_local_preceding_entities(
    ana: dict,
    sent_idx: int,
    entities: list[dict],
    spacy_doc: spacy.tokens.Doc,
) -> tuple[list[_CandidateAntecedent], list[_CandidateAntecedent]]:
    """Partition explicit entity mentions preceding `ana` in sentence `sent_idx` into:

    - `accessible`: grammatically accessible local antecedent candidates
      (respecting Binding Condition B and clause structure).
    - `separate`: preceding entities in separate/non-accessible clauses (never
      selected automatically, but checked so cross-sentence resolution does not
      silently jump over a compatible local entity).
    """
    anchor_tok: spacy.tokens.Token = ana["anchor_tok"]
    clause_tok: spacy.tokens.Token = ana["clause_tok"]
    role: str = ana["role"]
    anaphor_verb = _governing_clause_verb(clause_tok)

    accessible_map: dict[str, tuple[dict, list[dict]]] = {}
    separate_map: dict[str, tuple[dict, list[dict]]] = {}

    for ent in entities:
        for ev in ent["evidence"]:
            if ev["sentence_index"] != sent_idx or ev.get("coreference_role"):
                continue
            if ev["end_char"] > anchor_tok.idx:
                continue
            head = _span_head_token(ev, spacy_doc) if ev is not None else None
            ev_verb = _governing_clause_verb(head) if head is not None else None

            same_clause = (
                ev_verb is not None
                and anaphor_verb is not None
                and ev_verb.i == anaphor_verb.i
            )
            shared_vp = _verb_is_shared_subj_conj(anaphor_verb, ev_verb)
            prior_coord = _verb_is_prior_coord_clause(anaphor_verb, ev_verb)

            if role == "possessive":
                if same_clause or shared_vp:
                    accessible_map.setdefault(ent["id"], (ent, []))[1].append(ev)
                else:
                    separate_map.setdefault(ent["id"], (ent, []))[1].append(ev)
            else:
                # Nominal non-reflexive pronoun: Binding Condition B excludes
                # arguments of the same clause (and the shared subject of a
                # coordinated VP). Objects of a prior conjunct or entities in a
                # prior coordinated clause remain accessible local antecedents.
                if same_clause:
                    continue
                if shared_vp:
                    if _mention_is_subject_of(head, ev_verb):
                        continue
                    accessible_map.setdefault(ent["id"], (ent, []))[1].append(ev)
                elif prior_coord:
                    accessible_map.setdefault(ent["id"], (ent, []))[1].append(ev)
                else:
                    separate_map.setdefault(ent["id"], (ent, []))[1].append(ev)

    # Entities already accessible in the local clause take precedence over separate copies
    for eid in accessible_map:
        separate_map.pop(eid, None)

    return (
        _build_candidates_from_mentions(accessible_map, spacy_doc),
        _build_candidates_from_mentions(separate_map, spacy_doc),
    )


def _prev_sentence_candidates(
    prev_sent_idx: int,
    entities: list[dict],
    spacy_doc: spacy.tokens.Doc,
) -> list[_CandidateAntecedent]:
    """Build antecedent candidates from explicit (non-coreference) entity
    mentions in the immediately preceding sentence."""
    mentions_by_ent: dict[str, tuple[dict, list[dict]]] = {}
    for ent in entities:
        explicit_evs = [
            ev
            for ev in ent["evidence"]
            if ev["sentence_index"] == prev_sent_idx and not ev.get("coreference_role")
        ]
        if explicit_evs:
            mentions_by_ent[ent["id"]] = (ent, explicit_evs)
    return _build_candidates_from_mentions(mentions_by_ent, spacy_doc)


def _same_clause_entity_ids(
    clause_tok: spacy.tokens.Token,
    sent_idx: int,
    entities: list[dict],
    spacy_doc: spacy.tokens.Doc,
) -> set[str]:
    """Return entity IDs explicitly mentioned in the same verb clause as `clause_tok`."""
    anaphor_verb = _governing_clause_verb(clause_tok)
    if anaphor_verb is None:
        return set()
    same_clause: set[str] = set()
    for ent in entities:
        for ev in ent["evidence"]:
            if ev["sentence_index"] != sent_idx or ev.get("coreference_role"):
                continue
            head = _span_head_token(ev, spacy_doc) if ev is not None else None
            if head is None:
                continue
            ev_verb = _governing_clause_verb(head)
            if ev_verb is not None and ev_verb.i == anaphor_verb.i:
                same_clause.add(ent["id"])
    return same_clause


def resolve_lightweight_coreferences(
    raw_text: str,
    sentences: list[dict],
    entities: list[dict],
    spacy_doc: spacy.tokens.Doc,
) -> list[CoreferenceMention]:
    """Resolve clear, high-confidence third-person pronouns with local-antecedent
    precedence and conservative adjacent-sentence fallback.

    Resolution order for each anaphor:
    1. Accessible local antecedent(s) preceding the pronoun in sentence `si`
       (respecting Binding Condition B, grammatical number, animacy, and clause
       structure). If unique -> resolve; if multiple remain -> ambiguous (stop).
    2. If a compatible entity precedes the pronoun in a separate clause of `si`,
       preserve ambiguity instead of jumping across it to `si - 1`.
    3. Otherwise (no compatible local candidate in `si` and `si > 0`), evaluate
       explicit entities in `si - 1` under the same strict uniqueness gate.

    Returns resolved mentions without mutating `raw_text` or `entities`.
    """
    if not sentences or not entities:
        return []

    resolved: list[CoreferenceMention] = []

    for sent in sentences:
        si = sent["sentence_index"]

        anaphors = _extract_sentence_anaphors(sent, spacy_doc)
        if not anaphors:
            continue

        prev_cands = (
            _prev_sentence_candidates(si - 1, entities, spacy_doc) if si > 0 else []
        )

        for ana in anaphors:
            kind = ana["kind"]
            role = ana["role"]
            anchor_tok: spacy.tokens.Token = ana["anchor_tok"]
            clause_tok: spacy.tokens.Token = ana["clause_tok"]

            # Skip if an existing explicit entity span already covers this exact token
            already_covered = any(
                ev["start_char"] <= anchor_tok.idx < ev["end_char"]
                for ent in entities
                for ev in ent["evidence"]
                if ev["sentence_index"] == si
            )
            if already_covered:
                continue

            winner: _CandidateAntecedent | None = None

            # --- Scope 1: Local intra-sentence antecedents preceding the pronoun ---
            local_accessible, local_separate = _classify_local_preceding_entities(
                ana, si, entities, spacy_doc
            )
            if local_accessible:
                # For possessive "their" in a clause with a unique distributive singular
                # subject ("Each employee manages their own schedule"), allow fallback.
                allow_local_dist = (
                    kind == "poss_plural"
                    and len(local_accessible) == 1
                    and local_accessible[0].has_distributive_det
                )
                local_filtered = _filter_candidates_for_anaphor(
                    local_accessible,
                    kind,
                    allow_distributive_plural_fallback=allow_local_dist,
                )
                if len(local_filtered) == 1:
                    winner = local_filtered[0]
                elif len(local_filtered) > 1:
                    # Multiple plausible local antecedents -> preserve ambiguity; do not jump to si - 1.
                    continue

            # If a compatible entity exists in a separate preceding clause of the
            # same sentence, do not automatically pick it AND do not jump over it to si - 1.
            if winner is None and local_separate:
                sep_compatible = _filter_candidates_for_anaphor(
                    local_separate,
                    kind,
                    allow_distributive_plural_fallback=False,
                )
                if sep_compatible:
                    continue

            # --- Scope 2: Cross-sentence antecedents in immediately preceding sentence (si - 1) ---
            if winner is None and prev_cands:
                cands = list(prev_cands)

                # Clause binding exclusion (Condition B) for nominal non-reflexive pronouns:
                # "Each of them supervises multiple employees." -> cannot refer to employee.
                excluded_ids: set[str] = set()
                if role == "nominal":
                    excluded_ids = _same_clause_entity_ids(clause_tok, si, entities, spacy_doc)
                    if excluded_ids:
                        cands = [c for c in cands if c.entity_id not in excluded_ids]

                allow_prev_dist = len(cands) == 1 and (
                    bool(excluded_ids) or len(prev_cands) == 1
                )
                prev_filtered = _filter_candidates_for_anaphor(
                    cands,
                    kind,
                    allow_distributive_plural_fallback=allow_prev_dist,
                )
                if len(prev_filtered) == 1:
                    winner = prev_filtered[0]

            if winner is None:
                continue

            start_char = anchor_tok.idx
            end_char = anchor_tok.idx + len(anchor_tok.text)
            if not (0 <= start_char < end_char <= len(raw_text)):
                continue

            resolved.append(
                CoreferenceMention(
                    entity_id=winner.entity_id,
                    text=raw_text[start_char:end_char],
                    start_char=start_char,
                    end_char=end_char,
                    sentence_index=si,
                    role=role,
                    expression=ana["expression"],
                    antecedent_text=winner.sample_text,
                )
            )

    return resolved
