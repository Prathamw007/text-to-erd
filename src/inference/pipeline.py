"""End-to-end inference pipeline: Paragraph -> ExtractedFacts -> RelationalSchema -> SQL & Mermaid."""

from __future__ import annotations

import re
from pathlib import Path

import spacy
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

from src.engine import generate_relational_schema, to_mermaid_erd, to_sql_ddl
from src.engine.schema_generator import normalize_table_name
from src.ml.ner.label_alignment import ID2LABEL
from src.ml.relation_transformer.data_preparation import (
    REL_ID2LABEL,
    format_marked_sentence,
)

DEFAULT_NER_MODEL_DIR = Path("models/ner_distilbert_smoke/best_model")
DEFAULT_REL_MODEL_DIR = Path("models/relation_distilbert_v2/best_model")


def _is_identifier_context(raw_text: str, start_char: int, attr_text: str) -> bool:
    prefix = raw_text[max(0, start_char - 15) : start_char].lower()
    local_prefix = re.split(r"[,;]|\band\b|\bor\b", prefix)[-1]
    lower = attr_text.lower()
    if "unique" in local_prefix:
        return True
    return any(
        lower.endswith(suf) or suf in lower.split()
        for suf in ("id", "code", "sku", "isbn", "doi", "vin", "barcode", "email", "number")
    )


def _flip_cardinality(label: str) -> str:
    """Flip directional cardinality when entity markers are in reverse canonical order."""
    if label == "1:N":
        return "N:1"
    if label == "N:1":
        return "1:N"
    return label


def _split_sentence_clauses(sentence_text: str, sentence_start: int) -> list[dict]:
    """Split a sentence into clause spans on comma/semicolon boundaries."""
    clauses: list[dict] = []
    start = 0
    for m in re.finditer(r"[,;]", sentence_text):
        end = m.start()
        frag = sentence_text[start:end]
        c_start = start + (len(frag) - len(frag.lstrip()))
        c_end = end - (len(frag) - len(frag.rstrip()))
        if c_end > c_start:
            clauses.append(
                {
                    "clause_index": len(clauses),
                    "text": sentence_text[c_start:c_end],
                    "start_char": sentence_start + c_start,
                    "end_char": sentence_start + c_end,
                }
            )
        start = m.end()
    frag = sentence_text[start:]
    c_start = start + (len(frag) - len(frag.lstrip()))
    c_end = len(sentence_text) - (len(frag) - len(frag.rstrip()))
    if c_end > c_start:
        clauses.append(
            {
                "clause_index": len(clauses),
                "text": sentence_text[c_start:c_end],
                "start_char": sentence_start + c_start,
                "end_char": sentence_start + c_end,
            }
        )
    return clauses


def _span_head_token(span: dict, spacy_doc: spacy.tokens.Doc) -> spacy.tokens.Token | None:
    toks = [t for t in spacy_doc if span["start_char"] <= t.idx < span["end_char"]]
    if not toks:
        return None
    return min(toks, key=lambda t: 0 if t.head not in toks else 1)


def _governing_verb(
    tok: spacy.tokens.Token | None,
) -> spacy.tokens.Token | None:
    if tok is None:
        return None
    cur = tok
    seen = {cur.i}
    while cur.pos_ not in ("VERB", "AUX") and cur.head.i not in seen and cur.head != cur:
        cur = cur.head
        seen.add(cur.i)
    return cur if cur.pos_ in ("VERB", "AUX") else None


def _dependency_clause_key(
    ma: dict,
    mb: dict,
    spacy_doc: spacy.tokens.Doc,
    raw_text: str,
) -> tuple | None:
    """Return a hashable clause key if ma and mb are grammatically linked across a comma."""
    left, right = (ma, mb) if ma["start_char"] < mb["start_char"] else (mb, ma)
    between = raw_text[left["end_char"] : right["start_char"]]
    if ";" in between or re.search(r",\s*(?:and|or|but|while|whereas)\b", between, re.I):
        return None

    ha = _span_head_token(ma, spacy_doc)
    hb = _span_head_token(mb, spacy_doc)
    gov_a = _governing_verb(ha)
    gov_b = _governing_verb(hb)

    if gov_a is not None and gov_a == gov_b:
        return ("verb", gov_a.i)

    if gov_b is not None and gov_b.dep_ == "relcl" and ma["start_char"] <= gov_b.head.idx < ma["end_char"]:
        return ("relcl", gov_b.i)
    if gov_a is not None and gov_a.dep_ == "relcl" and mb["start_char"] <= gov_a.head.idx < mb["end_char"]:
        return ("relcl", gov_a.i)

    def _subord_matrix_match(
        sub_gov: spacy.tokens.Token | None,
        subj_tok: spacy.tokens.Token | None,
        subj_gov: spacy.tokens.Token | None,
    ) -> tuple | None:
        if sub_gov is None or subj_tok is None or subj_gov is None:
            return None
        if sub_gov.dep_ not in ("pcomp", "advcl") or subj_tok.dep_ not in ("nsubj", "nsubjpass"):
            return None
        mat = sub_gov.head
        while mat.pos_ not in ("VERB", "AUX") and mat.head != mat:
            mat = mat.head
        if mat == subj_gov:
            return ("subord", sub_gov.i)
        return None

    return _subord_matrix_match(gov_b, ha, gov_a) or _subord_matrix_match(gov_a, hb, gov_b)


def _apply_relation_threshold(label: str, confidence: float, threshold: float) -> str:
    """Downgrade directional/M:N predictions below threshold to UNKNOWN."""
    if label in ("NO_RELATION", "UNKNOWN"):
        return label
    return label if confidence >= threshold else "UNKNOWN"


def _reconcile_clause_predictions(
    clause_preds: list[dict], threshold: float
) -> tuple[str, float, float]:
    """Reconcile canonicalized predictions across distinct clauses conservatively."""
    if not clause_preds:
        return "NO_RELATION", 0.0, 0.0

    # Deduplicate by clause_index so repeated mentions in the same clause never double-count
    by_clause: dict[int, dict] = {}
    for pred in clause_preds:
        ci = pred["clause_index"]
        if ci not in by_clause:
            by_clause[ci] = pred

    deduped = list(by_clause.values())
    supported: list[tuple[int, str, float, float]] = []
    for pred in deduped:
        lbl = _apply_relation_threshold(
            pred["oriented_label"], pred["confidence"], threshold
        )
        if lbl not in ("NO_RELATION", "UNKNOWN"):
            supported.append(
                (
                    pred["clause_index"],
                    lbl,
                    pred["confidence"],
                    pred["existence_confidence"],
                )
            )

    if not supported:
        if all(p["oriented_label"] == "NO_RELATION" for p in deduped):
            best = max(deduped, key=lambda p: p["confidence"])
            return "NO_RELATION", best["confidence"], best["existence_confidence"]
        best = max(deduped, key=lambda p: p["confidence"])
        return "UNKNOWN", best["confidence"], best["existence_confidence"]

    labels_present = {lbl for _, lbl, _, _ in supported}
    distinct_clauses = {ci for ci, _, _, _ in supported}
    max_exist = max(ex for _, _, _, ex in supported)

    if "M:N" in labels_present and "1:1" not in labels_present:
        conf_mn = max(conf for _, lbl, conf, _ in supported if lbl == "M:N")
        return "M:N", conf_mn, max_exist

    if (
        "1:N" in labels_present
        and "N:1" in labels_present
        and "1:1" not in labels_present
        and len(distinct_clauses) >= 2
    ):
        conf_1n = max(conf for _, lbl, conf, _ in supported if lbl == "1:N")
        conf_n1 = max(conf for _, lbl, conf, _ in supported if lbl == "N:1")
        return "M:N", round(min(conf_1n, conf_n1), 4), max_exist

    if len(labels_present) == 1:
        only_lbl = next(iter(labels_present))
        max_conf = max(conf for _, lbl, conf, _ in supported if lbl == only_lbl)
        return only_lbl, max_conf, max_exist

    return "UNKNOWN", round(min(conf for _, _, conf, _ in supported), 4), max_exist


class TextToERDPipeline:
    """Runs local Model 1 (NER) + Model 2 (Relation) + Deterministic Schema Engine."""

    def __init__(
        self,
        ner_model_dir: Path = DEFAULT_NER_MODEL_DIR,
        rel_model_dir: Path = DEFAULT_REL_MODEL_DIR,
        spacy_model_name: str = "en_core_web_sm",
        rel_confidence_threshold: float = 0.55,
        use_multi_mention_relations: bool = True,
    ) -> None:
        if not ner_model_dir.exists():
            raise FileNotFoundError(
                f"Model 1 checkpoint not found at {ner_model_dir}. "
                "Please unzip ner_distilbert_smoke_best.zip into models/ner_distilbert_smoke/."
            )
        if not rel_model_dir.exists():
            raise FileNotFoundError(
                f"Model 2 checkpoint not found at {rel_model_dir}. "
                "Please place the trained Model 2 checkpoint in models/relation_distilbert_v2/best_model."
            )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rel_confidence_threshold = rel_confidence_threshold
        self.use_multi_mention_relations = use_multi_mention_relations
        self.nlp = spacy.load(spacy_model_name)

        self.ner_tokenizer = AutoTokenizer.from_pretrained(str(ner_model_dir))
        self.ner_model = AutoModelForTokenClassification.from_pretrained(
            str(ner_model_dir)
        ).to(self.device)
        self.ner_model.eval()

        self.rel_tokenizer = AutoTokenizer.from_pretrained(str(rel_model_dir))
        self.rel_model = AutoModelForSequenceClassification.from_pretrained(
            str(rel_model_dir)
        ).to(self.device)
        self.rel_model.eval()

        raw_id2label = getattr(self.rel_model.config, "id2label", None)
        if raw_id2label:
            self.rel_id2label: dict[int, str] = {
                int(k): str(v) for k, v in raw_id2label.items()
            }
        else:
            self.rel_id2label = dict(REL_ID2LABEL)
        self.no_relation_id: int = next(
            (idx for idx, lbl in self.rel_id2label.items() if lbl == "NO_RELATION"), 0
        )

    def _split_sentences(self, raw_text: str) -> list[dict]:
        doc = self.nlp(raw_text)
        sentences: list[dict] = []
        for idx, sent in enumerate(doc.sents):
            s_text = sent.text.strip()
            if not s_text:
                continue
            start = sent.start_char
            # Adjust for leading whitespace stripped
            lead_ws = len(sent.text) - len(sent.text.lstrip())
            start += lead_ws
            end = start + len(s_text)
            sentences.append(
                {
                    "sentence_index": len(sentences),
                    "text": s_text,
                    "start_char": start,
                    "end_char": end,
                }
            )
        return sentences

    def _sentence_for_offset(self, start_char: int, sentences: list[dict]) -> int:
        for s in sentences:
            if s["start_char"] <= start_char < s["end_char"]:
                return int(s["sentence_index"])
        return max(0, len(sentences) - 1)

    def _predict_ner_spans(self, raw_text: str) -> list[dict]:
        enc = self.ner_tokenizer(
            raw_text,
            return_offsets_mapping=True,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        word_ids = enc.word_ids(batch_index=0)
        offsets = enc.pop("offset_mapping")[0].tolist()
        inputs = {k: v.to(self.device) for k, v in enc.items()}

        with torch.no_grad():
            logits = self.ner_model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).cpu()

        pred_ids = torch.argmax(probs, dim=-1).tolist()

        # Reconstruct word-level predictions from WordPiece subwords so continuation
        # subwords (same word_id) can never start a separate entity/attribute span.
        words: list[dict] = []
        for idx, (tok_s, tok_e) in enumerate(offsets):
            wid = word_ids[idx]
            if wid is None or (tok_s == 0 and tok_e == 0):
                continue
            lbl = ID2LABEL[pred_ids[idx]]
            prob = float(probs[idx, pred_ids[idx]])
            if words and words[-1]["word_id"] == wid:
                words[-1]["end_char"] = max(words[-1]["end_char"], tok_e)
            else:
                words.append(
                    {
                        "word_id": wid,
                        "start_char": tok_s,
                        "end_char": tok_e,
                        "label": lbl,
                        "prob": prob,
                    }
                )

        spans: list[dict] = []
        cur: dict | None = None

        def flush() -> None:
            nonlocal cur
            if cur is not None:
                s, e = cur["start_char"], cur["end_char"]
                text = raw_text[s:e].strip()
                if text:
                    spans.append(
                        {
                            "start_char": s,
                            "end_char": s + len(text),
                            "text": text,
                            "type": cur["type"],
                            "confidence": round(sum(cur["probs"]) / len(cur["probs"]), 4),
                        }
                    )
                cur = None

        for w in words:
            lbl = w["label"]
            prob = w["prob"]
            if lbl == "O" or "-" not in lbl:
                flush()
                continue

            prefix, ent_type = lbl.split("-", 1)
            if prefix == "B" or cur is None or cur["type"] != ent_type:
                flush()
                cur = {
                    "start_char": w["start_char"],
                    "end_char": w["end_char"],
                    "type": ent_type,
                    "probs": [prob],
                }
            else:
                cur["end_char"] = w["end_char"]
                cur["probs"].append(prob)

        flush()
        return spans

    def _attach_attribute(
        self,
        attr_span: dict,
        sent_idx: int,
        entities: list[dict],
        spacy_doc: spacy.tokens.Doc,
    ) -> tuple[str | None, list[str]]:
        """Attach an attribute to an entity in the same sentence without guessing."""
        in_sent: list[tuple[int, str]] = []
        for ent in entities:
            for ev in ent["evidence"]:
                if ev["sentence_index"] == sent_idx:
                    in_sent.append((ev["start_char"], ent["id"]))

        unique_sent_ents = list(dict.fromkeys(eid for _, eid in sorted(in_sent)))
        if len(unique_sent_ents) == 1:
            return unique_sent_ents[0], []
        if len(unique_sent_ents) == 0:
            # No entity in this sentence; check preceding sentence if unambiguous
            prev_ents = [
                ent["id"]
                for ent in entities
                if any(ev["sentence_index"] == sent_idx - 1 for ev in ent["evidence"])
            ]
            if len(prev_ents) == 1:
                return prev_ents[0], []
            return None, prev_ents

        # Multiple entities in the same sentence: try grammatical dependency attachment first.
        dep_owner = self._attach_attribute_by_dependency(
            attr_span, sent_idx, entities, spacy_doc
        )
        if dep_owner is not None:
            return dep_owner, []

        # Fallback: pick nearest preceding entity in the same clause if unambiguous
        attr_s = attr_span["start_char"]
        preceding = [(pos, eid) for pos, eid in in_sent if pos < attr_s]
        if not preceding:
            return None, unique_sent_ents

        # Check if two distinct entities precede the attribute in the same short clause without
        # a clear clause boundary (", each <ent> has" / "where each <ent>").
        nearest_pos, nearest_eid = max(preceding, key=lambda x: x[0])
        clause_text = spacy_doc.text[nearest_pos:attr_s].lower()
        if any(
            cue in clause_text
            for cue in (" has ", " have ", " records ", " includes ", " stores ", " specifies ", " with ")
        ):
            # If another entity is also within 40 chars without a comma/semicolon break, flag ambiguous
            other_close = [
                eid
                for pos, eid in preceding
                if eid != nearest_eid
                and "," not in spacy_doc.text[pos:nearest_pos]
                and ";" not in spacy_doc.text[pos:nearest_pos]
                and (nearest_pos - pos) < 35
            ]
            if other_close:
                cands = list(dict.fromkeys([nearest_eid, *other_close]))
                return None, cands
            return nearest_eid, []

        return None, unique_sent_ents

    def _attach_attribute_by_dependency(
        self,
        attr_span: dict,
        sent_idx: int,
        entities: list[dict],
        spacy_doc: spacy.tokens.Doc,
    ) -> str | None:
        """Resolve unambiguous attribute owner via spaCy dependency relations."""
        ent_tokens: list[tuple[int, int, str]] = []
        for ent in entities:
            for ev in ent["evidence"]:
                if ev["sentence_index"] == sent_idx:
                    ent_tokens.append((ev["start_char"], ev["end_char"], ent["id"]))

        def _entity_for_token(tok: spacy.tokens.Token) -> str | None:
            for s, e, eid in ent_tokens:
                if s <= tok.idx < e:
                    return eid
            return None

        attr_s, attr_e = attr_span["start_char"], attr_span["end_char"]
        attr_toks = [t for t in spacy_doc if attr_s <= t.idx < attr_e]
        if not attr_toks:
            return None

        # Find the head token of the attribute span (usually the last/root noun)
        head_tok = min(
            attr_toks,
            key=lambda t: 0 if t.head not in attr_toks else 1,
        )

        # Walk up noun coordination / apposition / nmod chains inside the attribute phrase
        cur = head_tok
        seen = {cur.i}
        while (
            cur.dep_ in ("conj", "appos", "nmod", "compound")
            and cur.head.pos_ not in ("VERB", "AUX")
            and cur.head.i not in seen
        ):
            cur = cur.head
            seen.add(cur.i)

        # Case 1: Noun-phrase prepositional attachment (e.g., "payment with amount", "readings with timestamp")
        if cur.dep_ == "pobj" and cur.head.dep_ == "prep":
            prep_tok = cur.head
            prep_head = prep_tok.head
            if prep_head.pos_ in ("NOUN", "PROPN"):
                owner = _entity_for_token(prep_head)
                if owner is not None:
                    competing_conj = any(
                        (ce := _entity_for_token(conj_tok)) is not None and ce != owner
                        for conj_tok in prep_head.conjuncts
                        if conj_tok.i < prep_tok.i
                    )
                    if not competing_conj:
                        return owner
                    return None

            # Case 1b: spaCy often attaches a post-nominal "with <attrs>" PP to the verb
            # (e.g., "Each department offers multiple courses with a unique course code, title, and credits.").
            # Resolve to the preceding direct object entity only when grammatically and semantically unambiguous.
            if prep_head.pos_ in ("VERB", "AUX") and prep_tok.text.lower() == "with":
                dobj_toks = [
                    child
                    for child in prep_head.children
                    if child.dep_ in ("dobj", "attr") and child.i < prep_tok.i
                ]
                if len(dobj_toks) == 1:
                    dobj_tok = dobj_toks[0]
                    between = spacy_doc.text[dobj_tok.idx : prep_tok.idx]
                    dobj_eid = _entity_for_token(dobj_tok)
                    competing_obj = dobj_eid is not None and any(
                        (ce := _entity_for_token(conj_tok)) is not None and ce != dobj_eid
                        for conj_tok in dobj_tok.conjuncts
                        if conj_tok.i < prep_tok.i
                    )
                    if (
                        dobj_eid is not None
                        and not competing_obj
                        and "," not in between
                        and ";" not in between
                    ):
                        subj_eids = list(
                            dict.fromkeys(
                                eid
                                for child in prep_head.children
                                if child.dep_ in ("nsubj", "nsubjpass")
                                if (eid := _entity_for_token(child)) is not None
                            )
                        )
                        if not subj_eids:
                            return dobj_eid

                        ent_canon = {e["id"]: e["canonical_hint"] for e in entities}
                        dobj_canon = ent_canon.get(dobj_eid, "")
                        subj_canons = {ent_canon.get(eid, "") for eid in subj_eids} - {""}
                        phrase_tokens = {
                            t.lemma_.lower()
                            for t in cur.subtree
                            if t.pos_ in ("NOUN", "PROPN", "ADJ")
                        } | {
                            t.text.lower()
                            for t in cur.subtree
                            if t.pos_ in ("NOUN", "PROPN", "ADJ")
                        }

                        def _matches_canon(canon: str) -> bool:
                            parts = {p for p in canon.split("_") if p}
                            return bool(parts and parts.issubset(phrase_tokens))

                        matches_subj = any(_matches_canon(sc) for sc in subj_canons)
                        matches_dobj = _matches_canon(dobj_canon)
                        dobj_with_attr_verbs = {
                            "offer",
                            "provide",
                            "create",
                            "contain",
                            "include",
                            "produce",
                            "issue",
                            "publish",
                            "store",
                            "record",
                            "manage",
                            "maintain",
                            "define",
                            "specify",
                            "have",
                            "hold",
                        }
                        if not matches_subj and (
                            matches_dobj or prep_head.lemma_.lower() in dobj_with_attr_verbs
                        ):
                            return dobj_eid

        # Case 2: Direct object / attribute of a verb (or coordinated verb conjunct),
        # e.g., "Each ride is assigned to one driver and records a pickup location, dropoff location, and fare."
        verb = None
        if cur.dep_ in ("dobj", "attr", "oprd", "conj") and cur.head.pos_ in ("VERB", "AUX"):
            verb = cur.head

        if verb is not None:
            v_cur = verb
            v_seen = {v_cur.i}
            while True:
                subjs = [
                    child
                    for child in v_cur.children
                    if child.dep_ in ("nsubj", "nsubjpass")
                ]
                subj_eids = list(
                    dict.fromkeys(
                        eid
                        for s_tok in subjs
                        if (eid := _entity_for_token(s_tok)) is not None
                    )
                )
                if len(subj_eids) == 1:
                    return subj_eids[0]
                if len(subj_eids) > 1:
                    return None
                if v_cur.dep_ == "conj" and v_cur.head.pos_ in ("VERB", "AUX") and v_cur.head.i not in v_seen:
                    v_cur = v_cur.head
                    v_seen.add(v_cur.i)
                else:
                    break

        return None

    def _score_marked_sentence(self, marked_text: str) -> tuple[str, float, float]:
        """Run Model 2 on a marked sentence and return (label, confidence, existence_confidence)."""
        enc = self.rel_tokenizer(
            marked_text, return_tensors="pt", truncation=True, max_length=256
        )
        inputs = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            logits = self.rel_model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).cpu()

        pred_id = int(torch.argmax(probs).item())
        pred_lbl = self.rel_id2label[pred_id]
        pred_conf = round(float(probs[pred_id].item()), 4)
        exist_conf = round(1.0 - float(probs[self.no_relation_id].item()), 4)
        return pred_lbl, pred_conf, exist_conf

    def _predict_pair_multi_mention(
        self,
        sentence: dict,
        clauses: list[dict],
        spacy_doc: spacy.tokens.Doc,
        raw_text: str,
        mentions_a: list[dict],
        mentions_b: list[dict],
        id_a: str,
    ) -> tuple[str, float, float, dict | None, dict | None]:
        """Evaluate same-clause mention pairs and reconcile conservatively."""
        candidate_pairs: list[tuple[object, dict, dict, dict | None]] = []
        seen_span_pairs: set[tuple[int, int]] = set()
        seen_dep_keys: set[tuple] = set()

        for cl in clauses:
            in_cl_a = [
                m
                for m in mentions_a
                if cl["start_char"] <= m["start_char"] and m["end_char"] <= cl["end_char"]
            ]
            in_cl_b = [
                m
                for m in mentions_b
                if cl["start_char"] <= m["start_char"] and m["end_char"] <= cl["end_char"]
            ]
            if not in_cl_a or not in_cl_b:
                continue
            ma0 = min(in_cl_a, key=lambda m: m["start_char"])
            mb0 = min(in_cl_b, key=lambda m: m["start_char"])
            span_key = (min(ma0["start_char"], mb0["start_char"]), max(ma0["start_char"], mb0["start_char"]))
            if span_key not in seen_span_pairs:
                seen_span_pairs.add(span_key)
                candidate_pairs.append((cl["clause_index"], ma0, mb0, cl))

        # Bridge parenthetical/relative/subordinate clauses separated by commas
        for ma in sorted(mentions_a, key=lambda m: m["start_char"]):
            for mb in sorted(mentions_b, key=lambda m: m["start_char"]):
                dep_key = _dependency_clause_key(ma, mb, spacy_doc, raw_text)
                if dep_key is not None and dep_key not in seen_dep_keys:
                    seen_dep_keys.add(dep_key)
                    span_key = (min(ma["start_char"], mb["start_char"]), max(ma["start_char"], mb["start_char"]))
                    if span_key not in seen_span_pairs:
                        seen_span_pairs.add(span_key)
                        candidate_pairs.append((dep_key, ma, mb, None))

        # Use isolated clause text when a pair appears in only a single surface clause of a
        # multi-clause sentence (prevents adjacent clauses from biasing chained pairs to N:1);
        # preserve full-sentence text when a pair spans multiple clauses (reciprocal M:N).
        use_isolated_clause = (
            len(candidate_pairs) == 1
            and len(clauses) > 1
            and candidate_pairs[0][3] is not None
        )

        clause_preds: list[dict] = []
        for clause_key, ma, mb, cl_obj in candidate_pairs:
            if ma["start_char"] < mb["start_char"]:
                c_e1, c_e2, orientation = ma, mb, "forward"
            else:
                c_e1, c_e2, orientation = mb, ma, "reverse"

            if use_isolated_clause and cl_obj is not None:
                marked = format_marked_sentence(
                    sentence_text=cl_obj["text"],
                    sentence_start_char=cl_obj["start_char"],
                    e1_span=c_e1,
                    e2_span=c_e2,
                )
            else:
                marked = format_marked_sentence(
                    sentence_text=sentence["text"],
                    sentence_start_char=sentence["start_char"],
                    e1_span=c_e1,
                    e2_span=c_e2,
                )
            raw_lbl, raw_conf, exist_conf = self._score_marked_sentence(marked)
            oriented_lbl = (
                raw_lbl if orientation == "forward" else _flip_cardinality(raw_lbl)
            )
            clause_preds.append(
                {
                    "clause_index": clause_key,
                    "oriented_label": oriented_lbl,
                    "confidence": raw_conf,
                    "existence_confidence": exist_conf,
                    "e1": c_e1,
                    "e2": c_e2,
                }
            )

        card, conf, exist = _reconcile_clause_predictions(
            clause_preds, self.rel_confidence_threshold
        )
        best_pred = max(clause_preds, key=lambda p: p["confidence"]) if clause_preds else None
        return (
            card,
            conf,
            exist,
            best_pred["e1"] if best_pred else None,
            best_pred["e2"] if best_pred else None,
        )

    def predict_extracted_facts(
        self,
        raw_text: str,
        *,
        use_multi_mention_relations: bool | None = None,
    ) -> dict:
        """Run Model 1 + Model 2 on raw_text and return ExtractedFacts."""
        raw_text = raw_text.strip()
        if not raw_text:
            raise ValueError("Input paragraph cannot be empty.")

        sentences = self._split_sentences(raw_text)
        spacy_doc = self.nlp(raw_text)
        spans = self._predict_ner_spans(raw_text)

        # Group entity spans by canonical normalized name
        ent_groups: dict[str, list[dict]] = {}
        attr_spans: list[dict] = []
        for sp in spans:
            si = self._sentence_for_offset(sp["start_char"], sentences)
            sp["sentence_index"] = si
            if sp["type"] == "ENTITY":
                canon = normalize_table_name(sp["text"])
                ent_groups.setdefault(canon, []).append(sp)
            else:
                attr_spans.append(sp)

        entities: list[dict] = []
        for idx, (canon, group) in enumerate(ent_groups.items(), 1):
            mean_conf = round(sum(g["confidence"] for g in group) / len(group), 4)
            entities.append(
                {
                    "id": f"ent_{idx}",
                    "raw_name": group[0]["text"],
                    "canonical_hint": canon,
                    "confidence": mean_conf,
                    "evidence": [
                        {
                            "text": g["text"],
                            "start_char": g["start_char"],
                            "end_char": g["end_char"],
                            "sentence_index": g["sentence_index"],
                        }
                        for g in group
                    ],
                }
            )

        attributes: list[dict] = []
        ambiguities: list[dict] = []
        amb_counter = 0

        for idx, sp in enumerate(attr_spans, 1):
            attr_id = f"attr_{idx}"
            owner_id, cands = self._attach_attribute(
                sp, sp["sentence_index"], entities, spacy_doc
            )
            attributes.append(
                {
                    "id": attr_id,
                    "raw_name": sp["text"],
                    "entity_id": owner_id,
                    "candidate_entity_ids": cands,
                    "is_identifier_hint": _is_identifier_context(
                        raw_text, sp["start_char"], sp["text"]
                    ),
                    "confidence": sp["confidence"],
                    "evidence": {
                        "text": sp["text"],
                        "start_char": sp["start_char"],
                        "end_char": sp["end_char"],
                        "sentence_index": sp["sentence_index"],
                    },
                }
            )
            if owner_id is None:
                amb_counter += 1
                ambiguities.append(
                    {
                        "id": f"amb_{amb_counter}",
                        "type": "UNATTACHED_ATTRIBUTE",
                        "target_ir_id": attr_id,
                        "message": (
                            f"Could not deterministically assign '{sp['text']}' to a single entity."
                        ),
                        "evidence": {
                            "text": sp["text"],
                            "start_char": sp["start_char"],
                            "end_char": sp["end_char"],
                            "sentence_index": sp["sentence_index"],
                        },
                    }
                )

        # Model 2: within-sentence entity pairs
        multi_mention = (
            self.use_multi_mention_relations
            if use_multi_mention_relations is None
            else use_multi_mention_relations
        )
        relationships: list[dict] = []
        rel_counter = 0
        for s in sentences:
            si = s["sentence_index"]
            mentions: dict[str, dict] = {}
            all_in_sent: dict[str, list[dict]] = {}
            for ent in entities:
                for ev in ent["evidence"]:
                    if ev["sentence_index"] == si:
                        all_in_sent.setdefault(ent["id"], []).append(
                            {**ev, "entity_id": ent["id"]}
                        )
                        if ent["id"] not in mentions or ev["start_char"] < mentions[ent["id"]]["start_char"]:
                            mentions[ent["id"]] = {**ev, "entity_id": ent["id"]}

            ordered = sorted(mentions.values(), key=lambda m: m["start_char"])
            clauses = _split_sentence_clauses(s["text"], s["start_char"]) if multi_mention else []
            for i in range(len(ordered)):
                for j in range(i + 1, len(ordered)):
                    e1, e2 = ordered[i], ordered[j]
                    if multi_mention:
                        cardinality, pred_conf, exist_conf, span_e1, span_e2 = (
                            self._predict_pair_multi_mention(
                                s,
                                clauses,
                                spacy_doc,
                                raw_text,
                                all_in_sent[e1["entity_id"]],
                                all_in_sent[e2["entity_id"]],
                                e1["entity_id"],
                            )
                        )
                        if cardinality == "NO_RELATION":
                            continue
                        label_e1 = span_e1 or e1
                        label_e2 = span_e2 or e2
                    else:
                        marked = format_marked_sentence(
                            sentence_text=s["text"],
                            sentence_start_char=s["start_char"],
                            e1_span=e1,
                            e2_span=e2,
                        )
                        pred_lbl, pred_conf, exist_conf = self._score_marked_sentence(marked)
                        if pred_lbl == "NO_RELATION":
                            continue
                        cardinality = _apply_relation_threshold(
                            pred_lbl, pred_conf, self.rel_confidence_threshold
                        )
                        label_e1, label_e2 = e1, e2

                    between = re.sub(
                        r"\s+",
                        " ",
                        raw_text[label_e1["end_char"] : label_e2["start_char"]].strip(),
                    )
                    pred_text = " ".join(between.split()[:4]) if between else "relates to"

                    rel_counter += 1
                    relationships.append(
                        {
                            "id": f"rel_{rel_counter}",
                            "source_entity_id": e1["entity_id"],
                            "target_entity_id": e2["entity_id"],
                            "predicate_text": pred_text,
                            "cardinality": cardinality,
                            "cardinality_confidence": pred_conf,
                            "existence_confidence": exist_conf,
                            "evidence": {
                                "text": s["text"],
                                "start_char": s["start_char"],
                                "end_char": s["end_char"],
                                "sentence_index": si,
                            },
                        }
                    )

        return {
            "schema_version": "1.0.0",
            "input": {"raw_text": raw_text, "sentences": sentences},
            "entities": entities,
            "attributes": attributes,
            "relationships": relationships,
            "ambiguities": ambiguities,
        }

    def run(
        self,
        raw_text: str,
        *,
        use_multi_mention_relations: bool | None = None,
    ) -> dict:
        """Run full pipeline and return ExtractedFacts, RelationalSchema, SQL, and Mermaid."""
        facts = self.predict_extracted_facts(
            raw_text, use_multi_mention_relations=use_multi_mention_relations
        )
        schema = generate_relational_schema(facts)
        sql_ddl = to_sql_ddl(schema)
        mermaid_erd = to_mermaid_erd(schema)
        return {
            "extracted_facts": facts,
            "relational_schema": schema,
            "sql_ddl": sql_ddl,
            "mermaid_erd": mermaid_erd,
        }
