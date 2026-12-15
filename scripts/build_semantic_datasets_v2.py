"""Build v2 targeted contrastive datasets for Model 1 (NER) and Model 2 (Relation).

Directly addresses the three Model 1 gaps and two Model 2 gaps diagnosed in the v1 audit:
  Model 1 gaps closed:
    1. '<noun> management platform/system/portal' -> ALL O (no compound modifier leak)
    2. '<container> must track/maintain <noun> details/history/records/attendance/inventory' -> ALL O
    3. 'An application/portal maintains <ENTITY> for multiple <ENTITY>' -> container=O, domain=ENTITY
    4. Rich multi-word transactional compound entities ('refund requests', 'support tickets', etc.)
  Model 2 gaps closed:
    1. Intra-sentence cross-entity hard negatives (NO_RELATION between coordinated VP sibling objects
       and indirect action-chain pairs like patient-doctor / appointment-notification).
    2. Preserves Batch 002 human_reviewed provenance tags for weighted training alongside v3_clean.

Outputs:
  - data/processed/semantic_ner_v2/{train,validation,test}.jsonl + summary.json
  - data/processed/semantic_relation_v2/{train,validation,test}.jsonl + summary.json

All newly authored rows are tagged 'candidate_pending_human_review' (never 'human_verified').
Held-out prompts (Bookstore, Tests A-D, Demos, Batch 001) are strictly verified absent.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import AutoTokenizer

from scripts.build_semantic_datasets import (
    BASE_TOKENIZER_PATH,
    EXISTING_NER_DIR,
    EXISTING_REL_DIR,
    FORBIDDEN_HELD_OUT_PHRASES,
    _build_contrastive_specs,
    _load_jsonl,
    _locate_unique_spans,
    _new_provenance,
)
from src.ml.ner.label_alignment import align_spans_to_subwords
from src.ml.relation_transformer.data_preparation import (
    ENTITY_MARKER_TOKENS,
    format_marked_sentence,
)
from src.ml.relation_transformer.prepare_v2 import REL_V2_LABEL2ID

OUT_NER_V2_DIR = Path("data/processed/semantic_ner_v2")
OUT_REL_V2_DIR = Path("data/processed/semantic_relation_v2")
BATCH_001_CSV = Path("data/annotation/manual_review_batch_001.csv")


def _build_v2_extra_specs() -> list[dict]:
    """Additional targeted contrastive docs/pairs closing v1 diagnosed failure categories."""
    return [
        # === TRAIN ADDITIONS: Software compound modifiers, meta-summary tracking O, app-maintains-for-multiple, hard-negative NO_RELATION ===
        {
            "split": "train",
            "scenario_id": "sem2_hr_benefits",
            "domain": "benefits",
            "category": "compound_software_and_meta_tracking",
            "doc_id": "sem2_tr_01",
            "text": "A firm wants to build a benefits management platform. The software should allow staff and supervisors to submit refund requests, file expense reports, and review benefit plans. The firm must track enrollment metrics, staff details, and claim history.",
            "spans": [
                ("staff", "ENTITY", 1),
                ("supervisors", "ENTITY"),
                ("refund requests", "ENTITY"),
                ("expense reports", "ENTITY"),
                ("benefit plans", "ENTITY"),
            ],
            "rels": [
                ("firm", "platform", "NO_RELATION", "A firm wants to build a benefits management platform."),
                ("software", "staff", "NO_RELATION", "The software should allow staff and supervisors to submit refund requests, file expense reports, and review benefit plans."),
                ("refund requests", "expense reports", "NO_RELATION", "The software should allow staff and supervisors to submit refund requests, file expense reports, and review benefit plans."),
                ("expense reports", "benefit plans", "NO_RELATION", "The software should allow staff and supervisors to submit refund requests, file expense reports, and review benefit plans."),
                ("refund requests", "benefit plans", "NO_RELATION", "The software should allow staff and supervisors to submit refund requests, file expense reports, and review benefit plans."),
                ("staff", "refund requests", "UNKNOWN", "The software should allow staff and supervisors to submit refund requests, file expense reports, and review benefit plans."),
            ],
        },
        {
            "split": "train",
            "scenario_id": "sem2_helpdesk",
            "domain": "helpdesk",
            "category": "compound_software_and_meta_tracking",
            "doc_id": "sem2_tr_02",
            "text": "An agency plans to develop a ticket management system where clients open support tickets, upload attachments, and request callbacks. The system should also let agents resolve incidents. The agency must maintain client records, ticket history, and response metrics.",
            "spans": [
                ("clients", "ENTITY"),
                ("support tickets", "ENTITY"),
                ("attachments", "ENTITY"),
                ("callbacks", "ENTITY"),
                ("agents", "ENTITY"),
                ("incidents", "ENTITY"),
            ],
            "rels": [
                ("agency", "system", "NO_RELATION", "An agency plans to develop a ticket management system where clients open support tickets, upload attachments, and request callbacks."),
                ("support tickets", "attachments", "NO_RELATION", "An agency plans to develop a ticket management system where clients open support tickets, upload attachments, and request callbacks."),
                ("support tickets", "callbacks", "NO_RELATION", "An agency plans to develop a ticket management system where clients open support tickets, upload attachments, and request callbacks."),
                ("attachments", "callbacks", "NO_RELATION", "An agency plans to develop a ticket management system where clients open support tickets, upload attachments, and request callbacks."),
                ("system", "agents", "NO_RELATION", "The system should also let agents resolve incidents."),
                ("agents", "incidents", "UNKNOWN", "The system should also let agents resolve incidents."),
            ],
        },
        {
            "split": "train",
            "scenario_id": "sem2_clinic_chain",
            "domain": "veterinary",
            "category": "indirect_chain_hard_negatives",
            "doc_id": "sem2_tr_03",
            "text": "A shelter wants to develop a pet adoption portal where adopters schedule visits with veterinarians and receive reminders. The shelter must maintain adopter details and visit history.",
            "spans": [
                ("adopters", "ENTITY"),
                ("visits", "ENTITY"),
                ("veterinarians", "ENTITY"),
                ("reminders", "ENTITY"),
            ],
            "rels": [
                ("shelter", "portal", "NO_RELATION", "A shelter wants to develop a pet adoption portal where adopters schedule visits with veterinarians and receive reminders."),
                ("adopters", "veterinarians", "NO_RELATION", "A shelter wants to develop a pet adoption portal where adopters schedule visits with veterinarians and receive reminders."),
                ("visits", "reminders", "NO_RELATION", "A shelter wants to develop a pet adoption portal where adopters schedule visits with veterinarians and receive reminders."),
                ("veterinarians", "reminders", "NO_RELATION", "A shelter wants to develop a pet adoption portal where adopters schedule visits with veterinarians and receive reminders."),
                ("adopters", "visits", "UNKNOWN", "A shelter wants to develop a pet adoption portal where adopters schedule visits with veterinarians and receive reminders."),
                ("visits", "veterinarians", "N:1", "A shelter wants to develop a pet adoption portal where adopters schedule visits with veterinarians and receive reminders."),
                ("adopters", "reminders", "UNKNOWN", "A shelter wants to develop a pet adoption portal where adopters schedule visits with veterinarians and receive reminders."),
            ],
        },
        {
            "split": "train",
            "scenario_id": "sem2_vendor_registry",
            "domain": "procurement",
            "category": "app_maintains_for_multiple_orgs",
            "doc_id": "sem2_tr_04",
            "text": "An application must maintain contracts for multiple vendors. Each vendor has a business name, tax number, and billing address. A vendor can supply multiple parts.",
            "spans": [
                ("contracts", "ENTITY"),
                ("vendors", "ENTITY"),
                ("vendor", "ENTITY", 1),
                ("business name", "ATTR"),
                ("tax number", "ATTR"),
                ("billing address", "ATTR"),
                ("vendor", "ENTITY", 2),
                ("parts", "ENTITY"),
            ],
            "rels": [
                ("application", "contracts", "NO_RELATION", "An application must maintain contracts for multiple vendors."),
                ("application", "vendors", "NO_RELATION", "An application must maintain contracts for multiple vendors."),
                ("contracts", "vendors", "N:1", "An application must maintain contracts for multiple vendors."),
                ("vendor", "parts", "1:N", "A vendor can supply multiple parts."),
            ],
        },
        {
            "split": "train",
            "scenario_id": "sem2_school_directory",
            "domain": "school_admin",
            "category": "app_maintains_for_multiple_orgs",
            "doc_id": "sem2_tr_05",
            "text": "A web portal must maintain rosters for multiple schools. Each school has a district code, principal name, and street address. Each school employs multiple teachers.",
            "spans": [
                ("rosters", "ENTITY"),
                ("schools", "ENTITY"),
                ("school", "ENTITY", 1),
                ("district code", "ATTR"),
                ("principal name", "ATTR"),
                ("street address", "ATTR"),
                ("school", "ENTITY", 2),
                ("teachers", "ENTITY"),
            ],
            "rels": [
                ("web portal", "rosters", "NO_RELATION", "A web portal must maintain rosters for multiple schools."),
                ("rosters", "schools", "N:1", "A web portal must maintain rosters for multiple schools."),
                ("school", "teachers", "1:N", "Each school employs multiple teachers."),
            ],
        },
        {
            "split": "train",
            "scenario_id": "sem2_maintenance_ops",
            "domain": "facilities",
            "category": "compound_transactions_and_hard_neg",
            "doc_id": "sem2_tr_06",
            "text": "A campus wants to build a facility management software where residents submit maintenance requests, book study rooms, and pay utility fees. The software should also allow technicians to log service orders. The campus must track equipment inventory, resident details, and repair history.",
            "spans": [
                ("residents", "ENTITY"),
                ("maintenance requests", "ENTITY"),
                ("study rooms", "ENTITY"),
                ("utility fees", "ENTITY"),
                ("technicians", "ENTITY"),
                ("service orders", "ENTITY"),
            ],
            "rels": [
                ("campus", "software", "NO_RELATION", "A campus wants to build a facility management software where residents submit maintenance requests, book study rooms, and pay utility fees."),
                ("maintenance requests", "study rooms", "NO_RELATION", "A campus wants to build a facility management software where residents submit maintenance requests, book study rooms, and pay utility fees."),
                ("maintenance requests", "utility fees", "NO_RELATION", "A campus wants to build a facility management software where residents submit maintenance requests, book study rooms, and pay utility fees."),
                ("study rooms", "utility fees", "NO_RELATION", "A campus wants to build a facility management software where residents submit maintenance requests, book study rooms, and pay utility fees."),
                ("software", "technicians", "NO_RELATION", "The software should also allow technicians to log service orders."),
                ("technicians", "service orders", "UNKNOWN", "The software should also allow technicians to log service orders."),
            ],
        },
        {
            "split": "train",
            "scenario_id": "sem2_saas_tenants",
            "domain": "saas",
            "category": "app_maintains_for_multiple_orgs",
            "doc_id": "sem2_tr_07",
            "text": "A platform must maintain workspaces for multiple organizations. Each organization has a domain slug, billing email, and plan tier. An organization can invite multiple collaborators.",
            "spans": [
                ("workspaces", "ENTITY"),
                ("organizations", "ENTITY"),
                ("organization", "ENTITY", 1),
                ("domain slug", "ATTR"),
                ("billing email", "ATTR"),
                ("plan tier", "ATTR"),
                ("organization", "ENTITY", 2),
                ("collaborators", "ENTITY"),
            ],
            "rels": [
                ("platform", "workspaces", "NO_RELATION", "A platform must maintain workspaces for multiple organizations."),
                ("workspaces", "organizations", "N:1", "A platform must maintain workspaces for multiple organizations."),
                ("organization", "collaborators", "1:N", "An organization can invite multiple collaborators."),
            ],
        },
        {
            "split": "train",
            "scenario_id": "sem2_conference",
            "domain": "conferences",
            "category": "indirect_chain_hard_negatives",
            "doc_id": "sem2_tr_08",
            "text": "A society wants to create an event management website where speakers submit talk proposals, book hotel rooms, and download badges. Attendees can attend sessions with speakers and receive alerts. The society must track attendance, speaker records, and session history.",
            "spans": [
                ("speakers", "ENTITY", 1),
                ("talk proposals", "ENTITY"),
                ("hotel rooms", "ENTITY"),
                ("badges", "ENTITY"),
                ("Attendees", "ENTITY"),
                ("sessions", "ENTITY"),
                ("speakers", "ENTITY", 2),
                ("alerts", "ENTITY"),
            ],
            "rels": [
                ("talk proposals", "hotel rooms", "NO_RELATION", "A society wants to create an event management website where speakers submit talk proposals, book hotel rooms, and download badges."),
                ("talk proposals", "badges", "NO_RELATION", "A society wants to create an event management website where speakers submit talk proposals, book hotel rooms, and download badges."),
                ("Attendees", "speakers", "NO_RELATION", "Attendees can attend sessions with speakers and receive alerts."),
                ("sessions", "alerts", "NO_RELATION", "Attendees can attend sessions with speakers and receive alerts."),
                ("speakers", "alerts", "NO_RELATION", "Attendees can attend sessions with speakers and receive alerts."),
                ("Attendees", "sessions", "UNKNOWN", "Attendees can attend sessions with speakers and receive alerts."),
            ],
        },
        {
            "split": "train",
            "scenario_id": "sem2_nonprofit",
            "domain": "nonprofit",
            "category": "compound_software_and_meta_tracking",
            "doc_id": "sem2_tr_09",
            "text": "A charity wants to build a donor management application where supporters browse campaigns, submit pledge forms, and make donations. The application should also allow coordinators to manage campaign listings. The charity must track donor details, pledge history, and campaign inventory.",
            "spans": [
                ("supporters", "ENTITY"),
                ("campaigns", "ENTITY"),
                ("pledge forms", "ENTITY"),
                ("donations", "ENTITY"),
                ("coordinators", "ENTITY"),
                ("campaign listings", "ENTITY"),
            ],
            "rels": [
                ("charity", "application", "NO_RELATION", "A charity wants to build a donor management application where supporters browse campaigns, submit pledge forms, and make donations."),
                ("campaigns", "pledge forms", "NO_RELATION", "A charity wants to build a donor management application where supporters browse campaigns, submit pledge forms, and make donations."),
                ("pledge forms", "donations", "NO_RELATION", "A charity wants to build a donor management application where supporters browse campaigns, submit pledge forms, and make donations."),
                ("application", "coordinators", "NO_RELATION", "The application should also allow coordinators to manage campaign listings."),
                ("coordinators", "campaign listings", "UNKNOWN", "The application should also allow coordinators to manage campaign listings."),
            ],
        },
        {
            "split": "train",
            "scenario_id": "sem2_recruiting",
            "domain": "recruiting",
            "category": "compound_software_and_meta_tracking",
            "doc_id": "sem2_tr_10",
            "text": "An enterprise plans to launch a candidate tracking portal where applicants browse openings, submit job applications, and book interviews with recruiters. The enterprise must track hiring metrics, applicant records, and interview history.",
            "spans": [
                ("applicants", "ENTITY"),
                ("openings", "ENTITY"),
                ("job applications", "ENTITY"),
                ("interviews", "ENTITY"),
                ("recruiters", "ENTITY"),
            ],
            "rels": [
                ("enterprise", "portal", "NO_RELATION", "An enterprise plans to launch a candidate tracking portal where applicants browse openings, submit job applications, and book interviews with recruiters."),
                ("openings", "job applications", "NO_RELATION", "An enterprise plans to launch a candidate tracking portal where applicants browse openings, submit job applications, and book interviews with recruiters."),
                ("applicants", "recruiters", "NO_RELATION", "An enterprise plans to launch a candidate tracking portal where applicants browse openings, submit job applications, and book interviews with recruiters."),
                ("interviews", "recruiters", "N:1", "An enterprise plans to launch a candidate tracking portal where applicants browse openings, submit job applications, and book interviews with recruiters."),
                ("applicants", "job applications", "UNKNOWN", "An enterprise plans to launch a candidate tracking portal where applicants browse openings, submit job applications, and book interviews with recruiters."),
            ],
        },
        # === VALIDATION ADDITIONS (2 unseen domains) ===
        {
            "split": "validation",
            "scenario_id": "sem2_val_coworking",
            "domain": "coworking",
            "category": "compound_software_and_hard_neg",
            "doc_id": "sem2_val_01",
            "text": "A workspace operator wants to build a desk management application where members book desks, submit access requests, and receive invoices. The operator must track member details and booking history.",
            "spans": [
                ("members", "ENTITY"),
                ("desks", "ENTITY"),
                ("access requests", "ENTITY"),
                ("invoices", "ENTITY"),
            ],
            "rels": [
                ("operator", "application", "NO_RELATION", "A workspace operator wants to build a desk management application where members book desks, submit access requests, and receive invoices."),
                ("desks", "access requests", "NO_RELATION", "A workspace operator wants to build a desk management application where members book desks, submit access requests, and receive invoices."),
                ("access requests", "invoices", "NO_RELATION", "A workspace operator wants to build a desk management application where members book desks, submit access requests, and receive invoices."),
                ("members", "desks", "UNKNOWN", "A workspace operator wants to build a desk management application where members book desks, submit access requests, and receive invoices."),
            ],
        },
        {
            "split": "validation",
            "scenario_id": "sem2_val_franchises",
            "domain": "franchises",
            "category": "app_maintains_for_multiple_orgs",
            "doc_id": "sem2_val_02",
            "text": "A corporate system must maintain budgets for multiple franchises. Each franchise has a store ID, region, and opening date. A franchise employs multiple cashiers.",
            "spans": [
                ("budgets", "ENTITY"),
                ("franchises", "ENTITY"),
                ("franchise", "ENTITY", 1),
                ("store ID", "ATTR"),
                ("region", "ATTR"),
                ("opening date", "ATTR"),
                ("franchise", "ENTITY", 2),
                ("cashiers", "ENTITY"),
            ],
            "rels": [
                ("corporate system", "budgets", "NO_RELATION", "A corporate system must maintain budgets for multiple franchises."),
                ("budgets", "franchises", "N:1", "A corporate system must maintain budgets for multiple franchises."),
                ("franchise", "cashiers", "1:N", "A franchise employs multiple cashiers."),
            ],
        },
        # === HELD-OUT TEST ADDITIONS (4 more strictly unseen domains -> 8 unseen test docs total!) ===
        {
            "split": "test",
            "scenario_id": "sem2_test_marina",
            "domain": "marina",
            "category": "compound_software_and_meta_tracking",
            "doc_id": "sem2_test_05",
            "text": "A harbor authority wants to develop a berth management platform where captains reserve slips, submit fuel orders, and pay docking fees. The platform should also allow inspectors to file safety reports. The harbor authority must track slip inventory, captain details, and docking history.",
            "spans": [
                ("captains", "ENTITY"),
                ("slips", "ENTITY"),
                ("fuel orders", "ENTITY"),
                ("docking fees", "ENTITY"),
                ("inspectors", "ENTITY"),
                ("safety reports", "ENTITY"),
            ],
            "rels": [
                ("harbor authority", "platform", "NO_RELATION", "A harbor authority wants to develop a berth management platform where captains reserve slips, submit fuel orders, and pay docking fees."),
                ("slips", "fuel orders", "NO_RELATION", "A harbor authority wants to develop a berth management platform where captains reserve slips, submit fuel orders, and pay docking fees."),
                ("fuel orders", "docking fees", "NO_RELATION", "A harbor authority wants to develop a berth management platform where captains reserve slips, submit fuel orders, and pay docking fees."),
                ("platform", "inspectors", "NO_RELATION", "The platform should also allow inspectors to file safety reports."),
                ("inspectors", "safety reports", "UNKNOWN", "The platform should also allow inspectors to file safety reports."),
            ],
        },
        {
            "split": "test",
            "scenario_id": "sem2_test_lab",
            "domain": "laboratory",
            "category": "indirect_chain_hard_negatives",
            "doc_id": "sem2_test_06",
            "text": "A biotech lab wants to build a sample management system where researchers book assays with technicians and receive lab alerts. The lab must maintain sample records and assay history.",
            "spans": [
                ("researchers", "ENTITY"),
                ("assays", "ENTITY"),
                ("technicians", "ENTITY"),
                ("lab alerts", "ENTITY"),
            ],
            "rels": [
                ("biotech lab", "system", "NO_RELATION", "A biotech lab wants to build a sample management system where researchers book assays with technicians and receive lab alerts."),
                ("researchers", "technicians", "NO_RELATION", "A biotech lab wants to build a sample management system where researchers book assays with technicians and receive lab alerts."),
                ("assays", "lab alerts", "NO_RELATION", "A biotech lab wants to build a sample management system where researchers book assays with technicians and receive lab alerts."),
                ("technicians", "lab alerts", "NO_RELATION", "A biotech lab wants to build a sample management system where researchers book assays with technicians and receive lab alerts."),
                ("assays", "technicians", "N:1", "A biotech lab wants to build a sample management system where researchers book assays with technicians and receive lab alerts."),
                ("researchers", "assays", "UNKNOWN", "A biotech lab wants to build a sample management system where researchers book assays with technicians and receive lab alerts."),
            ],
        },
        {
            "split": "test",
            "scenario_id": "sem2_test_credit_union",
            "domain": "credit_union",
            "category": "app_maintains_for_multiple_orgs",
            "doc_id": "sem2_test_07",
            "text": "A web application must maintain ledgers for multiple credit unions. Each credit union has a charter number, headquarters city, and phone number. A credit union can serve multiple depositors.",
            "spans": [
                ("ledgers", "ENTITY"),
                ("credit unions", "ENTITY"),
                ("credit union", "ENTITY", 1),
                ("charter number", "ATTR"),
                ("headquarters city", "ATTR"),
                ("phone number", "ATTR"),
                ("credit union", "ENTITY", 2),
                ("depositors", "ENTITY"),
            ],
            "rels": [
                ("web application", "ledgers", "NO_RELATION", "A web application must maintain ledgers for multiple credit unions."),
                ("ledgers", "credit unions", "N:1", "A web application must maintain ledgers for multiple credit unions."),
                ("credit union", "depositors", "1:N", "A credit union can serve multiple depositors."),
            ],
        },
        {
            "split": "test",
            "scenario_id": "sem2_test_cinema",
            "domain": "cinema",
            "category": "genuine_org_and_mn",
            "doc_id": "sem2_test_08",
            "text": "An entertainment group manages multiple independent cinemas. Each cinema has a street address, screen count, and opening hours. Each film can screen at many cinemas, and each cinema can screen many films.",
            "spans": [
                ("entertainment group", "ENTITY"),
                ("cinemas", "ENTITY", 1),
                ("cinema", "ENTITY", 1),
                ("street address", "ATTR"),
                ("screen count", "ATTR"),
                ("opening hours", "ATTR"),
                ("film", "ENTITY"),
                ("cinemas", "ENTITY", 2),
                ("cinema", "ENTITY", 2),
                ("films", "ENTITY"),
            ],
            "rels": [
                ("entertainment group", "cinemas", "1:N", "An entertainment group manages multiple independent cinemas."),
                ("film", "cinemas", "M:N", "Each film can screen at many cinemas, and each cinema can screen many films."),
            ],
        },
    ]


def build_v2_datasets() -> dict[str, object]:
    ner_tok = AutoTokenizer.from_pretrained(str(BASE_TOKENIZER_PATH))
    rel_tok = AutoTokenizer.from_pretrained(str(BASE_TOKENIZER_PATH))
    rel_tok.add_special_tokens({"additional_special_tokens": list(ENTITY_MARKER_TOKENS)})

    batch001_descs = []
    with BATCH_001_CSV.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            batch001_descs.append(row["description"].strip().lower())

    specs = _build_contrastive_specs() + _build_v2_extra_specs()
    # Check zero leakage against held-out prompts AND Batch 001
    for sp in specs:
        low = sp["text"].strip().lower()
        for bad in FORBIDDEN_HELD_OUT_PHRASES:
            if bad in low:
                raise ValueError(f"Leakage detected: {bad!r} in {sp['doc_id']}")
        for b1 in batch001_descs:
            if b1 in low or low in b1:
                raise ValueError(f"Batch 001 leakage detected in {sp['doc_id']}")

    new_ner: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    new_rel: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}

    for spec in specs:
        split = spec["split"]
        raw = spec["text"]
        prov = _new_provenance(spec["category"])
        spans = _locate_unique_spans(raw, spec["spans"])
        aligned = align_spans_to_subwords(raw_text=raw, spans=spans, tokenizer=ner_tok)

        new_ner[split].append(
            {
                "doc_id": spec["doc_id"],
                "domain": spec["domain"],
                "scenario_id": spec["scenario_id"],
                "provenance": prov,
                "experimental_draft_smoke_test": True,
                "raw_text": raw,
                "input_ids": aligned["input_ids"],
                "attention_mask": aligned["attention_mask"],
                "offset_mapping": aligned["offset_mapping"],
                "labels": aligned["labels"],
                "bio_tags": aligned["bio_tags"],
            }
        )

        for idx, (e1_sub, e2_sub, label_str, sent_text) in enumerate(spec["rels"], start=1):
            s_idx = raw.index(sent_text)
            e1_m = re.search(rf"(?<!\w){re.escape(e1_sub)}(?!\w)", sent_text)
            if e1_m is None:
                raise ValueError(f"Missing {e1_sub!r} in {sent_text!r}")
            e1_pos = e1_m.start()
            e2_m = re.search(
                rf"(?<!\w){re.escape(e2_sub)}(?!\w)",
                sent_text[e1_pos + len(e1_sub) :],
            )
            if e2_m is None:
                raise ValueError(f"Missing {e2_sub!r} after {e1_sub!r} in {sent_text!r}")
            e2_pos = e1_pos + len(e1_sub) + e2_m.start()
            e1_span = {"start_char": s_idx + e1_pos, "end_char": s_idx + e1_pos + len(e1_sub), "text": e1_sub}
            e2_span = {"start_char": s_idx + e2_pos, "end_char": s_idx + e2_pos + len(e2_sub), "text": e2_sub}
            marked_text = format_marked_sentence(
                sentence_text=sent_text,
                sentence_start_char=s_idx,
                e1_span=e1_span,
                e2_span=e2_span,
            )
            enc = rel_tok(marked_text, truncation=True, max_length=256)
            new_rel[split].append(
                {
                    "pair_id": f"{spec['doc_id']}_rel_{idx}",
                    "doc_id": spec["doc_id"],
                    "domain": spec["domain"],
                    "sentence_index": 0,
                    "source_entity_id": "ent_src",
                    "target_entity_id": "ent_tgt",
                    "source_entity_name": e1_sub.lower().replace(" ", "_"),
                    "target_entity_name": e2_sub.lower().replace(" ", "_"),
                    "marked_text": marked_text,
                    "label_str": label_str,
                    "label": REL_V2_LABEL2ID[label_str],
                    "input_ids": list(enc["input_ids"]),
                    "attention_mask": list(enc["attention_mask"]),
                    "provenance": prov,
                    "experimental_draft_smoke_test": True,
                    "sample_weight": 0.85,
                }
            )

    orig_ner_train = _load_jsonl(EXISTING_NER_DIR / "train.jsonl")
    orig_ner_val = _load_jsonl(EXISTING_NER_DIR / "validation.jsonl")
    ner_splits = {
        "train": orig_ner_train + new_ner["train"],
        "validation": orig_ner_val + new_ner["validation"],
        "test": new_ner["test"],
    }

    # Verify zero domain/text leakage across new splits
    new_ner_domains = {k: {r["domain"] for r in rows} for k, rows in new_ner.items()}
    assert not (new_ner_domains["train"] & new_ner_domains["test"]), "Domain overlap train/test"
    assert not (new_ner_domains["validation"] & new_ner_domains["test"]), "Domain overlap val/test"

    ner_texts = {k: {r["raw_text"].strip().lower() for r in rows} for k, rows in ner_splits.items()}
    assert not (ner_texts["train"] & ner_texts["validation"]), "NER train/val overlap"
    assert not (ner_texts["train"] & ner_texts["test"]), "NER train/test overlap"
    assert not (ner_texts["validation"] & ner_texts["test"]), "NER val/test overlap"

    orig_rel_train = _load_jsonl(EXISTING_REL_DIR / "train.jsonl")
    orig_rel_val = _load_jsonl(EXISTING_REL_DIR / "validation.jsonl")
    rel_splits = {
        "train": orig_rel_train + new_rel["train"],
        "validation": orig_rel_val + new_rel["validation"],
        "test": new_rel["test"],
    }

    rel_texts = {k: {r["marked_text"].strip().lower() for r in rows} for k, rows in rel_splits.items()}
    assert not (rel_texts["train"] & rel_texts["validation"]), "REL train/val overlap"
    assert not (rel_texts["train"] & rel_texts["test"]), "REL train/test overlap"
    assert not (rel_texts["validation"] & rel_texts["test"]), "REL val/test overlap"

    OUT_NER_V2_DIR.mkdir(parents=True, exist_ok=True)
    ner_summary: dict[str, object] = {"provenance_note": "New records marked candidate_pending_human_review", "splits": {}}
    for sname, rows in ner_splits.items():
        (OUT_NER_V2_DIR / f"{sname}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        ner_summary["splits"][sname] = {
            "num_docs": len(rows),
            "new_contrastive_docs": len(new_ner[sname]),
            "prov_counts": dict(Counter(r["provenance"]["annotation_status"] for r in rows)),
        }
    (OUT_NER_V2_DIR / "summary.json").write_text(json.dumps(ner_summary, indent=2), encoding="utf-8")

    OUT_REL_V2_DIR.mkdir(parents=True, exist_ok=True)
    rel_summary: dict[str, object] = {"provenance_note": "New records marked candidate_pending_human_review", "splits": {}}
    for sname, rows in rel_splits.items():
        (OUT_REL_V2_DIR / f"{sname}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        rel_summary["splits"][sname] = {
            "num_pairs": len(rows),
            "new_contrastive_pairs": len(new_rel[sname]),
            "label_counts": dict(Counter(r["label_str"] for r in rows)),
            "prov_counts": dict(Counter(r["provenance"]["annotation_status"] for r in rows)),
        }
    (OUT_REL_V2_DIR / "summary.json").write_text(json.dumps(rel_summary, indent=2), encoding="utf-8")

    return {"ner_v2": ner_summary, "relation_v2": rel_summary}


if __name__ == "__main__":
    print(json.dumps(build_v2_datasets(), indent=2))
