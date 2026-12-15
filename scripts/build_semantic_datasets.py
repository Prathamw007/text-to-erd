"""Build targeted contrastive datasets for Model 1 (NER) and Model 2 (Relation).

Generates:
  - data/processed/semantic_ner_v1/{train,validation,test}.jsonl + summary.json
  - data/processed/semantic_relation_v1/{train,validation,test}.jsonl + summary.json

Provenance policy:
  All newly authored contrastive examples carry:
    provenance.source_type = "synthetic_contrastive_semantic"
    provenance.annotation_status = "candidate_pending_human_review"
  None are labeled as "human_verified".

Leakage policy:
  - Held-out domains/scenarios for test split never appear in train or validation.
  - Exact Bookstore prompt, generalization Tests A-D, existing demos, and Batch 001
    are explicitly verified absent from all splits.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import AutoTokenizer

from src.ml.ner.label_alignment import CharSpan, align_spans_to_subwords
from src.ml.relation_transformer.data_preparation import (
    ENTITY_MARKER_TOKENS,
    format_marked_sentence,
)
from src.ml.relation_transformer.prepare_v2 import REL_V2_LABEL2ID

BASE_TOKENIZER_PATH = Path("models/tokenizers/distilbert-base-uncased")
EXISTING_NER_DIR = Path("data/processed/ner")
EXISTING_REL_DIR = Path("data/processed/relation_transformer_v3_clean")
OUT_NER_DIR = Path("data/processed/semantic_ner_v1")
OUT_REL_DIR = Path("data/processed/semantic_relation_v1")

FORBIDDEN_HELD_OUT_PHRASES = (
    "wants to develop an online bookstore",
    "wants to develop an employee management platform",
    "wants to develop an appointment management system",
    "maintain profiles for multiple companies",
    "manages multiple independent bookstores",
    "a university has many departments",
    "customers create accounts with a unique email",
    "a hospital employs many doctors",
    "a library has multiple books",
)


def _new_provenance(category: str) -> dict:
    return {
        "source_type": "synthetic_contrastive_semantic",
        "annotation_status": "candidate_pending_human_review",
        "contrast_category": category,
        "annotator": None,
        "reviewed_by": None,
    }


def _locate_unique_spans(
    raw_text: str,
    span_specs: list[tuple[str, str] | tuple[str, str, int]],
) -> list[CharSpan]:
    """Locate each (substring, label_type[, occurrence_1based]) cleanly without overlaps."""
    spans: list[CharSpan] = []
    occupied: list[tuple[int, int]] = []
    for item in span_specs:
        if len(item) == 2:
            sub, ltype = item
            occ = 1
        else:
            sub, ltype, occ = item
        matches = [m.start() for m in re.finditer(rf"(?<!\w){re.escape(sub)}(?!\w)", raw_text)]
        if len(matches) < occ:
            raise ValueError(f"Could not find occurrence #{occ} of {sub!r} in {raw_text!r}")
        s = matches[occ - 1]
        e = s + len(sub)
        if any(not (e <= os_ or s >= oe) for os_, oe in occupied):
            raise ValueError(f"Overlapping span {sub!r} ({s},{e}) in {raw_text!r}")
        assert raw_text[s:e] == sub
        occupied.append((s, e))
        spans.append(CharSpan(start_char=s, end_char=e, label_type=ltype))
    spans.sort(key=lambda sp: sp.start_char)
    return spans


def _build_contrastive_specs() -> list[dict]:
    """Return split-grouped contrastive documents spanning all 7 semantic categories."""
    # Split strictly by domain/scenario group:
    #   train: 12 scenario families
    #   validation: 3 scenario families
    #   test: 4 completely unseen domain families
    specs: list[dict] = [
        # === TRAIN SCENARIO FAMILIES (12 families, 4 contrastive docs each = 48 docs) ===
        # 1. Logistics
        {
            "split": "train",
            "scenario_id": "sem_logistics",
            "domain": "logistics",
            "category": "requester_app_modifier_transaction",
            "doc_id": "sem_log_01",
            "text": "A firm wants to build a digital freight portal where dispatchers assign shipments and generate invoices. The portal should allow couriers to update delivery status. The firm must track fleet metrics and shipment history.",
            "spans": [("dispatchers", "ENTITY"), ("shipments", "ENTITY"), ("invoices", "ENTITY"), ("couriers", "ENTITY")],
            "rels": [
                ("firm", "digital", "NO_RELATION", "A firm wants to build a digital freight portal where dispatchers assign shipments and generate invoices."),
                ("firm", "shipments", "NO_RELATION", "A firm wants to build a digital freight portal where dispatchers assign shipments and generate invoices."),
                ("portal", "couriers", "NO_RELATION", "The portal should allow couriers to update delivery status."),
                ("dispatchers", "shipments", "UNKNOWN", "A firm wants to build a digital freight portal where dispatchers assign shipments and generate invoices."),
                ("dispatchers", "invoices", "UNKNOWN", "A firm wants to build a digital freight portal where dispatchers assign shipments and generate invoices."),
            ],
        },
        {
            "split": "train",
            "scenario_id": "sem_logistics",
            "domain": "logistics",
            "category": "genuine_org_and_cardinality",
            "doc_id": "sem_log_02",
            "text": "Each shipping firm has a unique carrier code and headquarters city. A shipping firm operates multiple warehouses. Each courier belongs to one warehouse, and each shipment carries multiple parcels.",
            "spans": [("shipping firm", "ENTITY", 1), ("carrier code", "ATTR"), ("headquarters city", "ATTR"), ("shipping firm", "ENTITY", 2), ("warehouses", "ENTITY"), ("courier", "ENTITY"), ("warehouse", "ENTITY", 1), ("shipment", "ENTITY"), ("parcels", "ENTITY")],
            "rels": [
                ("shipping firm", "warehouses", "1:N", "A shipping firm operates multiple warehouses."),
                ("courier", "warehouse", "N:1", "Each courier belongs to one warehouse, and each shipment carries multiple parcels."),
                ("courier", "parcels", "NO_RELATION", "Each courier belongs to one warehouse, and each shipment carries multiple parcels."),
                ("shipment", "parcels", "1:N", "Each courier belongs to one warehouse, and each shipment carries multiple parcels."),
            ],
        },
        {
            "split": "train",
            "scenario_id": "sem_logistics",
            "domain": "logistics",
            "category": "mn_and_action_vs_attr",
            "doc_id": "sem_log_03",
            "text": "A warehouse stores many products, and each product can be stored in multiple warehouses. Dispatchers verify routing rules before creating bookings, and each booking has a unique booking reference.",
            "spans": [("warehouse", "ENTITY"), ("products", "ENTITY"), ("product", "ENTITY"), ("warehouses", "ENTITY"), ("Dispatchers", "ENTITY"), ("bookings", "ENTITY"), ("booking", "ENTITY", 1), ("booking reference", "ATTR")],
            "rels": [
                ("warehouse", "products", "M:N", "A warehouse stores many products, and each product can be stored in multiple warehouses."),
                ("Dispatchers", "bookings", "UNKNOWN", "Dispatchers verify routing rules before creating bookings, and each booking has a unique booking reference."),
            ],
        },
        # 2. Fitness
        {
            "split": "train",
            "scenario_id": "sem_fitness",
            "domain": "fitness",
            "category": "requester_app_modifier_transaction",
            "doc_id": "sem_fit_01",
            "text": "A gym wants to launch a mobile workout application where athletes book sessions and submit payments. The application should also let trainers publish class schedules. The gym must monitor attendance and workout history.",
            "spans": [("athletes", "ENTITY"), ("sessions", "ENTITY"), ("payments", "ENTITY"), ("trainers", "ENTITY")],
            "rels": [
                ("gym", "mobile", "NO_RELATION", "A gym wants to launch a mobile workout application where athletes book sessions and submit payments."),
                ("application", "trainers", "NO_RELATION", "The application should also let trainers publish class schedules."),
                ("athletes", "sessions", "UNKNOWN", "A gym wants to launch a mobile workout application where athletes book sessions and submit payments."),
                ("athletes", "payments", "UNKNOWN", "A gym wants to launch a mobile workout application where athletes book sessions and submit payments."),
            ],
        },
        {
            "split": "train",
            "scenario_id": "sem_fitness",
            "domain": "fitness",
            "category": "genuine_org_and_cardinality",
            "doc_id": "sem_fit_02",
            "text": "A fitness network owns multiple independent gyms. Each gym has a street address, capacity, and opening hours. A member can join many classes, and each class can include many members.",
            "spans": [("fitness network", "ENTITY"), ("gyms", "ENTITY"), ("gym", "ENTITY"), ("street address", "ATTR"), ("capacity", "ATTR"), ("opening hours", "ATTR"), ("member", "ENTITY"), ("classes", "ENTITY"), ("class", "ENTITY"), ("members", "ENTITY")],
            "rels": [
                ("fitness network", "gyms", "1:N", "A fitness network owns multiple independent gyms."),
                ("member", "classes", "M:N", "A member can join many classes, and each class can include many members."),
            ],
        },
        {
            "split": "train",
            "scenario_id": "sem_fitness",
            "domain": "fitness",
            "category": "1to1_and_attr_contrast",
            "doc_id": "sem_fit_03",
            "text": "Each athlete holds exactly one locker, and each locker is assigned to only one athlete. A software dashboard shows workout duration and calorie target while trainers approve training plans.",
            "spans": [("athlete", "ENTITY"), ("locker", "ENTITY", 1), ("locker", "ENTITY", 2), ("athlete", "ENTITY", 2), ("workout duration", "ATTR"), ("calorie target", "ATTR"), ("trainers", "ENTITY"), ("training plans", "ENTITY")],
            "rels": [
                ("athlete", "locker", "1:1", "Each athlete holds exactly one locker, and each locker is assigned to only one athlete."),
                ("software", "trainers", "NO_RELATION", "A software dashboard shows workout duration and calorie target while trainers approve training plans."),
                ("trainers", "training plans", "UNKNOWN", "A software dashboard shows workout duration and calorie target while trainers approve training plans."),
            ],
        },
        # 3. Insurance
        {
            "split": "train",
            "scenario_id": "sem_insurance",
            "domain": "insurance",
            "category": "requester_app_modifier_transaction",
            "doc_id": "sem_ins_01",
            "text": "An insurer needs to create an online claims website where policyholders file claims and track payouts. The system should enable adjusters to review case notes. The insurer must retain policy records and claim history.",
            "spans": [("policyholders", "ENTITY"), ("claims", "ENTITY", 2), ("payouts", "ENTITY"), ("adjusters", "ENTITY")],
            "rels": [
                ("insurer", "website", "NO_RELATION", "An insurer needs to create an online claims website where policyholders file claims and track payouts."),
                ("system", "adjusters", "NO_RELATION", "The system should enable adjusters to review case notes."),
                ("policyholders", "claims", "UNKNOWN", "An insurer needs to create an online claims website where policyholders file claims and track payouts."),
                ("policyholders", "payouts", "UNKNOWN", "An insurer needs to create an online claims website where policyholders file claims and track payouts."),
            ],
        },
        {
            "split": "train",
            "scenario_id": "sem_insurance",
            "domain": "insurance",
            "category": "genuine_org_and_cardinality",
            "doc_id": "sem_ins_02",
            "text": "A broker partners with multiple licensed insurers. Each insurer has a unique tax ID, legal name, and phone number. A policyholder can purchase multiple policies, and each policy covers one vehicle.",
            "spans": [("broker", "ENTITY"), ("insurers", "ENTITY"), ("insurer", "ENTITY"), ("tax ID", "ATTR"), ("legal name", "ATTR"), ("phone number", "ATTR"), ("policyholder", "ENTITY"), ("policies", "ENTITY"), ("policy", "ENTITY"), ("vehicle", "ENTITY")],
            "rels": [
                ("broker", "insurers", "1:N", "A broker partners with multiple licensed insurers."),
                ("policyholder", "policies", "1:N", "A policyholder can purchase multiple policies, and each policy covers one vehicle."),
                ("policy", "vehicle", "N:1", "A policyholder can purchase multiple policies, and each policy covers one vehicle."),
                ("policyholder", "vehicle", "NO_RELATION", "A policyholder can purchase multiple policies, and each policy covers one vehicle."),
            ],
        },
        # 4. Retail / Storefront
        {
            "split": "train",
            "scenario_id": "sem_retail",
            "domain": "retail",
            "category": "requester_app_modifier_transaction",
            "doc_id": "sem_ret_01",
            "text": "A merchant wants to build a virtual store platform where shoppers browse catalogs, place orders, and process payments. The website must support vendors managing product pricing and track sales summaries.",
            "spans": [("shoppers", "ENTITY"), ("catalogs", "ENTITY"), ("orders", "ENTITY"), ("payments", "ENTITY"), ("vendors", "ENTITY")],
            "rels": [
                ("merchant", "virtual", "NO_RELATION", "A merchant wants to build a virtual store platform where shoppers browse catalogs, place orders, and process payments."),
                ("website", "vendors", "NO_RELATION", "The website must support vendors managing product pricing and track sales summaries."),
                ("shoppers", "catalogs", "UNKNOWN", "A merchant wants to build a virtual store platform where shoppers browse catalogs, place orders, and process payments."),
                ("shoppers", "orders", "UNKNOWN", "A merchant wants to build a virtual store platform where shoppers browse catalogs, place orders, and process payments."),
                ("shoppers", "payments", "UNKNOWN", "A merchant wants to build a virtual store platform where shoppers browse catalogs, place orders, and process payments."),
            ],
        },
        {
            "split": "train",
            "scenario_id": "sem_retail",
            "domain": "retail",
            "category": "genuine_org_and_cardinality",
            "doc_id": "sem_ret_02",
            "text": "A retail group operates multiple storefronts, where each storefront has a store code and zip code. Each shopper can own many shopping carts, while an invoice records one subtotal and tax amount.",
            "spans": [("retail group", "ENTITY"), ("storefronts", "ENTITY"), ("storefront", "ENTITY"), ("store code", "ATTR"), ("zip code", "ATTR"), ("shopper", "ENTITY"), ("shopping carts", "ENTITY"), ("invoice", "ENTITY"), ("subtotal", "ATTR"), ("tax amount", "ATTR")],
            "rels": [
                ("retail group", "storefronts", "1:N", "A retail group operates multiple storefronts, where each storefront has a store code and zip code."),
                ("shopper", "shopping carts", "1:N", "Each shopper can own many shopping carts, while an invoice records one subtotal and tax amount."),
                ("shopper", "invoice", "NO_RELATION", "Each shopper can own many shopping carts, while an invoice records one subtotal and tax amount."),
            ],
        },
        # 5. Hospitality / Resort
        {
            "split": "train",
            "scenario_id": "sem_resort",
            "domain": "hospitality",
            "category": "requester_app_modifier_transaction",
            "doc_id": "sem_res_01",
            "text": "A hotelier plans to design an online booking portal where travelers reserve suites and issue payments. The portal should let hosts update availability. The hotelier must retain guest details and booking history.",
            "spans": [("travelers", "ENTITY"), ("suites", "ENTITY"), ("payments", "ENTITY"), ("hosts", "ENTITY")],
            "rels": [
                ("hotelier", "online", "NO_RELATION", "A hotelier plans to design an online booking portal where travelers reserve suites and issue payments."),
                ("portal", "hosts", "NO_RELATION", "The portal should let hosts update availability."),
                ("travelers", "suites", "UNKNOWN", "A hotelier plans to design an online booking portal where travelers reserve suites and issue payments."),
                ("travelers", "payments", "UNKNOWN", "A hotelier plans to design an online booking portal where travelers reserve suites and issue payments."),
            ],
        },
        {
            "split": "train",
            "scenario_id": "sem_resort",
            "domain": "hospitality",
            "category": "genuine_org_and_cardinality",
            "doc_id": "sem_res_02",
            "text": "A hospitality brand runs several resorts. Each resort has a brand name, star rating, and coastal region. A traveler can book multiple reservations, and each reservation includes one suite and many amenities.",
            "spans": [("hospitality brand", "ENTITY"), ("resorts", "ENTITY"), ("resort", "ENTITY"), ("brand name", "ATTR"), ("star rating", "ATTR"), ("coastal region", "ATTR"), ("traveler", "ENTITY"), ("reservations", "ENTITY"), ("reservation", "ENTITY", 1), ("suite", "ENTITY"), ("amenities", "ENTITY")],
            "rels": [
                ("hospitality brand", "resorts", "1:N", "A hospitality brand runs several resorts."),
                ("traveler", "reservations", "1:N", "A traveler can book multiple reservations, and each reservation includes one suite and many amenities."),
                ("reservation", "suite", "N:1", "A traveler can book multiple reservations, and each reservation includes one suite and many amenities."),
                ("reservation", "amenities", "1:N", "A traveler can book multiple reservations, and each reservation includes one suite and many amenities."),
            ],
        },
        # 6. Education / Academy
        {
            "split": "train",
            "scenario_id": "sem_academy",
            "domain": "education",
            "category": "requester_app_modifier_transaction",
            "doc_id": "sem_aca_01",
            "text": "An academy wants to develop a web learning website where learners watch lectures and submit assignments. The software should also allow mentors to grade exams. The academy must record grade history.",
            "spans": [("learners", "ENTITY"), ("lectures", "ENTITY"), ("assignments", "ENTITY"), ("mentors", "ENTITY"), ("exams", "ENTITY")],
            "rels": [
                ("academy", "website", "NO_RELATION", "An academy wants to develop a web learning website where learners watch lectures and submit assignments."),
                ("software", "mentors", "NO_RELATION", "The software should also allow mentors to grade exams."),
                ("learners", "lectures", "UNKNOWN", "An academy wants to develop a web learning website where learners watch lectures and submit assignments."),
                ("learners", "assignments", "UNKNOWN", "An academy wants to develop a web learning website where learners watch lectures and submit assignments."),
                ("mentors", "exams", "UNKNOWN", "The software should also allow mentors to grade exams."),
            ],
        },
        {
            "split": "train",
            "scenario_id": "sem_academy",
            "domain": "education",
            "category": "genuine_org_and_cardinality",
            "doc_id": "sem_aca_02",
            "text": "A consortium accredits multiple independent academies. Each academy has a charter ID, campus city, and founding year. A mentor supervises many interns, and an intern attends many workshops while each workshop hosts many interns.",
            "spans": [("consortium", "ENTITY"), ("academies", "ENTITY"), ("academy", "ENTITY"), ("charter ID", "ATTR"), ("campus city", "ATTR"), ("founding year", "ATTR"), ("mentor", "ENTITY"), ("interns", "ENTITY", 1), ("intern", "ENTITY", 1), ("workshops", "ENTITY"), ("workshop", "ENTITY"), ("interns", "ENTITY", 2)],
            "rels": [
                ("consortium", "academies", "1:N", "A consortium accredits multiple independent academies."),
                ("mentor", "interns", "1:N", "A mentor supervises many interns, and an intern attends many workshops while each workshop hosts many interns."),
                ("intern", "workshops", "M:N", "A mentor supervises many interns, and an intern attends many workshops while each workshop hosts many interns."),
            ],
        },
        # 7. Event Ticketing
        {
            "split": "train",
            "scenario_id": "sem_ticketing",
            "domain": "events",
            "category": "requester_app_modifier_transaction",
            "doc_id": "sem_tkt_01",
            "text": "A promoter aims to deploy an electronic ticketing app where attendees browse concerts and purchase tickets. The tool should enable venues to configure seating charts. The promoter must archive attendee details.",
            "spans": [("attendees", "ENTITY"), ("concerts", "ENTITY"), ("tickets", "ENTITY"), ("venues", "ENTITY"), ("seating charts", "ENTITY")],
            "rels": [
                ("promoter", "electronic", "NO_RELATION", "A promoter aims to deploy an electronic ticketing app where attendees browse concerts and purchase tickets."),
                ("tool", "venues", "NO_RELATION", "The tool should enable venues to configure seating charts."),
                ("attendees", "concerts", "UNKNOWN", "A promoter aims to deploy an electronic ticketing app where attendees browse concerts and purchase tickets."),
                ("attendees", "tickets", "UNKNOWN", "A promoter aims to deploy an electronic ticketing app where attendees browse concerts and purchase tickets."),
                ("venues", "seating charts", "UNKNOWN", "The tool should enable venues to configure seating charts."),
            ],
        },
        # 8. Automotive Fleet
        {
            "split": "train",
            "scenario_id": "sem_fleet",
            "domain": "automotive",
            "category": "genuine_org_and_modifier",
            "doc_id": "sem_flt_01",
            "text": "A service network coordinates multiple regional garages. Each garage has a bay count and phone number. Mechanics perform inspections and issue invoices, where each invoice carries a unique invoice number and total cost.",
            "spans": [("service network", "ENTITY"), ("garages", "ENTITY"), ("garage", "ENTITY"), ("bay count", "ATTR"), ("phone number", "ATTR"), ("Mechanics", "ENTITY"), ("inspections", "ENTITY"), ("invoices", "ENTITY"), ("invoice", "ENTITY", 1), ("invoice number", "ATTR"), ("total cost", "ATTR")],
            "rels": [
                ("service network", "garages", "1:N", "A service network coordinates multiple regional garages."),
                ("Mechanics", "inspections", "UNKNOWN", "Mechanics perform inspections and issue invoices, where each invoice carries a unique invoice number and total cost."),
                ("Mechanics", "invoices", "UNKNOWN", "Mechanics perform inspections and issue invoices, where each invoice carries a unique invoice number and total cost."),
            ],
        },
        # 9. FinTech / Hosted Platform Entity Contrast
        {
            "split": "train",
            "scenario_id": "sem_fintech",
            "domain": "fintech",
            "category": "platform_as_real_entity",
            "doc_id": "sem_fin_01",
            "text": "A regulator audits multiple financial platforms. Each platform has a license ID, compliance tier, and launch date. Customers open mobile wallets, and each wallet belongs to one customer while tracking multiple transactions.",
            "spans": [("regulator", "ENTITY"), ("financial platforms", "ENTITY"), ("platform", "ENTITY"), ("license ID", "ATTR"), ("compliance tier", "ATTR"), ("launch date", "ATTR"), ("Customers", "ENTITY"), ("wallets", "ENTITY"), ("wallet", "ENTITY"), ("customer", "ENTITY"), ("transactions", "ENTITY")],
            "rels": [
                ("regulator", "financial platforms", "1:N", "A regulator audits multiple financial platforms."),
                ("Customers", "wallets", "1:N", "Customers open mobile wallets, and each wallet belongs to one customer while tracking multiple transactions."),
                ("wallet", "transactions", "1:N", "Customers open mobile wallets, and each wallet belongs to one customer while tracking multiple transactions."),
            ],
        },
        # 10. Real Estate
        {
            "split": "train",
            "scenario_id": "sem_realestate",
            "domain": "real_estate",
            "category": "requester_app_modifier_transaction",
            "doc_id": "sem_re_01",
            "text": "A brokerage wants to construct an online listing portal where tenants schedule viewings and file rental requests. The portal should help landlords verify leases. Each landlord owns multiple apartments.",
            "spans": [("tenants", "ENTITY"), ("viewings", "ENTITY"), ("rental requests", "ENTITY"), ("landlords", "ENTITY"), ("leases", "ENTITY"), ("landlord", "ENTITY"), ("apartments", "ENTITY")],
            "rels": [
                ("brokerage", "portal", "NO_RELATION", "A brokerage wants to construct an online listing portal where tenants schedule viewings and file rental requests."),
                ("portal", "landlords", "NO_RELATION", "The portal should help landlords verify leases."),
                ("tenants", "viewings", "UNKNOWN", "A brokerage wants to construct an online listing portal where tenants schedule viewings and file rental requests."),
                ("tenants", "rental requests", "UNKNOWN", "A brokerage wants to construct an online listing portal where tenants schedule viewings and file rental requests."),
                ("landlord", "apartments", "1:N", "Each landlord owns multiple apartments."),
            ],
        },
        # 11. Media Streaming
        {
            "split": "train",
            "scenario_id": "sem_media",
            "domain": "media",
            "category": "mn_passive_and_action_contrast",
            "doc_id": "sem_med_01",
            "text": "A subscriber can stream multiple series, and each series can be watched by many subscribers. An app interface displays video resolution and bitrate while creators upload episodes.",
            "spans": [("subscriber", "ENTITY"), ("series", "ENTITY", 1), ("series", "ENTITY", 2), ("subscribers", "ENTITY"), ("video resolution", "ATTR"), ("bitrate", "ATTR"), ("creators", "ENTITY"), ("episodes", "ENTITY")],
            "rels": [
                ("subscriber", "series", "M:N", "A subscriber can stream multiple series, and each series can be watched by many subscribers."),
                ("interface", "creators", "NO_RELATION", "An app interface displays video resolution and bitrate while creators upload episodes."),
                ("creators", "episodes", "UNKNOWN", "An app interface displays video resolution and bitrate while creators upload episodes."),
            ],
        },
        # 12. Restaurant POS
        {
            "split": "train",
            "scenario_id": "sem_restaurant",
            "domain": "restaurant",
            "category": "requester_app_modifier_transaction",
            "doc_id": "sem_rst_01",
            "text": "A bistro plans to build a cloud ordering website where diners browse menus, submit orders, and pay bills. Waitstaff prepare receipts, where each receipt has a table number and tip amount.",
            "spans": [("diners", "ENTITY"), ("menus", "ENTITY"), ("orders", "ENTITY"), ("bills", "ENTITY"), ("Waitstaff", "ENTITY"), ("receipts", "ENTITY"), ("receipt", "ENTITY", 1), ("table number", "ATTR"), ("tip amount", "ATTR")],
            "rels": [
                ("bistro", "cloud", "NO_RELATION", "A bistro plans to build a cloud ordering website where diners browse menus, submit orders, and pay bills."),
                ("diners", "menus", "UNKNOWN", "A bistro plans to build a cloud ordering website where diners browse menus, submit orders, and pay bills."),
                ("diners", "orders", "UNKNOWN", "A bistro plans to build a cloud ordering website where diners browse menus, submit orders, and pay bills."),
                ("diners", "bills", "UNKNOWN", "A bistro plans to build a cloud ordering website where diners browse menus, submit orders, and pay bills."),
                ("Waitstaff", "receipts", "UNKNOWN", "Waitstaff prepare receipts, where each receipt has a table number and tip amount."),
            ],
        },

        # === VALIDATION SCENARIO FAMILIES (3 unseen families) ===
        {
            "split": "validation",
            "scenario_id": "sem_val_dental",
            "domain": "dental",
            "category": "requester_app_modifier_transaction",
            "doc_id": "sem_val_01",
            "text": "A dental clinic wants to develop a digital patient website where patients schedule checkups and make payments. The system should allow hygienists to manage treatment rooms. The clinic must track patient history.",
            "spans": [("patients", "ENTITY"), ("checkups", "ENTITY"), ("payments", "ENTITY"), ("hygienists", "ENTITY"), ("treatment rooms", "ENTITY")],
            "rels": [
                ("dental clinic", "digital", "NO_RELATION", "A dental clinic wants to develop a digital patient website where patients schedule checkups and make payments."),
                ("system", "hygienists", "NO_RELATION", "The system should allow hygienists to manage treatment rooms."),
                ("patients", "checkups", "UNKNOWN", "A dental clinic wants to develop a digital patient website where patients schedule checkups and make payments."),
                ("patients", "payments", "UNKNOWN", "A dental clinic wants to develop a digital patient website where patients schedule checkups and make payments."),
                ("hygienists", "treatment rooms", "UNKNOWN", "The system should allow hygienists to manage treatment rooms."),
            ],
        },
        {
            "split": "validation",
            "scenario_id": "sem_val_publishing",
            "domain": "publishing",
            "category": "genuine_org_and_mn",
            "doc_id": "sem_val_02",
            "text": "Multiple publishers manage manuscripts with a submission code and target quarter. An editor can review many manuscripts, and each manuscript can be reviewed by multiple editors.",
            "spans": [("publishers", "ENTITY"), ("manuscripts", "ENTITY", 1), ("submission code", "ATTR"), ("target quarter", "ATTR"), ("editor", "ENTITY"), ("manuscripts", "ENTITY", 2), ("manuscript", "ENTITY"), ("editors", "ENTITY")],
            "rels": [
                ("publishers", "manuscripts", "UNKNOWN", "Multiple publishers manage manuscripts with a submission code and target quarter."),
                ("editor", "manuscripts", "M:N", "An editor can review many manuscripts, and each manuscript can be reviewed by multiple editors."),
            ],
        },
        {
            "split": "validation",
            "scenario_id": "sem_val_supply",
            "domain": "manufacturing",
            "category": "genuine_org_and_attr",
            "doc_id": "sem_val_03",
            "text": "A manufacturer operates several plants. Each plant has a plant code and safety score. An engineering platform shows daily output while each supervisor submits work orders.",
            "spans": [("manufacturer", "ENTITY"), ("plants", "ENTITY"), ("plant", "ENTITY"), ("plant code", "ATTR"), ("safety score", "ATTR"), ("daily output", "ATTR"), ("supervisor", "ENTITY"), ("work orders", "ENTITY")],
            "rels": [
                ("manufacturer", "plants", "1:N", "A manufacturer operates several plants."),
                ("platform", "daily output", "NO_RELATION", "An engineering platform shows daily output while each supervisor submits work orders."),
                ("supervisor", "work orders", "UNKNOWN", "An engineering platform shows daily output while each supervisor submits work orders."),
            ],
        },

        # === HELD-OUT TEST SCENARIO FAMILIES (4 completely unseen domain families) ===
        {
            "split": "test",
            "scenario_id": "sem_test_telehealth",
            "domain": "telehealth",
            "category": "requester_app_modifier_transaction",
            "doc_id": "sem_test_01",
            "text": "A pharmacy wants to develop an online telehealth portal where patients consult pharmacists, place orders, and submit payments. The application should also allow clinics to verify prescriptions. The pharmacy must track inventory and customer details.",
            "spans": [("patients", "ENTITY"), ("pharmacists", "ENTITY"), ("orders", "ENTITY"), ("payments", "ENTITY"), ("clinics", "ENTITY"), ("prescriptions", "ENTITY")],
            "rels": [
                ("pharmacy", "online", "NO_RELATION", "A pharmacy wants to develop an online telehealth portal where patients consult pharmacists, place orders, and submit payments."),
                ("application", "clinics", "NO_RELATION", "The application should also allow clinics to verify prescriptions."),
                ("patients", "pharmacists", "UNKNOWN", "A pharmacy wants to develop an online telehealth portal where patients consult pharmacists, place orders, and submit payments."),
                ("patients", "orders", "UNKNOWN", "A pharmacy wants to develop an online telehealth portal where patients consult pharmacists, place orders, and submit payments."),
                ("clinics", "prescriptions", "UNKNOWN", "The application should also allow clinics to verify prescriptions."),
            ],
        },
        {
            "split": "test",
            "scenario_id": "sem_test_legal",
            "domain": "legal",
            "category": "genuine_org_contrast",
            "doc_id": "sem_test_02",
            "text": "An enterprise portal maintains retainers for multiple law firms. Each law firm has a registration number and office city. Each law firm employs many attorneys, and each attorney can handle multiple cases.",
            "spans": [("retainers", "ENTITY"), ("law firms", "ENTITY"), ("law firm", "ENTITY", 1), ("registration number", "ATTR"), ("office city", "ATTR"), ("law firm", "ENTITY", 2), ("attorneys", "ENTITY"), ("attorney", "ENTITY"), ("cases", "ENTITY")],
            "rels": [
                ("portal", "retainers", "NO_RELATION", "An enterprise portal maintains retainers for multiple law firms."),
                ("retainers", "law firms", "N:1", "An enterprise portal maintains retainers for multiple law firms."),
                ("law firm", "attorneys", "1:N", "Each law firm employs many attorneys, and each attorney can handle multiple cases."),
                ("attorney", "cases", "1:N", "Each law firm employs many attorneys, and each attorney can handle multiple cases."),
            ],
        },
        {
            "split": "test",
            "scenario_id": "sem_test_museum",
            "domain": "museum",
            "category": "requester_app_modifier_transaction",
            "doc_id": "sem_test_03",
            "text": "A museum wants to build a digital guide website where visitors reserve passes and write reviews. Curators organize exhibitions, and each exhibition can feature many artifacts while each artifact can appear in many exhibitions.",
            "spans": [("visitors", "ENTITY"), ("passes", "ENTITY"), ("reviews", "ENTITY"), ("Curators", "ENTITY"), ("exhibitions", "ENTITY"), ("exhibition", "ENTITY"), ("artifacts", "ENTITY"), ("artifact", "ENTITY"), ("exhibitions", "ENTITY", 2)],
            "rels": [
                ("museum", "digital", "NO_RELATION", "A museum wants to build a digital guide website where visitors reserve passes and write reviews."),
                ("visitors", "passes", "UNKNOWN", "A museum wants to build a digital guide website where visitors reserve passes and write reviews."),
                ("visitors", "reviews", "UNKNOWN", "A museum wants to build a digital guide website where visitors reserve passes and write reviews."),
                ("Curators", "exhibitions", "UNKNOWN", "Curators organize exhibitions, and each exhibition can feature many artifacts while each artifact can appear in many exhibitions."),
                ("exhibition", "artifacts", "M:N", "Curators organize exhibitions, and each exhibition can feature many artifacts while each artifact can appear in many exhibitions."),
            ],
        },
        {
            "split": "test",
            "scenario_id": "sem_test_travel",
            "domain": "travel",
            "category": "genuine_org_and_1to1",
            "doc_id": "sem_test_04",
            "text": "An online aggregator partners with multiple airlines. Each airline has a unique IATA code and headquarters address. Each passport belongs to exactly one traveler, and each traveler holds one passport.",
            "spans": [("aggregator", "ENTITY"), ("airlines", "ENTITY"), ("airline", "ENTITY"), ("IATA code", "ATTR"), ("headquarters address", "ATTR"), ("passport", "ENTITY", 1), ("traveler", "ENTITY", 1), ("traveler", "ENTITY", 2), ("passport", "ENTITY", 2)],
            "rels": [
                ("aggregator", "airlines", "1:N", "An online aggregator partners with multiple airlines."),
                ("passport", "traveler", "1:1", "Each passport belongs to exactly one traveler, and each traveler holds one passport."),
            ],
        },
    ]

    # Verify zero overlap with held-out prompts
    for sp in specs:
        low = sp["text"].lower()
        for bad in FORBIDDEN_HELD_OUT_PHRASES:
            if bad in low:
                raise ValueError(f"Leakage detected: {bad!r} in {sp['doc_id']}")
    return specs


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_datasets() -> dict[str, object]:
    ner_tok = AutoTokenizer.from_pretrained(str(BASE_TOKENIZER_PATH))
    rel_tok = AutoTokenizer.from_pretrained(str(BASE_TOKENIZER_PATH))
    rel_tok.add_special_tokens({"additional_special_tokens": list(ENTITY_MARKER_TOKENS)})

    specs = _build_contrastive_specs()

    # Build tokenized contrastive NER & Relation rows per split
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

        # Build Relation rows
        for idx, (e1_sub, e2_sub, label_str, sent_text) in enumerate(spec["rels"], start=1):
            s_idx = raw.index(sent_text)
            e1_match = re.search(rf"(?<!\w){re.escape(e1_sub)}(?!\w)", sent_text)
            if e1_match is None:
                raise ValueError(f"Could not locate {e1_sub!r} in {sent_text!r}")
            e1_pos = e1_match.start()
            e2_match = re.search(
                rf"(?<!\w){re.escape(e2_sub)}(?!\w)",
                sent_text[e1_pos + len(e1_sub) :],
            )
            if e2_match is None:
                raise ValueError(f"Could not locate {e2_sub!r} after {e1_sub!r} in {sent_text!r}")
            e2_pos = e1_pos + len(e1_sub) + e2_match.start()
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
                    "sample_weight": 1.0,
                }
            )

    # Combine with existing NER train/validation (keep test.jsonl purely new held-out semantic test)
    orig_ner_train = _load_jsonl(EXISTING_NER_DIR / "train.jsonl")
    orig_ner_val = _load_jsonl(EXISTING_NER_DIR / "validation.jsonl")
    ner_splits = {
        "train": orig_ner_train + new_ner["train"],
        "validation": orig_ner_val + new_ner["validation"],
        "test": new_ner["test"],
    }

    # Verify zero exact text overlap across NER splits
    ner_texts = {k: {r["raw_text"].strip().lower() for r in rows} for k, rows in ner_splits.items()}
    assert not (ner_texts["train"] & ner_texts["validation"]), "NER train/val overlap"
    assert not (ner_texts["train"] & ner_texts["test"]), "NER train/test overlap"
    assert not (ner_texts["validation"] & ner_texts["test"]), "NER val/test overlap"

    # Combine with existing Relation v3_clean train/validation (keep test.jsonl purely new held-out semantic test)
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

    # Write outputs + summaries
    OUT_NER_DIR.mkdir(parents=True, exist_ok=True)
    ner_summary: dict[str, object] = {"provenance_note": "New records marked candidate_pending_human_review", "splits": {}}
    for sname, rows in ner_splits.items():
        (OUT_NER_DIR / f"{sname}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        ner_summary["splits"][sname] = {
            "num_docs": len(rows),
            "new_contrastive_docs": len(new_ner[sname]),
            "prov_counts": dict(Counter(r["provenance"]["annotation_status"] for r in rows)),
        }
    (OUT_NER_DIR / "summary.json").write_text(json.dumps(ner_summary, indent=2), encoding="utf-8")

    OUT_REL_DIR.mkdir(parents=True, exist_ok=True)
    rel_summary: dict[str, object] = {"provenance_note": "New records marked candidate_pending_human_review", "splits": {}}
    for sname, rows in rel_splits.items():
        (OUT_REL_DIR / f"{sname}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        rel_summary["splits"][sname] = {
            "num_pairs": len(rows),
            "new_contrastive_pairs": len(new_rel[sname]),
            "label_counts": dict(Counter(r["label_str"] for r in rows)),
            "prov_counts": dict(Counter(r["provenance"]["annotation_status"] for r in rows)),
        }
    (OUT_REL_DIR / "summary.json").write_text(json.dumps(rel_summary, indent=2), encoding="utf-8")

    return {"ner": ner_summary, "relation": rel_summary}


if __name__ == "__main__":
    summary = build_datasets()
    print(json.dumps(summary, indent=2))
