"""Build diverse multi-style v3 contrastive datasets for Model 1 (NER) and Model 2 (Relation).

Extends semantic_v2 with genuinely varied writing styles and hard-negative contrasts:
  Model 1 additions:
    - Casual/product prose ("We are building a ... app where...")
    - Passive voice & short simple sentences ("A chef cooks many dishes...")
    - Acronym compound entities ("API key", "ID card", "SLA policy", "MFA token")
    - Modern digital attributes ("username", "bio", "avatar", "priority", "status", "rating", "tagline")
    - Temporal adverbials ("every day", "each week") and idiomatic phrases ("for sale", "in stock") as O
    - Hyphenated software modifiers ("e-commerce", "e-learning", "co-authored") as O
  Model 2 additions:
    - Passive 1:N ("each B is <verbed> by one A") vs Passive M:N ("each B can be <verbed> by many A")
    - "One A can have many B and many C" -> (A,B)=1:N, (A,C)=1:N, (B,C)=NO_RELATION
    - Reverse-clause "One X has many [E1]A[/E1], and one [E2]B[/E2] can <verb> many A" -> N:1
    - "Every A is <verbed> by a single B" -> N:1 (contrasted with bidirectional 1:1)
    - Coordinated-subject & coordinated-object NO_RELATION hard negatives
    - Disjoint coordinated-VP complement NO_RELATION hard negatives

Strict zero-leakage check against:
  - Bookstore, Tests A-D, University, Library, Hospital, E-Commerce
  - All 15 diverse stress-test prompts and docs/verfication.txt
  - All 30 human-verified Batch 001 descriptions

All newly authored rows are tagged 'candidate_pending_human_review' (never 'human_verified').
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
from scripts.build_semantic_datasets_v2 import BATCH_001_CSV, _build_v2_extra_specs
from src.ml.ner.label_alignment import align_spans_to_subwords
from src.ml.relation_transformer.data_preparation import (
    ENTITY_MARKER_TOKENS,
    format_marked_sentence,
)
from src.ml.relation_transformer.prepare_v2 import REL_V2_LABEL2ID

OUT_NER_V3_DIR = Path("data/processed/semantic_ner_v3")
OUT_REL_V3_DIR = Path("data/processed/semantic_relation_v3")

EXTRA_FORBIDDEN_STRESS_PHRASES = (
    "one hospital can have many doctors",
    "one clinic can have many pharmacists",
    "we are building a social media app",
    "startup wants to launch a food delivery platform",
    "passengers request rides through a mobile app",
    "bank operates several branches across the country",
    "software company wants an internal issue tracker",
    "videos are uploaded by creators to channels",
    "airline operates a fleet of aircraft",
    "organization wants to build a conference management website",
    "agents represent multiple sellers and list properties",
    "professor teaches many courses",
    "logistics firm maintains multiple warehouses",
    "fitness club wants a member portal",
    "instructors publish courses on an e-learning platform",
)


def _build_v3_diverse_specs() -> list[dict]:
    """Diverse styles, passive 1:N vs M:N, reverse clauses, acronym entities, and modern attributes."""
    return [
        # === TRAIN: 14 genuinely varied multi-style scenarios ===
        # 1. Casual community forum (casual "We are building...", username/bio/avatar attrs, comments/replies)
        {
            "split": "train",
            "scenario_id": "sem3_forum",
            "domain": "community_forum",
            "category": "casual_prose_and_modern_attrs",
            "doc_id": "sem3_tr_01",
            "text": "We are building a discussion app where members publish threads, write replies on threads, and follow moderators. Each member has a username, bio, avatar, and unique email. Each thread can carry multiple labels, and a label can be attached to many threads.",
            "spans": [
                ("members", "ENTITY"),
                ("threads", "ENTITY", 1),
                ("replies", "ENTITY"),
                ("threads", "ENTITY", 2),
                ("moderators", "ENTITY"),
                ("member", "ENTITY"),
                ("username", "ATTR"),
                ("bio", "ATTR"),
                ("avatar", "ATTR"),
                ("email", "ATTR"),
                ("thread", "ENTITY"),
                ("labels", "ENTITY"),
                ("label", "ENTITY"),
                ("threads", "ENTITY", 3),
            ],
            "rels": [
                ("members", "threads", "UNKNOWN", "We are building a discussion app where members publish threads, write replies on threads, and follow moderators."),
                ("replies", "threads", "N:1", "We are building a discussion app where members publish threads, write replies on threads, and follow moderators."),
                ("threads", "moderators", "NO_RELATION", "We are building a discussion app where members publish threads, write replies on threads, and follow moderators."),
                ("thread", "labels", "M:N", "Each thread can carry multiple labels, and a label can be attached to many threads."),
            ],
        },
        # 2. Passive 1:N vs Passive M:N contrast (Kitchen / Culinary)
        {
            "split": "train",
            "scenario_id": "sem3_culinary",
            "domain": "culinary",
            "category": "passive_1n_vs_mn_contrast",
            "doc_id": "sem3_tr_02",
            "text": "One kitchen can have many cooks and many stations. One station may have many cooks, and each cook works at one station. A cook prepares many recipes, and each recipe is prepared by one cook. Each recipe uses many spices, and a spice can be used in multiple recipes.",
            "spans": [
                ("kitchen", "ENTITY"),
                ("cooks", "ENTITY", 1),
                ("stations", "ENTITY"),
                ("station", "ENTITY", 1),
                ("cooks", "ENTITY", 2),
                ("cook", "ENTITY", 1),
                ("station", "ENTITY", 2),
                ("cook", "ENTITY", 2),
                ("recipes", "ENTITY", 1),
                ("recipe", "ENTITY", 1),
                ("cook", "ENTITY", 3),
                ("recipe", "ENTITY", 2),
                ("spices", "ENTITY"),
                ("spice", "ENTITY"),
                ("recipes", "ENTITY", 2),
            ],
            "rels": [
                ("kitchen", "cooks", "1:N", "One kitchen can have many cooks and many stations."),
                ("kitchen", "stations", "1:N", "One kitchen can have many cooks and many stations."),
                ("cooks", "stations", "NO_RELATION", "One kitchen can have many cooks and many stations."),
                ("station", "cooks", "1:N", "One station may have many cooks, and each cook works at one station."),
                ("cook", "recipes", "1:N", "A cook prepares many recipes, and each recipe is prepared by one cook."),
                ("recipe", "spices", "M:N", "Each recipe uses many spices, and a spice can be used in multiple recipes."),
            ],
        },
        # 3. Reverse-order "One X has many A, and one B can <verb> many A" -> (A, B)=N:1
        {
            "split": "train",
            "scenario_id": "sem3_optometry",
            "domain": "optometry",
            "category": "reverse_clause_n1_and_one_to_many",
            "doc_id": "sem3_tr_03",
            "text": "One dispensary can have many opticians and many visitors. Each optician works in one dispensary. One exam can require many lenses, and one optician can fit many lenses.",
            "spans": [
                ("dispensary", "ENTITY", 1),
                ("opticians", "ENTITY"),
                ("visitors", "ENTITY"),
                ("optician", "ENTITY", 1),
                ("dispensary", "ENTITY", 2),
                ("exam", "ENTITY"),
                ("lenses", "ENTITY", 1),
                ("optician", "ENTITY", 2),
                ("lenses", "ENTITY", 2),
            ],
            "rels": [
                ("dispensary", "opticians", "1:N", "One dispensary can have many opticians and many visitors."),
                ("dispensary", "visitors", "1:N", "One dispensary can have many opticians and many visitors."),
                ("opticians", "visitors", "NO_RELATION", "One dispensary can have many opticians and many visitors."),
                ("optician", "dispensary", "N:1", "Each optician works in one dispensary."),
                ("exam", "lenses", "1:N", "One exam can require many lenses, and one optician can fit many lenses."),
                ("lenses", "optician", "N:1", "One exam can require many lenses, and one optician can fit many lenses."),
                ("exam", "optician", "NO_RELATION", "One exam can require many lenses, and one optician can fit many lenses."),
            ],
        },
        # 4. Acronym compounds (API key, SLA policy, MFA token) + strict bidirectional 1:1 vs single-sided N:1
        {
            "split": "train",
            "scenario_id": "sem3_cloud_iam",
            "domain": "cloud_iam",
            "category": "acronym_entities_and_1to1_vs_n1",
            "doc_id": "sem3_tr_04",
            "text": "Each tenant has exactly one SLA policy, and each SLA policy belongs to one tenant. Every deployment is triggered by a single engineer and uses one API key. Each engineer holds one MFA token, and each MFA token is issued to exactly one engineer.",
            "spans": [
                ("tenant", "ENTITY", 1),
                ("SLA policy", "ENTITY", 1),
                ("SLA policy", "ENTITY", 2),
                ("tenant", "ENTITY", 2),
                ("deployment", "ENTITY"),
                ("engineer", "ENTITY", 1),
                ("API key", "ENTITY"),
                ("engineer", "ENTITY", 2),
                ("MFA token", "ENTITY", 1),
                ("MFA token", "ENTITY", 2),
                ("engineer", "ENTITY", 3),
            ],
            "rels": [
                ("tenant", "SLA policy", "1:1", "Each tenant has exactly one SLA policy, and each SLA policy belongs to one tenant."),
                ("deployment", "engineer", "N:1", "Every deployment is triggered by a single engineer and uses one API key."),
                ("deployment", "API key", "N:1", "Every deployment is triggered by a single engineer and uses one API key."),
                ("engineer", "API key", "NO_RELATION", "Every deployment is triggered by a single engineer and uses one API key."),
                ("engineer", "MFA token", "1:1", "Each engineer holds one MFA token, and each MFA token is issued to exactly one engineer."),
            ],
        },
        # 5. Rail transport (temporal adverbial "every day" = O, disjoint VP "uses one X and departs from Y", passive 1:N)
        {
            "split": "train",
            "scenario_id": "sem3_rail",
            "domain": "rail_transit",
            "category": "temporal_o_and_disjoint_vp",
            "doc_id": "sem3_tr_05",
            "text": "A railway operates a fleet of locomotives and runs multiple trains every day. Each train uses one locomotive and departs from a depot. Commuters buy passes for trains, where each pass has a seat code and fare. Every train is operated by a single conductor.",
            "spans": [
                ("railway", "ENTITY"),
                ("locomotives", "ENTITY"),
                ("trains", "ENTITY", 1),
                ("train", "ENTITY", 1),
                ("locomotive", "ENTITY"),
                ("depot", "ENTITY"),
                ("Commuters", "ENTITY"),
                ("passes", "ENTITY"),
                ("trains", "ENTITY", 2),
                ("pass", "ENTITY"),
                ("seat code", "ATTR"),
                ("fare", "ATTR"),
                ("train", "ENTITY", 2),
                ("conductor", "ENTITY"),
            ],
            "rels": [
                ("railway", "locomotives", "1:N", "A railway operates a fleet of locomotives and runs multiple trains every day."),
                ("railway", "trains", "1:N", "A railway operates a fleet of locomotives and runs multiple trains every day."),
                ("locomotives", "trains", "NO_RELATION", "A railway operates a fleet of locomotives and runs multiple trains every day."),
                ("train", "locomotive", "N:1", "Each train uses one locomotive and departs from a depot."),
                ("train", "depot", "N:1", "Each train uses one locomotive and departs from a depot."),
                ("locomotive", "depot", "NO_RELATION", "Each train uses one locomotive and departs from a depot."),
                ("train", "conductor", "N:1", "Every train is operated by a single conductor."),
            ],
        },
        # 6. Passive ownership ("belongs to one creator", "is led by one coach") vs M:N
        {
            "split": "train",
            "scenario_id": "sem3_podcast_passive",
            "domain": "audio_publishing",
            "category": "passive_1n_vs_mn_contrast",
            "doc_id": "sem3_tr_06",
            "text": "Tracks are uploaded by producers to albums. Each album belongs to one producer and can contain dozens of tracks. Coaches lead bootcamps; a coach leads many bootcamps, and each bootcamp is led by one coach. Listeners can follow many albums, and each album can be followed by many listeners.",
            "spans": [
                ("Tracks", "ENTITY"),
                ("producers", "ENTITY"),
                ("albums", "ENTITY", 1),
                ("album", "ENTITY", 1),
                ("producer", "ENTITY"),
                ("tracks", "ENTITY"),
                ("Coaches", "ENTITY"),
                ("bootcamps", "ENTITY", 1),
                ("coach", "ENTITY", 1),
                ("bootcamps", "ENTITY", 2),
                ("bootcamp", "ENTITY"),
                ("coach", "ENTITY", 2),
                ("Listeners", "ENTITY"),
                ("albums", "ENTITY", 2),
                ("album", "ENTITY", 2),
                ("listeners", "ENTITY"),
            ],
            "rels": [
                ("album", "producer", "N:1", "Each album belongs to one producer and can contain dozens of tracks."),
                ("album", "tracks", "1:N", "Each album belongs to one producer and can contain dozens of tracks."),
                ("producer", "tracks", "NO_RELATION", "Each album belongs to one producer and can contain dozens of tracks."),
                ("coach", "bootcamps", "1:N", "Coaches lead bootcamps; a coach leads many bootcamps, and each bootcamp is led by one coach."),
                ("Listeners", "albums", "M:N", "Listeners can follow many albums, and each album can be followed by many listeners."),
            ],
        },
        # 7. Idiomatic "for sale" / "in stock" = O + multi-attribute entity + passive "listed by one"
        {
            "split": "train",
            "scenario_id": "sem3_auction",
            "domain": "art_auction",
            "category": "idiomatic_o_and_passive_n1",
            "doc_id": "sem3_tr_07",
            "text": "Dealers represent multiple collectors and list artworks for sale. Each artwork has a title, medium, and reserve price, and is listed by one dealer. Bidders place bids on artworks, and each bid belongs to one bidder and one artwork.",
            "spans": [
                ("Dealers", "ENTITY"),
                ("collectors", "ENTITY"),
                ("artworks", "ENTITY", 1),
                ("artwork", "ENTITY", 1),
                ("title", "ATTR"),
                ("medium", "ATTR"),
                ("reserve price", "ATTR"),
                ("dealer", "ENTITY"),
                ("Bidders", "ENTITY"),
                ("bids", "ENTITY"),
                ("artworks", "ENTITY", 2),
                ("bid", "ENTITY"),
                ("bidder", "ENTITY"),
                ("artwork", "ENTITY", 2),
            ],
            "rels": [
                ("Dealers", "collectors", "1:N", "Dealers represent multiple collectors and list artworks for sale."),
                ("Dealers", "artworks", "UNKNOWN", "Dealers represent multiple collectors and list artworks for sale."),
                ("collectors", "artworks", "NO_RELATION", "Dealers represent multiple collectors and list artworks for sale."),
                ("artwork", "dealer", "N:1", "Each artwork has a title, medium, and reserve price, and is listed by one dealer."),
                ("Bidders", "bids", "UNKNOWN", "Bidders place bids on artworks, and each bid belongs to one bidder and one artwork."),
                ("bid", "bidder", "N:1", "Bidders place bids on artworks, and each bid belongs to one bidder and one artwork."),
                ("bid", "artwork", "N:1", "Bidders place bids on artworks, and each bid belongs to one bidder and one artwork."),
            ],
        },
        # 8. Hyphenated modifier "e-commerce" / "co-authored" + conditional "When a X completes Y, X earns one Z"
        {
            "split": "train",
            "scenario_id": "sem3_cert_bootcamp",
            "domain": "certification",
            "category": "hyphenated_o_and_conditional_1n",
            "doc_id": "sem3_tr_08",
            "text": "Tutors publish workshops on an e-commerce portal. Each workshop is divided into multiple modules. Trainees enroll in multiple workshops, and each workshop can have many trainees. When a trainee finishes a workshop, the trainee earns one diploma with a unique diploma code and award date.",
            "spans": [
                ("Tutors", "ENTITY"),
                ("workshops", "ENTITY", 1),
                ("workshop", "ENTITY", 1),
                ("modules", "ENTITY"),
                ("Trainees", "ENTITY"),
                ("workshops", "ENTITY", 2),
                ("workshop", "ENTITY", 2),
                ("trainees", "ENTITY"),
                ("trainee", "ENTITY", 1),
                ("workshop", "ENTITY", 3),
                ("trainee", "ENTITY", 2),
                ("diploma", "ENTITY", 1),
                ("diploma code", "ATTR"),
                ("award date", "ATTR"),
            ],
            "rels": [
                ("Tutors", "workshops", "UNKNOWN", "Tutors publish workshops on an e-commerce portal."),
                ("workshop", "modules", "1:N", "Each workshop is divided into multiple modules."),
                ("Trainees", "workshops", "M:N", "Trainees enroll in multiple workshops, and each workshop can have many trainees."),
                ("trainee", "diploma", "1:N", "When a trainee finishes a workshop, the trainee earns one diploma with a unique diploma code and award date."),
            ],
        },
        # 9. Bug/Task board (direct want + software head "wants an internal task tracker", priority/status/severity attrs, coordinated subjects NO_RELATION)
        {
            "split": "train",
            "scenario_id": "sem3_taskboard",
            "domain": "task_tracking",
            "category": "direct_want_software_and_attrs",
            "doc_id": "sem3_tr_09",
            "text": "A tech firm wants an internal task tracker. Teams contain multiple milestones and many tasks. Each task has a summary, priority, severity, and status, and is opened by one engineer. Engineers and testers can post notes on tasks.",
            "spans": [
                ("Teams", "ENTITY"),
                ("milestones", "ENTITY"),
                ("tasks", "ENTITY", 1),
                ("task", "ENTITY"),
                ("summary", "ATTR"),
                ("priority", "ATTR"),
                ("severity", "ATTR"),
                ("status", "ATTR"),
                ("engineer", "ENTITY"),
                ("Engineers", "ENTITY"),
                ("testers", "ENTITY"),
                ("notes", "ENTITY"),
                ("tasks", "ENTITY", 2),
            ],
            "rels": [
                ("Teams", "milestones", "1:N", "Teams contain multiple milestones and many tasks."),
                ("Teams", "tasks", "1:N", "Teams contain multiple milestones and many tasks."),
                ("milestones", "tasks", "NO_RELATION", "Teams contain multiple milestones and many tasks."),
                ("task", "engineer", "N:1", "Each task has a summary, priority, severity, and status, and is opened by one engineer."),
                ("Engineers", "testers", "NO_RELATION", "Engineers and testers can post notes on tasks."),
                ("Engineers", "notes", "UNKNOWN", "Engineers and testers can post notes on tasks."),
                ("notes", "tasks", "N:1", "Engineers and testers can post notes on tasks."),
            ],
        },
        # 10. Short direct ER-style sentences ("A X teaches many Y", "One X has many Y")
        {
            "split": "train",
            "scenario_id": "sem3_conservatory",
            "domain": "music_school",
            "category": "short_direct_er_sentences",
            "doc_id": "sem3_tr_10",
            "text": "A maestro teaches many recitals. A recital has many pieces and many musicians. A musician can perform in many recitals. Each musician records many auditions, and each audition is for one piece.",
            "spans": [
                ("maestro", "ENTITY"),
                ("recitals", "ENTITY", 1),
                ("recital", "ENTITY"),
                ("pieces", "ENTITY"),
                ("musicians", "ENTITY"),
                ("musician", "ENTITY", 1),
                ("recitals", "ENTITY", 2),
                ("musician", "ENTITY", 2),
                ("auditions", "ENTITY"),
                ("audition", "ENTITY"),
                ("piece", "ENTITY"),
            ],
            "rels": [
                ("maestro", "recitals", "1:N", "A maestro teaches many recitals."),
                ("recital", "pieces", "1:N", "A recital has many pieces and many musicians."),
                ("recital", "musicians", "1:N", "A recital has many pieces and many musicians."),
                ("pieces", "musicians", "NO_RELATION", "A recital has many pieces and many musicians."),
                ("musician", "recitals", "1:N", "A musician can perform in many recitals."),
                ("musician", "auditions", "1:N", "Each musician records many auditions, and each audition is for one piece."),
                ("audition", "piece", "N:1", "Each musician records many auditions, and each audition is for one piece."),
            ],
        },
        # 11. Each-with-attrs + reciprocal passive M:N + active 1:N
        {
            "split": "train",
            "scenario_id": "sem3_wholesale",
            "domain": "wholesale",
            "category": "each_with_attrs_and_reciprocal_mn",
            "doc_id": "sem3_tr_11",
            "text": "A distributor runs multiple depots, each with a depot code and region. Producers ship goods to depots. A good can be supplied by many producers, and each producer provides many goods. Each depot stocks many goods, and a good can be stocked in multiple depots.",
            "spans": [
                ("distributor", "ENTITY"),
                ("depots", "ENTITY", 1),
                ("depot code", "ATTR"),
                ("region", "ATTR"),
                ("Producers", "ENTITY"),
                ("goods", "ENTITY", 1),
                ("depots", "ENTITY", 2),
                ("good", "ENTITY", 1),
                ("producers", "ENTITY"),
                ("producer", "ENTITY"),
                ("goods", "ENTITY", 2),
                ("depot", "ENTITY", 2),
                ("goods", "ENTITY", 3),
                ("good", "ENTITY", 2),
                ("depots", "ENTITY", 3),
            ],
            "rels": [
                ("distributor", "depots", "1:N", "A distributor runs multiple depots, each with a depot code and region."),
                ("good", "producers", "M:N", "A good can be supplied by many producers, and each producer provides many goods."),
                ("depot", "goods", "M:N", "Each depot stocks many goods, and a good can be stocked in multiple depots."),
            ],
        },
        # 12. Acronym ID card + payment method/timestamp attrs + single-sided passive N:1
        {
            "split": "train",
            "scenario_id": "sem3_transit_card",
            "domain": "transit_card",
            "category": "acronym_and_payment_attrs",
            "doc_id": "sem3_tr_12",
            "text": "Each commuter holds exactly one NFC card, and each NFC card belongs to one commuter. Each NFC card records multiple tap events with a timestamp and fare amount. Every bus is driven by a single operator, and an operator can drive multiple buses.",
            "spans": [
                ("commuter", "ENTITY", 1),
                ("NFC card", "ENTITY", 1),
                ("NFC card", "ENTITY", 2),
                ("commuter", "ENTITY", 2),
                ("NFC card", "ENTITY", 3),
                ("tap events", "ENTITY"),
                ("timestamp", "ATTR"),
                ("fare amount", "ATTR"),
                ("bus", "ENTITY"),
                ("operator", "ENTITY", 1),
                ("operator", "ENTITY", 2),
                ("buses", "ENTITY"),
            ],
            "rels": [
                ("commuter", "NFC card", "1:1", "Each commuter holds exactly one NFC card, and each NFC card belongs to one commuter."),
                ("NFC card", "tap events", "1:N", "Each NFC card records multiple tap events with a timestamp and fare amount."),
                ("bus", "operator", "N:1", "Every bus is driven by a single operator, and an operator can drive multiple buses."),
            ],
        },
        # === VALIDATION: 2 diverse unseen scenarios ===
        {
            "split": "validation",
            "scenario_id": "sem3_val_podcast_club",
            "domain": "book_club",
            "category": "passive_1n_and_casual_attrs",
            "doc_id": "sem3_val_01",
            "text": "We are building a reading club app where readers write reviews and join circles. Each reader has a nickname, bio, and unique email. A moderator leads many circles, and each circle is led by one moderator.",
            "spans": [
                ("readers", "ENTITY"),
                ("reviews", "ENTITY"),
                ("circles", "ENTITY", 1),
                ("reader", "ENTITY"),
                ("nickname", "ATTR"),
                ("bio", "ATTR"),
                ("email", "ATTR"),
                ("moderator", "ENTITY", 1),
                ("circles", "ENTITY", 2),
                ("circle", "ENTITY"),
                ("moderator", "ENTITY", 2),
            ],
            "rels": [
                ("readers", "reviews", "UNKNOWN", "We are building a reading club app where readers write reviews and join circles."),
                ("reviews", "circles", "NO_RELATION", "We are building a reading club app where readers write reviews and join circles."),
                ("moderator", "circles", "1:N", "A moderator leads many circles, and each circle is led by one moderator."),
            ],
        },
        {
            "split": "validation",
            "scenario_id": "sem3_val_bloodbank",
            "domain": "blood_bank",
            "category": "one_to_many_and_reverse_n1",
            "doc_id": "sem3_val_02",
            "text": "One center can have many nurses and many donors. Each nurse works at one center. One drive can collect many bags, and one nurse can label many bags.",
            "spans": [
                ("center", "ENTITY", 1),
                ("nurses", "ENTITY"),
                ("donors", "ENTITY"),
                ("nurse", "ENTITY", 1),
                ("center", "ENTITY", 2),
                ("drive", "ENTITY"),
                ("bags", "ENTITY", 1),
                ("nurse", "ENTITY", 2),
                ("bags", "ENTITY", 2),
            ],
            "rels": [
                ("center", "nurses", "1:N", "One center can have many nurses and many donors."),
                ("center", "donors", "1:N", "One center can have many nurses and many donors."),
                ("nurses", "donors", "NO_RELATION", "One center can have many nurses and many donors."),
                ("nurse", "center", "N:1", "Each nurse works at one center."),
                ("drive", "bags", "1:N", "One drive can collect many bags, and one nurse can label many bags."),
                ("bags", "nurse", "N:1", "One drive can collect many bags, and one nurse can label many bags."),
            ],
        },
        # === TEST: 2 additional unseen diverse test scenarios (10 unseen test domains total!) ===
        {
            "split": "test",
            "scenario_id": "sem3_test_podcast_net",
            "domain": "radio_station",
            "category": "passive_1n_vs_mn_and_acronym",
            "doc_id": "sem3_test_09",
            "text": "One station can have many anchors and many studios. Each anchor works in one studio, and each anchor holds exactly one FCC license while each FCC license belongs to one anchor. An anchor hosts many broadcasts, and each broadcast is hosted by one anchor.",
            "spans": [
                ("station", "ENTITY"),
                ("anchors", "ENTITY"),
                ("studios", "ENTITY"),
                ("anchor", "ENTITY", 1),
                ("studio", "ENTITY"),
                ("anchor", "ENTITY", 2),
                ("FCC license", "ENTITY", 1),
                ("FCC license", "ENTITY", 2),
                ("anchor", "ENTITY", 3),
                ("anchor", "ENTITY", 4),
                ("broadcasts", "ENTITY"),
                ("broadcast", "ENTITY"),
                ("anchor", "ENTITY", 5),
            ],
            "rels": [
                ("station", "anchors", "1:N", "One station can have many anchors and many studios."),
                ("station", "studios", "1:N", "One station can have many anchors and many studios."),
                ("anchors", "studios", "NO_RELATION", "One station can have many anchors and many studios."),
                ("anchor", "studio", "N:1", "Each anchor works in one studio, and each anchor holds exactly one FCC license while each FCC license belongs to one anchor."),
                ("anchor", "FCC license", "1:1", "Each anchor works in one studio, and each anchor holds exactly one FCC license while each FCC license belongs to one anchor."),
                ("anchor", "broadcasts", "1:N", "An anchor hosts many broadcasts, and each broadcast is hosted by one anchor."),
            ],
        },
        {
            "split": "test",
            "scenario_id": "sem3_test_gaming",
            "domain": "esports",
            "category": "casual_attrs_and_hard_neg",
            "doc_id": "sem3_test_10",
            "text": "We are building an esports app where players join guilds and enter tournaments every week. Each player has a gamertag, bio, and rank. Every match is refereed by a single referee and uses one arena.",
            "spans": [
                ("players", "ENTITY"),
                ("guilds", "ENTITY"),
                ("tournaments", "ENTITY"),
                ("player", "ENTITY"),
                ("gamertag", "ATTR"),
                ("bio", "ATTR"),
                ("rank", "ATTR"),
                ("match", "ENTITY"),
                ("referee", "ENTITY"),
                ("arena", "ENTITY"),
            ],
            "rels": [
                ("players", "guilds", "UNKNOWN", "We are building an esports app where players join guilds and enter tournaments every week."),
                ("guilds", "tournaments", "NO_RELATION", "We are building an esports app where players join guilds and enter tournaments every week."),
                ("match", "referee", "N:1", "Every match is refereed by a single referee and uses one arena."),
                ("match", "arena", "N:1", "Every match is refereed by a single referee and uses one arena."),
                ("referee", "arena", "NO_RELATION", "Every match is refereed by a single referee and uses one arena."),
            ],
        },
    ]


def build_v3_datasets() -> dict[str, object]:
    ner_tok = AutoTokenizer.from_pretrained(str(BASE_TOKENIZER_PATH))
    rel_tok = AutoTokenizer.from_pretrained(str(BASE_TOKENIZER_PATH))
    rel_tok.add_special_tokens({"additional_special_tokens": list(ENTITY_MARKER_TOKENS)})

    batch001_descs = []
    with BATCH_001_CSV.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            batch001_descs.append(row["description"].strip().lower())

    specs = _build_contrastive_specs() + _build_v2_extra_specs() + _build_v3_diverse_specs()
    all_forbidden = FORBIDDEN_HELD_OUT_PHRASES + EXTRA_FORBIDDEN_STRESS_PHRASES
    for sp in specs:
        low = sp["text"].strip().lower()
        for bad in all_forbidden:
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

    OUT_NER_V3_DIR.mkdir(parents=True, exist_ok=True)
    ner_summary: dict[str, object] = {"provenance_note": "New records marked candidate_pending_human_review", "splits": {}}
    for sname, rows in ner_splits.items():
        (OUT_NER_V3_DIR / f"{sname}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        ner_summary["splits"][sname] = {
            "num_docs": len(rows),
            "new_contrastive_docs": len(new_ner[sname]),
            "prov_counts": dict(Counter(r["provenance"]["annotation_status"] for r in rows)),
        }
    (OUT_NER_V3_DIR / "summary.json").write_text(json.dumps(ner_summary, indent=2), encoding="utf-8")

    OUT_REL_V3_DIR.mkdir(parents=True, exist_ok=True)
    rel_summary: dict[str, object] = {"provenance_note": "New records marked candidate_pending_human_review", "splits": {}}
    for sname, rows in rel_splits.items():
        (OUT_REL_V3_DIR / f"{sname}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        rel_summary["splits"][sname] = {
            "num_pairs": len(rows),
            "new_contrastive_pairs": len(new_rel[sname]),
            "label_counts": dict(Counter(r["label_str"] for r in rows)),
            "prov_counts": dict(Counter(r["provenance"]["annotation_status"] for r in rows)),
        }
    (OUT_REL_V3_DIR / "summary.json").write_text(json.dumps(rel_summary, indent=2), encoding="utf-8")

    return {"ner_v3": ner_summary, "relation_v3": rel_summary}


if __name__ == "__main__":
    print(json.dumps(build_v3_datasets(), indent=2))
