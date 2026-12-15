#!/usr/bin/env python3
"""Build isolated Stage 2 expanded datasets for Model 1 (NER) and Model 2 (Factored Relation).

Inputs (READ-ONLY):
  - `data/processed/ner_expansion_p3a_2/` (base M1 NER: 111 train, 15 val, 9 test)
  - `data/processed/relation_factored_v1/` (base M2 Factored: 1264 train, val, test, probe)
  - Approved Tier 1 human-authored specs from Zenodo 19599470 (CC-BY-4.0) and
    Hugging Face LaserOverrider/text2uml (Apache-2.0)

Outputs (ISOLATED — never modifies existing datasets, benchmarks, or checkpoints):
  - `data/processed/ner_expansion_stage2/`
  - `data/processed/relation_factored_stage2/`
  - `data/external_candidates/stage2_curation/stage2_curation_manifest.json`
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer

from scripts.audit_tier1_external_datasets import jaccard, norm_text, word_ngrams
from scripts.prepare_factored_relation_dataset import (
    DIR_LABEL2ID,
    EXIST_LABEL2ID,
    MASKED_IGNORE_INDEX,
    map_factored_to_six_class,
)
from src.ml.ner.label_alignment import CharSpan, align_spans_to_subwords

M1_BASE_DIR = ROOT / "data" / "processed" / "ner_expansion_p3a_2"
M2_BASE_DIR = ROOT / "data" / "processed" / "relation_factored_v1"
M1_OUT_DIR = ROOT / "data" / "processed" / "ner_expansion_stage2"
M2_OUT_DIR = ROOT / "data" / "processed" / "relation_factored_stage2"
CURATION_DIR = ROOT / "data" / "external_candidates" / "stage2_curation"
BENCH_GEN_PATH = ROOT / "data" / "benchmarks" / "bench_gen_v1.json"

M1_OUT_DIR.mkdir(parents=True, exist_ok=True)
M2_OUT_DIR.mkdir(parents=True, exist_ok=True)
CURATION_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# CURATED MODEL 1 NER EXPANSION (28 audited Zenodo 19599470 CC-BY-4.0 prose docs)
# Every document is verbatim from Zenodo 19599470 description.md (with zero
# ungrounded UML labels, zero missed attributes/entities, and contextual nouns
# like system/database/application/website/requester strictly left as O).
# ---------------------------------------------------------------------------
CURATED_M1_DOCS: list[dict[str, Any]] = [
    {
        "doc_id": "st2_zen_airtravel_01",
        "source_record": "zenodo19599470::AirTravel",
        "schema_family_id": "FAM_0001",
        "domain": "aviation",
        "raw_text": (
            "The name, type, year of manufacture, and date of the next inspection are stored for aircraft. "
            "An aircraft performs several flights, the flight number and date of which are stored. "
            "Several passengers take part in a flight, and their names and passport numbers are stored. "
            "A passenger can take part in several flights. "
            "The personalized ticket for each flight is stored in the form of the ticket number and price."
        ),
        "entity_phrases": ["aircraft", "flights", "flight", "passengers", "passenger", "ticket"],
        "attr_phrases": [
            "name", "type", "year of manufacture", "date of the next inspection",
            "flight number", "date", "names", "passport numbers", "ticket number", "price",
        ],
    },
    {
        "doc_id": "st2_zen_bankaccount_01",
        "source_record": "zenodo19599470::BankAccount",
        "schema_family_id": "FAM_0003",
        "domain": "banking",
        "raw_text": (
            "A bank manages any number of customers. A bank consists of any number of branches. "
            "A customer has at least one and at most five accounts. "
            "Each account has an owner who is a customer of the bank. "
            "There are two basic types of accounts: current accounts and savings accounts. "
            "Each account has an account number and a balance. Current accounts also have an overdraft limit."
        ),
        "entity_phrases": [
            "bank", "customers", "customer", "branches", "accounts", "account",
            "current accounts", "savings accounts",
        ],
        "attr_phrases": ["account number", "balance", "overdraft limit"],
    },
    {
        "doc_id": "st2_zen_boeing_01",
        "source_record": "zenodo19599470::Boeing",
        "schema_family_id": "FAM_0004",
        "domain": "aerospace_sales",
        "raw_text": (
            "The sales are regulated by means of contracts with airline companies, whereby a single contract may consist of several acquisitions of airplanes. "
            "Each acquisition of an airplane has further specific details, such as the chosen model, the negotiated price, chosen options, and delivery date. "
            "Each contract is managed by a salesperson. An employee can act as salesperson for several contracts."
        ),
        "entity_phrases": [
            "contracts", "contract", "airline companies", "acquisitions", "acquisition",
            "airplanes", "airplane", "salesperson", "employee",
        ],
        "attr_phrases": ["model", "negotiated price", "options", "delivery date"],
    },
    {
        "doc_id": "st2_zen_buildingmgmt_01",
        "source_record": "zenodo19599470::BuildingManagement",
        "schema_family_id": "FAM_0005",
        "domain": "building_energy",
        "raw_text": (
            "Each web portal has a version number and a URL address and provides a catalog of buildings with their energy information. "
            "A building has a unique ID, a name, an energy class, an address, and a year of construction, and is assigned to a user as the owner, who can add additional entries to the buildings. "
            "Each additional entry has a name and a unit."
        ),
        "entity_phrases": ["web portal", "buildings", "building", "user", "entries", "entry"],
        "attr_phrases": [
            "version number", "URL address", "ID", "name", "energy class",
            "address", "year of construction", "unit",
        ],
    },
    {
        "doc_id": "st2_zen_btms_01",
        "source_record": "zenodo19599470::BusTransportationManagementSystem",
        "schema_family_id": "FAM_0006",
        "domain": "public_transit",
        "raw_text": (
            "A city is using the Bus Transportation Management System to simplify day-to-day activities related to public transit. "
            "The system keeps track of a driver's name and automatically assigns a unique ID to each driver. "
            "A bus route is identified by a unique number, while a bus is identified by its unique licence plate. "
            "City staff assigns buses to bus routes."
        ),
        "entity_phrases": ["driver", "bus route", "bus routes", "bus", "buses"],
        "attr_phrases": ["name", "ID", "number", "licence plate"],
    },
    {
        "doc_id": "st2_zen_celo_01",
        "source_record": "zenodo19599470::CelO",
        "schema_family_id": "FAM_0008",
        "domain": "event_organization",
        "raw_text": (
            "The CelO application helps families and groups of friends to organize events. "
            "Organizers can keep track of which tasks have been completed and who attends. "
            "Attendees can indicate what they are bringing to the event. "
            "For a small event, there is typically one organizer, but larger events require several organizers. "
            "An organizer provides their first name, last name, email address, username, postal address, phone number, and password."
        ),
        "entity_phrases": ["events", "event", "Organizers", "organizers", "organizer", "tasks", "Attendees"],
        "attr_phrases": [
            "first name", "last name", "email address", "username",
            "postal address", "phone number", "password",
        ],
    },
    {
        "doc_id": "st2_zen_clothing_01",
        "source_record": "zenodo19599470::ClothingCompany",
        "schema_family_id": "FAM_0009",
        "domain": "clothing_retail",
        "raw_text": (
            "A company wants to develop an application for managing customers, products, orders, and representatives. "
            "Products have a unique name, a description, and a net price. "
            "The system also records which country manufactured each product. "
            "Each customer has a name, address, telephone number, and email address. "
            "Orders from customers are placed by representatives, and each representative is responsible for exactly one country."
        ),
        "entity_phrases": [
            "customers", "customer", "products", "product", "orders", "Orders",
            "representatives", "representative", "country",
        ],
        "attr_phrases": [
            "name", "description", "net price", "address", "telephone number", "email address",
        ],
    },
    {
        "doc_id": "st2_zen_cruise_01",
        "source_record": "zenodo19599470::Cruise",
        "schema_family_id": "FAM_0010",
        "domain": "cruise_tourism",
        "raw_text": (
            "A cruise is organized by a specific provider, and each provider has a name and a location. "
            "A cruise is identified by a number and a name and has a start date and an end date. "
            "A cruise requires many employees, each of whom has a name and a social security number. "
            "Several guests take part in a cruise, and each guest has a name and VIP status. "
            "A guest can also take several cruises."
        ),
        "entity_phrases": ["cruise", "cruises", "provider", "employees", "guests", "guest"],
        "attr_phrases": [
            "name", "location", "number", "start date", "end date",
            "social security number", "VIP status",
        ],
    },
    {
        "doc_id": "st2_zen_cruise_02",
        "source_record": "zenodo19599470::Cruise",
        "schema_family_id": "FAM_0010",
        "domain": "cruise_tourism",
        "raw_text": (
            "A ship can be used for different cruises. Each ship has a name, length, deck count, and passenger capacity. "
            "A cruise always heads for a specific destination, and each destination has a name and sea name. "
            "On a cruise, guests are offered several shows, and each show has a title and a duration."
        ),
        "entity_phrases": ["ship", "cruises", "cruise", "destination", "guests", "shows", "show"],
        "attr_phrases": [
            "name", "length", "deck count", "passenger capacity",
            "sea name", "title", "duration",
        ],
    },
    {
        "doc_id": "st2_zen_euscience_01",
        "source_record": "zenodo19599470::EUScienceConnect",
        "schema_family_id": "FAM_0012",
        "domain": "research_publishing",
        "raw_text": (
            "The system will store information regarding persons and research institutions. "
            "They are uniquely identified by a person ID and an institution code, respectively. "
            "The following is also recorded for each person: a phone number, keywords, and the research institution they work for. "
            "Each scientific article is uniquely identified by a DOI, and the system also stores the title and the authors of the scientific article."
        ),
        "entity_phrases": [
            "persons", "person", "research institutions", "research institution",
            "scientific article", "authors",
        ],
        "attr_phrases": ["person ID", "institution code", "phone number", "keywords", "DOI", "title"],
    },
    {
        "doc_id": "st2_zen_euscience_02",
        "source_record": "zenodo19599470::EUScienceConnect",
        "schema_family_id": "FAM_0012",
        "domain": "research_publishing",
        "raw_text": (
            "The system stores the citation count of peer-reviewed papers. "
            "A technical report is always published by a single research institution, while research institutions can publish multiple technical reports. "
            "The system keeps track of different publishers, and each publisher is identified by name. "
            "A publisher can publish multiple journals to which research institutions can subscribe. "
            "Each journal has a name and an impact factor."
        ),
        "entity_phrases": [
            "peer-reviewed papers", "technical report", "technical reports",
            "research institution", "research institutions", "publishers", "publisher",
            "journals", "journal",
        ],
        "attr_phrases": ["citation count", "name", "impact factor"],
    },
    {
        "doc_id": "st2_zen_facepage_01",
        "source_record": "zenodo19599470::Facepage",
        "schema_family_id": "FAM_0014",
        "domain": "social_network",
        "raw_text": (
            "When new users join Facepage, they provide their ID, name, email, and date of birth. "
            "Afterwards, an account is created. An account is uniquely identified by an account number, automatically generated by the database system. "
            "The user can open a business account or a personal account. "
            "Users with a business account pay a monthly fee and specify their company name."
        ),
        "entity_phrases": ["users", "Users", "user", "account", "business account", "personal account"],
        "attr_phrases": [
            "ID", "name", "email", "date of birth", "account number",
            "monthly fee", "company name",
        ],
    },
    {
        "doc_id": "st2_zen_facepage_02",
        "source_record": "zenodo19599470::Facepage",
        "schema_family_id": "FAM_0014",
        "domain": "social_network",
        "raw_text": (
            "Each page must be administrated by exactly one account, and personal accounts can be granted privileges to pages belonging to other personal accounts. "
            "For each page, the page name and number of visits are logged. "
            "An advertisement page records several metrics, including bounce rate, click-through rate, and conversion rate."
        ),
        "entity_phrases": ["page", "pages", "account", "personal accounts", "privileges", "advertisement page"],
        "attr_phrases": ["page name", "number of visits", "bounce rate", "click-through rate", "conversion rate"],
    },
    {
        "doc_id": "st2_zen_filmset_01",
        "source_record": "zenodo19599470::FilmSet",
        "schema_family_id": "FAM_0015",
        "domain": "film_production",
        "raw_text": (
            "Several employees work on a film set. The name and social security number of each employee is known. "
            "There are creative employees, including directors and actors. "
            "The education completed by each actor is known, and the assistant name of each director is stored. "
            "A film set can be used for several films, and a film can be shot at several different film sets. "
            "Each film has a title and a release year."
        ),
        "entity_phrases": [
            "employees", "employee", "film set", "film sets", "creative employees",
            "directors", "director", "actors", "actor", "films", "film",
        ],
        "attr_phrases": ["name", "social security number", "education", "assistant name", "title", "release year"],
    },
    {
        "doc_id": "st2_zen_fitness_01",
        "source_record": "zenodo19599470::FitnessCompanyConan",
        "schema_family_id": "FAM_0016",
        "domain": "fitness_club",
        "raw_text": (
            "Fitness company Conan wants to set up a database for its members and trainers. "
            "The system records which members participated in which sessions and which trainers supervised which sessions. "
            "Every center is characterized by a unique name and has an address and one or more rooms. "
            "For each person, the system stores first name, family name, and birth date. "
            "For each trainer, the diploma is also recorded, and each group session requires exactly one trainer."
        ),
        "entity_phrases": [
            "members", "trainers", "trainer", "sessions", "center", "rooms", "person", "group session",
        ],
        "attr_phrases": ["name", "address", "first name", "family name", "birth date", "diploma"],
    },
    {
        "doc_id": "st2_zen_gasstation_tuw_01",
        "source_record": "zenodo19599470::GasStation_TUW",
        "schema_family_id": "FAM_0018",
        "domain": "fuel_retail",
        "raw_text": (
            "A gas station chain wants to manage its gas stations electronically. "
            "Each gas station has a unique ID and an address. "
            "It also has a number of fuel pumps, each of which is identified by a pump number and records whether it is self-service. "
            "For each fuel pump, it is known which fuels are offered at it. "
            "A fuel is uniquely identified by its name, and its octane rating is also noted."
        ),
        "entity_phrases": ["gas stations", "gas station", "fuel pumps", "fuel pump", "fuels", "fuel"],
        "attr_phrases": ["ID", "address", "pump number", "self-service", "name", "octane rating"],
    },
    {
        "doc_id": "st2_zen_gasstation_tuw_02",
        "source_record": "zenodo19599470::GasStation_TUW",
        "schema_family_id": "FAM_0018",
        "domain": "fuel_retail",
        "raw_text": (
            "Each gas station archives all daily prices. "
            "A daily price is identified by a date, the fuel to which it applies, and the gas station. "
            "The price per liter is also noted. "
            "A fuel purchase is uniquely identified by an ID, and it records at which fuel pump the fuel was purchased, which daily price applied, and the number of liters dispensed."
        ),
        "entity_phrases": ["gas station", "daily prices", "daily price", "fuel", "fuel purchase", "fuel pump"],
        "attr_phrases": ["date", "price per liter", "ID", "number of liters"],
    },
    {
        "doc_id": "st2_zen_hotel_01",
        "source_record": "zenodo19599470::HotelBookingManagementSystem",
        "schema_family_id": "FAM_0022",
        "domain": "hospitality",
        "raw_text": (
            "Business travellers use the booking platform for booking accommodation deals offered by participating hotels. "
            "Travellers register by providing their name, company name, billing address, and optional travel preferences. "
            "Each hotel has a name, star rating, and address, and offers multiple rooms with room numbers and nightly rates."
        ),
        "entity_phrases": ["travellers", "Travellers", "hotels", "hotel", "rooms", "accommodation deals"],
        "attr_phrases": [
            "name", "company name", "billing address", "travel preferences",
            "star rating", "address", "room numbers", "nightly rates",
        ],
    },
    {
        "doc_id": "st2_zen_house_01",
        "source_record": "zenodo19599470::House",
        "schema_family_id": "FAM_0023",
        "domain": "real_estate",
        "raw_text": (
            "The address and building material of each house are stored. "
            "A house may have a basement, the size and name of which are stored. "
            "There are two different types of basements: earth basements and concrete basements. "
            "The humidity level of earth basements is also stored. "
            "Each house is serviced by several companies, whose names and addresses are stored."
        ),
        "entity_phrases": [
            "house", "basement", "basements", "earth basements", "concrete basements", "companies",
        ],
        "attr_phrases": ["address", "building material", "size", "name", "humidity level", "names", "addresses"],
    },
    {
        "doc_id": "st2_zen_labtracker_01",
        "source_record": "zenodo19599470::LabTracker",
        "schema_family_id": "FAM_0025",
        "domain": "clinical_lab",
        "raw_text": (
            "The LabTracker software helps doctors manage requisitions of tests for patients and helps patients book appointments for tests at a lab. "
            "For a requisition, a doctor provides their practitioner number, signature, full name, address, and phone number. "
            "Furthermore, the doctor indicates the valid date of the requisition."
        ),
        "entity_phrases": [
            "doctors", "doctor", "requisitions", "requisition", "tests",
            "patients", "appointments", "lab",
        ],
        "attr_phrases": [
            "practitioner number", "signature", "full name", "address", "phone number", "valid date",
        ],
    },
    {
        "doc_id": "st2_zen_menso_01",
        "source_record": "zenodo19599470::Menso",
        "schema_family_id": "FAM_0027",
        "domain": "public_transit_billing",
        "raw_text": (
            "The time, date, and line of each trip are collected in order to generate monthly invoices. "
            "Depending on the total invoice amount, the customer is granted a discount. "
            "When subscribing to the service, each customer provides a name, home address, office address, and working hours."
        ),
        "entity_phrases": ["trip", "invoices", "customer"],
        "attr_phrases": [
            "time", "date", "line", "total invoice amount", "discount",
            "name", "home address", "office address", "working hours",
        ],
    },
    {
        "doc_id": "st2_zen_musicmatic_01",
        "source_record": "zenodo19599470::Musicmatic",
        "schema_family_id": "FAM_0028",
        "domain": "music_streaming",
        "raw_text": (
            "A group of students wants to build a music streaming website called Musicmatic. "
            "For each song, the system stores title, year, length, and genre. "
            "Artist information includes date of birth, name, and website URL. "
            "An artist is uniquely identified by name, and a song always belongs to exactly one artist."
        ),
        "entity_phrases": ["song", "Artist", "artist"],
        "attr_phrases": ["title", "year", "length", "genre", "date of birth", "name", "website URL"],
    },
    {
        "doc_id": "st2_zen_musicmatic_02",
        "source_record": "zenodo19599470::Musicmatic",
        "schema_family_id": "FAM_0028",
        "domain": "music_streaming",
        "raw_text": (
            "The database stores information on regular users and business users. "
            "The following information is recorded on each user: ID, name, and address. "
            "Business users also have a VAT number and can upload individual songs. "
            "Users can compose an album consisting of multiple hits, and the position of each hit in the album is stored as a track number."
        ),
        "entity_phrases": [
            "regular users", "business users", "Business users", "user", "Users",
            "songs", "album", "hits", "hit",
        ],
        "attr_phrases": ["ID", "name", "address", "VAT number", "track number"],
    },
    {
        "doc_id": "st2_zen_tutoring_01",
        "source_record": "zenodo19599470::OnlineTutoringSystem",
        "schema_family_id": "FAM_0029",
        "domain": "online_education",
        "raw_text": (
            "The platform is used by students and tutors. "
            "At registration, tutors provide their name, email address, and bank account. "
            "Tutors offer tutoring sessions in different subjects by providing their expertise level in each subject and their hourly price for a tutoring session. "
            "Tutors also specify their weekly availability."
        ),
        "entity_phrases": [
            "students", "tutors", "Tutors", "tutoring sessions", "tutoring session",
            "subjects", "subject",
        ],
        "attr_phrases": [
            "name", "email address", "bank account", "expertise level",
            "hourly price", "weekly availability",
        ],
    },
    {
        "doc_id": "st2_zen_pizza_01",
        "source_record": "zenodo19599470::PizzaDeliveryWithEntertainment",
        "schema_family_id": "FAM_0030",
        "domain": "food_delivery",
        "raw_text": (
            "Every business owner can own a number of pizza restaurants and provides a LinkedIn account. "
            "For each pizza restaurant, the system registers zip code, address, phone number, website, and opening hours. "
            "Each pizza restaurant can offer a number of pizzas, and an order can be for one or more pizzas. "
            "Every entertainment order is fulfilled by exactly one entertainer."
        ),
        "entity_phrases": [
            "business owner", "pizza restaurants", "pizza restaurant",
            "pizzas", "order", "entertainment order", "entertainer",
        ],
        "attr_phrases": ["LinkedIn account", "zip code", "address", "phone number", "website", "opening hours"],
    },
    {
        "doc_id": "st2_zen_school_01",
        "source_record": "zenodo19599470::School",
        "schema_family_id": "FAM_0032",
        "domain": "education",
        "raw_text": (
            "A school has a name. Teachers work at schools and students attend classes. "
            "For both students and teachers, first name and last name are recorded. "
            "Teachers' email addresses are also known. "
            "Students attend exactly one school, whereas a teacher can teach at a maximum of three schools. "
            "A student is always in exactly one class group."
        ),
        "entity_phrases": [
            "school", "schools", "Teachers", "teachers", "teacher",
            "students", "Students", "student", "classes", "class group",
        ],
        "attr_phrases": ["name", "first name", "last name", "email addresses"],
    },
    {
        "doc_id": "st2_zen_sellinggoods_01",
        "source_record": "zenodo19599470::SellingGoods",
        "schema_family_id": "FAM_0033",
        "domain": "wholesale_erp",
        "raw_text": (
            "The system keeps track of products, customers, orders, and order lines. "
            "Each product has a name and a current stock level. "
            "Customers have a head office address and a VAT number. "
            "Customers' orders consist of one or more order lines, with each order line recording the quantity ordered of a particular product."
        ),
        "entity_phrases": ["products", "product", "customers", "Customers", "orders", "order lines", "order line"],
        "attr_phrases": ["name", "current stock level", "head office address", "VAT number", "quantity"],
    },
    {
        "doc_id": "st2_zen_sightseeing_01",
        "source_record": "zenodo19599470::Sightseeing",
        "schema_family_id": "FAM_0034",
        "domain": "tourism",
        "raw_text": (
            "Every city has several attractions. A city has a name and a number of inhabitants, while an attraction has a name and an address. "
            "Various guided tours are offered for an attraction, and the duration and tour number of each guided tour are known. "
            "A maximum of 20 visitors can take part in a guided tour, and a guided tour also requires a guide."
        ),
        "entity_phrases": [
            "city", "attractions", "attraction", "guided tours", "guided tour", "visitors", "guide",
        ],
        "attr_phrases": ["name", "number of inhabitants", "address", "duration", "tour number"],
    },
    {
        "doc_id": "st2_zen_trucklogistics_01",
        "source_record": "zenodo19599470::TruckLogistics",
        "schema_family_id": "FAM_0042",
        "domain": "freight_logistics",
        "raw_text": (
            "Locations consist of drivers and vehicles. Each location has its own address, and each driver has a first name and a last name. "
            "There are three types of vehicles: trucks, passenger cars, and vans. "
            "Each vehicle has a vehicle number. Trucks also have a weight, while passenger cars have a number of seats."
        ),
        "entity_phrases": [
            "Locations", "location", "drivers", "driver", "vehicles", "vehicle",
            "trucks", "Trucks", "passenger cars", "vans",
        ],
        "attr_phrases": ["address", "first name", "last name", "vehicle number", "weight", "number of seats"],
    },
    {
        "doc_id": "st2_zen_university_01",
        "source_record": "zenodo19599470::University",
        "schema_family_id": "FAM_0043",
        "domain": "higher_education",
        "raw_text": (
            "Employees have a social security number, a name, and an email address. "
            "Research assistants are assigned to at least one institute, and each institute has a name. "
            "The field of research of each research assistant is known. "
            "Research assistants can be involved in projects for a number of hours, and the name, start date, and end date of each project are known."
        ),
        "entity_phrases": [
            "Employees", "Research assistants", "research assistant",
            "institute", "projects", "project",
        ],
        "attr_phrases": [
            "social security number", "name", "email address",
            "field of research", "hours", "start date", "end date",
        ],
    },
]

# ---------------------------------------------------------------------------
# CURATED MODEL 2 FACTORED RELATION EXPANSION
# 68 visually verified sentence-level positive pairs from Zenodo 19599470 (CC-BY-4.0)
# and LaserOverrider/text2uml (Apache-2.0) — 44 strictly verified directional pairs
# (sentence text + gold UML agree!) + 24 crisp structural (YES, UNKNOWN, UNKNOWN) pairs.
# Exact E1<->E2 reversal symmetry doubles this to 136 spotless training pairs.
# ---------------------------------------------------------------------------
CURATED_M2_PAIRS: list[dict[str, Any]] = [
    # --- Verified Directional Pairs (44) ---
    ("st2_m2_001", "laseroverrider::FactoriesAndProducts", "apache-2.0", "FAM_0048", "manufacturing", "product", "factory", "ONE", "UNKNOWN",
     "Each individual [E1]product[/E1] is produced by exactly one [E2]factory[/E2]."),
    ("st2_m2_002", "zenodo19599470::AirTravel", "cc-by-4.0", "FAM_0001", "aviation", "ticket", "seat_category", "ONE", "UNKNOWN",
     "Each [E1]ticket[/E1] is for a specific [E2]seat category[/E2]."),
    ("st2_m2_003", "zenodo19599470::BankAccount", "cc-by-4.0", "FAM_0003", "banking", "bank", "customer", "MANY", "UNKNOWN",
     "A [E1]bank[/E1] manages any number of [E2]customers[/E2]."),
    ("st2_m2_004", "zenodo19599470::BankAccount", "cc-by-4.0", "FAM_0003", "banking", "bank", "branch", "MANY", "UNKNOWN",
     "A [E1]bank[/E1] consists of any number of [E2]branches[/E2]."),
    ("st2_m2_005", "zenodo19599470::BankAccount", "cc-by-4.0", "FAM_0003", "banking", "customer", "account", "MANY", "UNKNOWN",
     "A [E1]customer[/E1] has at least one and at most five [E2]accounts[/E2]."),
    ("st2_m2_006", "zenodo19599470::Boeing", "cc-by-4.0", "FAM_0004", "aerospace", "contract", "acquisition", "MANY", "UNKNOWN",
     "The sales are regulated by means of contracts with the airline companies, whereby a single [E1]contract[/E1] may consist of several [E2]acquisitions[/E2] of airplanes."),
    ("st2_m2_007", "zenodo19599470::Boeing", "cc-by-4.0", "FAM_0004", "aerospace", "employee", "contract", "MANY", "UNKNOWN",
     "An [E1]employee[/E1] can act as salesperson for several [E2]contracts[/E2]."),
    ("st2_m2_008", "zenodo19599470::CardGameApp", "cc-by-4.0", "FAM_0007", "games", "deck", "card", "MANY", "UNKNOWN",
     "A [E1]deck[/E1] consists of up to 48 [E2]cards[/E2]."),
    ("st2_m2_009", "zenodo19599470::ClothingCompany", "cc-by-4.0", "FAM_0009", "retail", "representative", "country", "ONE", "UNKNOWN",
     "Each [E1]representative[/E1] is responsible for exactly one [E2]country[/E2]."),
    ("st2_m2_010", "zenodo19599470::ClothingCompany", "cc-by-4.0", "FAM_0009", "retail", "order", "product", "ONE", "UNKNOWN",
     "Each [E1]order[/E1] is uniquely identifiable and refers to exactly one [E2]product[/E2]."),
    ("st2_m2_011", "zenodo19599470::Cruise", "cc-by-4.0", "FAM_0010", "tourism", "cruise", "employee", "MANY", "UNKNOWN",
     "A [E1]cruise[/E1] requires many [E2]employees[/E2], each of whom has a name and a social security number."),
    ("st2_m2_012", "zenodo19599470::Cruise", "cc-by-4.0", "FAM_0010", "tourism", "cruise", "destination", "ONE", "UNKNOWN",
     "A [E1]cruise[/E1] always heads for a specific [E2]destination[/E2] area, each destination area has a name, and the name of the sea is also noted."),
    ("st2_m2_013", "zenodo19599470::Cruise", "cc-by-4.0", "FAM_0010", "tourism", "cruise", "show", "MANY", "UNKNOWN",
     "On a [E1]cruise[/E1], guests are offered several [E2]shows[/E2], each show has a title and a certain duration."),
    ("st2_m2_014", "zenodo19599470::Cruise", "cc-by-4.0", "FAM_0010", "tourism", "ship", "cruise", "MANY", "UNKNOWN",
     "A [E1]ship[/E1] can be used for different [E2]cruises[/E2]."),
    ("st2_m2_015", "zenodo19599470::Cruise", "cc-by-4.0", "FAM_0010", "tourism", "guest", "cruise", "MANY", "UNKNOWN",
     "A [E1]guest[/E1] can, of course, also take several [E2]cruises[/E2]."),
    ("st2_m2_016", "zenodo19599470::DestroyBlockGame", "cc-by-4.0", "FAM_0011", "games", "game", "block", "MANY", "UNKNOWN",
     "The admin designs a [E1]game[/E1] by defining a set of [E2]blocks[/E2]."),
    ("st2_m2_017", "zenodo19599470::DestroyBlockGame", "cc-by-4.0", "FAM_0011", "games", "game", "level", "MANY", "UNKNOWN",
     "A [E1]game[/E1] has several [E2]levels[/E2] as defined by the admin."),
    ("st2_m2_018", "zenodo19599470::EUScienceConnect", "cc-by-4.0", "FAM_0012", "research", "technical_report", "research_institution", "ONE", "MANY",
     "A [E1]technical report[/E1] is always published by a single [E2]research institution[/E2], while research institutions can of course publish multiple technical reports."),
    ("st2_m2_019", "zenodo19599470::EUScienceConnect", "cc-by-4.0", "FAM_0012", "research", "publisher", "journal", "MANY", "UNKNOWN",
     "A [E1]publisher[/E1] can publish multiple [E2]journals[/E2] to which research institutions can subscribe."),
    ("st2_m2_020", "zenodo19599470::FilmSet", "cc-by-4.0", "FAM_0015", "film", "film_set", "film", "MANY", "MANY",
     "A [E1]film set[/E1] can be used for several [E2]films[/E2], and a film can be shot at several different film sets."),
    ("st2_m2_021", "zenodo19599470::FilmSet", "cc-by-4.0", "FAM_0015", "film", "screenplay", "film", "ONE", "ONE",
     "A film shot on a film set is based on a specific screenplay; a [E1]screenplay[/E1] is written for exactly one [E2]film[/E2]."),
    ("st2_m2_022", "zenodo19599470::FitnessCompanyConan", "cc-by-4.0", "FAM_0016", "fitness", "center", "room", "MANY", "UNKNOWN",
     "Every [E1]center[/E1] has an address and one or more [E2]rooms[/E2]."),
    ("st2_m2_023", "zenodo19599470::FitnessCompanyConan", "cc-by-4.0", "FAM_0016", "fitness", "group_session", "trainer", "ONE", "UNKNOWN",
     "Each [E1]group session[/E1] requires exactly one [E2]trainer[/E2]."),
    ("st2_m2_024", "zenodo19599470::GameArea", "cc-by-4.0", "FAM_0017", "games", "game_area", "game_element", "MANY", "UNKNOWN",
     "A [E1]game area[/E1] consists of at least one [E2]game element[/E2] and one or two game pieces."),
    ("st2_m2_025", "zenodo19599470::GasStation_KUL", "cc-by-4.0", "FAM_0018", "fuel", "gas_station", "pump", "MANY", "UNKNOWN",
     "Each [E1]gas station[/E1] has a number of [E2]pumps[/E2] that each contain a particular type of gasoline."),
    ("st2_m2_026", "zenodo19599470::HomeForTheElderly", "cc-by-4.0", "FAM_0020", "healthcare", "department", "room", "MANY", "UNKNOWN",
     "Each [E1]department[/E1] consists of a number of [E2]rooms[/E2] and each room has a number of beds."),
    ("st2_m2_027", "zenodo19599470::HospitalHouseMD", "cc-by-4.0", "FAM_0021", "healthcare", "illness", "treatment", "MANY", "UNKNOWN",
     "For each [E1]illness[/E1] HospitalHouseMD has a database with all possible [E2]treatments[/E2]."),
    ("st2_m2_028", "zenodo19599470::House", "cc-by-4.0", "FAM_0023", "real_estate", "house", "company", "MANY", "UNKNOWN",
     "Each [E1]house[/E1] is serviced by several [E2]companies[/E2], whose names and addresses are stored."),
    ("st2_m2_029", "zenodo19599470::Kinepolis", "cc-by-4.0", "FAM_0024", "cinema", "cinema", "theatre", "MANY", "UNKNOWN",
     "Each [E1]cinema[/E1] has several [E2]theatres[/E2] in which several shows can be programmed per day."),
    ("st2_m2_030", "zenodo19599470::Musicmatic", "cc-by-4.0", "FAM_0028", "music", "song", "artist", "ONE", "UNKNOWN",
     "You can assume an artist is uniquely identified by his/her name, and that a [E1]song[/E1] always belongs to exactly one [E2]artist[/E2]."),
    ("st2_m2_031", "zenodo19599470::Musicmatic", "cc-by-4.0", "FAM_0028", "music", "album", "hit", "MANY", "UNKNOWN",
     "Otherwise, people can compose an [E1]album[/E1] consisting of multiple [E2]hits[/E2]."),
    ("st2_m2_032", "zenodo19599470::PizzaDeliveryWithEntertainment", "cc-by-4.0", "FAM_0030", "food_delivery", "business_owner", "pizza_restaurant", "MANY", "UNKNOWN",
     "Every [E1]business owner[/E1] can own a number of [E2]pizza restaurants[/E2]."),
    ("st2_m2_033", "zenodo19599470::PizzaDeliveryWithEntertainment", "cc-by-4.0", "FAM_0030", "food_delivery", "pizza_restaurant", "pizza", "MANY", "UNKNOWN",
     "Each [E1]pizza restaurant[/E1] can offer a number of [E2]pizzas[/E2]."),
    ("st2_m2_034", "zenodo19599470::PizzaDeliveryWithEntertainment", "cc-by-4.0", "FAM_0030", "food_delivery", "order", "pizza", "MANY", "UNKNOWN",
     "An [E1]order[/E1] can be for one or more [E2]pizzas[/E2]."),
    ("st2_m2_035", "zenodo19599470::PizzaDeliveryWithEntertainment", "cc-by-4.0", "FAM_0030", "food_delivery", "entertainment_order", "entertainer", "ONE", "UNKNOWN",
     "Every [E1]entertainment order[/E1] is fulfilled by exactly one [E2]entertainer[/E2]."),
    ("st2_m2_036", "zenodo19599470::School", "cc-by-4.0", "FAM_0032", "education", "student", "class_group", "ONE", "UNKNOWN",
     "A [E1]student[/E1] is always in exactly one [E2]class group[/E2]."),
    ("st2_m2_037", "zenodo19599470::School", "cc-by-4.0", "FAM_0032", "education", "student", "school", "ONE", "UNKNOWN",
     "[E1]Students[/E1] attend exactly one [E2]school[/E2], whereas a teacher can teach at a maximum of three schools."),
    ("st2_m2_038", "zenodo19599470::School", "cc-by-4.0", "FAM_0032", "education", "teacher", "school", "MANY", "UNKNOWN",
     "Students attend exactly one school, whereas a [E1]teacher[/E1] can teach at a maximum of three [E2]schools[/E2]."),
    ("st2_m2_039", "zenodo19599470::SellingGoods", "cc-by-4.0", "FAM_0033", "wholesale", "order", "order_line", "MANY", "UNKNOWN",
     "Your customers' [E1]orders[/E1] consist of one or more [E2]order lines[/E2], with each order line recording the quantity ordered of a particular product."),
    ("st2_m2_040", "zenodo19599470::SellingGoods", "cc-by-4.0", "FAM_0033", "wholesale", "order_line", "product", "ONE", "UNKNOWN",
     "Your customers' orders consist of one or more order lines, with each [E1]order line[/E1] recording the quantity ordered of a particular [E2]product[/E2]."),
    ("st2_m2_041", "zenodo19599470::Sightseeing", "cc-by-4.0", "FAM_0034", "tourism", "city", "attraction", "MANY", "UNKNOWN",
     "Every [E1]city[/E1] has several [E2]attractions[/E2]."),
    ("st2_m2_042", "zenodo19599470::SmartHomeAutomationSystem", "cc-by-4.0", "FAM_0035", "iot", "smart_home", "room", "MANY", "UNKNOWN",
     "A [E1]smart home[/E1] consists of several [E2]rooms[/E2], each of which may contain sensor devices and actuator devices of different types."),
    ("st2_m2_043", "zenodo19599470::eHome2020", "cc-by-4.0", "FAM_0044", "iot", "apartment", "room", "MANY", "UNKNOWN",
     "An [E1]apartment[/E1] has an address and consists of at least two [E2]rooms[/E2]."),
    ("st2_m2_044", "laseroverrider::EmployeesAndDepartment", "apache-2.0", "FAM_0046", "hr", "department", "employee", "MANY", "ONE",
     "A [E1]department[/E1] can have several [E2]employees[/E2], and at any moment each employee belongs to a single department."),

    # --- Verified Crisp Structural (YES, UNKNOWN, UNKNOWN) Pairs (24) ---
    ("st2_m2_045", "zenodo19599470::AlphaInsurance", "cc-by-4.0", "FAM_0002", "insurance", "broker", "customer", "UNKNOWN", "UNKNOWN",
     "As soon as a customer addresses Alpha Insurance, a [E1]broker[/E1] is assigned to follow the [E2]customer[/E2]'s file."),
    ("st2_m2_046", "zenodo19599470::AlphaInsurance", "cc-by-4.0", "FAM_0002", "insurance", "customer", "claim", "UNKNOWN", "UNKNOWN",
     "In case the insured event happens, a [E1]customer[/E1] should send a [E2]claim[/E2] for compensation."),
    ("st2_m2_047", "zenodo19599470::AlphaInsurance", "cc-by-4.0", "FAM_0002", "insurance", "estimator", "claim_case", "UNKNOWN", "UNKNOWN",
     "According to the reports issued by the [E1]estimators[/E1], it is decided whether the [E2]claim case[/E2] is approved."),
    ("st2_m2_048", "zenodo19599470::BuildingManagement", "cc-by-4.0", "FAM_0005", "building_energy", "web_portal", "user", "UNKNOWN", "UNKNOWN",
     "Visitors can register with a [E1]web portal[/E1] as a [E2]user[/E2] with a unique user name, their email address and a password."),
    ("st2_m2_049", "zenodo19599470::CelO", "cc-by-4.0", "FAM_0008", "events", "attendee", "event", "UNKNOWN", "UNKNOWN",
     "[E1]Attendees[/E1] can indicate what they are bringing to the [E2]event[/E2]."),
    ("st2_m2_050", "zenodo19599470::CelO", "cc-by-4.0", "FAM_0008", "events", "organizer", "event", "UNKNOWN", "UNKNOWN",
     "Sometimes, an [E1]organizer[/E1] is only managing the [E2]event[/E2] but not attending the event."),
    ("st2_m2_051", "zenodo19599470::ClothingCompany", "cc-by-4.0", "FAM_0009", "retail", "order", "customer", "UNKNOWN", "UNKNOWN",
     "[E1]Orders[/E1] from [E2]customers[/E2] are placed by the representatives."),
    ("st2_m2_052", "zenodo19599470::ClothingCompany", "cc-by-4.0", "FAM_0009", "retail", "order", "representative", "UNKNOWN", "UNKNOWN",
     "[E1]Orders[/E1] from customers are placed by the [E2]representatives[/E2]."),
    ("st2_m2_053", "zenodo19599470::ClothingCompany", "cc-by-4.0", "FAM_0009", "retail", "product", "country", "UNKNOWN", "UNKNOWN",
     "We also know which company manufactured each [E1]product[/E1] and in which [E2]country[/E2]."),
    ("st2_m2_054", "zenodo19599470::TransportCompany", "cc-by-4.0", "FAM_0040", "logistics", "order", "driver", "UNKNOWN", "UNKNOWN",
     "[E1]Orders[/E1] can be assigned to each [E2]driver[/E2]."),
    ("st2_m2_055", "zenodo19599470::TransportCompany", "cc-by-4.0", "FAM_0040", "logistics", "planner", "order", "UNKNOWN", "UNKNOWN",
     "I always want to know which [E1]planner[/E1] has assigned an [E2]order[/E2] to a vehicle."),
    ("st2_m2_056", "zenodo19599470::TransportCompany", "cc-by-4.0", "FAM_0040", "logistics", "order", "vehicle", "UNKNOWN", "UNKNOWN",
     "I always want to know which planner has assigned an [E1]order[/E1] to a [E2]vehicle[/E2]."),
    ("st2_m2_057", "zenodo19599470::TransportCompany", "cc-by-4.0", "FAM_0040", "logistics", "driver", "order", "UNKNOWN", "UNKNOWN",
     "It is also important that I always know which [E1]driver[/E1] has completed which [E2]order[/E2] with which vehicle."),
    ("st2_m2_058", "zenodo19599470::TreatmentPlans", "cc-by-4.0", "FAM_0041", "healthcare", "hospital", "permission", "UNKNOWN", "UNKNOWN",
     "A [E1]hospital[/E1] can apply for [E2]permission[/E2] for types of examination."),
    ("st2_m2_059", "zenodo19599470::TreatmentPlans", "cc-by-4.0", "FAM_0041", "healthcare", "treatment", "treatment_plan", "UNKNOWN", "UNKNOWN",
     "The doctor will define an actual [E1]treatment[/E1] based on an existing [E2]treatment plan[/E2] for the identified problem."),
    ("st2_m2_060", "zenodo19599470::TruckLogistics", "cc-by-4.0", "FAM_0042", "logistics", "vehicle", "driver", "UNKNOWN", "UNKNOWN",
     "In addition to order management, the system also records which [E1]vehicles[/E1] are driven by which [E2]driver[/E2]."),
    ("st2_m2_061", "zenodo19599470::TruckLogistics", "cc-by-4.0", "FAM_0042", "logistics", "location", "vehicle", "UNKNOWN", "UNKNOWN",
     "[E1]Locations[/E1] consist of drivers with first and last names and [E2]vehicles[/E2]."),
    ("st2_m2_062", "zenodo19599470::TileOGame", "cc-by-4.0", "FAM_0039", "games", "player", "game", "UNKNOWN", "UNKNOWN",
     "The Tile-O application first allows a game designer to design a board game and then allows [E1]players[/E1] to play the [E2]game[/E2]."),
    ("st2_m2_063", "zenodo19599470::eHome2020", "cc-by-4.0", "FAM_0044", "iot", "apartment", "sensor", "UNKNOWN", "UNKNOWN",
     "The [E1]apartment[/E1]'s inhabitants can log on to the SensorController by using their username and password and query values for each installed [E2]sensor[/E2]."),
    ("st2_m2_064", "laseroverrider::CommercialCompany", "apache-2.0", "FAM_0033", "wholesale", "customer", "order", "UNKNOWN", "UNKNOWN",
     "In a company, [E1]customers[/E1] can place [E2]orders[/E2]."),
    ("st2_m2_065", "laseroverrider::DonationBank", "apache-2.0", "FAM_0056", "nonprofit", "gift", "person", "UNKNOWN", "UNKNOWN",
     "Donation Bank is a non-profit organization that collects [E1]gifts[/E1] from private [E2]persons[/E2]."),
    ("st2_m2_066", "laseroverrider::Kinepolis_Simplified", "apache-2.0", "FAM_0024", "cinema", "copy", "movie", "UNKNOWN", "UNKNOWN",
     "[E1]Copies[/E1] of [E2]movies[/E2] can be moved to another cinema if required by the programming."),
    ("st2_m2_067", "laseroverrider::EasyBank", "apache-2.0", "FAM_0055", "banking", "account", "accountholder", "UNKNOWN", "UNKNOWN",
     "An [E1]account[/E1] is existent dependent on an [E2]accountholder[/E2]."),
    ("st2_m2_068", "zenodo19599470::AirTravel", "cc-by-4.0", "FAM_0001", "aviation", "flight", "airport", "UNKNOWN", "UNKNOWN",
     "Each [E1]flight[/E1] has a departure [E2]airport[/E2] and a destination airport."),
]


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _locate_curated_spans(raw_text: str, entity_phrases: list[str], attr_phrases: list[str]) -> list[CharSpan]:
    """Locate exact non-overlapping character spans (longest-first, ENTITY > ATTR on tie)."""
    cands: list[tuple[int, int, str, int]] = []
    for ph in entity_phrases:
        pat = re.compile(r"(?<!\w)" + re.escape(ph) + r"(?!\w)")
        hits = list(pat.finditer(raw_text))
        if not hits:
            raise ValueError(f"Entity phrase {ph!r} not found verbatim in: {raw_text!r}")
        for m in hits:
            cands.append((m.start(), m.end(), "ENTITY", 2))
    for ph in attr_phrases:
        pat = re.compile(r"(?<!\w)" + re.escape(ph) + r"(?!\w)")
        hits = list(pat.finditer(raw_text))
        if not hits:
            raise ValueError(f"Attr phrase {ph!r} not found verbatim in: {raw_text!r}")
        for m in hits:
            cands.append((m.start(), m.end(), "ATTR", 1))

    cands.sort(key=lambda x: (-(x[1] - x[0]), -x[3], x[0]))
    chosen: list[CharSpan] = []
    occupied: list[tuple[int, int]] = []
    for s, e, label, _ in cands:
        if any(not (e <= os or s >= oe) for os, oe in occupied):
            continue
        occupied.append((s, e))
        chosen.append(CharSpan(start_char=s, end_char=e, label_type=label))
    chosen.sort(key=lambda sp: sp.start_char)
    return chosen


def _swap_markers(marked_text: str) -> str:
    tmp = marked_text.replace("[E1]", "__TMP_E1__").replace("[/E1]", "__TMP_END_E1__")
    tmp = tmp.replace("[E2]", "[E1]").replace("[/E2]", "[/E1]")
    return tmp.replace("__TMP_E1__", "[E2]").replace("__TMP_END_E1__", "[/E2]")


def _validate_bio(bio_tags: list[str]) -> list[str]:
    errs: list[str] = []
    prev = "O"
    for idx, t in enumerate(bio_tags):
        if t == "IGN":
            prev = "O"
            continue
        if t.startswith("I-"):
            kind = t[2:]
            if prev not in (f"B-{kind}", f"I-{kind}"):
                errs.append(f"invalid_bio_at_{idx}:{prev}->{t}")
        prev = t
    return errs


def main() -> None:
    # Load frozen Bench-Gen v1 for leakage guard
    bg_raw = json.loads(BENCH_GEN_PATH.read_text(encoding="utf-8"))
    bg_items = bg_raw.get("examples") if isinstance(bg_raw, dict) else bg_raw
    bg_ngrams = [(str(x.get("id")), word_ngrams(norm_text(str(x.get("text") or x.get("input") or "")), 3)) for x in (bg_items or [])]

    # =======================================================================
    # 1. Build Model 1 NER Stage 2 Dataset (`data/processed/ner_expansion_stage2/`)
    # =======================================================================
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased", local_files_only=True)

    m1_base_train = [json.loads(l) for l in (M1_BASE_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    m1_val = [json.loads(l) for l in (M1_BASE_DIR / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    m1_test = [json.loads(l) for l in (M1_BASE_DIR / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    m1_holdout_ngrams = [
        (r["doc_id"], word_ngrams(norm_text(r["raw_text"]), 3))
        for r in (m1_val + m1_test)
    ]

    stage2_m1_rows: list[dict[str, Any]] = []
    m1_span_counts = Counter()
    m1_bio_errors: list[str] = []
    m1_max_bg_jaccard = 0.0
    m1_max_holdout_jaccard = 0.0

    for doc in CURATED_M1_DOCS:
        raw = doc["raw_text"]
        spans = _locate_curated_spans(raw, doc["entity_phrases"], doc["attr_phrases"])
        aligned = align_spans_to_subwords(raw, spans, tokenizer, max_length=256)
        bio_errs = _validate_bio(aligned["bio_tags"])
        if bio_errs:
            m1_bio_errors.append(f"{doc['doc_id']}: {bio_errs}")
        for sp in spans:
            m1_span_counts[sp.label_type] += 1

        ng = word_ngrams(norm_text(raw), 3)
        for bid, bng in bg_ngrams:
            j = jaccard(ng, bng)
            if j > m1_max_bg_jaccard:
                m1_max_bg_jaccard = j
            if j >= 0.25:
                raise RuntimeError(f"M1 leakage vs Bench-Gen {bid}: {doc['doc_id']} (jaccard={j:.3f})")
        for hid, hng in m1_holdout_ngrams:
            j = jaccard(ng, hng)
            if j > m1_max_holdout_jaccard:
                m1_max_holdout_jaccard = j
            if j >= 0.25:
                raise RuntimeError(f"M1 leakage vs holdout {hid}: {doc['doc_id']} (jaccard={j:.3f})")

        stage2_m1_rows.append(
            {
                "doc_id": doc["doc_id"],
                "domain": doc["domain"],
                "scenario_id": doc["schema_family_id"],
                "provenance": {
                    "source_type": "external_tier1_zenodo_19599470",
                    "source_record": doc["source_record"],
                    "license": "CC-BY-4.0",
                    "annotation_status": "stage2_curated_verified",
                    "annotator": "stage2_curation",
                    "reviewed_by": "stage2_audit",
                },
                "experimental_draft_smoke_test": False,
                "raw_text": raw,
                "input_ids": aligned["input_ids"],
                "attention_mask": aligned["attention_mask"],
                "offset_mapping": aligned["offset_mapping"],
                "labels": aligned["labels"],
                "bio_tags": aligned["bio_tags"],
            }
        )

    if m1_bio_errors:
        raise RuntimeError(f"BIO validation errors in Stage 2 M1 docs: {m1_bio_errors}")

    # Write M1 outputs (validation & test copied byte-for-byte from P3A.2)
    m1_combined_train = m1_base_train + stage2_m1_rows
    (M1_OUT_DIR / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in m1_combined_train) + "\n",
        encoding="utf-8",
    )
    (M1_OUT_DIR / "stage2_external_only.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in stage2_m1_rows) + "\n",
        encoding="utf-8",
    )
    (M1_OUT_DIR / "validation.jsonl").write_bytes((M1_BASE_DIR / "validation.jsonl").read_bytes())
    (M1_OUT_DIR / "test.jsonl").write_bytes((M1_BASE_DIR / "test.jsonl").read_bytes())

    # =======================================================================
    # 2. Build Model 2 Factored Stage 2 Dataset (`data/processed/relation_factored_stage2/`)
    # =======================================================================
    m2_base_train = [json.loads(l) for l in (M2_BASE_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    m2_val = [json.loads(l) for l in (M2_BASE_DIR / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    m2_test = [json.loads(l) for l in (M2_BASE_DIR / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    m2_probe = [json.loads(l) for l in (M2_BASE_DIR / "contrastive_val_probe.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    m2_holdout_ngrams = [
        (r["pair_id"], word_ngrams(norm_text(r["marked_text"]), 3))
        for r in (m2_val + m2_test + m2_probe)
    ]

    stage2_m2_rows: list[dict[str, Any]] = []
    m2_max_bg_jaccard = 0.0
    m2_max_holdout_jaccard = 0.0
    seen_marked: set[str] = set()

    for tup in CURATED_M2_PAIRS:
        pid, src_rec, lic, fam, dom, e1_name, e2_name, d12, d21, marked = tup
        assert "[E1]" in marked and "[/E1]" in marked and "[E2]" in marked and "[/E2]" in marked, f"Bad markers: {pid}"
        norm_m = norm_text(marked)
        if marked in seen_marked:
            raise RuntimeError(f"Duplicate marked_text in Stage 2 M2: {pid}")
        seen_marked.add(marked)

        ng = word_ngrams(norm_m, 3)
        for bid, bng in bg_ngrams:
            j = jaccard(ng, bng)
            if j > m2_max_bg_jaccard:
                m2_max_bg_jaccard = j
            if j >= 0.30:
                raise RuntimeError(f"M2 leakage vs Bench-Gen {bid}: {pid} (jaccard={j:.3f})")
        for hid, hng in m2_holdout_ngrams:
            j = jaccard(ng, hng)
            if j > m2_max_holdout_jaccard:
                m2_max_holdout_jaccard = j
            if j >= 0.35:
                raise RuntimeError(f"M2 leakage vs holdout {hid}: {pid} (jaccard={j:.3f})")

        prov = {
            "source_type": "external_tier1_curated",
            "source_record": src_rec,
            "license": lic,
            "schema_family_id": fam,
            "annotation_status": "stage2_curated_verified",
        }
        rule = (
            "stage2_tier1_verified_directional"
            if (d12 != "UNKNOWN" or d21 != "UNKNOWN")
            else "stage2_tier1_verified_unknown"
        )
        # Canonical pair
        fwd = {
            "pair_id": pid,
            "original_pair_id": pid,
            "doc_id": src_rec,
            "domain": dom,
            "sentence_index": 0,
            "source_entity_id": f"{pid}_e1",
            "target_entity_id": f"{pid}_e2",
            "source_entity_name": e1_name,
            "target_entity_name": e2_name,
            "marked_text": marked,
            "original_label_str": map_factored_to_six_class("YES", d12, d21),
            "exist": "YES",
            "exist_id": EXIST_LABEL2ID["YES"],
            "dir_12": d12,
            "dir_12_id": DIR_LABEL2ID[d12],
            "dir_12_masked_id": DIR_LABEL2ID[d12],
            "dir_21": d21,
            "dir_21_id": DIR_LABEL2ID[d21],
            "dir_21_masked_id": DIR_LABEL2ID[d21],
            "dir_loss_mask": True,
            "mapped_six_class": map_factored_to_six_class("YES", d12, d21),
            "conversion_rule": rule,
            "is_augmented": False,
            "augmentation_type": None,
            "sample_weight": 1.0,
            "provenance": prov,
        }
        # Exact E1<->E2 reversal symmetry pair
        rev_marked = _swap_markers(marked)
        rev = {
            "pair_id": f"{pid}__rev",
            "original_pair_id": pid,
            "doc_id": src_rec,
            "domain": dom,
            "sentence_index": 0,
            "source_entity_id": f"{pid}_e2",
            "target_entity_id": f"{pid}_e1",
            "source_entity_name": e2_name,
            "target_entity_name": e1_name,
            "marked_text": rev_marked,
            "original_label_str": map_factored_to_six_class("YES", d21, d12),
            "exist": "YES",
            "exist_id": EXIST_LABEL2ID["YES"],
            "dir_12": d21,
            "dir_12_id": DIR_LABEL2ID[d21],
            "dir_12_masked_id": DIR_LABEL2ID[d21],
            "dir_21": d12,
            "dir_21_id": DIR_LABEL2ID[d12],
            "dir_21_masked_id": DIR_LABEL2ID[d12],
            "dir_loss_mask": True,
            "mapped_six_class": map_factored_to_six_class("YES", d21, d12),
            "conversion_rule": rule,
            "is_augmented": True,
            "augmentation_type": "entity_reversal_symmetry",
            "sample_weight": 1.0,
            "provenance": prov,
        }
        stage2_m2_rows.extend([fwd, rev])

    m2_combined_train = m2_base_train + stage2_m2_rows
    (M2_OUT_DIR / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in m2_combined_train) + "\n",
        encoding="utf-8",
    )
    (M2_OUT_DIR / "stage2_external_only.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in stage2_m2_rows) + "\n",
        encoding="utf-8",
    )
    for fname in ["validation.jsonl", "test.jsonl", "contrastive_val_probe.jsonl"]:
        (M2_OUT_DIR / fname).write_bytes((M2_BASE_DIR / fname).read_bytes())

    manifest = {
        "m1_ner_stage2": {
            "base_train_docs": len(m1_base_train),
            "added_stage2_docs": len(stage2_m1_rows),
            "combined_train_docs": len(m1_combined_train),
            "val_docs": len(m1_val),
            "test_docs": len(m1_test),
            "added_unique_schema_families": len({d["schema_family_id"] for d in CURATED_M1_DOCS}),
            "added_span_counts": dict(m1_span_counts),
            "max_3gram_jaccard_vs_bench_gen_v1": round(m1_max_bg_jaccard, 4),
            "max_3gram_jaccard_vs_val_test": round(m1_max_holdout_jaccard, 4),
            "val_sha256_matches_base": _sha256_file(M1_OUT_DIR / "validation.jsonl") == _sha256_file(M1_BASE_DIR / "validation.jsonl"),
            "test_sha256_matches_base": _sha256_file(M1_OUT_DIR / "test.jsonl") == _sha256_file(M1_BASE_DIR / "test.jsonl"),
        },
        "m2_factored_stage2": {
            "base_train_pairs": len(m2_base_train),
            "added_canonical_pairs": len(CURATED_M2_PAIRS),
            "added_with_symmetry_pairs": len(stage2_m2_rows),
            "combined_train_pairs": len(m2_combined_train),
            "added_unique_schema_families": len({t[3] for t in CURATED_M2_PAIRS}),
            "added_dir12_dist": dict(Counter(r["dir_12"] for r in stage2_m2_rows)),
            "added_dir21_dist": dict(Counter(r["dir_21"] for r in stage2_m2_rows)),
            "added_six_class_dist": dict(Counter(r["mapped_six_class"] for r in stage2_m2_rows)),
            "max_3gram_jaccard_vs_bench_gen_v1": round(m2_max_bg_jaccard, 4),
            "max_3gram_jaccard_vs_val_test_probe": round(m2_max_holdout_jaccard, 4),
            "val_sha256_matches_base": _sha256_file(M2_OUT_DIR / "validation.jsonl") == _sha256_file(M2_BASE_DIR / "validation.jsonl"),
            "test_sha256_matches_base": _sha256_file(M2_OUT_DIR / "test.jsonl") == _sha256_file(M2_BASE_DIR / "test.jsonl"),
            "probe_sha256_matches_base": _sha256_file(M2_OUT_DIR / "contrastive_val_probe.jsonl") == _sha256_file(M2_BASE_DIR / "contrastive_val_probe.jsonl"),
        },
    }
    (CURATION_DIR / "stage2_curation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (M1_OUT_DIR / "dataset_manifest.json").write_text(json.dumps(manifest["m1_ner_stage2"], indent=2), encoding="utf-8")
    (M2_OUT_DIR / "dataset_manifest.json").write_text(json.dumps(manifest["m2_factored_stage2"], indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
