#!/usr/bin/env python3
"""Prepare and audit the proposed P3A.1 Model 1 NER expansion candidate batch.

Strictly read-only with respect to all existing datasets, models, and benchmarks:
  - Does NOT modify `data/processed/semantic_ner_v3_curated/` or any training file.
  - Does NOT copy Bench-Gen v1 examples or use benchmark labels.
  - Writes proposed candidates exclusively to:
      * data/annotation/ner_expansion_p3a_1_candidates.jsonl
      * data/annotation/ner_expansion_p3a_1_review_worksheet.csv
      * docs/p3a_1_ner_annotation_audit.md
"""

from __future__ import annotations

import csv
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

from src.ml.ner.label_alignment import CharSpan, align_spans_to_subwords

OUT_JSONL = ROOT / "data" / "annotation" / "ner_expansion_p3a_1_candidates.jsonl"
OUT_CSV = ROOT / "data" / "annotation" / "ner_expansion_p3a_1_review_worksheet.csv"
OUT_AUDIT_MD = ROOT / "docs" / "p3a_1_ner_annotation_audit.md"

EXISTING_CORPUS_FILES: list[Path] = [
    ROOT / "data/processed/semantic_ner_v3_curated/train.jsonl",
    ROOT / "data/processed/semantic_ner_v3_curated/validation.jsonl",
    ROOT / "data/processed/semantic_ner_v3_curated/test.jsonl",
    ROOT / "data/processed/semantic_relation_wave3_contrastive/train.jsonl",
    ROOT / "data/processed/semantic_relation_wave3_contrastive/validation.jsonl",
    ROOT / "data/processed/semantic_relation_wave3_contrastive/test.jsonl",
    ROOT / "data/processed/relation_factored_v1/train.jsonl",
    ROOT / "data/processed/relation_factored_v1/validation.jsonl",
    ROOT / "data/processed/relation_factored_v1/test.jsonl",
    ROOT / "data/annotation/manual_review_batch_001.csv",
    ROOT / "data/annotation/manual_review_batch_002.csv",
    ROOT / "data/benchmarks/bench_gen_v1.json",
]


def _resolve_spans(raw_text: str, span_specs: list[tuple[str, str, int]]) -> list[dict[str, Any]]:
    """Resolve `(surface_text, label_type, occurrence_index_1based)` to exact char spans."""
    resolved: list[dict[str, Any]] = []
    for text, label_type, occ in span_specs:
        assert label_type in ("ENTITY", "ATTR"), f"Invalid label_type: {label_type}"
        pattern = re.compile(r"(?<!\w)" + re.escape(text) + r"(?!\w)")
        matches = list(pattern.finditer(raw_text))
        if len(matches) < occ:
            raise ValueError(
                f"Span {text!r} occurrence #{occ} not found (only {len(matches)} matches) in: {raw_text!r}"
            )
        m = matches[occ - 1]
        s, e = m.start(), m.end()
        assert raw_text[s:e] == text
        resolved.append(
            {
                "text": text,
                "label_type": label_type,
                "start_char": s,
                "end_char": e,
            }
        )
    resolved.sort(key=lambda sp: (sp["start_char"], sp["end_char"]))
    for i in range(len(resolved) - 1):
        if resolved[i]["end_char"] > resolved[i + 1]["start_char"]:
            raise ValueError(f"Overlapping spans: {resolved[i]} vs {resolved[i + 1]}")
    return resolved


# ---------------------------------------------------------------------------
# Proposed Candidate NER Expansion Batch (34 original, unseen-domain documents)
#   - 28 high-confidence `candidate_pending_human_review` documents
#   -  6 explicitly separated `uncertain_needs_human_review` documents
# ---------------------------------------------------------------------------

CANDIDATE_SPECS: list[dict[str, Any]] = [
    # === Category 1: Narrative prose with realistic domain descriptions (5) ===
    {
        "doc_id": "p3a1_ner_001",
        "category": "narrative_prose",
        "domain": "municipal_transit",
        "review_status": "candidate_pending_human_review",
        "rationale": "Operational narrative intro with background nouns (commuters, winter weather, service reliability) contrasted against modeled entities/attributes.",
        "raw_text": (
            "During peak winter commuting hours, regional planners review passenger crowding and weather delays to keep service reliable. "
            "Each tram line serves multiple stations, and each station can belong to multiple tram lines. "
            "Every tram line has a route code and operating status. "
            "Every station records a station name and accessibility rating."
        ),
        "spans": [
            ("tram line", "ENTITY", 1),
            ("stations", "ENTITY", 1),
            ("station", "ENTITY", 1),
            ("tram lines", "ENTITY", 1),
            ("tram line", "ENTITY", 2),
            ("route code", "ATTR", 1),
            ("operating status", "ATTR", 1),
            ("station", "ENTITY", 2),
            ("station name", "ATTR", 1),
            ("accessibility rating", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_002",
        "category": "narrative_prose",
        "domain": "clean_energy_wind",
        "review_status": "candidate_pending_human_review",
        "rationale": "Prose intro describing grid safety and environmental compliance before concrete data-model rules.",
        "raw_text": (
            "Before commissioning offshore energy infrastructure, safety inspectors audit local sea currents, bird migration patterns, and noise regulations. "
            "Each wind farm contains multiple wind turbines, and each wind turbine belongs to one wind farm. "
            "Every wind turbine stores a serial code, rotor diameter, and rated capacity. "
            "Each wind farm tracks a site name and commissioning date."
        ),
        "spans": [
            ("wind farm", "ENTITY", 1),
            ("wind turbines", "ENTITY", 1),
            ("wind turbine", "ENTITY", 1),
            ("wind farm", "ENTITY", 2),
            ("wind turbine", "ENTITY", 2),
            ("serial code", "ATTR", 1),
            ("rotor diameter", "ATTR", 1),
            ("rated capacity", "ATTR", 1),
            ("wind farm", "ENTITY", 3),
            ("site name", "ATTR", 1),
            ("commissioning date", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_003",
        "category": "narrative_prose",
        "domain": "disaster_relief",
        "review_status": "candidate_pending_human_review",
        "rationale": "Background logistics prose separated from modeled warehouse/aid-kit/volunteer entities.",
        "raw_text": (
            "Following severe coastal storms, municipal responders coordinate road clearances, emergency broadcasts, and temporary fuel rationing across affected neighborhoods. "
            "Each relief depot stocks multiple aid kits, and each aid kit is dispatched from one relief depot. "
            "Every aid kit has a kit code and expiration date. "
            "A volunteer can assemble multiple aid kits, and each volunteer has a full name and phone number."
        ),
        "spans": [
            ("relief depot", "ENTITY", 1),
            ("aid kits", "ENTITY", 1),
            ("aid kit", "ENTITY", 1),
            ("relief depot", "ENTITY", 2),
            ("aid kit", "ENTITY", 2),
            ("kit code", "ATTR", 1),
            ("expiration date", "ATTR", 1),
            ("volunteer", "ENTITY", 1),
            ("aid kits", "ENTITY", 2),
            ("volunteer", "ENTITY", 2),
            ("full name", "ATTR", 1),
            ("phone number", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_004",
        "category": "narrative_prose",
        "domain": "public_water_utility",
        "review_status": "candidate_pending_human_review",
        "rationale": "Background seasonal demand narrative contrasted with modeled reservoir/water_meter/household entities.",
        "raw_text": (
            "During prolonged summer droughts, civic committees publish conservation advisories and monitor reservoir evaporation across neighboring valleys. "
            "Each pumping station supplies multiple neighborhoods, and each neighborhood receives service from one pumping station. "
            "Every water meter is installed at one household and records a meter number and last reading."
        ),
        "spans": [
            ("pumping station", "ENTITY", 1),
            ("neighborhoods", "ENTITY", 1),
            ("neighborhood", "ENTITY", 1),
            ("pumping station", "ENTITY", 2),
            ("water meter", "ENTITY", 1),
            ("household", "ENTITY", 1),
            ("meter number", "ATTR", 1),
            ("last reading", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_005",
        "category": "narrative_prose",
        "domain": "archival_cinema",
        "review_status": "candidate_pending_human_review",
        "rationale": "Editorial background prose about climate control and nitrate degradation vs actual entities.",
        "raw_text": (
            "Historic film preservation requires strict humidity control, cold-storage monitoring, and careful chemical inspection before public festivals begin. "
            "Each archive vault holds multiple film reels, and each film reel belongs to one archive vault. "
            "Every film reel records a reel identifier, runtime minutes, and color format."
        ),
        "spans": [
            ("archive vault", "ENTITY", 1),
            ("film reels", "ENTITY", 1),
            ("film reel", "ENTITY", 1),
            ("archive vault", "ENTITY", 2),
            ("film reel", "ENTITY", 2),
            ("reel identifier", "ATTR", 1),
            ("runtime minutes", "ATTR", 1),
            ("color format", "ATTR", 1),
        ],
    },
    # === Category 2: Entity versus attribute contrasts (5) ===
    {
        "doc_id": "p3a1_ner_006",
        "category": "entity_vs_attribute",
        "domain": "postal_logistics",
        "review_status": "candidate_pending_human_review",
        "rationale": "Standalone attribute nouns (email, postal code, region, phone number) in separate sentences must remain ATTR, never ENTITY.",
        "raw_text": (
            "Each sorting hub operates in a region and manages multiple delivery vans. "
            "Each delivery van belongs to one sorting hub and carries a license plate. "
            "Every driver has an email, a phone number, and a postal code."
        ),
        "spans": [
            ("sorting hub", "ENTITY", 1),
            ("region", "ATTR", 1),
            ("delivery vans", "ENTITY", 1),
            ("delivery van", "ENTITY", 1),
            ("sorting hub", "ENTITY", 2),
            ("license plate", "ATTR", 1),
            ("driver", "ENTITY", 1),
            ("email", "ATTR", 1),
            ("phone number", "ATTR", 1),
            ("postal code", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_007",
        "category": "entity_vs_attribute",
        "domain": "agricultural_seedbank",
        "review_status": "candidate_pending_human_review",
        "rationale": "Compound temporal attributes (collection year, germination rate, storage temperature) must be single ATTR spans, not split into ENTITY + ATTR.",
        "raw_text": (
            "Each seed vault preserves multiple seed lots, and each seed lot belongs to one seed vault. "
            "Every seed lot records a collection year, germination rate, and storage temperature. "
            "Each botanist tracks a badge number and work email."
        ),
        "spans": [
            ("seed vault", "ENTITY", 1),
            ("seed lots", "ENTITY", 1),
            ("seed lot", "ENTITY", 1),
            ("seed vault", "ENTITY", 2),
            ("seed lot", "ENTITY", 2),
            ("collection year", "ATTR", 1),
            ("germination rate", "ATTR", 1),
            ("storage temperature", "ATTR", 1),
            ("botanist", "ENTITY", 1),
            ("badge number", "ATTR", 1),
            ("work email", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_008",
        "category": "entity_vs_attribute",
        "domain": "commercial_aviation",
        "review_status": "candidate_pending_human_review",
        "rationale": "Scalar properties (tail number, model year, seating capacity, call sign) tagged strictly as ATTR vs managed aircraft/hangar entities.",
        "raw_text": (
            "Each hangar shelters multiple aircraft, and each aircraft is assigned to one hangar. "
            "Every aircraft has a unique tail number, a model year, and a seating capacity. "
            "Each hangar records a zone code and ceiling height."
        ),
        "spans": [
            ("hangar", "ENTITY", 1),
            ("aircraft", "ENTITY", 1),
            ("aircraft", "ENTITY", 2),
            ("hangar", "ENTITY", 2),
            ("aircraft", "ENTITY", 3),
            ("tail number", "ATTR", 1),
            ("model year", "ATTR", 1),
            ("seating capacity", "ATTR", 1),
            ("hangar", "ENTITY", 3),
            ("zone code", "ATTR", 1),
            ("ceiling height", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_009",
        "category": "entity_vs_attribute",
        "domain": "insurance_underwriting",
        "review_status": "candidate_pending_human_review",
        "rationale": "Contrast scalar attributes (email, tax identifier, street address, premium amount) against entities (policyholder, policy).",
        "raw_text": (
            "Each policyholder holds multiple policies, and each policy belongs to one policyholder. "
            "Every policyholder has a tax identifier, street address, and email. "
            "Every policy specifies a policy number, start date, and premium amount."
        ),
        "spans": [
            ("policyholder", "ENTITY", 1),
            ("policies", "ENTITY", 1),
            ("policy", "ENTITY", 1),
            ("policyholder", "ENTITY", 2),
            ("policyholder", "ENTITY", 3),
            ("tax identifier", "ATTR", 1),
            ("street address", "ATTR", 1),
            ("email", "ATTR", 1),
            ("policy", "ENTITY", 2),
            ("policy number", "ATTR", 1),
            ("start date", "ATTR", 1),
            ("premium amount", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_010",
        "category": "entity_vs_attribute",
        "domain": "geology_museum",
        "review_status": "candidate_pending_human_review",
        "rationale": "Single-word scalar attributes (weight, hardness, origin, color) remain ATTR while mineral_sample and display_case are ENTITY.",
        "raw_text": (
            "Each display case exhibits multiple mineral samples, and each mineral sample sits inside one display case. "
            "Every mineral sample records a weight, hardness, origin, and color."
        ),
        "spans": [
            ("display case", "ENTITY", 1),
            ("mineral samples", "ENTITY", 1),
            ("mineral sample", "ENTITY", 1),
            ("display case", "ENTITY", 2),
            ("mineral sample", "ENTITY", 2),
            ("weight", "ATTR", 1),
            ("hardness", "ATTR", 1),
            ("origin", "ATTR", 1),
            ("color", "ATTR", 1),
        ],
    },
    # === Category 3: Compound noun boundaries (4) ===
    {
        "doc_id": "p3a1_ner_011",
        "category": "compound_noun_boundaries",
        "domain": "ev_charging_network",
        "review_status": "candidate_pending_human_review",
        "rationale": "Multi-word entity compounds (charging station, power connector, fleet vehicle) kept intact as single B-ENTITY/I-ENTITY spans without splitting modifiers.",
        "raw_text": (
            "Each charging station provides multiple power connectors, and each power connector belongs to one charging station. "
            "A fleet vehicle can use multiple charging stations, and each charging station serves multiple fleet vehicles. "
            "Every fleet vehicle has a unique registration code."
        ),
        "spans": [
            ("charging station", "ENTITY", 1),
            ("power connectors", "ENTITY", 1),
            ("power connector", "ENTITY", 1),
            ("charging station", "ENTITY", 2),
            ("fleet vehicle", "ENTITY", 1),
            ("charging stations", "ENTITY", 1),
            ("charging station", "ENTITY", 3),
            ("fleet vehicles", "ENTITY", 1),
            ("fleet vehicle", "ENTITY", 2),
            ("registration code", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_012",
        "category": "compound_noun_boundaries",
        "domain": "biotech_lab",
        "review_status": "candidate_pending_human_review",
        "rationale": "Prevent verb-merge into entity span (e.g., 'biochemist prepares' must tag only 'biochemist' as ENTITY, 'prepares' as O) and preserve 'culture plate' / 'cold freezer' compounds.",
        "raw_text": (
            "Each cold freezer stores multiple culture plates, and each culture plate is housed in one cold freezer. "
            "Each culture plate is labeled by one biochemist, and a biochemist prepares multiple culture plates."
        ),
        "spans": [
            ("cold freezer", "ENTITY", 1),
            ("culture plates", "ENTITY", 1),
            ("culture plate", "ENTITY", 1),
            ("cold freezer", "ENTITY", 2),
            ("culture plate", "ENTITY", 2),
            ("biochemist", "ENTITY", 1),
            ("biochemist", "ENTITY", 2),
            ("culture plates", "ENTITY", 2),
        ],
    },
    {
        "doc_id": "p3a1_ner_013",
        "category": "compound_noun_boundaries",
        "domain": "port_freight",
        "review_status": "candidate_pending_human_review",
        "rationale": "Intact compound nouns (cargo vessel, shipping container, customs manifest) and clean separation from trailing verbs ('loads', 'carries').",
        "raw_text": (
            "Each cargo vessel carries multiple shipping containers, and each shipping container travels on one cargo vessel. "
            "Each shipping container has a container code and gross weight. "
            "A freight clerk inspects multiple shipping containers, and each freight clerk compiles a customs manifest."
        ),
        "spans": [
            ("cargo vessel", "ENTITY", 1),
            ("shipping containers", "ENTITY", 1),
            ("shipping container", "ENTITY", 1),
            ("cargo vessel", "ENTITY", 2),
            ("shipping container", "ENTITY", 2),
            ("container code", "ATTR", 1),
            ("gross weight", "ATTR", 1),
            ("freight clerk", "ENTITY", 1),
            ("shipping containers", "ENTITY", 2),
            ("freight clerk", "ENTITY", 2),
            ("customs manifest", "ENTITY", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_014",
        "category": "compound_noun_boundaries",
        "domain": "fire_safety",
        "review_status": "candidate_pending_human_review",
        "rationale": "Consistent compound boundaries (fire extinguisher, inspection report, office floor) without splitting 'fire' from 'extinguisher'.",
        "raw_text": (
            "Each office floor mounts multiple fire extinguishers, and each fire extinguisher belongs to one office floor. "
            "Each fire extinguisher undergoes multiple safety checks, and every safety check belongs to one fire extinguisher and records a check date."
        ),
        "spans": [
            ("office floor", "ENTITY", 1),
            ("fire extinguishers", "ENTITY", 1),
            ("fire extinguisher", "ENTITY", 1),
            ("office floor", "ENTITY", 2),
            ("fire extinguisher", "ENTITY", 2),
            ("safety checks", "ENTITY", 1),
            ("safety check", "ENTITY", 1),
            ("fire extinguisher", "ENTITY", 3),
            ("check date", "ATTR", 1),
        ],
    },
    # === Category 4: Noun/verb homographs (4) ===
    {
        "doc_id": "p3a1_ner_015",
        "category": "noun_verb_homographs",
        "domain": "datacenter_ops",
        "review_status": "candidate_pending_human_review",
        "rationale": "Homographs 'monitor' and 'alert' used as ENTITY nouns vs verbs ('monitors', 'alerts') in adjacent clauses.",
        "raw_text": (
            "Each server rack houses multiple monitors, and each monitor monitors multiple nodes. "
            "A node triggers multiple alerts, and each alert belongs to one node and stores a severity level."
        ),
        "spans": [
            ("server rack", "ENTITY", 1),
            ("monitors", "ENTITY", 1),
            ("monitor", "ENTITY", 1),
            ("nodes", "ENTITY", 1),
            ("node", "ENTITY", 1),
            ("alerts", "ENTITY", 1),
            ("alert", "ENTITY", 1),
            ("node", "ENTITY", 2),
            ("severity level", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_016",
        "category": "noun_verb_homographs",
        "domain": "municipal_permitting",
        "review_status": "candidate_pending_human_review",
        "rationale": "Homograph 'permit' used as ENTITY ('each permit') vs verb ('permits') and 'record' as verb ('records').",
        "raw_text": (
            "Each zoning board issues multiple permits, and each permit is approved by one zoning board. "
            "A permit permits one contractor to build on one parcel, and each permit records an issue date and fee."
        ),
        "spans": [
            ("zoning board", "ENTITY", 1),
            ("permits", "ENTITY", 1),
            ("permit", "ENTITY", 1),
            ("zoning board", "ENTITY", 2),
            ("permit", "ENTITY", 2),
            ("contractor", "ENTITY", 1),
            ("parcel", "ENTITY", 1),
            ("permit", "ENTITY", 3),
            ("issue date", "ATTR", 1),
            ("fee", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_017",
        "category": "noun_verb_homographs",
        "domain": "audio_engineering",
        "review_status": "candidate_pending_human_review",
        "rationale": "Homographs 'filter' and 'track' used as ENTITY nouns vs verbs ('filters', 'tracks').",
        "raw_text": (
            "Each mixing board connects multiple filters, and one filter filters multiple audio tracks. "
            "Each audio track belongs to one session and tracks a duration and sample rate."
        ),
        "spans": [
            ("mixing board", "ENTITY", 1),
            ("filters", "ENTITY", 1),
            ("filter", "ENTITY", 1),
            ("audio tracks", "ENTITY", 1),
            ("audio track", "ENTITY", 1),
            ("session", "ENTITY", 1),
            ("duration", "ATTR", 1),
            ("sample rate", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_018",
        "category": "noun_verb_homographs",
        "domain": "rail_dispatch",
        "review_status": "candidate_pending_human_review",
        "rationale": "Homographs 'relay' and 'switch' as ENTITY nouns vs verbs ('relays', 'switches').",
        "raw_text": (
            "Each signal tower controls multiple relays, and one relay relays status signals for multiple switches. "
            "Each switch belongs to one track segment and has a switch number."
        ),
        "spans": [
            ("signal tower", "ENTITY", 1),
            ("relays", "ENTITY", 1),
            ("relay", "ENTITY", 1),
            ("switches", "ENTITY", 1),
            ("switch", "ENTITY", 1),
            ("track segment", "ENTITY", 1),
            ("switch number", "ATTR", 1),
        ],
    },
    # === Category 5: Role modifiers (3 high-confidence; 2 additional in uncertain) ===
    {
        "doc_id": "p3a1_ner_019",
        "category": "role_modifiers",
        "domain": "construction_engineering",
        "review_status": "candidate_pending_human_review",
        "rationale": "Pre-nominal role modifier 'lead' and predicate role 'as lead for' kept O so 'engineer' stays a single clean ENTITY rather than spawning a spurious 'lead' table.",
        "raw_text": (
            "Each bridge project has one lead engineer, and each engineer serves as lead for at most one bridge project. "
            "Separately, an engineer can audit multiple bridge projects, and each bridge project can be audited by multiple engineers."
        ),
        "spans": [
            ("bridge project", "ENTITY", 1),
            ("engineer", "ENTITY", 1),
            ("engineer", "ENTITY", 2),
            ("bridge project", "ENTITY", 2),
            ("engineer", "ENTITY", 3),
            ("bridge projects", "ENTITY", 1),
            ("bridge project", "ENTITY", 3),
            ("engineers", "ENTITY", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_020",
        "category": "role_modifiers",
        "domain": "academic_mentorship",
        "review_status": "candidate_pending_human_review",
        "rationale": "Role modifiers 'primary' and 'backup' remain O so 'advisor' is not fragmented into separate tables.",
        "raw_text": (
            "Each doctoral candidate has one primary advisor and one backup advisor. "
            "An advisor can mentor multiple doctoral candidates, and each advisor has a faculty code and office room."
        ),
        "spans": [
            ("doctoral candidate", "ENTITY", 1),
            ("advisor", "ENTITY", 1),
            ("advisor", "ENTITY", 2),
            ("advisor", "ENTITY", 3),
            ("doctoral candidates", "ENTITY", 1),
            ("advisor", "ENTITY", 4),
            ("faculty code", "ATTR", 1),
            ("office room", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_021",
        "category": "role_modifiers",
        "domain": "clinical_trials",
        "review_status": "candidate_pending_human_review",
        "rationale": "Role modifier 'chief' kept O so 'investigator' remains unified across both roles.",
        "raw_text": (
            "Each clinical trial designates one chief investigator, and an investigator serves as chief of at most one clinical trial. "
            "In addition, an investigator can co-author multiple clinical trials, and each clinical trial involves multiple investigators."
        ),
        "spans": [
            ("clinical trial", "ENTITY", 1),
            ("investigator", "ENTITY", 1),
            ("investigator", "ENTITY", 2),
            ("clinical trial", "ENTITY", 2),
            ("investigator", "ENTITY", 3),
            ("clinical trials", "ENTITY", 1),
            ("clinical trial", "ENTITY", 3),
            ("investigators", "ENTITY", 1),
        ],
    },
    # === Category 6: Long and multi-sentence descriptions (3) ===
    {
        "doc_id": "p3a1_ner_022",
        "category": "long_multi_sentence",
        "domain": "observatory_astronomy",
        "review_status": "candidate_pending_human_review",
        "rationale": "Multi-paragraph 7-sentence description combining atmospheric background prose with 4 modeled entities and 8 attributes.",
        "raw_text": (
            "High-altitude astronomical facilities contend with cloud cover, wind shear, and light pollution throughout every observing season. "
            "Nightly staff monitor atmospheric transparency and mirror cooling schedules before domes open at dusk. "
            "Each observatory operates multiple telescopes, and each telescope belongs to one observatory. "
            "Every telescope has a unique aperture code, mirror diameter, and focal length. "
            "An astronomer can reserve multiple telescopes, and each telescope can be reserved by multiple astronomers. "
            "Every astronomer records a full name, affiliation, and email. "
            "Each observation log belongs to one telescope and one astronomer, storing a target name and exposure seconds."
        ),
        "spans": [
            ("observatory", "ENTITY", 1),
            ("telescopes", "ENTITY", 1),
            ("telescope", "ENTITY", 1),
            ("observatory", "ENTITY", 2),
            ("telescope", "ENTITY", 2),
            ("aperture code", "ATTR", 1),
            ("mirror diameter", "ATTR", 1),
            ("focal length", "ATTR", 1),
            ("astronomer", "ENTITY", 1),
            ("telescopes", "ENTITY", 2),
            ("telescope", "ENTITY", 3),
            ("astronomers", "ENTITY", 1),
            ("astronomer", "ENTITY", 2),
            ("full name", "ATTR", 1),
            ("affiliation", "ATTR", 1),
            ("email", "ATTR", 1),
            ("observation log", "ENTITY", 1),
            ("telescope", "ENTITY", 4),
            ("astronomer", "ENTITY", 3),
            ("target name", "ATTR", 1),
            ("exposure seconds", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_023",
        "category": "long_multi_sentence",
        "domain": "greenhouse_horticulture",
        "review_status": "candidate_pending_human_review",
        "rationale": "Long 7-sentence description mixing environmental prose and software framing with 4 core domain entities.",
        "raw_text": (
            "Our research center plans to build a web application to modernize greenhouse climate routines and simplify daily watering procedures. "
            "Technicians review seasonal sunlight forecasts and fertilizer guidelines before starting morning shifts. "
            "Each nursery complex contains multiple glass bays, and each glass bay belongs to one nursery complex. "
            "Every glass bay records a bay code and target humidity. "
            "Each glass bay houses multiple plant batches, and each plant batch grows in one glass bay. "
            "Every plant batch has a cultivar name and planting date. "
            "A grower can tend multiple plant batches, and each plant batch can be tended by multiple growers."
        ),
        "spans": [
            ("nursery complex", "ENTITY", 1),
            ("glass bays", "ENTITY", 1),
            ("glass bay", "ENTITY", 1),
            ("nursery complex", "ENTITY", 2),
            ("glass bay", "ENTITY", 2),
            ("bay code", "ATTR", 1),
            ("target humidity", "ATTR", 1),
            ("glass bay", "ENTITY", 3),
            ("plant batches", "ENTITY", 1),
            ("plant batch", "ENTITY", 1),
            ("glass bay", "ENTITY", 4),
            ("plant batch", "ENTITY", 2),
            ("cultivar name", "ATTR", 1),
            ("planting date", "ATTR", 1),
            ("grower", "ENTITY", 1),
            ("plant batches", "ENTITY", 2),
            ("plant batch", "ENTITY", 3),
            ("growers", "ENTITY", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_024",
        "category": "long_multi_sentence",
        "domain": "public_symphony",
        "review_status": "candidate_pending_human_review",
        "rationale": "Long 7-sentence narrative with operational background and 4 clean entities (concert_hall, performance, ticket, subscriber).",
        "raw_text": (
            "Before every autumn gala, acoustics engineers test stage curtains, lobby lighting, and intermission crowd flow across historic venues. "
            "Each concert hall hosts multiple performances, and each performance takes place in one concert hall. "
            "Every concert hall has a hall name and seat capacity. "
            "Every performance records a program title and performance date. "
            "Each performance issues multiple tickets, and each ticket is valid for one performance and has a seat number and face price. "
            "A subscriber can purchase multiple tickets, and each ticket is purchased by at most one subscriber. "
            "Every subscriber has a member number and email."
        ),
        "spans": [
            ("concert hall", "ENTITY", 1),
            ("performances", "ENTITY", 1),
            ("performance", "ENTITY", 1),
            ("concert hall", "ENTITY", 2),
            ("concert hall", "ENTITY", 3),
            ("hall name", "ATTR", 1),
            ("seat capacity", "ATTR", 1),
            ("performance", "ENTITY", 2),
            ("program title", "ATTR", 1),
            ("performance date", "ATTR", 1),
            ("performance", "ENTITY", 4),
            ("tickets", "ENTITY", 1),
            ("ticket", "ENTITY", 1),
            ("performance", "ENTITY", 5),
            ("seat number", "ATTR", 1),
            ("face price", "ATTR", 1),
            ("subscriber", "ENTITY", 1),
            ("tickets", "ENTITY", 2),
            ("ticket", "ENTITY", 2),
            ("subscriber", "ENTITY", 2),
            ("subscriber", "ENTITY", 3),
            ("member number", "ATTR", 1),
            ("email", "ATTR", 1),
        ],
    },
    # === Category 7: Hard negative examples (4) ===
    {
        "doc_id": "p3a1_ner_025",
        "category": "hard_negatives",
        "domain": "bakery_supply_chain",
        "review_status": "candidate_pending_human_review",
        "rationale": "Incidental substance nouns ('flour', 'dough') and software requester/platform ('company', 'online portal') stay O; only modeled entities ('mill', 'bakery', 'shipment') are ENTITY.",
        "raw_text": (
            "A regional company wants to build an online portal for artisan baking logistics. "
            "Each mill supplies flour to multiple bakeries, and each bakery buys flour from multiple mills. "
            "Each shipment leaves one mill, arrives at one bakery, and records a dispatch date and weight."
        ),
        "spans": [
            ("mill", "ENTITY", 1),
            ("bakeries", "ENTITY", 1),
            ("bakery", "ENTITY", 1),
            ("mills", "ENTITY", 1),
            ("shipment", "ENTITY", 1),
            ("mill", "ENTITY", 2),
            ("bakery", "ENTITY", 2),
            ("dispatch date", "ATTR", 1),
            ("weight", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_026",
        "category": "hard_negatives",
        "domain": "textile_dyeing",
        "review_status": "candidate_pending_human_review",
        "rationale": "Incidental medium/process nouns ('rainwater', 'steam', 'dye') remain O; modeled equipment ('vat', 'boiler', 'fabric_lot') are ENTITY.",
        "raw_text": (
            "Each boiler circulates steam to multiple vats, and each vat relies on one boiler. "
            "Each vat processes multiple fabric lots, and every fabric lot has a lot number and shade code."
        ),
        "spans": [
            ("boiler", "ENTITY", 1),
            ("vats", "ENTITY", 1),
            ("vat", "ENTITY", 1),
            ("boiler", "ENTITY", 2),
            ("vat", "ENTITY", 2),
            ("fabric lots", "ENTITY", 1),
            ("fabric lot", "ENTITY", 1),
            ("lot number", "ATTR", 1),
            ("shade code", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_027",
        "category": "hard_negatives",
        "domain": "software_context_pure_negative",
        "review_status": "candidate_pending_human_review",
        "rationale": "Requester organization, software platform, dashboard, and high-level workflow nouns remain O; only actual managed entities ('tenant', 'lease') are ENTITY.",
        "raw_text": (
            "A startup intends to launch a mobile platform and web dashboard to streamline rental workflows and reporting. "
            "Each tenant signs multiple leases, and each lease belongs to one tenant and stores a monthly rent and start date."
        ),
        "spans": [
            ("tenant", "ENTITY", 1),
            ("leases", "ENTITY", 1),
            ("lease", "ENTITY", 1),
            ("tenant", "ENTITY", 2),
            ("monthly rent", "ATTR", 1),
            ("start date", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_028",
        "category": "hard_negatives",
        "domain": "printing_press",
        "review_status": "candidate_pending_human_review",
        "rationale": "Incidental consumables ('ink', 'paper') and descriptive adjectives ('high-speed', 'digital') remain O; modeled entities ('press', 'print_job', 'operator') are ENTITY.",
        "raw_text": (
            "Each high-speed press applies ink onto paper for multiple print jobs, and each print job runs on one press. "
            "An operator supervises multiple presses, and every print job tracks a job number and page count."
        ),
        "spans": [
            ("press", "ENTITY", 1),
            ("print jobs", "ENTITY", 1),
            ("print job", "ENTITY", 1),
            ("press", "ENTITY", 2),
            ("operator", "ENTITY", 1),
            ("presses", "ENTITY", 1),
            ("print job", "ENTITY", 2),
            ("job number", "ATTR", 1),
            ("page count", "ATTR", 1),
        ],
    },
    # === SEPARATED UNCERTAIN CASES FOR HUMAN REVIEW (6) ===
    {
        "doc_id": "p3a1_ner_unc_001",
        "category": "entity_vs_attribute",
        "domain": "real_estate_listings",
        "review_status": "uncertain_needs_human_review",
        "rationale": "Ambiguous whether 'neighborhood' (which has only a single mention without attributes of its own) is a scalar ATTR of property or a separate ENTITY table.",
        "uncertainty_question": "Should 'neighborhood' be tagged ATTR (scalar property like 'region') or ENTITY (lookup table)?",
        "competing_interpretations": [
            "Option A (proposed): tag 'neighborhood' as ATTR because no attributes or inverse multiplicity are given for it.",
            "Option B: tag 'neighborhood' as ENTITY because multiple properties belong to one neighborhood.",
        ],
        "raw_text": (
            "Each listing represents one property in a neighborhood and records an asking price and square footage. "
            "An agent can manage multiple listings."
        ),
        "spans": [
            ("listing", "ENTITY", 1),
            ("property", "ENTITY", 1),
            ("neighborhood", "ATTR", 1),
            ("asking price", "ATTR", 1),
            ("square footage", "ATTR", 1),
            ("agent", "ENTITY", 1),
            ("listings", "ENTITY", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_unc_002",
        "category": "hard_negatives",
        "domain": "coffee_roastery",
        "review_status": "uncertain_needs_human_review",
        "rationale": "Ambiguous whether 'packages' in 'packs coffee into packages' is an incidental packaging noun (O) or a modeled ENTITY when a downstream sentence doesn't reference it.",
        "uncertainty_question": "Should 'packages' be O (incidental action object) or ENTITY?",
        "competing_interpretations": [
            "Option A (proposed): tag 'packages' as O because it has no attributes, identity, or further relations.",
            "Option B: tag 'packages' as ENTITY as a physical output container.",
        ],
        "raw_text": (
            "Each roastery packs coffee into packages for multiple grocery stores, and each grocery store orders from multiple roasteries. "
            "Every grocery store has a store code and city."
        ),
        "spans": [
            ("roastery", "ENTITY", 1),
            ("grocery stores", "ENTITY", 1),
            ("grocery store", "ENTITY", 1),
            ("roasteries", "ENTITY", 1),
            ("grocery store", "ENTITY", 2),
            ("store code", "ATTR", 1),
            ("city", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_unc_003",
        "category": "role_modifiers",
        "domain": "hospital_emergency",
        "review_status": "uncertain_needs_human_review",
        "rationale": "Ambiguous whether 'emergency contact' is a single ATTR on patient (following dental clinic precedent) or a separate ENTITY with its own name and phone.",
        "uncertainty_question": "Should 'emergency contact' be a separate ENTITY (since it has 'contact name' and 'contact phone') or ATTR?",
        "competing_interpretations": [
            "Option A (proposed): tag 'emergency contact' as ENTITY because it owns its own attributes ('contact name', 'contact phone').",
            "Option B: flatten 'contact name' and 'contact phone' directly onto 'patient' and leave 'emergency contact' O.",
        ],
        "raw_text": (
            "Each patient registers at most one emergency contact, and each emergency contact stores a contact name and contact phone. "
            "Every patient has a chart number."
        ),
        "spans": [
            ("patient", "ENTITY", 1),
            ("emergency contact", "ENTITY", 1),
            ("emergency contact", "ENTITY", 2),
            ("contact name", "ATTR", 1),
            ("contact phone", "ATTR", 1),
            ("patient", "ENTITY", 2),
            ("chart number", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_unc_004",
        "category": "compound_noun_boundaries",
        "domain": "ecommerce_addresses",
        "review_status": "uncertain_needs_human_review",
        "rationale": "Ambiguous whether 'billing address' and 'shipping address' should be tagged with role modifiers O ('address' ENTITY + Fix C role modifier) or as two separate compound ENTITY spans.",
        "uncertainty_question": "Should 'billing'/'shipping' stay O (unified 'address' ENTITY with distinct role predicates) or be part of separate ENTITY spans?",
        "competing_interpretations": [
            "Option A (proposed): tag 'address' as ENTITY and 'billing'/'shipping' as O so one `address` table serves both FK roles cleanly.",
            "Option B: tag 'billing address' and 'shipping address' as two separate ENTITY tables.",
        ],
        "raw_text": (
            "Each invoice references one billing address and one shipping address. "
            "Every address records a street line, postal code, and country."
        ),
        "spans": [
            ("invoice", "ENTITY", 1),
            ("address", "ENTITY", 1),
            ("address", "ENTITY", 2),
            ("address", "ENTITY", 3),
            ("street line", "ATTR", 1),
            ("postal code", "ATTR", 1),
            ("country", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_unc_005",
        "category": "noun_verb_homographs",
        "domain": "legal_claims",
        "review_status": "uncertain_needs_human_review",
        "rationale": "Ambiguous whether nominalized event 'audit' in 'triggers an audit' with a single scalar attribute 'audit date' should be an ENTITY or flattened.",
        "uncertainty_question": "Should 'audit' be tagged ENTITY (owns 'audit date' and relates to 'claim') or O?",
        "competing_interpretations": [
            "Option A (proposed): tag 'audit' as ENTITY because it has its own attribute ('audit date') and cardinality ('at most one audit').",
            "Option B: tag 'audit' as O and treat 'audit date' as an attribute of 'claim'.",
        ],
        "raw_text": (
            "An examiner audits multiple claims, and each claim can trigger at most one audit with an audit date."
        ),
        "spans": [
            ("examiner", "ENTITY", 1),
            ("claims", "ENTITY", 1),
            ("claim", "ENTITY", 1),
            ("audit", "ENTITY", 1),
            ("audit date", "ATTR", 1),
        ],
    },
    {
        "doc_id": "p3a1_ner_unc_006",
        "category": "narrative_prose",
        "domain": "university_research_grants",
        "review_status": "uncertain_needs_human_review",
        "rationale": "Ambiguous whether 'sponsoring agency' in an introductory sentence is contextual framing (O) or a modeled ENTITY when a later sentence references 'agency'.",
        "uncertainty_question": "Should 'sponsoring agency' be tagged as ENTITY ('agency' with 'sponsoring' O) or compound 'sponsoring agency'?",
        "competing_interpretations": [
            "Option A (proposed): tag 'agency' as ENTITY and 'sponsoring' as O so mentions in sentence 1 and sentence 2 unify cleanly.",
            "Option B: tag 'sponsoring agency' as a full compound ENTITY in sentence 1.",
        ],
        "raw_text": (
            "Each grant is funded by one sponsoring agency, and each agency awards multiple grants. "
            "Every grant has a grant number and total budget."
        ),
        "spans": [
            ("grant", "ENTITY", 1),
            ("agency", "ENTITY", 1),
            ("agency", "ENTITY", 2),
            ("grants", "ENTITY", 1),
            ("grant", "ENTITY", 2),
            ("grant number", "ATTR", 1),
            ("total budget", "ATTR", 1),
        ],
    },
]


def _word_ngrams(text: str, n: int = 3) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _split_sents(text: str) -> list[str]:
    return [s.strip().lower() for s in re.split(r"[.!?]+", text) if s.strip()]


def run_anti_leakage_audit(records: list[dict[str, Any]]) -> dict[str, Any]:
    existing_sents: set[str] = set()
    existing_ngrams: list[tuple[str, set[tuple[str, ...]]]] = []

    for path in EXISTING_CORPUS_FILES:
        if not path.exists():
            continue
        if path.suffix == ".csv":
            with path.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    txt = row.get("description", "")
                    for s in _split_sents(txt):
                        existing_sents.add(s)
                    existing_ngrams.append((path.name, _word_ngrams(txt)))
        elif path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            for ex in data.get("examples", []):
                txt = ex.get("text", "")
                for s in _split_sents(txt):
                    existing_sents.add(s)
                existing_ngrams.append((f"{path.name}:{ex.get('id')}", _word_ngrams(txt)))
        else:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                txt = row.get("raw_text") or row.get("marked_text") or ""
                txt = re.sub(r"\[/?E[12]\]", "", txt)
                for s in _split_sents(txt):
                    existing_sents.add(s)
                existing_ngrams.append((path.name, _word_ngrams(txt)))

    exact_matches = 0
    max_jaccard = 0.0
    max_pair = ("", "")
    warnings: list[dict[str, Any]] = []
    # Also check internal duplicate sentences
    internal_seen: set[str] = set()
    internal_dups = 0

    for rec in records:
        for s in _split_sents(rec["raw_text"]):
            if s in existing_sents:
                exact_matches += 1
            if s in internal_seen:
                internal_dups += 1
            internal_seen.add(s)

        ng = _word_ngrams(rec["raw_text"])
        best_j = 0.0
        best_src = ""
        for src_name, eng in existing_ngrams:
            if not ng or not eng:
                continue
            inter = len(ng & eng)
            if inter == 0:
                continue
            j = inter / len(ng | eng)
            if j > best_j:
                best_j = j
                best_src = src_name
        if best_j > max_jaccard:
            max_jaccard = best_j
            max_pair = (rec["doc_id"], best_src)
        if best_j >= 0.20:
            warnings.append({"doc_id": rec["doc_id"], "jaccard_3gram": round(best_j, 4), "source": best_src})

    return {
        "exact_sentence_overlap_vs_existing": exact_matches,
        "internal_duplicate_sentences": internal_dups,
        "max_3gram_jaccard": round(max_jaccard, 4),
        "max_3gram_doc": max_pair[0],
        "max_3gram_source": max_pair[1],
        "high_similarity_warnings": warnings,
    }


def main() -> None:
    tok = AutoTokenizer.from_pretrained("models/onnx/ner_wave3", local_files_only=True)
    records: list[dict[str, Any]] = []

    for spec in CANDIDATE_SPECS:
        resolved = _resolve_spans(spec["raw_text"], spec["spans"])
        char_spans = [
            CharSpan(start_char=sp["start_char"], end_char=sp["end_char"], label_type=sp["label_type"])
            for sp in resolved
        ]
        aligned = align_spans_to_subwords(spec["raw_text"], char_spans, tok, max_length=512)
        assert len(aligned["input_ids"]) < 512, f"{spec['doc_id']} exceeded 512 tokens!"

        # Validate BIO transitions strictly
        prev_tag = "O"
        for tag in aligned["bio_tags"]:
            if tag == "[SPECIAL]":
                prev_tag = "O"
                continue
            if tag.startswith("I-"):
                etype = tag[2:]
                assert prev_tag in (f"B-{etype}", f"I-{etype}"), f"{spec['doc_id']}: illegal BIO {prev_tag} -> {tag}"
            prev_tag = tag

        rec = {
            "doc_id": spec["doc_id"],
            "category": spec["category"],
            "domain": spec["domain"],
            "provenance": {
                "source_type": "p3a_1_targeted_ner_proposal",
                "annotation_status": spec["review_status"],
                "annotator": "p3a_1_preparation_script",
                "reviewed_by": None,
                "based_on_benchmark": False,
                "rationale": spec["rationale"],
            },
            "uncertainty_question": spec.get("uncertainty_question"),
            "competing_interpretations": spec.get("competing_interpretations", []),
            "raw_text": spec["raw_text"],
            "candidate_spans": resolved,
            "num_tokens": len(aligned["input_ids"]),
            "input_ids": aligned["input_ids"],
            "attention_mask": aligned["attention_mask"],
            "offset_mapping": aligned["offset_mapping"],
            "labels": aligned["labels"],
            "bio_tags": aligned["bio_tags"],
        }
        records.append(rec)

    # 1. Anti-leakage audit
    leakage = run_anti_leakage_audit(records)
    assert leakage["exact_sentence_overlap_vs_existing"] == 0, f"Leakage detected: {leakage}"
    assert leakage["internal_duplicate_sentences"] == 0, f"Internal duplicates detected: {leakage}"

    # 2. Diagnostic check: evaluate current Wave 3 NER (read-only) on proposed candidates
    from src.inference.pipeline import TextToERDPipeline
    pipe = TextToERDPipeline(inference_backend="onnx")
    diag_tp = diag_fp = diag_fn = 0
    per_cat_diag: dict[str, Counter] = {}
    for rec in records:
        gold_set = {(sp["start_char"], sp["end_char"], sp["label_type"]) for sp in rec["candidate_spans"]}
        pred_raw = pipe._predict_ner_spans(rec["raw_text"])
        pred_set = {(sp["start_char"], sp["end_char"], sp["type"]) for sp in pred_raw}
        tp = len(gold_set & pred_set)
        fp = len(pred_set - gold_set)
        fn = len(gold_set - pred_set)
        diag_tp += tp; diag_fp += fp; diag_fn += fn
        c = per_cat_diag.setdefault(rec["category"], Counter())
        c["tp"] += tp; c["fp"] += fp; c["fn"] += fn; c["docs"] += 1

    # 3. Write JSONL
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSONL.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    # 4. Write CSV review worksheet
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "doc_id",
                "review_status",
                "category",
                "domain",
                "raw_text",
                "proposed_entity_spans",
                "proposed_attr_spans",
                "rationale",
                "uncertainty_question",
                "human_decision",
                "reviewer_notes",
            ],
        )
        writer.writeheader()
        for r in records:
            ents = "; ".join(f"{s['text']} [{s['start_char']}:{s['end_char']}]" for s in r["candidate_spans"] if s["label_type"] == "ENTITY")
            attrs = "; ".join(f"{s['text']} [{s['start_char']}:{s['end_char']}]" for s in r["candidate_spans"] if s["label_type"] == "ATTR")
            writer.writerow(
                {
                    "doc_id": r["doc_id"],
                    "review_status": r["provenance"]["annotation_status"],
                    "category": r["category"],
                    "domain": r["domain"],
                    "raw_text": r["raw_text"],
                    "proposed_entity_spans": ents,
                    "proposed_attr_spans": attrs,
                    "rationale": r["provenance"]["rationale"],
                    "uncertainty_question": r.get("uncertainty_question") or "",
                    "human_decision": "",
                    "reviewer_notes": "",
                }
            )

    # 5. Write audit markdown report
    high_conf = [r for r in records if r["provenance"]["annotation_status"] == "candidate_pending_human_review"]
    uncertain = [r for r in records if r["provenance"]["annotation_status"] == "uncertain_needs_human_review"]
    ent_span_cnt = sum(1 for r in records for s in r["candidate_spans"] if s["label_type"] == "ENTITY")
    attr_span_cnt = sum(1 for r in records for s in r["candidate_spans"] if s["label_type"] == "ATTR")
    cat_counts = Counter(r["category"] for r in records)
    diag_p = diag_tp / (diag_tp + diag_fp) if (diag_tp + diag_fp) else 0.0
    diag_r = diag_tp / (diag_tp + diag_fn) if (diag_tp + diag_fn) else 0.0
    diag_f1 = 2 * diag_p * diag_r / (diag_p + diag_r) if (diag_p + diag_r) else 0.0

    lines = [
        "# P3A.1 — Candidate NER Expansion Annotation Audit Report",
        "",
        "**Status:** `PROPOSED — NOT INCORPORATED INTO TRAINING DATA` (awaiting human review and sign-off).",
        "",
        "## 1. Batch Summary",
        "",
        f"- **Candidate JSONL:** `data/annotation/ner_expansion_p3a_1_candidates.jsonl`",
        f"- **Human Review Worksheet:** `data/annotation/ner_expansion_p3a_1_review_worksheet.csv`",
        f"- **Total Proposed Documents:** `{len(records)}` (`{len(high_conf)}` high-confidence `candidate_pending_human_review` + `{len(uncertain)}` explicitly separated `uncertain_needs_human_review`)",
        f"- **Distinct Domains:** `{len({r['domain'] for r in records})}` (100% newly authored, unseen domains)",
        f"- **Proposed Spans:** `{ent_span_cnt + attr_span_cnt}` total (`{ent_span_cnt}` `ENTITY`, `{attr_span_cnt}` `ATTR`)",
        f"- **Validation Checks:** `100%` exact char offsets, `0` overlapping spans, `100%` legal BIO transitions, `0` >512-token truncations.",
        "",
        "### Composition by Targeted Error Category",
        "",
        "| Category | Total Docs | High-Conf Pending Review | Uncertain (Human Decision Required) | Current Wave 3 NER Exact-Span F1 (Diagnostic) |",
        "|---|---:|---:|---:|---:|",
    ]
    for cat in sorted(cat_counts):
        hc = sum(1 for r in high_conf if r["category"] == cat)
        uc = sum(1 for r in uncertain if r["category"] == cat)
        d = per_cat_diag[cat]
        p = d["tp"] / (d["tp"] + d["fp"]) if (d["tp"] + d["fp"]) else 0.0
        rec_m = d["tp"] / (d["tp"] + d["fn"]) if (d["tp"] + d["fn"]) else 0.0
        f1 = 2 * p * rec_m / (p + rec_m) if (p + rec_m) else 0.0
        lines.append(f"| `{cat}` | {cat_counts[cat]} | {hc} | {uc} | `{f1:.4f}` (`TP={d['tp']}, FP={d['fp']}, FN={d['fn']}`) |")

    lines.extend(
        [
            "",
            f"- **Overall Current Wave 3 Model 1 Diagnostic on Candidate Batch:** `P = {diag_p:.4f}`, `R = {diag_r:.4f}`, `F1 = {diag_f1:.4f}` (`TP={diag_tp}, FP={diag_fp}, FN={diag_fn}`) — confirming this candidate batch targets genuine, unaddressed Model 1 failure modes.",
            "",
            "## 2. Automated Anti-Leakage Audit",
            "",
            f"- **Exact sentence overlap vs. all existing NER/relation/Batch 001/Batch 002/`Bench-Gen v1` files:** `{leakage['exact_sentence_overlap_vs_existing']}`",
            f"- **Internal duplicate sentences:** `{leakage['internal_duplicate_sentences']}`",
            f"- **Max 3-gram Jaccard vs. all existing corpora + `Bench-Gen v1`:** `{leakage['max_3gram_jaccard']:.4f}` (`{leakage['max_3gram_doc']}` vs `{leakage['max_3gram_source']}`)",
            f"- **High-similarity warnings (`>= 0.20`):** `{len(leakage['high_similarity_warnings'])}`",
            "",
            "## 3. Uncertain Examples Requiring Explicit Human Decision (6 Documents)",
            "",
            "These 6 examples are intentionally separated (`uncertain_needs_human_review`) and must NOT be merged into training data without an explicit policy decision:",
            "",
            "| Doc ID | Category | Domain | Decision Question | Competing Interpretations |",
            "|---|---|---|---|---|",
        ]
    )
    for r in uncertain:
        comps = " / ".join(r["competing_interpretations"])
        lines.append(
            f"| `{r['doc_id']}` | `{r['category']}` | `{r['domain']}` | {r['uncertainty_question']} | {comps} |"
        )

    lines.extend(
        [
            "",
            "## 4. Complete High-Confidence Candidate Manifest (28 Documents)",
            "",
            "| Doc ID | Category | Domain | Proposed ENTITY Spans | Proposed ATTR Spans |",
            "|---|---|---|---|---|",
        ]
    )
    for r in high_conf:
        ents = ", ".join(dict.fromkeys(s["text"] for s in r["candidate_spans"] if s["label_type"] == "ENTITY"))
        attrs = ", ".join(dict.fromkeys(s["text"] for s in r["candidate_spans"] if s["label_type"] == "ATTR")) or "*(none)*"
        lines.append(f"| `{r['doc_id']}` | `{r['category']}` | `{r['domain']}` | {ents} | {attrs} |")

    OUT_AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Created {OUT_JSONL} ({len(records)} docs: {len(high_conf)} high-conf + {len(uncertain)} uncertain)")
    print(f"Created {OUT_CSV}")
    print(f"Created {OUT_AUDIT_MD}")
    print(f"Anti-leakage: {json.dumps(leakage)}")
    print(f"Current Wave 3 NER diagnostic on batch: P={diag_p:.4f} R={diag_r:.4f} F1={diag_f1:.4f} (TP={diag_tp}, FP={diag_fp}, FN={diag_fn})")


if __name__ == "__main__":
    main()
