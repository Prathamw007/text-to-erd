# P3A.1 — Candidate NER Expansion Annotation Audit Report

**Status:** `PROPOSED — NOT INCORPORATED INTO TRAINING DATA` (awaiting human review and sign-off).

## 1. Batch Summary

- **Candidate JSONL:** `data/annotation/ner_expansion_p3a_1_candidates.jsonl`
- **Human Review Worksheet:** `data/annotation/ner_expansion_p3a_1_review_worksheet.csv`
- **Total Proposed Documents:** `34` (`28` high-confidence `candidate_pending_human_review` + `6` explicitly separated `uncertain_needs_human_review`)
- **Distinct Domains:** `34` (100% newly authored, unseen domains)
- **Proposed Spans:** `333` total (`236` `ENTITY`, `97` `ATTR`)
- **Validation Checks:** `100%` exact char offsets, `0` overlapping spans, `100%` legal BIO transitions, `0` >512-token truncations.

### Composition by Targeted Error Category

| Category | Total Docs | High-Conf Pending Review | Uncertain (Human Decision Required) | Current Wave 3 NER Exact-Span F1 (Diagnostic) |
|---|---:|---:|---:|---:|
| `compound_noun_boundaries` | 5 | 4 | 1 | `0.9451` (`TP=43, FP=3, FN=2`) |
| `entity_vs_attribute` | 6 | 5 | 1 | `0.9748` (`TP=58, FP=1, FN=2`) |
| `hard_negatives` | 5 | 4 | 1 | `0.8791` (`TP=40, FP=11, FN=0`) |
| `long_multi_sentence` | 3 | 3 | 0 | `0.8212` (`TP=62, FP=27, FN=0`) |
| `narrative_prose` | 6 | 5 | 1 | `0.7692` (`TP=55, FP=32, FN=1`) |
| `noun_verb_homographs` | 5 | 4 | 1 | `0.9620` (`TP=38, FP=2, FN=1`) |
| `role_modifiers` | 4 | 3 | 1 | `0.8438` (`TP=27, FP=6, FN=4`) |

- **Overall Current Wave 3 Model 1 Diagnostic on Candidate Batch:** `P = 0.7975`, `R = 0.9700`, `F1 = 0.8753` (`TP=323, FP=82, FN=10`) — confirming this candidate batch targets genuine, unaddressed Model 1 failure modes.

## 2. Automated Anti-Leakage Audit

- **Exact sentence overlap vs. all existing NER/relation/Batch 001/Batch 002/`Bench-Gen v1` files:** `0`
- **Internal duplicate sentences:** `0`
- **Max 3-gram Jaccard vs. all existing corpora + `Bench-Gen v1`:** `0.1395` (`p3a1_ner_011` vs `train.jsonl`)
- **High-similarity warnings (`>= 0.20`):** `0`

## 3. Uncertain Examples Requiring Explicit Human Decision (6 Documents)

These 6 examples are intentionally separated (`uncertain_needs_human_review`) and must NOT be merged into training data without an explicit policy decision:

| Doc ID | Category | Domain | Decision Question | Competing Interpretations |
|---|---|---|---|---|
| `p3a1_ner_unc_001` | `entity_vs_attribute` | `real_estate_listings` | Should 'neighborhood' be tagged ATTR (scalar property like 'region') or ENTITY (lookup table)? | Option A (proposed): tag 'neighborhood' as ATTR because no attributes or inverse multiplicity are given for it. / Option B: tag 'neighborhood' as ENTITY because multiple properties belong to one neighborhood. |
| `p3a1_ner_unc_002` | `hard_negatives` | `coffee_roastery` | Should 'packages' be O (incidental action object) or ENTITY? | Option A (proposed): tag 'packages' as O because it has no attributes, identity, or further relations. / Option B: tag 'packages' as ENTITY as a physical output container. |
| `p3a1_ner_unc_003` | `role_modifiers` | `hospital_emergency` | Should 'emergency contact' be a separate ENTITY (since it has 'contact name' and 'contact phone') or ATTR? | Option A (proposed): tag 'emergency contact' as ENTITY because it owns its own attributes ('contact name', 'contact phone'). / Option B: flatten 'contact name' and 'contact phone' directly onto 'patient' and leave 'emergency contact' O. |
| `p3a1_ner_unc_004` | `compound_noun_boundaries` | `ecommerce_addresses` | Should 'billing'/'shipping' stay O (unified 'address' ENTITY with distinct role predicates) or be part of separate ENTITY spans? | Option A (proposed): tag 'address' as ENTITY and 'billing'/'shipping' as O so one `address` table serves both FK roles cleanly. / Option B: tag 'billing address' and 'shipping address' as two separate ENTITY tables. |
| `p3a1_ner_unc_005` | `noun_verb_homographs` | `legal_claims` | Should 'audit' be tagged ENTITY (owns 'audit date' and relates to 'claim') or O? | Option A (proposed): tag 'audit' as ENTITY because it has its own attribute ('audit date') and cardinality ('at most one audit'). / Option B: tag 'audit' as O and treat 'audit date' as an attribute of 'claim'. |
| `p3a1_ner_unc_006` | `narrative_prose` | `university_research_grants` | Should 'sponsoring agency' be tagged as ENTITY ('agency' with 'sponsoring' O) or compound 'sponsoring agency'? | Option A (proposed): tag 'agency' as ENTITY and 'sponsoring' as O so mentions in sentence 1 and sentence 2 unify cleanly. / Option B: tag 'sponsoring agency' as a full compound ENTITY in sentence 1. |

## 4. Complete High-Confidence Candidate Manifest (28 Documents)

| Doc ID | Category | Domain | Proposed ENTITY Spans | Proposed ATTR Spans |
|---|---|---|---|---|
| `p3a1_ner_001` | `narrative_prose` | `municipal_transit` | tram line, stations, station, tram lines | route code, operating status, station name, accessibility rating |
| `p3a1_ner_002` | `narrative_prose` | `clean_energy_wind` | wind farm, wind turbines, wind turbine | serial code, rotor diameter, rated capacity, site name, commissioning date |
| `p3a1_ner_003` | `narrative_prose` | `disaster_relief` | relief depot, aid kits, aid kit, volunteer | kit code, expiration date, full name, phone number |
| `p3a1_ner_004` | `narrative_prose` | `public_water_utility` | pumping station, neighborhoods, neighborhood, water meter, household | meter number, last reading |
| `p3a1_ner_005` | `narrative_prose` | `archival_cinema` | archive vault, film reels, film reel | reel identifier, runtime minutes, color format |
| `p3a1_ner_006` | `entity_vs_attribute` | `postal_logistics` | sorting hub, delivery vans, delivery van, driver | region, license plate, email, phone number, postal code |
| `p3a1_ner_007` | `entity_vs_attribute` | `agricultural_seedbank` | seed vault, seed lots, seed lot, botanist | collection year, germination rate, storage temperature, badge number, work email |
| `p3a1_ner_008` | `entity_vs_attribute` | `commercial_aviation` | hangar, aircraft | tail number, model year, seating capacity, zone code, ceiling height |
| `p3a1_ner_009` | `entity_vs_attribute` | `insurance_underwriting` | policyholder, policies, policy | tax identifier, street address, email, policy number, start date, premium amount |
| `p3a1_ner_010` | `entity_vs_attribute` | `geology_museum` | display case, mineral samples, mineral sample | weight, hardness, origin, color |
| `p3a1_ner_011` | `compound_noun_boundaries` | `ev_charging_network` | charging station, power connectors, power connector, fleet vehicle, charging stations, fleet vehicles | registration code |
| `p3a1_ner_012` | `compound_noun_boundaries` | `biotech_lab` | cold freezer, culture plates, culture plate, biochemist | *(none)* |
| `p3a1_ner_013` | `compound_noun_boundaries` | `port_freight` | cargo vessel, shipping containers, shipping container, freight clerk, customs manifest | container code, gross weight |
| `p3a1_ner_014` | `compound_noun_boundaries` | `fire_safety` | office floor, fire extinguishers, fire extinguisher, safety checks, safety check | check date |
| `p3a1_ner_015` | `noun_verb_homographs` | `datacenter_ops` | server rack, monitors, monitor, nodes, node, alerts, alert | severity level |
| `p3a1_ner_016` | `noun_verb_homographs` | `municipal_permitting` | zoning board, permits, permit, contractor, parcel | issue date, fee |
| `p3a1_ner_017` | `noun_verb_homographs` | `audio_engineering` | mixing board, filters, filter, audio tracks, audio track, session | duration, sample rate |
| `p3a1_ner_018` | `noun_verb_homographs` | `rail_dispatch` | signal tower, relays, relay, switches, switch, track segment | switch number |
| `p3a1_ner_019` | `role_modifiers` | `construction_engineering` | bridge project, engineer, bridge projects, engineers | *(none)* |
| `p3a1_ner_020` | `role_modifiers` | `academic_mentorship` | doctoral candidate, advisor, doctoral candidates | faculty code, office room |
| `p3a1_ner_021` | `role_modifiers` | `clinical_trials` | clinical trial, investigator, clinical trials, investigators | *(none)* |
| `p3a1_ner_022` | `long_multi_sentence` | `observatory_astronomy` | observatory, telescopes, telescope, astronomer, astronomers, observation log | aperture code, mirror diameter, focal length, full name, affiliation, email, target name, exposure seconds |
| `p3a1_ner_023` | `long_multi_sentence` | `greenhouse_horticulture` | nursery complex, glass bays, glass bay, plant batches, plant batch, grower, growers | bay code, target humidity, cultivar name, planting date |
| `p3a1_ner_024` | `long_multi_sentence` | `public_symphony` | concert hall, performances, performance, tickets, ticket, subscriber | hall name, seat capacity, program title, performance date, seat number, face price, member number, email |
| `p3a1_ner_025` | `hard_negatives` | `bakery_supply_chain` | mill, bakeries, bakery, mills, shipment | dispatch date, weight |
| `p3a1_ner_026` | `hard_negatives` | `textile_dyeing` | boiler, vats, vat, fabric lots, fabric lot | lot number, shade code |
| `p3a1_ner_027` | `hard_negatives` | `software_context_pure_negative` | tenant, leases, lease | monthly rent, start date |
| `p3a1_ner_028` | `hard_negatives` | `printing_press` | press, print jobs, print job, operator, presses | job number, page count |
