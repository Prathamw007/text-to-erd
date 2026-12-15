# Stage 1 Audit Report — Tier 1 External Text-to-ER / Text-to-UML Datasets

**Date:** 2026-12-14  
**Branch:** `feature/frontend-redesign`  
**Scope:** Acquisition, record-level inspection, license verification, UML-to-ER safety filtering, exhaustive deduplication against all local datasets and frozen `Bench-Gen v1`, schema-family clustering, and triage **ONLY**. No training, validation, test, benchmark, or model files were modified.

**Staged Artifacts (Isolated under `data/external_candidates/tier1_staging/`):**
- Fetch script: [fetch_tier1_external_datasets.py](file:///Users/pratham/Desktop/Projects/text-to-erd/scripts/fetch_tier1_external_datasets.py)
- Offline audit script: [audit_tier1_external_datasets.py](file:///Users/pratham/Desktop/Projects/text-to-erd/scripts/audit_tier1_external_datasets.py)
- Machine-readable audit summary: [tier1_audit_results.json](file:///Users/pratham/Desktop/Projects/text-to-erd/data/external_candidates/tier1_staging/tier1_audit_results.json)
- Combined usable + review candidates (`60` records): [tier1_usable_candidates.jsonl](file:///Users/pratham/Desktop/Projects/text-to-erd/data/external_candidates/tier1_staging/tier1_usable_candidates.jsonl)
- Questionable records human-review queue (`58` records): [tier1_questionable_review_queue.jsonl](file:///Users/pratham/Desktop/Projects/text-to-erd/data/external_candidates/tier1_staging/tier1_questionable_review_queue.jsonl)

---

## Executive Summary

Across **11 inventoried Tier 1 sources** (`17,792` raw records inspected; `1,680` ER/UML-class records parsed and audited), direct inspection of actual records revealed a stark split between **human-authored academic conceptual modeling corpora** and **synthetic LLM / scraped diagram corpora**:

- **Worth incorporating (after focused human review): 2 sources (`60` unique human-authored English conceptual modeling specifications across `56` distinct schema families)**
  1. **Zenodo `19599470` — *Text2UML Golden UML Dataset*** (`CC-BY-4.0`, `45` multi-paragraph human-authored case studies from KU Leuven, TU Wien, McGill, and RWTH)
  2. **Hugging Face `LaserOverrider/text2uml`** (`Apache-2.0`, `27` MERODE-style specs → **`15` genuinely non-duplicate records** after removing `12` exact/near duplicates of Zenodo `19599470`)
- **Zero leakage:** Across all **798 unique existing local texts** (all NER/Relation train/val/test splits, manual batches 001/002, ER2Text, Mendeley, Material-RE24) and all **48 frozen `Bench-Gen v1` examples**, there are **0 exact or near-duplicate overlaps** (maximum 3-gram Jaccard vs `Bench-Gen v1` is `0.0370`; vs local corpus is `0.0625`).
- **Rejected (do NOT incorporate): 8 sources + 1 GPL mirror (`1,620` audited ER/class records rejected)**
  - `Celiadraw/text-to-mermaid` (`685` ER rows) & `Celiadraw/text-to-mermaid-2` (`413` ER rows): **UNSPECIFIED license**, synthetic terse commands (*"Draw an ERD for X..."*) with LLM-hallucinated attributes and ungrounded cardinalities.
  - `huytd189/pintora-instruct` (`179` ER rows): generic 5–13 word prompts paired with randomly generated `Ent0`/`TABLE_0`/`field_0` placeholder schemas (`154/179`).
  - `huytd189/pintora-edit-instruct` (`55` ER rows): diagram-editing delta instructions, not text-to-ER descriptions.
  - `martincousseau/mermaid-persona-queries` (`50` queries): prompt-only evaluation queries with zero ground-truth schemas.
  - `ibivibiv/plantuml-training` (`276` class/entity rows): **UNSPECIFIED license**, LLM back-translated chatbot replies (*"Certainly! Here's a possible written request..."*) mostly describing software OOP APIs/interfaces.
  - Zenodo `14793041` (*Python-UML*) & `14045263` (*Java-UML*): obfuscated source-code-to-UML corpora, zero natural-language requirements.
  - GitHub `IlKaiser/text2uml`: `GPL-3.0` upstream mirror of the exact same `45` scenarios archived under `CC-BY-4.0` on Zenodo `19599470` (not double-counted).

> [!CAUTION]
> **Critical Integrity Finding in Zenodo `19599470` (`plantuml.txt` vs `plantuml_adjusted.txt`):**
> Each scenario directory contains both `plantuml.txt` and `plantuml_adjusted.txt` (differing in `34/45` scenarios). Direct inspection proved that `plantuml_adjusted.txt` **replaces UML inheritance (`<|--`) with synthetic `"0..*"--"0..*"` associations** (e.g., `Employee <|-- Pilot` becomes `Employee "0..*"--"0..*" Pilot`) for the original authors' LLM grading script. **Only `plantuml.txt` was parsed in this audit**, and `plantuml_adjusted.txt` must NEVER be used for ER/relationship extraction.

---

## 1. Source Inventory & License Verification

| # | Source ID | URL | Verified License | Redistribution | Format | Raw Size | ER / Class Subset | Provenance |
|---|---|---|---|---|---|---:|---:|---|
| 1 | `zenodo_19599470_text2uml` | [zenodo.org/records/19599470](https://zenodo.org/records/19599470) (DOI `10.5281/zenodo.19599470`, MD5 verified) | **CC-BY-4.0** | Permitted w/ attribution | 45 dirs: `description.md`, `plantuml.txt`, `metadata.txt` | 45 | 45 | **Human-authored academic** (KU Leuven 18, TU Wien 10, McGill 10, RWTH 7) |
| 2 | `github_IlKaiser__text2uml` | [github.com/IlKaiser/text2uml](https://github.com/IlKaiser/text2uml) | **GPL-3.0** | Copyleft (prefer Zenodo CC-BY-4.0 mirror) | GitHub repo (same 45 `dataset/` folders) | 45 | 0 *(mirror)* | Human-authored academic mirror *(not double-counted)* |
| 3 | `hf_LaserOverrider__text2uml` | [huggingface.co/datasets/LaserOverrider/text2uml](https://huggingface.co/datasets/LaserOverrider/text2uml) | **Apache-2.0** | Permitted | Parquet/JSONL (`name`, `instruction`, `input`, `output` PlantUML) | 27 | 27 | **Human-authored academic** (KU Leuven / MERODE style) |
| 4 | `hf_Celiadraw__text-to-mermaid` | [huggingface.co/datasets/Celiadraw/text-to-mermaid](https://huggingface.co/datasets/Celiadraw/text-to-mermaid) | **UNSPECIFIED** | Unclear — no license declared | CSV (`prompt`, `output` Mermaid) | 9,748 | 685 | **Synthetic LLM** |
| 5 | `hf_Celiadraw__text-to-mermaid-2` | [huggingface.co/datasets/Celiadraw/text-to-mermaid-2](https://huggingface.co/datasets/Celiadraw/text-to-mermaid-2) | **UNSPECIFIED** | Unclear — no license declared | CSV (`prompt`, `output` Mermaid) | 5,410 | 413 | **Synthetic LLM** |
| 6 | `hf_huytd189__pintora-instruct` | [huggingface.co/datasets/huytd189/pintora-instruct](https://huggingface.co/datasets/huytd189/pintora-instruct) | **MIT** | Permitted | CSV (`instruction`, `code` Pintora, `output`) | 1,004 | 179 | **Synthetic random template** |
| 7 | `hf_huytd189__pintora-edit-instruct` | [huggingface.co/datasets/huytd189/pintora-edit-instruct](https://huggingface.co/datasets/huytd189/pintora-edit-instruct) | **MIT** | Permitted | CSV (`instruction`, `input`, `output` Pintora) | 500 | 55 | **Synthetic diagram edit** |
| 8 | `hf_martincousseau__mermaid-persona-queries` | [huggingface.co/datasets/martincousseau/mermaid-persona-queries](https://huggingface.co/datasets/martincousseau/mermaid-persona-queries) | **CC-BY-4.0** | Permitted w/ attribution | JSONL (`id`, `query`, `persona_*`) | 50 *(+5 personas)* | 0 | **Synthetic prompt-only** (no ground-truth diagrams) |
| 9 | `hf_ibivibiv__plantuml-training` | [huggingface.co/datasets/ibivibiv/plantuml-training](https://huggingface.co/datasets/ibivibiv/plantuml-training) | **UNSPECIFIED** | Unclear — no license declared | Parquet/JSONL (`text`: `Instruction: ... Output: @startuml...`) | 972 | 276 | **Synthetic LLM back-translated** |
| 10 | `zenodo_14793041_python_uml` | [zenodo.org/records/14793041](https://zenodo.org/records/14793041) | **CC-BY-4.0** | Permitted w/ attribution | Plain text (`Python-UML.txt`, 25.5 MB) | 1 archive | 0 | **Code-to-UML** (obfuscated Python code) |
| 11 | `zenodo_14045263_java_uml` | [zenodo.org/records/14045263](https://zenodo.org/records/14045263) | **CC-BY-4.0** | Permitted w/ attribution | Plain text (`Java-UML.txt`, 24.5 MB) | 1 archive | 0 | **Code-to-UML** (obfuscated Java code) |

*Note on Complexity-Levels UML Study:* Web verification confirmed that *Leveraging Linguistic Metrics to Improve UML Class Diagram Generation Using Large Language Models* (`text2uml-complexity-levels-experiment.zip`) consists of 18 LLM-rewritten complexity paraphrases of the **exact same 45 source specifications** already acquired cleanly under `CC-BY-4.0` in Zenodo `19599470`. It was not double-acquired as an independent schema source.

---

## 2. Per-Dataset Quality & Suitability Report

| Source ID | Total Rows | ER / Class Parsed | Verified Usable | Potentially Usable (Review) | Rejected (ER Subset) | Primary Suitability Diagnosis |
|---|---:|---:|---:|---:|---:|---|
| `zenodo_19599470_text2uml` | 45 | 45 | **0** | **45** | 0 | **High-value human prose (96–674 words, all 45 English)** with gold PlantUML classes, attributes, and explicit multiplicities. All 45 placed in review because of UML constructs excluded (`102` inheritance, `35` methods, `33` enums, `26` abstract classes, `57` dotted/assoc-class, `3` n-ary diamonds) and/or ungrounded CamelCase/implicit spans requiring human check. |
| `hf_LaserOverrider__text2uml` | 27 | 27 | **2** | **13** | 12 | **High-value human MERODE prose** with explicit PlantUML multiplicities, **0 attributes**. `12/27` rejected as exact/near duplicates of Zenodo `19599470`; `2` spotless verified; `13` unique/variant specs need review mainly for MERODE reified association classes (e.g., `MemberAssignment`, `Assignment`). |
| `hf_Celiadraw__text-to-mermaid` | 9,748 | 685 | 0 | 0 | **685** | **Unsuitable:** UNSPECIFIED license; 685/685 terse synthetic commands (8–41 words, median 24) like *"Draw an ERD for a library management system. Include entities like..."*; attributes (`377` ungrounded) and cardinalities (`413` lacking text cues) are LLM-invented and violate our text-grounded cardinality policy. |
| `hf_Celiadraw__text-to-mermaid-2` | 5,410 | 413 | 0 | 0 | **413** | **Unsuitable:** UNSPECIFIED license; very short 1-sentence synthetic prompts (6–31 words, median 14); `355` terse commands, `330` `<18` words; attributes and cardinalities are ungrounded/hallucinated. |
| `hf_huytd189__pintora-instruct` | 1,004 | 179 | 0 | 0 | **179** | **Unsuitable:** All 179 prompts are 5–13 word generic requests (*"Design an Entity Relationship diagram"*); `154/179` have random placeholder identifiers (`Ent0`, `TABLE_0`, `field_0`) and nonsensical attribute types (`bool name`, `float address`). |
| `hf_huytd189__pintora-edit-instruct` | 500 | 55 | 0 | 0 | **55** | **Unsuitable:** Diagram-editing delta prompts (*"Add timestamps and soft delete to this ER diagram"*), not text-to-ER system specifications. |
| `hf_martincousseau__mermaid-persona-queries` | 50 | 0 | 0 | 0 | 0 | **Unsuitable:** Prompt-only evaluation queries (`id`, `query`, `persona_*`), zero target schemas or annotations. |
| `hf_ibivibiv__plantuml-training` | 972 | 276 | 0 | 0 | **276** | **Unsuitable:** UNSPECIFIED license; `272/276` are LLM back-translated chatbot replies (*"Certainly! Here's a possible written word request... Dear [Your Name]..."*); `107` software OOP/interface hierarchies (`NodeInterface`, `skinparam`, methods `135`); `187` lack `>=2` entities & `>=1` binary ER relation. |
| `zenodo_14793041_python_uml` | 1 | 0 | 0 | 0 | 0 | **Unsuitable:** Code-to-UML with obfuscated Python identifiers (`class fgfgfdg`, `def gfgdf`). |
| `zenodo_14045263_java_uml` | 1 | 0 | 0 | 0 | 0 | **Unsuitable:** Code-to-UML with obfuscated Java identifiers (`class PUUlCcOlkIv`). |

### UML-to-ER Construct Filtering Summary (Zenodo `19599470` + `LaserOverrider`)

Our PlantUML parser strictly excluded non-ER UML constructs instead of silently coercing them:
- **Inheritance (`<|--`, `--|>`, `-|>`) excluded:** `102` edges (across `28` Zenodo scenarios)
- **Methods (`(...)`) excluded:** `35` operations (across `8` Zenodo scenarios)
- **Enums (`enum ...`) excluded:** `33` enums (across `16` Zenodo scenarios)
- **Abstract classes (`abstract class`) flagged:** `26` superclasses (across `15` Zenodo scenarios)
- **Dotted dependencies / association-class links / `{XOR}` notes excluded:** `57` links (across `25` Zenodo scenarios)
- **PlantUML n-ary association `diamond` nodes excluded:** `3` edges (in `zenodo19599470::Cruise`)
- **Explicit binary associations / compositions (`*--`) / aggregations (`o--`) retained:** `427` binary relationships (`403` with explicit UML multiplicities; `24` genuinely unspecified → `UNKNOWN`)

---

## 3. Deduplication & Schema-Family Clustering Report

### 3.1 Deduplication Against All Existing Local Corpora & Frozen `Bench-Gen v1`

We indexed **798 unique local texts** spanning:
- Frozen `data/benchmarks/bench_gen_v1.json` (**48** benchmark examples)
- `semantic_ner_v3_curated`, `ner_expansion_p3a_2`, legacy `ner`, `semantic_ner_v1..v3`
- `relation_factored_v1`, `semantic_relation_wave3_contrastive`, `relation_transformer_v2`, `relation_transformer_v3_clean`, `semantic_relation_v3_curated`
- `manual_review_batch_001.csv`, `manual_review_batch_002.csv`, `pilot.jsonl`, `expansion_batch_001.jsonl`, `relations_*.jsonl`, `ner_expansion_p3a_1_candidates.jsonl`
- Existing `data/external_candidates/*.jsonl` (`ER2Text`, `Mendeley`, `RE24`) and raw text files in `data/raw/`

**Results:**
- **Bench-Gen v1 exact / sentence / near-duplicate hits (`>= 0.25` 3-gram Jaccard):** **0** (closest human candidate: `laseroverrider::FactoriesAndProducts` vs `BG-34`, 3-gram Jaccard = `0.0370`)
- **Existing local corpus exact / sentence / near-duplicate hits (`>= 0.25` 3-gram Jaccard):** **0** (closest human candidate: `laseroverrider::EmployeesAndDepartment` vs `rel_exp_009`, 3-gram Jaccard = `0.0625`)

### 3.2 Cross-Source Deduplication & Schema-Family Clusters (`12` Multi-Member Human Families)

To prevent train/val/test leakage, all duplicates and same-schema variants across `zenodo_19599470_text2uml` and `hf_LaserOverrider__text2uml` were clustered into shared `schema_family_id` groups. **`12` exact/near duplicates from `LaserOverrider/text2uml` were automatically rejected** in favor of the richer `Zenodo 19599470` CC-BY-4.0 records (which also include attributes and provenance metadata):

| Schema Family | Canonical Record (Retained) | Same-Family Duplicates (Rejected) | Same-Family Variants (Flagged for Review — Keep in Same Split!) |
|---|---|---|---|
| `FAM_0002` | `zenodo19599470::AlphaInsurance` | `laseroverrider::Alpha_Insurance_Basic` (exact `1.00`) | — |
| `FAM_0004` | `zenodo19599470::Boeing` | `laseroverrider::Boeing` (near-dup `0.739`) | — |
| `FAM_0018` | `zenodo19599470::GasStation_KUL` | `laseroverrider::GasStation` (exact `1.00`) | `zenodo19599470::GasStation_TUW` (independent TU Wien text, Jaccard `0.091`) |
| `FAM_0020` | `zenodo19599470::HomeForTheElderly` | `laseroverrider::HomeForTheElderly_Complex` (near-dup `0.964`) | — |
| `FAM_0021` | `zenodo19599470::HospitalHouseMD` | `laseroverrider::HospitalHouseMD` (exact `1.00`) | — |
| `FAM_0024` | `zenodo19599470::Kinepolis` | `laseroverrider::Kinepolis` (exact `1.00`) | `laseroverrider::Kinepolis_Simplified` (variant `0.833`) |
| `FAM_0026` | `zenodo19599470::Louvre` | `laseroverrider::LouvreMuseum` (exact `1.00`) | — |
| `FAM_0027` | `zenodo19599470::Menso` | `laseroverrider::Menso` (exact `1.00`) | — |
| `FAM_0031` | `zenodo19599470::ProjectManagement` | `laseroverrider::ProjectManagement_MPC` (near-dup `0.650`) | `laseroverrider::ProjectAdministration_` (variant `0.571`) |
| `FAM_0033` | `zenodo19599470::SellingGoods` | `laseroverrider::SellingGoods` (near-dup `0.983`) | `laseroverrider::CommercialCompany` (variant, entity Jaccard `1.00`) |
| `FAM_0037` | `zenodo19599470::StudentAppointment` | `laseroverrider::StudentAppointment` (exact `1.00`) | — |
| `FAM_0041` | `zenodo19599470::TreatmentPlans` | `laseroverrider::TreatmentPlans` (exact `1.00`) | — |

---

## 4. Combined Triage & Annotation Breakdown

All `60` non-rejected candidates are human-authored English conceptual modeling specifications under permissive licenses (`45` CC-BY-4.0, `15` Apache-2.0) spanning **`56` unique schema families**.

| Triage Category | Records | Unique Families | Entities (Grounded / Ungrounded) | Domain Attrs (Grounded / Ungrounded) | Relationships (Explicit Card. / UNKNOWN) | Cardinality Breakdown (`1:1` / `1:N` / `N:1` / `M:N` / `UNKNOWN`) |
|---|---:|---:|---:|---:|---:|---|
| **Verified Usable** *(zero flags, 100% grounded, 0 UML exclusions)* | **2** | 2 | **4** (`4` / `0`) | **0** (`0` / `0`) | **2** (`2` / `0`) | `0` / `1` / `0` / `1` / `0` |
| **Potentially Usable — Needs Review** *(human prose, explicit review flags)* | **58** | 54 | **492** (`399` / `93`) | **551** (`400` / `151`) | **425** (`401` / `24`) | `64` / `227` / `64` / `46` / `24` |
| **Combined Pool (Verified + Review)** | **60** | **56** | **496** (`403` / `93`) | **551** (`400` / `151`) | **427** (`403` / `24`) | `64` / `228` / `64` / `47` / `24` |
| **Rejected (Audited ER/Class Subset)** | **1,620** | — | — | — | — | Rejected due to license, synthetic hallucination, placeholder junk, edit/OOP format, or duplicates |

### 4.1 Verified Usable (`2` Spotless Records — Zero Review Flags)
1. `laseroverrider::FactoriesAndProducts` (`FAM_0048`, Apache-2.0): `2/2` grounded entities (`Factory`, `Product`), `1` explicit relationship (`M:N`).
2. `laseroverrider::EasyBank` (`FAM_0055`, Apache-2.0): `2/2` grounded entities (`Accountholder`, `Account`), `1` explicit relationship (`1:N`).

### 4.2 Fastest-to-Verify High-Cleanliness Subset Inside the Review Queue (`10` Zenodo Records — Zero UML Inheritance/Abstract/Enums)
These `10` Zenodo `19599470` specifications have **zero UML inheritance, zero abstract classes, zero enums, and zero dotted dependencies** — they only need quick spot-checking of a small number of ungrounded attribute/entity names or stripped methods:
- `zenodo19599470::GasStation_TUW` (`FAM_0018`, TU Wien): `5/5` grounded entities, `8/8` grounded attributes, `6/6` explicit cardinalities (flagged only because its folder name shares `GasStation` with `GasStation_KUL`).
- `zenodo19599470::HospitalHouseMD` (`FAM_0021`): `6/6` grounded entities, `3/3` grounded attributes, `6/6` explicit cardinalities (only `3` UML methods excluded).
- `zenodo19599470::Menso` (`FAM_0027`): `11/11` grounded entities, `8/10` grounded attributes, `11/11` explicit cardinalities.
- `zenodo19599470::SellingGoods` (`FAM_0033`): `8/8` grounded entities, `6/9` grounded attributes, `9/9` explicit cardinalities.
- `zenodo19599470::Boeing` (`FAM_0004`): `6/6` grounded entities, `2/5` grounded attributes, `6/6` explicit cardinalities.
- `zenodo19599470::Louvre` (`FAM_0026`): `7/7` grounded entities, `1/6` grounded attributes, `7/7` explicit cardinalities.
- `zenodo19599470::BusTransportationManagementSystem` (`FAM_0006`): `4/6` grounded entities, `6/7` grounded attributes, `4/4` explicit cardinalities.
- `zenodo19599470::GasStation_KUL` (`FAM_0018`): `6/7` grounded entities, `7/12` grounded attributes, `7/7` explicit cardinalities.
- `zenodo19599470::DestroyBlockGame` (`FAM_0011`): `12/14` grounded entities, `12/30` grounded attributes, `19/19` explicit cardinalities.
- `zenodo19599470::Kinepolis` (`FAM_0024`): `8/11` grounded entities, `3/13` grounded attributes, `12/12` explicit cardinalities (`8` methods excluded).

---

## 5. Questionable Records Requiring Human Review (`58` Records)

Full record-by-record payload is staged in [tier1_questionable_review_queue.jsonl](file:///Users/pratham/Desktop/Projects/text-to-erd/data/external_candidates/tier1_staging/tier1_questionable_review_queue.jsonl). Never auto-infer uncertain entity spans, attribute spans, or ungrounded cardinalities — every record in this queue carries explicit review flags:

1. **MERODE / UML Reified Association Classes & Ungrounded Entity Names (`45` records across Zenodo + LaserOverrider; `93` ungrounded entity names):**
   - Example: `laseroverrider::EmployeesAndLeaders` models *"employees are assigned as team-members, and one employee is assigned as a project-leader"* with reified classes `MemberAssignment` and `LeaderAssignment`, which do NOT appear as noun spans in the text.
   - Example: `zenodo19599470::AirTravel` uses `FlightExecution` and `ProviderCompany` (`Cruise`) where the prose says `flight` or `company`.
   - **Action needed in Stage 2 (if approved):** Keep only text-grounded spans for Model 1 NER BIO tagging; do NOT auto-project ungrounded reified classes into sentence-level NER spans.
2. **Ungrounded / Implicit / Typo Attributes (`34` Zenodo records; `151/551` domain attributes):**
   - Examples: typos in golden PlantUML (`Employee.Nmae`, `Ship.lenght`, `SeatCategory.Enterainment`) and implicit standard attributes (`Customer.Name`, `Employee.Ssn`, `Trajectory.Status`) added by the UML modeler without explicit mention in the prose.
   - **Action needed in Stage 2:** Include ONLY text-grounded attributes in Model 1 NER; exclude ungrounded or typo attributes unless verified verbatim in prose.
3. **Excluded UML Inheritance / Abstract Superclasses / Enums / Dotted Links (`32` Zenodo records):**
   - `28` scenarios contain `<|--` inheritance (`102` edges), `15` contain `abstract class` (`26`), `16` contain `enum` (`33`), `25` contain dotted dependencies/association classes (`57`), and `1` (`Cruise`) contains an n-ary `diamond` (`3`).
   - **Action needed in Stage 2:** Verify that after removing inheritance/enums/methods, the remaining concrete classes and binary associations accurately reflect the prose without orphaned relationships or inherited-cardinality loss.
4. **Missing Multiplicities in 3 Golden Diagrams (`CardGameApp`, `Ebike`, `TeamSportsScoutingSystem`):**
   - These `3` Zenodo scenarios omit multiplicities on all `23` of their PlantUML associations (`UNKNOWN` in our parser). They are usable for **Model 1 NER** and **relationship existence**, but NOT for directional cardinality supervision unless manually annotated against our text-grounded cardinality policy.
5. **Same-Schema-Family Variants (`4` records: `GasStation_TUW`, `CommercialCompany`, `Kinepolis_Simplified`, `ProjectAdministration_`):**
   - Must stay in the same split (`schema_family_id`) as their canonical counterpart (`FAM_0018`, `FAM_0033`, `FAM_0024`, `FAM_0031`) to guarantee zero split leakage.
6. **Text-Grounded Cardinality Verification (Critical for Model 2):**
   - Academic UML case studies frequently specify multiplicities in the diagram using domain conventions (e.g., `"0..1"` vs `"1..1"` or implicit inverse bounds) even when one side is only implied in prose. Before ANY extracted relationship pair enters Model 2 training (`relation_factored_v1` / factored Model 2), **every sentence-level `(E1, E2)` pair must pass our text-grounded directional cardinality audit** (preserving `UNKNOWN` whenever one direction is not explicitly stated in the text!).

---

## 6. Stage 1 Recommendation (Awaiting Your Approval)

| Source | Recommendation | Best Use in Text-to-ERD | Rationale |
|---|---|---|---|
| **Zenodo `19599470` (*Text2UML Golden UML Dataset*, `CC-BY-4.0`)** | **RECOMMENDED FOR STAGE 2 CURATION** (`45` unique human specs; start with the `10` zero-inheritance scenarios + `35` remaining reviewed scenarios) | **Both Model 1 NER** (`~350+` grounded `ENTITY`, `~400` grounded `ATTR` in rich multi-paragraph prose) **and Model 2 Factored Relation** (`~370` explicit-multiplicity binary associations across diverse unseen domains — after sentence-level text-grounding audit) | Best-in-class open (`CC-BY-4.0`), 100% human-authored, English, zero overlap with local data or `Bench-Gen v1`, rich multi-sentence prose that directly addresses our multi-sentence / real-world domain bottleneck. |
| **`LaserOverrider/text2uml` (`Apache-2.0`)** | **RECOMMENDED SELECTIVELY** (`15` non-duplicate specs only: `2` verified + `13` reviewed; drop the `12` Zenodo duplicates) | **Model 2 Factored Relation** (dense explicit multiplicity descriptions, including tricky 1:1 / 0..1 / M:N / temporal-transfer cases) + **Model 1 NER (entities only, no attributes)** | Clean `Apache-2.0`, 100% human-authored MERODE prose, zero local/`Bench-Gen v1` overlap; careful handling required for reified association classes (`Assignment`, `MemberAssignment`). |
| **`Celiadraw/text-to-mermaid` & `-2`, `pintora-instruct`, `pintora-edit-instruct`, `mermaid-persona-queries`, `ibivibiv/plantuml-training`, Zenodo `14793041` & `14045263`** | **DO NOT INCORPORATE (REJECT)** | None | Unspecified licenses (`Celiadraw`, `plantuml-training`), hallucinated ungrounded attributes/cardinalities, placeholder junk (`Ent0`/`TABLE_0`), prompt-only / diagram-edit / code-to-UML mismatch. Adding them would actively degrade both Model 1 and Model 2. |

### Proposed Next Step (Waiting for Your Approval)
If you approve incorporating **Zenodo `19599470` (`45` specs)** and the **`15` non-duplicate `LaserOverrider/text2uml` specs**:
1. Run **Stage 2 — Controlled Extraction & Human-Review Alignment**: align ONLY verbatim text-grounded `ENTITY` and `ATTR` spans (for Model 1 NER) and sentence-grounded `(exist, dir_12, dir_21)` pairs (for Model 2 Factored), preserving `schema_family_id` grouping and flagging all uncertain spans/cardinalities in a compact human-review worksheet before any training happens.
2. Keep all `8` rejected sources out of training (optionally deleting the large `~50 MB` rejected code-to-UML staging files if you want disk space back).
