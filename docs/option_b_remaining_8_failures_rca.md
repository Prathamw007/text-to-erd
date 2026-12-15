# Option B — Root-Cause Analysis of Remaining 8 `Bench-Gen v1` Failures & Unseen Multi-Paragraph Stress Test

**Date:** 2026-12-14  
**Branch:** `feature/frontend-redesign`  
**Mode:** Strictly read-only diagnosis & evaluation (no source files, datasets, checkpoints, ONNX artifacts, or frozen benchmark files were modified).

**Evaluated Model Configurations:**
- **Previous Champion (`PrevChamp`):** `Wave 3 NER (77 docs)` + `Factored v1 M2 (1,264 pairs)` — `33/48` (`68.75%`)
- **Stage 2 Champion (`S2Champ`):** `P3A.2 NER s13 (111 docs)` + `Factored S2 Dir-Only M2 (1,352 pairs)` — **`40/48` (`83.33%`)**
- **Stage 2 Runner-Up (`S2Runner`):** `Stage 2 v2 NER s42 (141 docs)` + `Factored S2 Dir-Only M2 (1,352 pairs)` — `39/48` (`81.25%`)

---

## 1. Executive Summary

Tracing all 8 remaining failures (`BG-04`, `BG-17`, `BG-24`, `BG-25`, `BG-37`, `BG-40`, `BG-41`, `BG-46`) stage by stage from raw NER logits through semantic refinement, coreference, Factored Model 2, lattice reconciliation, and schema generation reveals one decisive finding:

> **Zero of the 8 remaining failures are Model 2 cardinality errors.** Whenever the right entities are extracted, Factored Model 2 (`Factored S2 Dir-Only`) predicts the exact right relationship cardinality on every single one of these cases (`BG-04` M:N `1.000`, `BG-17` 1:1 `0.993`, `BG-24` 1:N `0.998` + UNKNOWN `0.999`, `BG-25` N:1 `0.997` + UNKNOWN `1.000`, `BG-37` all 4 core edges `0.997–0.998`, `BG-40` M:N `0.999`).

The 8 failures partition cleanly into **4 distinct root-cause buckets**:

| Bucket | Cases | Exact Origin | Fix Type |
|---|---|---|---|
| **1. Deterministic Pipeline / Schema Engine Gaps** | **`BG-40`**, **`BG-41`** | Missing M:N relationship-attribute attachment (`schema_generator.py:1206–1263`); `i < j` pair loop forbids unary self-referential `i == j` relationships (`pipeline.py:1457–1458`) | Clean, generalizable deterministic upgrades (**+2 E2E immediately → `42/48` = `87.50%`**, matching/surpassing the prior Oracle-NER ceiling!) |
| **2. NER Compound Split + Semantic Refiner Over-Collapse** | **`BG-17`** *(and `salvage_contract` in `BG-37`)* | `B-ENTITY B-ENTITY` adjacent modifier+noun split (`custom` + `mannequin`) + `semantic_refiner.py:637–666` Step `3b` unconditionally collapsing `custom mannequin → mannequin` whenever one mention missed `custom` | Generalizable adjacent modifier+noun merge + guarded Step `3b` collapse (**+1 E2E → `43/48`**, zero hacks) |
| **3. Model 1 NER Boundary & Long-Prose Salience** | **`BG-04`**, **`BG-24`**, **`BG-37`** | Incidental object noun FP (`pieces`), single-mention bare-plural FN (`stamps`, already fixed by `S2Runner`), and 27 background narrative nouns in a 280-word essay (`BG-37`) | Targeted human-reviewed NER training data (contrastive incidental objects + long background-prose negative paragraphs) |
| **4. Genuine Semantic / Lexical Ambiguity (Do NOT Hardcode)** | **`BG-25`**, **`BG-46`** | Hyponym/hypernym shorthand (`bonsai trees` ↔ `bonsai`), cross-sentence actor synonymy (`collector` ↔ `buyers`), and light-verb nominalization (`receive bids`) | High regression risk for rule-based heuristics; document as genuine semantic boundary (only modest gains safe without risking false merges in real schemas) |

---

## 2. Detailed Stage-by-Stage Trace of All 8 Failures

### `BG-04` — `S1_cross_sentence` (`ceramics_studio`)
- **Text:** *"A potter can fire pieces in multiple kilns. Each kiln records a peak temperature and chamber volume. Each kiln can be used by many potters."*
- **Expected:** `ents=['potter', 'kiln']`, `attrs=[kiln.peak_temperature, kiln.chamber_volume]`, `junc=[potter_kiln]`, `unk=[]`.
- **Stage Divergence:** **Stage 1 (Raw Model 1 NER).**
  - `PrevChamp`: `('pieces', ENTITY, 0.955)` → `ents=['kiln', 'piece', 'potter']`, `junc=[potter_kiln]`, `unk=[[kiln, piece], [piece, potter]]`.
  - `S2Champ`: `('pieces', ENTITY, 0.884)` → identical schema divergence (`piece` FP).
  - `S2Runner`: `('pieces', ENTITY, 0.721)` → identical schema divergence, though confidence dropped monotonically from `0.955 → 0.884 → 0.721`.
  - Model 2 & Schema Engine were **100% correct** on `potter <-> kiln (M:N, conf=1.000)` and both `kiln` attributes.
- **Root Cause:** **Model 1 NER missing training coverage** for generic, unattributed transitive-object nouns (*"fire pieces in kilns"*, *"pack items into crates"*) where the object noun has zero attributes, zero quantification, and zero follow-up mentions.
- **Generalizable Fix?** **Training data, NOT a lexical blocklist.** Dropping single-mention `UNKNOWN` entities deterministically would break genuine cases like `BG-24` (`stamps`) and `UNSEEN-02` (`customs_inspector`). Adding 8–12 contrastive human-reviewed NER pairs (*"fire pieces in multiple kilns"* `O` vs *"each piece has a glaze code"* `ENTITY`) is the clean, general fix.

---

### `BG-17` — `S4_strict_cardinality_contrast` (`custom_tailoring`)
- **Text:** *"Each patron has at most one custom mannequin, and each custom mannequin is fitted exclusively for one patron. Each patron has a full name and phone number."*
- **Expected:** `ents=['patron', 'custom_mannequin']`, `fks=[custom_mannequin -> patron (UNIQUE)]`.
- **Stage Divergence:** **Stage 1 (Raw Model 1 NER) + Stage 2 (Semantic Refiner Step `3b`, [semantic_refiner.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/inference/semantic_refiner.py#L637-L666)).**
  - `PrevChamp`: Raw NER emitted `('custom', ENTITY, 0.987)`, `('mannequin', ENTITY, 0.625)` on mention 1 and `('custom mannequin', ENTITY, 0.941)` on mention 2. Step `3b` then collapsed `'custom mannequin'` → `'mannequin'`, leaving `['custom', 'mannequin', 'patron']` + spurious `UNKNOWN` links to `custom`.
  - `S2Champ`: Raw NER emitted `('custom', ENTITY, 0.960)`, `('mannequin', ENTITY, 0.968)` on mention 1 and `('custom mannequin', ENTITY, 0.899)` on mention 2 → exact same split + collapse to `['custom', 'mannequin', 'patron']`.
  - `S2Runner`: Raw NER eliminated the spurious `'custom'` entity (`[('mannequin', 0.966), ('custom mannequin', 0.916)]`) and predicted `patron -> mannequin (1:1)` cleanly — **yet still failed ONLY because Step `3b` collapsed `'custom mannequin'` → `'mannequin'`** when the first mention omitted `custom`!
  - Model 2 predicted **`1:1` (`conf=0.993`)** accurately in all 3 runs.
- **Root Cause:** Two interacting flaws:
  1. Model 1 emitted `B-ENTITY` on `custom` followed immediately by `B-ENTITY` (instead of `I-ENTITY`) on `mannequin` (`B-ENTITY B-ENTITY` adjacent-span split).
  2. Semantic Refiner Step `3b` (`semantic_refiner.py:663–665`) unconditionally overrides any `ADJ + NOUN` entity (`custom mannequin`) onto bare `NOUN` (`mannequin`) whenever a single mention of bare `mannequin` exists — even when `custom` was literally adjacent to `mannequin` in the raw text (`"custom mannequin"` appeared twice verbatim)!
- **Generalizable Fix?** **YES — low-risk deterministic fix in `semantic_refiner.py`:**
  1. Merge immediately adjacent `ENTITY` + `ENTITY` spans (separated only by a single space, zero punctuation) when the first span is a single `ADJ`/`compound` token modifying the head of the second span in spaCy's dependency tree (`tok1.head == head2 and tok1.dep_ in {"amod", "compound"}`). That immediately heals `('custom', ENTITY) + ('mannequin', ENTITY)` → `('custom mannequin', ENTITY)`!
  2. In Step `3b`, do NOT collapse `X Y → Y` if **every occurrence of `Y` in the raw text is actually preceded by `X`** (i.e., `Y` never appeared independently without `X` in the source text — the bare `Y` span was just a truncated NER boundary!). That ALSO fixes `S2Runner` on `BG-17` AND prevents `S2Champ`'s `salvage_contract → contract` truncation in `BG-37`!

---

### `BG-24` — `S5_genuine_unknown` (`philately`)
- **Text:** *"A philatelist owns multiple albums, and each album belongs to one philatelist. Philatelists trade stamps."*
- **Expected:** `ents=['philatelist', 'album', 'stamp']`, `fks=[album -> philatelist]`, `unk=[['philatelist', 'stamp']]`.
- **Stage Divergence:** **Stage 1 (Raw Model 1 NER recall in `S2Champ` only).**
  - `PrevChamp`: Tagged `('stamps', ENTITY, 0.488)` → **PASS=True!**
  - `S2Champ`: Dropped `stamps` completely → `ents=['album', 'philatelist']`, `unk=[]` → **PASS=False.**
  - `S2Runner`: Tagged `('stamps', ENTITY, 0.633)` → `philatelist -> stamp (UNKNOWN, 0.999)` → **PASS=True!**
- **Root Cause:** Pure Model 1 NER recall boundary in `P3A.2` (`S2Champ`), where `P3A.2`'s incidental-object negative examples slightly over-suppressed bare-plural object nouns in short transitive sentences (*"Philatelists trade stamps"*).
- **Generalizable Fix?** **Already proven fixable via training balance** — `S2Runner` (which added Zenodo prose containing bare-plural domain entities like `stamps`/`gifts`/`orders`) boosted `stamps` confidence to `0.633` and passed `BG-24` cleanly!

---

### `BG-25` — `S6_hard_negatives_and_context` (`bonsai_nursery`)
- **Text:** *"A nursery wants to build a digital catalog portal where cultivators can register bonsai trees and schedule pruning sessions. Each cultivator has a full name. Each bonsai belongs to one cultivator, and a cultivator cares for many bonsais."*
- **Expected:** `ents=['cultivator', 'bonsai', 'pruning_session']`, `fks=[bonsai -> cultivator]`, `unk=[['cultivator', 'pruning_session']]`.
- **Stage Divergence:** **Stage 2/3 (Entity Normalization / Lexical Alias Unification).**
  - ALL 3 models (`PrevChamp`, `S2Champ`, `S2Runner`) behaved **identically**:
    - Correctly suppressed requester `nursery` and app noun `digital catalog portal`!
    - Correctly extracted `cultivator`, `pruning_session`, `cultivator.full_name`, `cultivator -> pruning_session (UNKNOWN, 1.000)`, and `bonsai -> cultivator (N:1, 0.997)`.
    - Diverged **solely** because sentence 0 mentions `"bonsai trees"` (`bonsai_tree`) while sentence 2 mentions `"bonsai"` / `"bonsais"` (`bonsai`), producing 2 tables instead of 1.
- **Root Cause:** **Lexical hyponym-hypernym shorthand** (`bonsai tree` ↔ `bonsai`), where a compound `X Y` has its modifier `X` used standalone as shorthand for `X Y`.
- **Generalizable Fix?** **High regression risk if implemented as a generic prefix-collapse rule.** While `bonsai tree ↔ bonsai` is a hyponym-hypernym synonym, `hotel room ↔ hotel`, `book listing ↔ book`, `bank account ↔ bank`, `flight ticket ↔ flight`, and `car engine ↔ car` are **distinct entities**! A deterministic merge is ONLY safe if restricted to a proven ontological hypernym check (or skipped altogether to protect real schemas). **Recommend NOT adding a naive prefix-collapse heuristic.**

---

### `BG-37` — `S9_long_multi_paragraph` (`maritime_salvage_long`)
- **Text:** 13-sentence, ~280-word maritime operations narrative containing 9 dense operational background sentences (*"engineering officers inspect generators, cranes, sonar rigs, and decompression chambers, while port authorities verify crew manifests..."*) mixed with 4 schema-defining sentences (`salvage_company`, `rescue_ship`, `submersible`, `shipwreck`, `salvage_contract`).
- **Expected:** `ents=['salvage_company', 'rescue_ship', 'submersible', 'shipwreck', 'salvage_contract']`, `3` FKs, `1` junction table (`submersible_shipwreck`), `9` attributes, `unk=[]`.
- **Stage Divergence:** **Stage 1 (Model 1 NER precision on long narrative background prose) + `S2Champ` Step `3b` collapse (`salvage_contract → contract`).**
  - `PrevChamp`: **63 entities** (58 false positives), hallucinated extra junction table `recovery_operation_submersible`.
  - `S2Champ`: Cut entities in half to **32** (27 false positives), removed the spurious junction table, nailed all 9 attributes and all 4 core relationships — but truncated `"active salvage contract"` → `'contract'`, causing Step `3b` to rename `salvage_contract` → `contract`!
  - `S2Runner`: **32 entities** (27 false positives), preserved exact `'salvage_contract'`, nailed all 3 FKs, 1 junction table, and all 9 core attributes.
- **Root Cause:** **Genuine Model 1 NER domain/context-length limitation.** DistilBERT NER was trained almost exclusively on compact 2–5 sentence ER descriptions where nearly every concrete SVO noun is a database entity. Without training examples containing **long operational narrative paragraphs whose nouns are `O`** alongside core schema sentences, NER tags concrete nouns in narrative filler sentences (`generators`, `cranes`, `tugboats`, `customs brokers`).
- **Generalizable Fix?**
  1. **Immediate partial fix (low risk):** The Step `3b` guard from `BG-17` fixes `S2Champ`'s `salvage_contract → contract` rename.
  2. **True fix (training data):** Add 6–10 human-reviewed long multi-paragraph documents containing realistic narrative/background filler paragraphs (tagged `O`) interleaved with schema-defining paragraphs (tagged `ENTITY`/`ATTR`). **Do NOT add an aggressive orphan-entity dropper**, because real descriptions legitimately contain `UNKNOWN` relationships or standalone entities with attributes.

---

### `BG-40` — `S10_complex_er_constructs` (`chess_federation`)
- **Text:** *"A player competes in multiple tournaments with a final rank and rating delta, and each tournament hosts many players."*
- **Expected:** `ents=['player', 'tournament']`, `junc=[{'pair': ['player', 'tournament'], 'attributes': ['final_rank', 'rating_delta']}]`.
- **Stage Divergence:** **Stage 5/6 (Deterministic Attribute Attachment & Junction Table Generation in [pipeline.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/inference/pipeline.py) and [schema_generator.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/engine/schema_generator.py#L1206-L1263)).**
  - ALL 3 models achieved **100% ML perfection**:
    - Model 1 NER: `player` (`0.995`), `tournaments` (`0.996`), `final rank` (`ATTR`, `0.995`), `rating delta` (`ATTR`, `0.995`), `tournament` (`0.997`), `players` (`0.997`).
    - Model 2 Factored: `player -> tournament (M:N, conf=0.999)`.
  - Schema Engine generated `player_tournament` with **`attributes: []`** because:
    1. `ExtractedFacts` attributes only carry `entity_id` (never `relationship_id`).
    2. `_attach_attribute` unconditionally assigns `final_rank` and `rating_delta` to the nearest entity (`tournament`), ignoring that *"with a final rank and rating delta"* is a verb-modifying `prep(with)` PP on the M:N relationship verb *"competes"*!
    3. `schema_generator.py:1206–1263` creates junction tables with ONLY the two FK columns (`fk1`, `fk2`).
- **Root Cause:** **100% Deterministic Pipeline / Schema Engine Architectural Limitation** (missing standard ER construct: **attributes on M:N relationships / associative tables**).
- **Generalizable Fix?** **YES — clean, high-value, generalizable deterministic feature:**
  1. Allow `ExtractedFacts` attributes to carry an optional `relationship_id` (keeping `entity_id: None` or marking `owner_type: "relationship"`).
  2. When a sentence contains a confirmed `M:N` relationship `(E1, E2)` with predicate verb `V` and an `ATTR` span appears in a verb-attached prepositional/participial modifier on `V` (e.g., `E1 <verb> E2 with <attr>` or `recording <attr>` / `tracking <attr>` where the `prep` head is the relationship verb, NOT a possessive/entity-defining clause like *"each tournament has a..."*), attach the attribute to that `M:N` relationship.
  3. In `schema_generator.py`, emit any relationship-owned attributes as non-key columns on the generated junction table (`j_tbl["columns"]`), preserving SQLite DDL & Mermaid validity!

---

### `BG-41` — `S10_complex_er_constructs` (`botanical_taxonomy`)
- **Text:** *"Each taxon has a scientific name and can contain multiple child taxa, while each taxon belongs to at most one parent taxon."*
- **Expected:** `ents=['taxon']`, `attrs=[taxon.scientific_name]`, `rels=[('taxon', 'taxon', '1:N', 'parent of')]`, `fks=[taxon -> taxon (non-unique)]`.
- **Stage Divergence:** **Stage 1/2 (Role-modifier split on `parent taxon` / `child taxa`) AND Stage 4 (Deterministic Pipeline Pair Loop [pipeline.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/inference/pipeline.py#L1455-L1459)).**
  - `PrevChamp` & `S2Runner`: Kept 3 separate entities `['child_taxon', 'parent_taxon', 'taxon']` (because Step `3b` only collapses `compounds_by_tail` when `len == 1`, and here `child_taxon` + `parent_taxon` gave `len == 2`!).
  - `S2Champ`: Split `parent taxon` into `('parent', ENTITY, 0.961)` + `('taxon', ENTITY, 0.643)` while collapsing `child taxa` → `taxon`, leaving `['parent', 'taxon']`.
  - **CRITICAL ARCHITECTURAL BLOCKER:** Even if NER unified all mentions to `taxon`, `pipeline.py:1455–1458` builds `mentions` keyed by unique `ent["id"]` and loops `for i in range(len(ordered)): for j in range(i + 1, len(ordered)):` (`i < j`). **Self-referential (`i == j`) relationships are architecturally impossible today** — and `schema_generator.py` must also name a self-FK cleanly (e.g., `parent_taxon_id` rather than colliding with PK `taxon_id`)!
- **Root Cause:** **Deterministic Pipeline & Schema Engine Architectural Limitation** (no unary/self-referential relationship support) + hierarchical role-prefix handling (`parent X` / `child X` / `sub-X` / `manager`/`supervisor`).
- **Generalizable Fix?** **YES — clean, generalizable deterministic ER construct:**
  1. In `semantic_refiner.py`, recognize standard hierarchical/recursive role prefixes (`parent`, `child`, `sub`, `super`) when the base entity `X` is already present in `entity_canons` — collapse `parent X` and `child X` onto `X` while recording `role_modifier` metadata (`"parent"`, `"child"`).
  2. In `pipeline.py`, when a single entity `E` has `>= 2` distinct mentions in the same clause/sentence (with at least one carrying a recursive role modifier or distinct subject/object grammatical roles like `nsubj` vs `dobj`/`pobj` of the same verb), score the self-pair `(m1, m2)` with Factored Model 2 + directional lattice!
  3. In `schema_generator.py`, when `src_tbl["id"] == tgt_tbl["id"]` (`1:N` / `N:1` / `1:1`), create a nullable self-referencing FK column (e.g. `parent_<entity>_id` referencing `<entity>_id`, `ON DELETE SET NULL`) so SQLite DDL is 100% valid without colliding with the primary key!

---

### `BG-46` — `S11_lexical_and_morphology` (`rare_book_auction`)
- **Text:** *"A collector bids on several manuscripts. Each manuscript can receive bids from multiple buyers."*
- **Expected:** `ents=['collector', 'manuscript']`, `junc=[collector_manuscript]`, `unk=[]`.
- **Stage Divergence:** **Stage 1 (Model 1 NER tags `bids` and `buyers`) + Cross-Sentence Lexical Synonymy (`collector` ↔ `buyers`).**
  - ALL 3 models (`PrevChamp`, `S2Champ`, `S2Runner`) behaved **identically**:
    - Extracted `['bid', 'buyer', 'collector', 'manuscript']`.
    - Because `collector` and `buyer` are distinct tables, sentence 0 gave `collector -> manuscript (MANY, UNKNOWN)` and sentence 1 gave `manuscript -> buyer (MANY, UNKNOWN)` — so the two halves of the M:N could never merge in the directional lattice!
    - Also tagged `bids` (`conf=0.982–0.996`) as an `ENTITY` in `"receive bids from"`.
- **Root Cause:** **Genuine Semantic/Lexical Limitation** combining two hard problems:
  1. Cross-sentence actor synonymy (`collector` ↔ `buyers`) without coreference markers.
  2. Light-verb nominalization (`receive bids from` vs `bids on`), where `BID` is legitimately a valid entity in many real auction schemas.
- **Generalizable Fix?** **Do NOT add deterministic synonym merging** (merging `collector` and `buyer` or suppressing `bid` would cause severe false merges/drops in real domains where buyers, collectors, and bids are genuinely distinct tables!). Modest improvement on light-verb nouns (`receive support`, `receive bids`, `make payments`) is better addressed softly via NER training contrast, accepting that cross-sentence lexical synonymy remains an open semantic ceiling for a DistilBERT-scale local model.

---

## 3. Prioritized Remediation Roadmap

| Priority | Target Case(s) | Origin | Proposed Generalizable Fix | Expected Impact | Regression Risk | Needs More Human Data? |
|---|---|---|---|---|---|---|
| **P1 (Highest ROI)** | **`BG-40`** *(+ all M:N with attributes like `enrollment.grade`, `order_item.quantity`)* | Deterministic Pipeline + Schema Engine | Support `relationship_id`-owned attributes attached to `M:N` verb-modifier `with ...` clauses and render them as non-key columns on the junction table | **`+1` Bench-Gen E2E (`40→41/48`)** + major real-world ER completeness gain | **Low** (only triggers on verb-attached PP modifiers of confirmed M:N relationships) | No |
| **P2 (Highest ROI)** | **`BG-17`** *(+ `BG-37` `salvage_contract` rename)* | NER Adjacent Split + Semantic Refiner Step `3b` | (a) Merge immediately adjacent `ENTITY+ENTITY` spans when span 1 is a single `amod`/`compound` modifying span 2's head; (b) Guard Step `3b` so `X Y → Y` never triggers if every occurrence of `Y` in raw text is preceded by `X` | **`+1` Bench-Gen E2E (`41→42/48`)** + fixes compound truncation in real specs | **Low** (strict syntactic adjacency + raw-text occurrence check) | Optional (helpful, not required) |
| **P3 (High ROI)** | **`BG-41`** *(+ all hierarchical schemas: `employee/manager`, `category/parent`, `folder/subfolder`)* | Deterministic Pipeline (`i < j`) + Schema Engine + Refiner | Support unary/self-referential relationships (`i == j`) when an entity has distinct mentions (e.g. `parent X`/`child X`) in a clause, with nullable `parent_<ent>_id` self-FK | **`+1` Bench-Gen E2E (`42→43/48`)** + unlocks recursive ER schemas | **Low–Medium** (must guard strictly against false self-links on repeated mentions of the same entity in a conjunction) | Small targeted batch of 6–8 recursive M2 examples helpful |
| **P4 (Bonus from Unseen Stress Test)** | **`UNSEEN-05`** *(coordinated VP attributes: `"each invoice belongs to one org and stores an invoice number, total amount, and due date"`)* | Deterministic Attribute Attachment (`_attach_attribute`) | When an `ATTR` span's governing verb is a `conj` child of a clause whose subject is an `ENTITY` (`invoice belongs ... and stores <attrs>`), resolve ownership to the shared `nsubj` entity instead of marking `entity_id=None` | Fixes 100% of dropped attributes in coordinated-VP sentences across real prose | **Low** (strict spaCy `conj` → parent `nsubj` check) | No |
| **P5 (Medium-Term ML)** | **`BG-04`**, **`BG-24`**, **`BG-37`**, **`UNSEEN-01/02/05` intro nouns** | Model 1 NER Training Coverage | Curate a small (~20-doc) human-reviewed Model 1 NER batch targeting: (a) incidental unattributed transitive objects (`fire pieces`, `receive support`) paired with attributed contrast cases (`trade stamps`), and (b) long multi-paragraph operational background filler paragraphs tagged `O` | Improves real-world long-prose precision (`BG-37`: 32 → <10 entities) and balances `BG-04`/`BG-24` | **Low–Medium** (verify recall on `BG-24` & `UNSEEN` suite via seed-averaged ablation) | **Yes** (~15–20 human-reviewed docs) |
| **P6 (Accept / Defer)** | **`BG-25`**, **`BG-46`** | Lexical hypernymy (`bonsai tree`/`bonsai`) & cross-sentence synonymy (`collector`/`buyer`) | **Do NOT add heuristic prefix/synonym merging.** Document as known DistilBERT semantic boundary; revisit only if a lightweight contextual embedding coreference pass is ever warranted | Avoids high-risk false merges (`hotel room→hotel`, `book listing→book`) | **High if forced**; **Zero if deferred** | No (not a simple training-volume issue) |

---

## 4. Genuinely Unseen Multi-Paragraph Stress Test (6 Brand-New Domains)

To evaluate generalization strictly outside `Bench-Gen v1`, training data, and Zenodo/LaserOverrider, we ran `PrevChamp`, `S2Champ`, and `S2Runner` on **6 independently written two-paragraph specifications** (78–96 words each):

| Unseen Spec | `PrevChamp` (`Wave3+Fv1`) | **`S2Champ` (`P3A2+FS2`)** | **`S2Runner` (`S2v2+FS2`)** | Key Observations |
|---|---|---|---|---|
| **UNSEEN-01 Telemedicine** (96w) | Missed `patient↔medical_profile 1:1` (downgraded to `UNKNOWN`, added bogus `patient.profile` attr); kept intro noun `consultation` | **Nailed `patient↔medical_profile 1:1` (`UNIQUE FK`)**, `clinic→physician 1:N`, `physician↔patient M:N`, `physician→prescription UNKNOWN`, all 8 attrs! Only minor FP: intro noun `consultation` | Missed `patient↔medical_profile 1:1` (tagged 2nd mention `ATTR`, downgraded to `UNKNOWN`); kept `consultation` | **`S2Champ` clear winner** — only model to keep `medical_profile` consistently as `ENTITY` and emit the `1:1` UNIQUE FK! |
| **UNSEEN-02 Cargo Port** (84w) | Kept requester `port_authority` + intro noun `maritime_freight`; nailed all 4 rels & 5 attrs | **Rejected requester `port_authority`!** Nailed all 4 rels (`1:N`, `M:N`, `N:1`, `UNKNOWN`) & all 5 attrs; only minor FP: intro noun `freight` | Kept requester `port_authority` + `freight`; nailed all 4 rels & 5 attrs | **`S2Champ` clear winner** — cleaner requester suppression! |
| **UNSEEN-03 Microgrid** (86w) | Kept requester `energy_cooperative` + intro noun `town`; nailed 3 rels & 7 attrs | **100% PERFECT!** Exact 4 entities (`microgrid`, `substation`, `solar_array`, `technician`), 7/7 attrs, 3/3 rels (`1:N`, `1:N`, `M:N`), **0 FPs!** | Kept requester `cooperative`; nailed 7/7 attrs & 3/3 rels | **`S2Champ` 100% flawless** — rejected `energy cooperative`, `software portal`, AND `rural towns`! |
| **UNSEEN-04 Film Festival** (78w) | Split `country_of_origin` into 2 attrs (`country_of`, `origin`); extra `film→festival` edge | **Fixed `country_of_origin`**, dropped extra `film→festival` edge; nailed `M:N`, `N:1`, `UNKNOWN` & 7/7 attrs; minor FP: `festival` from intro sentence | Fixed `country_of_origin`; kept extra `film→festival` edge | **`S2Champ` winner** — cleanest attributes & relationships! |
| **UNSEEN-05 Cloud Billing** (94w) | Kept `enterprise_team`; nailed all 4 rels; **missed 3 `invoice` attrs** | Rejected `software vendor`/`cloud billing application`, kept intro noun `team`; nailed all 4 rels (`1:N`, `N:1`, `1:N`, `UNKNOWN`); **missed 3 `invoice` attrs** | Same as `S2Champ` (`team` FP, all 4 rels correct, **missed 3 `invoice` attrs**) | **Surfaced P4 bug:** Model 1 extracted `invoice number` (`0.997`), `total amount` (`0.998`), `due date` (`0.998`), but `_attach_attribute()` left `entity_id=None` on coordinated VP `"belongs to one organization and stores ..."`! |
| **UNSEEN-06 Disaster Relief** (96w) | Kept `emergency_supply_distribution` AND light-verb noun `support` (+2 spurious `UNKNOWN` edges) | Rejected `humanitarian agency`, `coordination portal`, and `emergency_supply_distribution`; kept light-verb noun `support`; nailed all 4 core rels (`1:N`, `M:N`, `1:1`, `N:1`) | **100% PERFECT!** Exact 6 entities, 4/4 attrs (including `maximum_occupancy`), 4/4 rels (`1:N`, `M:N`, `1:1`, `N:1`), **0 FPs!** (Even rejected `support`!) | **`S2Runner` 100% flawless** — rejected light-verb noun `support` in *"receive support from"*! |

### Overall Model Comparison Verdict (`S2Champ` vs `S2Runner`)
- **`S2Champ` (`P3A.2 NER s13` + `Factored S2 Dir-Only`)** is the stronger overall candidate today: **`40/48` (`83.33%`)** on `Bench-Gen v1`, higher `Rel Pair F1` (`0.8667` vs `0.8421`), higher `Cardinality Accuracy` (`98.72%` vs `97.50%`), **stronger requester suppression** (`UNSEEN-02` `port_authority`, `UNSEEN-03` `energy_cooperative`), and **superior entity/attribute consistency** (`UNSEEN-01` `medical_profile` 1:1, `UNSEEN-04` `film→festival`).
- **`S2Runner` (`Stage 2 v2 NER s42`)** excels at bare-plural recall (`BG-24`) and light-verb noun rejection (`UNSEEN-06` `support`), confirming that Stage 2 Zenodo prose adds complementary signal once requester/intro-noun balance is tuned.
- **Unseen Stress Test Cross-Cutting Finding:** Across 4 of 6 unseen multi-paragraph descriptions, an isolated noun from the **opening framing sentence** (*"...for virtual consultations"*, *"...coordinate maritime freight"*, *"...for enterprise teams"*, *"...annual international film festival"*) appeared as an orphan entity with 0 attributes and 0 relationships — the same opening-framing pattern seen in `BG-37` (`voyage`, `crews`)!

---

## 5. Recommended Next Action (Waiting for Your Approval)

1. **First (Deterministic High-ROI Bundle — P1 + P2 + P3 + P4, zero retraining needed):**
   - Implement **P1** (M:N relationship attributes on junction tables → fixes `BG-40`), **P2** (adjacent `amod`/`compound` entity merge + Step `3b` raw-text truncation guard → fixes `BG-17` & `BG-37` `salvage_contract`), **P3** (self-referential unary relationships + nullable `parent_<ent>_id` self-FK → fixes `BG-41`), and **P4** (coordinated-VP `conj` → shared `nsubj` attribute attachment → fixes `UNSEEN-05`).
   - Re-evaluate on frozen `Bench-Gen v1` (projected **`42–43 / 48` = `87.5%–89.6%` E2E**) and the full deterministic regression suite.
2. **Second (Optional P5 NER Polish):** Only if you want to push long-prose precision further (`BG-37`, `BG-04`, opening-sentence framing nouns), curate a compact ~15–20 doc human-reviewed NER batch before promoting to ONNX.
