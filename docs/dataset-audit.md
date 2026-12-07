# Dataset Audit Report (Read-Only)

This document audits the two downloaded research datasets in `data/raw/` against the requirements of our **Text-to-ERD** pipeline (`Model 1: Entity & Attribute Extractor` and `Model 2: Relation & Cardinality Classifier`, as defined in [schema-contract.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/schema-contract.md)).

**Audit Constraints Observed:** No models were trained, no original files were modified, no notebooks were executed, no new datasets were generated, and `vectors.pickle` was not loaded or deserialized.

---

## 1. Executive Summary: What These Datasets Actually Contain

| Capability Required for Text-to-ERD | Present in Mendeley Dataset? | Present in Dalpiaz (RE24) Dataset? | Notes |
| :--- | :--- | :--- | :--- |
| **Explicit entity annotations** | **Project-level only** (stemmed/unstemmed entity names in `Entities/` & `Taggings/`) | **Project-level only** (`Gold standard - Classes.xlsx`) | **No token/span-level BIO annotations** in the `.txt` files. |
| **Explicit attribute annotations** | **No** | **No** | Conceptual domain models only; attributes are not separated from entities. |
| **Entity-to-attribute mappings** | **No** | **No** | No `(entity, attribute)` ownership links exist. |
| **Relationship existence labels** | **Yes (project-level pairs)** (`Datasets/*.csv` `target` ∈ `{0,1}`, `Entities/*.csv`, `Taggings/*.csv`) | **Yes (project-level pairs)** (`Gold standard - Associations.xlsx`) | Pairs are **not** linked to specific sentences or character offsets. |
| **Explicit cardinality labels (`1:1`, `1:N`, `M:N`)** | **No** | **No** | Zero cardinality, FK, or junction-table labels exist. |

---

## 2. Mendeley Dataset Audit
**Path:** `data/raw/Experimental Material - From User Stories to Domain Models Recommending Relationships between Entities/`  
**Source:** *From User Stories to Domain Models: Recommending Relationships between Entities* (DOI: `10.17632/tvjyw4pzsk.1`).

### 2.1 `Datasets/*.csv` (7 files)
All 7 files share the exact same **40-column** structure (`['', 'name_a', 'name_b', 'most_similar_1', 'most_similar_2', 'most_similar_3', 'similarity_prev_1', 'target', 'appear_a', 'apepar_b', 'similarity_a', 'similarity_b', 'both', 'sum', 'actor_a', 'actor_b', 'window_3', 'window_5', 'action_a', 'action_b', 'benefit_a', 'benefit_b', 'sub_obj', 'obj_sub', 'obj_obj', 'sub_sub', 'and_or_btw', 'common_firends', 'both_a', 'both_b', 'both_a_b', 'sim_a_prev_1', 'sim_b_prev_1', 'sim_a_prev_2', 'sim_b_prev_2', 'sim_a_prev_3', 'sim_b_prev_3', 'similarity_prev_2', 'similarity_prev_3', 'sim_avg_3_rel']`).

| File | Data Rows | Columns | Representative Rows (first 10 cols shown) |
| :--- | :---: | :---: | :--- |
| `camperplus.csv` | 171 | 40 | 1. `['0', 'camper', 'photo', "('Entities', 'Photo')", ..., '0.5788', '1', '0.4545', '0.0182']`<br>2. `['1', 'facil', 'schedul', "('Operator', 'Schedule')", ..., '0.7894', '1', '0.0182', '0.1455']`<br>3. `['2', 'parent', 'messag', "('Employee', 'Message')", ..., '0.7770', '1', '0.3636', '0.0182']` |
| `datahub.csv` | 78 | 40 | 1. `['0', 'site', 'key metr', "('Site', 'Main Page')", ..., '0.7595', '1', '0.0896', '0.0149']`<br>2. `['1', 'data packag', 'tag', "('Data', 'Tag')", ..., '0.9724', '1', '0.5970', '0.0597']`<br>3. `['2', 'consum', 'data', "('Product', 'Data')", ..., '0.8369', '1', '0.3731', '0.2388']` |
| `frictionless.csv` | 136 | 40 | 1. `['0', 'dataset', 'geographic data', "('Dataset', 'Data')", ..., '0.9772', '1', '0.2239', '0.0149']`<br>2. `['1', 'ckan', 'github', "('Vcs Repository', 'Git Repository')", ..., '0.3875', '1', '0.0299', '0.0299']`<br>3. `['2', 'data packag', 'julia', "('Data Model', 'senora')", ..., '0.6865', '1', '0.4030', '0.0299']` |
| `planingpoker.csv` | 28 | 40 | 1. `['0', 'estim', 'item', "('Property Value', 'Item')", ..., '0.7765', '1', '0.6415', '0.3585']`<br>2. `['1', 'game', 'transcript', "('Game', 'Activity Section')", ..., '0.7758', '1', '0.2075', '0.0566']`<br>3. `['2', 'item', 'team', "('Product', 'Team')", ..., '0.7976', '1', '0.3585', '0.0755']` |
| `recycling.csv` | 36 | 40 | 1. `['0', 'profil', 'user', "('Profile', 'User')", ..., '1.0', '1', '0.0588', '0.6667']`<br>2. `['1', 'reward', 'user', "('Unlocked Achievement', 'User')", ..., '0.7985', '1', '0.0196', '0.6667']`<br>3. `['2', 'donation cent', 'profil', "('Located Element', 'Profile')", ..., '0.8421', '1', '0.0196', '0.0588']` |
| `unibath.csv` | 91 | 40 | 1. `['0', 'dataset', 'external repositori', "('Dataset', 'External Dataset')", ..., '0.9350', '1', '0.3585', '0.0189']`<br>2. `['1', 'dataset', 'pure', "('Virtual Specification', 'Pure Virtual')", ..., '0.6640', '1', '0.3585', '0.0189']`<br>3. `['2', 'workflow tool', 'dataset', "('Software Tool', 'Data Repository')", ..., '0.8548', '1', '0.0189', '0.3585']` |
| `zooniverse.csv` | 190 | 40 | 1. `['0', 'video', 'area', "('Video', 'Element Interface')", ..., '0.7131', '1', '0.3', '0.05']`<br>2. `['1', 'pictur', 'comment', "('picture', 'continuance')", ..., '0.7727', '1', '0.0333', '0.0667']`<br>3. `['2', 'user', 'product', "('Customer Db', 'Product')", ..., '0.8704', '1', '0.3167', '0.0167']` |

- **Total rows across `Datasets/*.csv`:** **730** entity-pair feature rows.
- **What the columns represent:**
  - `name_a`, `name_b`: Stemmed candidate entity names (e.g., `facil`, `schedul`).
  - `target`: Binary ground-truth label (`0` = no relationship, `1` = relationship exists).
  - Remaining 37 columns: Engineered tabular features for a Random Forest classifier—co-occurrence/role counts in user stories (`appear_a`, `actor_a`, `action_a`, `benefit_a`, `window_3`, `window_5`, `sub_obj`, `and_or_btw`), embedding similarities (`similarity_a`, `similarity_b`), and nearest-neighbor matches from `edges.csv` (`most_similar_1..3`, `common_firends`, `sim_*`).

### 2.2 `Entities/*.csv` (7 files)
All 7 files have **2 columns**: `['x', 'y']`.

| File | Data Rows | Columns | Representative Rows |
| :--- | :---: | :---: | :--- |
| `Campers_tags.csv` | 34 | 2 | `['Camper', 'Camp']`, `['Camper', 'Behavior']`, `['Camper', 'Group']` |
| `datahub_tags.csv` | 16 | 2 | `['Site', 'Pricing plan']`, `['Site', 'configuration parameter']`, `['Site', 'Key metric']` |
| `frictionless_tags.csv` | 16 | 2 | `['Data Package', 'Julia']`, `['Data Package', 'ML datasets']`, `['Data Package', 'Clojure']` |
| `planingpoker_tags.csv` | 14 | 2 | `['Account', 'Game']`, `['Game', 'Round']`, `['Game', 'Estimate']` |
| `recycling_tags.csv` | 9 | 2 | `['User', 'Website']`, `['User', 'Feedback']`, `['Map', 'Special Waste']` |
| `unibath_tags.csv` | 13 | 2 | `['virtual research Environments', 'workflow tools']`, `['workflow tools', 'dataset']`, `['dataset', 'pure']` |
| `zooniverse_tags.csv` | 23 | 2 | `['music', 'content identification']`, `['music', 'fingerprinting']`, `['user', 'profile']` |

- **Total rows:** **125** positive relationship pairs.
- **What the columns represent:** Pre-selected ground-truth positive relationships `(x, y)` between domain entities for each project (used to construct positive/negative pairs in `Datasets/*.csv`).

### 2.3 `Taggings/*.csv` (7 files)
Raw multi-annotator spreadsheets used to adjudicate relationship labels.

| File | Data Rows | Columns | Representative Rows (first 12 cols shown) |
| :--- | :---: | :---: | :--- |
| `_Class Diagram tagging V2 - Camperplus.csv` | 171 | 27 | 1. `['3', 'account', 'parent', '1', '1', '1', '1', '1', '1', '1', '1', 'behavior']`<br>2. `['40', 'account', 'rule', '3', '3', '3', '3', '3', '3', '3', '0', 'camper']`<br>3. `['64', 'account', 'feedback', '3', '3', '3', '3', '3', '3', '3', '0', 'enrol']` |
| `_Class Diagram tagging V2 - Datahub.csv` | 78 | 27 | 1. `['9', 'account', 'consum', '3', '2', '1', '2', '2', '2', '2', '0', 'billing system']`<br>2. `['15', 'account', 'data packag', '3', '1', '1', '1', '2', '2', '1.6667', '0', 'configuration paramet']`<br>3. `['21', 'account', 'site', '1', '2', '3', '2', '3', '2', '2.3333', '0', 'tag']` |
| `_Class Diagram tagging V2 - Planning Poker.csv` | 28 | 31 | 1. `['27', 'account', 'round', '3', '3', '3', '3', '3', '3', '3', '0', 'team']`<br>2. `['26', 'transcript', 'account', '3', '3', '3', '3', '3', '3', '3', '0', '']`<br>3. `['25', 'estimator', 'account', '3', '2', '3', '3', '3', '3', '3', '0', '']` |
| `_Class Diagram tagging V2 - Recyling.csv` | 36 | 27 | 1. `['3', 'donation cent', 'profil', '3', '1', '1', '2', '1', '1', '1.3333', '0', 'donation cent']`<br>2. `['21', 'donation cent', 'map', '3', '1', '3', '3', '3', '1', '2.3333', '0', 'profil']`<br>3. `['23', 'donation cent', 'user', '2', '2', '3', '2', '2', '2', '2', '0', 'special wast']` |
| `_Class Diagram tagging V2 - Zooniverse.csv` | 190 | 27 | 1. `['53', 'annot', 'profil', '3', '2', '3', '3', '3', '3', '3', '0', 'annot']`<br>2. `['58', 'annot', 'ringback ton', '3', '2', '3', '3', '3', '3', '3', '0', 'area']`<br>3. `['83', 'annot', 'music', '3', '2', '3', '3', '3', '2', '2.6667', '0', 'broadcaster logo']` |
| `_Class Diagram tagging V2 - frictionless.csv` | 136 | 24 | 1. `['', 'c', 'ckan', '3', '3', '3', '3', '0', 'c', '0', '0', '0']`<br>2. `['', 'c', 'clojur', '3', '3', '3', '3', '0', 'ckan', '0', '0', '0']`<br>3. `['', 'c', 'spss', '3', '3', '3', '3', '0', 'clojur', '0', '0', '0']` |
| `_Class Diagram tagging V2 - unibath.csv` | 91 | 24 | 1. `['', 'archiv', 'hcp', '3', '2', '1', '2', '0', 'cri', '0', '1', '1']`<br>2. `['', 'archiv', 'research', '3', '3', '2', '2.6667', '0', 'dmp', '0', '0', '1']`<br>3. `['', 'archiv', 'cri', '1', '1', '1', '1', '0', 'external repositori', '1', '1', '1']` |

- **Column Names (27-col schema):** `['ID', 'aaEntity_1', 'Entity_2', 'Tag_FD', 'Tag_AS', 'Tag_MB', 'New_FD', 'New_AS', 'New_MB', 'Target', 'VN', 'not in', 'New_FD', 'New_AS', 'New_MB', 'Positive', 'Negative', 'SUM', 'SP', 'SN', 'E', 'O', 'N', 'SE', 'SO', 'SN', 'SUM']` (minor variations in `Planning Poker` with 31 cols, `frictionless`/`unibath` with 24 cols).
- **What the columns represent:** Raw and reconciled 1–3 ratings from 3 human taggers (`FD`, `AS`, `MB`), mean `Target` score, Visual Narrator (`VN`) baseline prediction, and evaluation/agreement counts.

### 2.4 `Code/edges.csv` (1 file)
- **Dimensions:** **119,552** data rows, **3** columns.
- **Columns:** `['', 'entity_1', 'entity_2']`
- **Representative Rows:**
  1. `['0', 'Shark Expression', 'List Expression']`
  2. `['1', 'Attribute Declaration', 'Event Attribute']`
  3. `['2', 'Chapter', 'Researcher']`
- **What the columns represent:** An external reference graph of conceptual/domain-model entity pairs used solely to compute similarity and common-neighbor features (`most_similar_*`, `common_firends`) for `Datasets/*.csv`.

### 2.5 `User Stories/*.txt` (7 files)
- **File count:** **7** files (**405** total non-empty lines): `g04-recycling.txt` (51), `g08-frictionless.txt` (66), `g12-camperplus.txt` (55), `g13-planningpoker.txt` (53), `g14-datahub.txt` (67), `g24-unibath.txt` (53), `g28-zooniverse.txt` (60).
- **Representative Excerpt (`g04-recycling.txt`):**
  > `As a user, I want to click on the address, so that it takes me to a new tab with Google Maps.`  
  > `As a user, I want to be able to anonymously view public information, so that I know about recycling centers near me before creating an account.`  
  > `As a user, I want to be able to enter my zip code and get a list of nearby recycling facilities, so that I can determine which ones I should consider.`
- **Structure:** Plain text, one Connextra-format user story per line (`As a <role>, I want <goal>, so that <benefit>`), with no inline annotations.

---

## 3. Dalpiaz (RE24) Dataset Audit
**Path:** `data/raw/Material-RE24-main/A Benchmark for Domain Model/`  
**Source:** *Deriving Domain Models from User Stories: Human vs. Machines* (Zenodo: `10.5281/zenodo.12740518`).

### 3.1 `Domain Models/Gold standard - Classes.xlsx`
- **Sheet Names:** `['Sheet1']`
- **Dimensions:** **18** non-empty rows (**17** data rows + 1 header row), **9** columns.
- **Column Headers (9 projects):** `['Camperplus', 'Fish&Chips', 'Grocery', 'Planningpoker', 'Recycling', 'School', 'Sports', 'Supermarket', 'Ticket']`
- **Representative Rows:**
  1. `['payments', 'payment', 'employee', 'estimators', 'questions', 'submission', 'rooms', 'recipes', 'user']`
  2. `['rules', 'products', 'payments', 'round', 'user', 'assignment', 'subscription', 'newsletter', 'artists']`
  3. `['camp worker', 'orders', 'schedule', 'game', 'feedback', 'behavior', 'schedule', 'order', 'events']`
- **What it represents:** Gold-standard domain **class/entity lists** per project (no attributes, no SQL types, no text offsets).

### 3.2 `Domain Models/Gold standard - Associations.xlsx`
- **Sheet Names:** `['Sheet1']`
- **Dimensions:** **25** non-empty rows (**23** data rows + 1 project header row + 1 `x`/`y` sub-header row), **18** columns.
- **Column Headers:** 9 project pairs `(x, y)` for `Camperplus`, `Fish&Chips`, `Grocery`, `Planningpoker`, `Recycling`, `School`, `Sports`, `Supermarket`, `Ticket`.
- **Representative Rows:**
  - Header 1: `['Camperplus', '', 'Fish&Chips', '', 'Grocery', '', ...]`
  - Sub-header: `['x', 'y', 'x', 'y', 'x', 'y', ...]`
  1. `['camper', 'parentguardian', 'order', 'products', 'employee', 'schedule', 'game', 'round', 'user', 'question', 'question', 'answer', 'room', 'lesson', 'customer', 'newsletter', 'user', 'genre']`
  2. `['camper', 'form', 'requests', 'product', 'employee', 'working hours', 'estimate', 'item', 'user', 'feedback', 'question', 'digital learning modules', 'schedule', 'lesson', 'customer', 'wishlist', 'user', 'event types']`
  3. *(Row 3 varies by project; up to 23 pairs per project)*
- **What it represents:** Gold-standard **undirected/untyped association pairs** `(x, y)` per project. No verb labels and no cardinality (`1:1`, `1:N`, `M:N`) annotations.

### 3.3 `User Stories/*.txt` (9 files)
- **File count:** **9** files (**477** total non-empty lines): `Fish_Chips.txt` (50), `Ticket.txt` (54), `camperplus.txt` (55), `grocery.txt` (49), `planningpoker.txt` (53), `recycling.txt` (51), `school.txt` (61), `sports.txt` (63), `supermarket.txt` (51). *(Note: `camperplus`, `planningpoker`, and `recycling` overlap with the Mendeley dataset.)*
- **Representative Excerpt (`Fish_Chips.txt`):**
  > `As a Kitchen Employee, I want to see the orders with their status, so that I am aware of the progress of each order.`  
  > `As a Kitchen Employee, I want to have an overview of all orders at a glance, so that I cannot miss any relevant orders.`  
  > `As a Kitchen Employee, I want to receive only the products of an order, so that I do not get confused by other irrelevant products.`
- **Structure:** Same Connextra-format user stories, one per line, unannotated. Notice that attributes like `status` and `order number` appear in the text but are **not** annotated in `Gold standard - Classes.xlsx`.

---

## 4. Mapping Files to Our Two ML Models

### Model 1: Entity & Attribute Extractor (Token Classification)
- **Genuinely useful files:**
  - `Dalpiaz/Domain Models/Gold standard - Classes.xlsx` + `Dalpiaz/User Stories/*.txt`
  - `Mendeley/Entities/*.csv` + `Mendeley/User Stories/*.txt`
- **How they can be used:** Only as **distant-supervision seed lists** to locate candidate `ENTITY` mentions in the 13 unique user-story files (7 Mendeley + 9 Dalpiaz, 3 overlapping).
- **Critical limitation:** **Zero `ATTRIBUTE` labels** and **zero entity-to-attribute mappings** exist. You cannot train Model 1's attribute extraction or attribute-ownership logic from these files without new human annotation.

### Model 2: Relation & Cardinality Classifier (Pair/Sequence Classification)
- **Genuinely useful files:**
  - `Mendeley/Datasets/*.csv` (730 labeled pairs, binary `target` ∈ `{0, 1}`)
  - `Mendeley/Entities/*.csv` (125 positive pairs)
  - `Dalpiaz/Domain Models/Gold standard - Associations.xlsx` (positive `(x, y)` pairs across 9 projects)
- **How they can be used:** Useful **only for binary relation existence** (`NO_RELATION` vs. `HAS_RELATION`) at the project level.
- **Critical limitations:**
  1. **No cardinality labels (`1:1`, `1:N`, `M:N`)** exist anywhere.
  2. `Datasets/*.csv` contains stemmed entity names (`facil`, `schedul`) and precomputed tabular features—**not** sentence-level text spans with `[E1]...[/E1]` and `[E2]...[/E2]` markers required by a Transformer sequence classifier.
  3. `Code/edges.csv` (119k rows) is an external feature-engineering graph, not grounded training text.
