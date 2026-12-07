# End-to-End Correctness Audit (`docs/end-to-end-validation.md`)

**Date:** 2026-12-05  
**Scope:** End-to-end validation of `TextToERDPipeline` (`src/inference/pipeline.py`), FastAPI (`src/api/main.py`), Deterministic Schema Engine (`src/engine/`), SQLite DDL execution, and the Hospital sample shown in the web UI (`frontend/src/App.jsx`).

---

## 1. Checkpoint & Non-Mocking Verification

Inspected `src/inference/pipeline.py` and `src/api/main.py` and verified live model loading:
- **Model 1 (NER):** Loaded via `AutoModelForTokenClassification.from_pretrained("models/ner_distilbert_smoke/best_model")` (`pipe.ner_model.config._name_or_path == "models/ner_distilbert_smoke/best_model"`).
- **Model 2 (Relation & Cardinality):** Loaded via `AutoModelForSequenceClassification.from_pretrained("models/relation_distilbert_smoke/best_model")` (`pipe.rel_model.config._name_or_path == "models/relation_distilbert_smoke/best_model"`).
- **No external LLM APIs or mock/hardcoded predictions:** `POST /api/generate-erd` invokes `get_pipeline().run(req.text)` directly. Sample prompts in `frontend/src/App.jsx` are UI input convenience buttons only; they do not bypass `/api/generate-erd`.
- **Important Baseline Caveat:** Both checkpoints are **smoke-test models** trained on `draft_unverified` datasets (`data/processed/ner` with 35 train / 8 val / 7 test docs; Model 2 test macro-F1 = `0.4603`, `NO_RELATION` recall = `0.1429`).

---

## 2. Investigation of the Website Hospital Example (`doctor.patient_id` FK)

**Input (`SAMPLE_PROMPTS[2]` in `frontend/src/App.jsx`):**
> *"A hospital employs many doctors, and each doctor belongs to one medical department. Each doctor has a full name, specialty, and unique license number. A patient can book multiple appointments with doctors, and each appointment has an appointment date and notes."*

### Observed Pipeline Output
- **Entities (Model 1):** `hospital` (`0.9318`), `doctors` (`0.9143`), `medical department` (`0.8411`), `patient` (`0.9261`), `appointments` (`0.8967`) — **5/5 accurate**.
- **Attributes & Ownership:** `full name` → `doctors`, `specialty` → `doctors`, `license number` (`is_identifier_hint=True`) → `doctors`, `appointment date` → `appointments`, `notes` → `appointments` — **5/5 accurate, 0 ambiguities**.
- **Relationships (Model 2, `rel_confidence_threshold=0.45`):**
  1. `hospital -> doctors`: `1:N` (`pred='employs many'`, `card_conf=0.5202`, `exist_conf=0.7956`)
  2. `hospital -> medical department`: `1:N` (`pred='employs many doctors, and'`, `card_conf=0.5046`, `exist_conf=0.7565`)
  3. `doctors -> medical department`: `N:1` (`pred=', and each doctor'`, `card_conf=0.4662`, `exist_conf=0.8065`)
  4. `patient -> appointments`: `1:N` (`pred='can book multiple'`, `card_conf=0.4750`, `exist_conf=0.7505`)
  5. **`patient -> doctors`**: **`1:N`** (`pred='can book multiple appointments'`, `card_conf=0.4584`, `exist_conf=0.7161`)
  6. `appointments -> doctors`: `N:1` (`pred='with'`, `card_conf=0.5629`, `exist_conf=0.8513`)
- **Generated Tables:**
  - `hospital(hospital_id PK)`
  - `doctor(doctor_id PK, full_name, specialty, license_number, hospital_id FK, medical_department_id FK, patient_id FK)`
  - `medical_department(medical_department_id PK, hospital_id FK)`
  - `patient(patient_id PK)`
  - `appointment(appointment_id PK, appointment_date, notes, patient_id FK, doctor_id FK)`
- **SQLite Execution:** **PASS** (`PRAGMA foreign_keys = ON;`).

### Root Cause of `doctor.patient_id` FK
- **Not a Schema-Engine bug.** The Deterministic Schema Engine (`src/engine/schema_generator.py`) faithfully materialized `rel_5` (`patient -> doctors`, `1:N`), which by rule places `patient_id` FK on `doctor`.
- **Root Cause = Pipeline Pair Enumeration + Model 2 `NO_RELATION` Weakness:**
  - `TextToERDPipeline` enumerates **all** entity pairs within each sentence. In Sentence 3 (`patient`, `appointments`, `doctors`), it queries Model 2 on `(patient, doctors)` even though `appointments` is an associative entity between them.
  - Model 2 predicted `1:N` (`card_conf=0.4584`, barely above `0.45`, and `exist_conf=0.7161`) instead of `NO_RELATION`, creating a spurious direct FK `doctor.patient_id` alongside the valid associative links `appointment.patient_id` and `appointment.doctor_id`.
  - Similarly, in Sentence 1, `hospital -> doctors` (`1:N`) + `hospital -> medical_department` (`1:N`) + `doctors -> medical_department` (`N:1`) creates a redundant transitive FK `doctor.hospital_id`.

---

## 3. Five Novel End-to-End Test Cases

All 5 descriptions were authored in domains absent from the 13 existing training/annotation domains (`banking`, `booking`, `e-commerce`, `employee_management`, `event_management`, `healthcare`, `hospital`, `insurance`, `inventory`, `library`, `logistics`, `restaurant`, `university`).

### Summary Matrix

| Case | Entities (M1) | Attrs Found (M1) | Attrs Attached | Rels Resolved (M2) | M:N Junctions | SQLite DDL | Key Failure Mode |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Ride-Sharing** | 5/5 | 8/8 | 0/8 | 1/5 (`driver->vehicle` 1:N) | N/A | **PASS** | Proximity guard blocked all 8 attrs; 5/6 rels `UNKNOWN` |
| **2. Music Streaming** | 5/5 | 5/5 | 4/5 | 2/4 (`listener->playlists` 1:N, spurious `listener->tracks` 1:N) | 0/1 (`playlist_track` missed) | **PASS** | Invented `track.listener_id` FK; missed `M:N` junction |
| **3. Smart Greenhouse** | 4/4 | 7/7 | 4/7 | 0/3 (all `UNKNOWN`) | N/A | **PASS** | 0 FKs generated (all `card_conf < 0.45`); 3 attrs unattached |
| **4. Podcast Publishing** | 4/4 + **2 split** | 6/6 | 6/6 | 2/4 + **1 bogus** (`sub->scriber` 1:N) | 0/1 (`podcast_subscriber` missed) | **PASS** | WordPiece split `"subscriber"` into `sub` + `scriber` entities |
| **5. Fitness Gym** | 4/4 | 6/6 | 4/6 | 2/4 (`member->gym` inverted 1:N) | 0/1 (`member_fitness_class` missed) | **PASS** | Inverted `member->gym` FK (`gym.member_id`); missed `M:N` |

---

### Detailed Case-by-Case Inspection

#### Case 1: Ride-Sharing Platform
> *"A driver registers a vehicle with a unique license plate, model, and year. Each driver can own multiple vehicles. A passenger requests many rides, and each ride is assigned to one driver and records a pickup location, dropoff location, and fare. Each ride generates one payment with an amount and payment method."*
- **Model 1:** Extracted all 5 entities (`driver`, `vehicle`, `passenger`, `rides`, `payment`) and all 8 attributes (`license plate` [ID], `model`, `year`, `pickup location`, `dropoff location`, `fare`, `amount`, `payment method`).
- **Attribute Ownership (`_attach_attribute`):** **0/8 attached.** Every attribute was flagged `AMBIGUOUS_ATTRIBUTE_OWNER` because each sentence had two entities within 35 characters without a comma break (e.g., `"driver registers a vehicle with..."`, `"ride is assigned to one driver and records..."`).
- **Model 2:** Only `driver -> vehicle` (`'registers a'`, `1:N`, `0.4512`) cleared the `0.45` threshold. The remaining 5 pairs (`driver->vehicle` `'can own multiple'`, `passenger->rides`, `passenger->driver`, `rides->driver`, `rides->payment`) fell below `0.45` and became `UNKNOWN`.
- **Schema Engine & SQLite:** Synthesized 5 tables with surrogate PKs, `vehicle.driver_id` FK, and 13 `unresolved_items`. **SQLite PASS.**

#### Case 2: Music Streaming Service
> *"An artist releases many albums, where each album has a title and release year. Each album contains multiple tracks, and each track has a track title and duration. A listener creates many playlists with a playlist name, and playlists can include many tracks while a track can appear in many playlists."*
- **Model 1:** Extracted all 5 entities (`artist`, `albums`, `tracks`, `listener`, `playlists`) and all 5 attributes.
- **Attribute Ownership:** 4/5 attached accurately (`title`, `release year` → `album`; `track title`, `duration` → `track`); `playlist name` flagged ambiguous (`['tbl_playlist', 'tbl_listener']`).
- **Model 2:**
  - `listener -> playlists` (`1:N`, `0.4899`): **Correct** (`playlist.listener_id`).
  - `listener -> tracks` (`1:N`, `0.4971`): **Spurious false positive** (`track.listener_id` FK invented, same multi-entity sentence issue as Hospital).
  - `artist -> albums` (`0.4462`), `albums -> tracks` (`0.4228`), `playlists -> tracks` (`0.3880`): all `UNKNOWN` — **missed M:N junction table**.
- **Schema Engine & SQLite:** Correctly refused to invent FKs for `UNKNOWN` pairs; materialized `track.listener_id` from Model 2's prediction. **SQLite PASS.**

#### Case 3: Smart Greenhouse Monitoring
> *"A farm operates multiple greenhouses, and each greenhouse has a name and climate zone. Each greenhouse contains many sensors, where each sensor has a unique serial number and sensor type. A sensor records many readings with a timestamp, temperature, and humidity."*
- **Model 1:** Extracted all 4 entities (`farm`, `greenhouses`, `sensors`, `readings`) and all 7 attributes (`serial number` flagged `is_identifier_hint=True`).
- **Attribute Ownership:** 4/7 attached accurately; `timestamp`, `temperature`, `humidity` flagged ambiguous between `reading` and `sensor` (proximity guard).
- **Model 2:** **0/3 relationships resolved** (`0.4368`, `0.4427`, `0.2980` — all `< 0.45`), producing 4 isolated tables with **0 foreign keys**.
- **Schema Engine & SQLite:** Validated and serialized 4 tables + 6 `unresolved_items`. **SQLite PASS.**

#### Case 4: Podcast Publishing
> *"A creator hosts multiple podcasts, where each podcast has a title, category, and RSS URL. Each podcast publishes many episodes, and each episode has an episode title, audio length, and publish date. A subscriber can follow many podcasts, and each podcast can have many subscribers."*
- **Model 1 + Pipeline BIO Decoder Bug:** `"subscriber"` was tokenized by DistilBERT WordPiece into `sub` + `##scriber`. Model 1 predicted `B-ENTITY` on both subwords, and `_predict_ner_spans` in `src/inference/pipeline.py` (line 153: `if prefix == "B"`) flushed them as **two separate entities**: `sub` (`0.6929`) and `scriber` (`0.5324`), alongside `subscribers` (`0.6769`).
- **Attribute Ownership:** 6/6 attributes extracted and attached accurately (`podcasts` and `episodes`).
- **Model 2:** `creator -> podcasts` (`1:N`) and `podcasts -> episodes` (`1:N`) were **correct**. However, Model 2 also predicted `sub -> scriber` as `1:N` (`0.4586`), creating bogus tables `sub` and `scriber` with `scriber.sub_id` FK. `podcasts -> subscribers` (`M:N`) was `UNKNOWN` (`0.3151`).
- **SQLite:** **PASS** (structurally valid DDL, semantically polluted by `sub`/`scriber`).

#### Case 5: Fitness Gym Management
> *"A gym employs many trainers, and each trainer has a full name and certification. A member joins a gym with a unique membership number and email. Trainers lead many fitness classes, and each fitness class has a class name and schedule. Members can attend many fitness classes, and each fitness class can have many members."*
- **Model 1:** Extracted all 4 entities (`gym`, `trainers`, `member`, `fitness classes`) and all 6 attributes (`membership number`, `email` flagged `is_identifier_hint=True`).
- **Attribute Ownership:** 4/6 attached accurately; `membership number` and `email` flagged ambiguous (`['tbl_gym', 'tbl_member']`).
- **Model 2:**
  - `gym -> trainers` (`1:N`, `0.4900`): **Correct** (`trainer.gym_id`).
  - `member -> gym` (`1:N`, `0.4515`, `'joins a'`): **Inverted direction** (should be `N:1` so `member` has `gym_id`, instead `gym` received `member_id` FK!).
  - `trainers -> fitness classes` (`0.4190`) and `member -> fitness classes` (`0.3849`): both `UNKNOWN` — **missed M:N junction table**.
- **SQLite:** **PASS.**

---

## 4. Attribution: Model Errors vs. Pipeline Errors vs. Schema-Engine Errors

| Component | What Works Well | Observed Defects |
| :--- | :--- | :--- |
| **Model 1 (NER DistilBERT)** | Strong entity/attribute recall across novel domains (100% entity recall on 4/5 novel cases; 100% attribute recall on all 5 novel cases). | Predicted `B-ENTITY` on continuation WordPiece subword `##scriber`. |
| **Pipeline (`src/inference/pipeline.py`)** | Safe fallback to `UNKNOWN` when `card_conf < 0.45`; refuses to guess ambiguous attribute owners. | 1. `_predict_ner_spans` splits single words on `B-` subword predictions instead of merging contiguous WordPiece tokens.<br>2. `_attach_attribute` proximity guard (`< 35` chars without comma) is overly conservative on `"A X verb a Y with attr1, attr2"` patterns (0/8 attached in Case 1).<br>3. All-pairs sentence enumeration queries indirect pairs (e.g., `patient <-> doctor` across `appointment`), exposing Model 2 to false positives. |
| **Model 2 (Relation DistilBERT)** | Accurately identifies clear `1:N` phrases (`employs many`, `hosts multiple`, `publishes many`, `creates many`). | 1. **High `NO_RELATION` false-positive rate** on indirect pairs (`patient -> doctors`, `listener -> tracks`, `sub -> scriber`).<br>2. **Low `M:N` recall** (0/3 `M:N` relationships cleared `0.45` threshold; 0 junction tables generated).<br>3. **Low confidence calibration** (`0.29–0.44` on clear `1:N` phrases like `contains many`, `records many`, `releases many`).<br>4. **Direction inversion** on `member joins a gym` (`1:N` instead of `N:1`). |
| **Deterministic Schema Engine (`src/engine/`)** | **100% reliable across all 6 cases.** Zero invented FKs/junctions for `UNKNOWN` relations, zero guessed owners for ambiguous attributes, clean surrogate PK synthesis, **6/6 SQLite DDL executions passed** with `PRAGMA foreign_keys = ON`. | None observed; all spurious FKs (`doctor.patient_id`, `track.listener_id`, `gym.member_id`, `scriber.sub_id`) originated upstream in Model 2 / pipeline decoding. |

---

## 5. Reproducibility

Run the exact verification suite and pipeline check locally:
```zsh
.venv/bin/pytest -v
```
All 6 audit cases above were executed directly against `TextToERDPipeline()` loading `models/ner_distilbert_smoke/best_model` and `models/relation_distilbert_smoke/best_model`, and validated with Python `sqlite3` (`PRAGMA foreign_keys = ON;`).
