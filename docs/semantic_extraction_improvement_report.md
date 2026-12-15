# Semantic Extraction Improvement Report

**Date:** 2026-12-12  
**Branch:** `feature/frontend-redesign`  
**Module Implemented:** [`src/inference/semantic_refiner.py`](file:///Users/pratham/Desktop/Projects/text-to-erd/src/inference/semantic_refiner.py)  
**Pipeline Integration:** [`TextToERDPipeline.predict_extracted_facts`](file:///Users/pratham/Desktop/Projects/text-to-erd/src/inference/pipeline.py)

---

## 1. Summary of Architecture & Design

To fix semantic modeling errors without hardcoding domain-specific blacklists or rewriting the Model 1/Model 2 ML architectures, a generalizable syntactic/semantic refinement stage was implemented in `src/inference/semantic_refiner.py` and wired into `TextToERDPipeline.predict_extracted_facts`:

1. **Syntactic Modifier Suppression (`_is_modifier_only_span`)**:
   - Removes Model 1 spans that consist purely of adjectival/determiner/adverbial modifiers modifying a token outside the span (e.g., `online` in `"an online bookstore"` or `digital` in `"a digital portal"`), while keeping full compound noun phrases such as `medical department`.
2. **Transactional Object Promotion & Coordinated Conjunct Recovery (`_promote_transactional_and_coordinated_spans`)**:
   - Trims accidental leading bare verbs fused by NER (e.g., `"check schedules"` -> `"schedules"`), while leaving gerund modifiers (`"opening hours"`) intact.
   - Promotes `ATTR` spans (and detects missed noun-phrase objects) governed by transactional action verbs (`place`, `make`, `submit`, `create`, `book`, `schedule`, etc.) with transactional noun heads (`order`, `payment`, `request`, `booking`, `invoice`, etc.) to `ENTITY` — handling spaCy's occasional compound parse on `"place orders"`.
   - Recovers coordinated subject nouns paired with kept `ENTITY` subjects (e.g., `managers` in `"employees and managers"`).
3. **Contextual Role vs. Genuine Domain-Entity Disambiguation (`_span_contextual_signals`)**:
   - Evaluates each canonical concept across all of its mentions in `spacy_doc`.
   - Detects contextual/software-container signals: software-meta heads (`system`, `application`, `platform`, `website`, `portal`, `software`, etc., including compound modifiers inside `"appointment management system"`), desire+creation requester subjects (`"A company wants to develop..."`), permission-modal subjects (`"should allow ... to ..."`), and modal maintenance subjects tracking meta-summary phrases (`inventory`, `customer details`, `order history`, `patient records`, `appointment history`).
   - Detects counter-balancing genuine domain-entity signals: plural/instance quantifiers (`each`, `multiple`, `many`, `several`, `independent`, `for multiple companies`), explicit scalar attribute possession (`has legal name, registration number, and address`), and direct non-meta business predicates (`employs doctors`, `manages multiple independent bookstores`).
   - Suppresses a concept only when it has contextual signals and zero genuine domain-entity signals — preserving legitimate `Company`, `Bookstore`, `Hospital`, `University`, and `Library` tables whenever the text models them as domain data.
   - Collapses alias container compounds (`book listings` -> `Book` when `Book` already exists) and suppresses orphan meta-summary attributes governed by suppressed containers.
4. **Relationship Filtering & Coordinated VP Recovery (`filter_and_augment_relationships`)**:
   - Filters pseudo-relationships whose predicates are software/requirement meta phrases (`wants to develop`, `should allow`, `must track`).
   - When Strategy E (`use_multi_mention_relations=True`) is active, recovers syntactically governed domain relationships split across commas in coordinated verb phrases (`"users can browse books, place orders, and make payments"`) or coordinated subjects (`"authors and publishers to manage their book listings"`) by constructing minimal SVO clauses and scoring them through the real Model 2 classifier with the `0.55` threshold (never fabricating cardinalities).

---

## 2. Before vs. After Results

### 2.1 Motivating Online Bookstore Prompt
- **Before (`old_raw`):**
  - Tables: `company`, `online`, `bookstore`, `user`, `book`, `system`, `author`, `publisher`, `book_listing` (spurious `company`, `online`, `bookstore`, `system`, `book_listing` + `company_online` / `wants to develop an`).
  - Attributes: `orders -> user`, `payments -> company`, `inventory -> bookstore`, `customer details -> bookstore`, `order history -> bookstore`.
  - Relationships: `company -> online (UNKNOWN)`, `company -> bookstore (1:N)`, `company -> book (1:N)`, `online -> bookstore (UNKNOWN)`, `system -> author (1:N)`.
- **After (`old_refined`, current pipeline default):**
  - Tables: **`user`, `book`, `order`, `payment`, `author`, `publisher`** (SQLite FK execution passes cleanly).
  - Attributes: `[]` (all spurious contextual summary attributes removed; transactional `Order` & `Payment` promoted).
  - Relationships: `user -> book (UNKNOWN)`, `user -> order (UNKNOWN)`, `user -> payment (UNKNOWN)`, `author -> book (UNKNOWN)`, `publisher -> book (UNKNOWN)` (all ready for interactive UNKNOWN cardinality clarification via `/api/rebuild-schema`).

### 2.2 Generalization Benchmarks (Tests A–D & Existing Demos)
| Case | Tables After Refinement | Contextual Noise Removed | Genuine Domain Entities Preserved |
|---|---|---|---|
| **Test A (HR Platform)** | `employee`, `manager`, `leave_request`, `department` | `company`, `application`, `employee_management_platform` | `Employee`, `Manager`, `LeaveRequest`, `Department` (`employee -> department N:1`, `employee -> leave_request 1:N`, `manager -> leave_request 1:N`) |
| **Test B (Hospital Appt)** | `patient`, `appointment`, `doctor` | `hospital`, `appointment_management_system`, `patient records`, `appointment history` | `Patient`, `Appointment`, `Doctor` (`appointment -> doctor N:1`, `patient -> appointment UNKNOWN`) |
| **Test C (Legit Company)** | `profile`, `company`, `employee` | `application` | `Company` (with `legal_name`, `registration_number`, `address`, `company -> employee 1:N`, `profile -> company N:1`) |
| **Test D (Legit Bookstore)** | `online_marketplace`, `bookstore`, `customer`, `book` | `online` modifier (would not appear standalone) | `Bookstore` (with `address`, `opening_hours`, `inventory`, `customer -> book 1:N`, `book -> bookstore N:1`) |
| **University Demo** | `university`, `department`, `course`, `student`, `student_course` | — | Unchanged (`student_course` M:N junction preserved) |
| **Library Demo** | `library`, `book`, `member` | — | Unchanged (`library -> book 1:N`, `member -> book UNKNOWN` preserved for clarification UX) |
| **Hospital Demo** | `hospital`, `doctor`, `medical_department`, `patient`, `appointment` | — | Unchanged (`Hospital` preserved via `"employs many doctors"`) |

---

## 3. Compatibility & Verification

- **PyTorch vs. ONNX Runtime Parity:** Verified in [`tests/test_semantic_refiner.py`](file:///Users/pratham/Desktop/Projects/text-to-erd/tests/test_semantic_refiner.py) — `inference_backend="onnx"` and `inference_backend="pytorch"` produce identical tables, entities, and relationships on the motivating Bookstore prompt because `semantic_refiner` operates deterministically inside `predict_extracted_facts`.
- **Test Suites:** All **58** backend pytest tests pass, all **4** frontend `unknownClarification` unit tests pass, and `npm --prefix frontend run build` succeeds.
