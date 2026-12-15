# Semantic Extraction and ERD Generation Audit

**Date:** 2026-12-12  
**Branch:** `feature/frontend-redesign`  
**Active Default Models:**
- Model 1 (NER): `models/ner_distilbert_smoke/best_model`
- Model 2 (Relation): `models/relation_distilbert_v2/best_model` (`threshold = 0.55`, Strategy E multi-mention enabled)

---

## 1. Purpose

Reproduce and diagnose semantic entity extraction, attribute ownership, and relationship-generation failures on natural-language system descriptions—starting with the motivating online bookstore description and four generalization contrasts (Tests A–D)—before implementing a principled, generalizable semantic refinement stage.

---

## 2. Motivating Bookstore Prompt Reproduction

**Input:**
> "A company wants to develop an online bookstore where users can browse books, place orders, and make payments. The system should also allow authors and publishers to manage their book listings. The bookstore must track inventory, customer details, and order history."

### 2.1 Raw Model 1 Spans (`ner_distilbert_smoke`)
| Span Text | Predicted Type | Confidence | Problem |
|---|---|---:|---|
| `company` | `ENTITY` | 0.6867 | Contextual software requester ("A company wants to develop..."), not a stored domain entity |
| `online` | `ENTITY` | 0.8607 | Adjectival modifier in "an online bookstore", split from its head noun |
| `bookstore` | `ENTITY` | 0.7183, 0.8880 | Software/context noun acting as container/subject of "track inventory, customer details, and order history" |
| `users` | `ENTITY` | 0.7409 | Valid actor/entity (`User`), though also appears alongside "customer details" |
| `books` | `ENTITY` | 0.4487 | Valid domain entity (`Book`) |
| `orders` | `ATTR` | 0.7159 | Misclassified transactional entity ("place orders") as an attribute |
| `payments` | `ATTR` | 0.3701 | Misclassified transactional entity ("make payments") as an attribute |
| `system` | `ENTITY` | 0.5378 | Application-meta noun ("The system should also allow..."), not a database table |
| `authors` | `ENTITY` | 0.7062 | Valid domain entity (`Author`) |
| `publishers` | `ENTITY` | 0.6551 | Valid domain entity (`Publisher`) |
| `book listings` | `ENTITY` | 0.7273 | Process/listing concept overlapping `Book` |
| `inventory` | `ATTR` | 0.7326 | Concept tracked by the bookstore system, attached to `Bookstore` |
| `customer details` | `ATTR` | 0.9346 | Implicitly points to `Customer` data / details rather than a `Bookstore` column |
| `order history` | `ATTR` | 0.9409 | Implicitly summarizes `Order` history rather than a scalar column on `Bookstore` |

### 2.2 Baseline Extracted Relationships & Attributes
- **Relationships emitted:**
  - `ent_1(company) -> ent_2(online)`: `UNKNOWN` (0.5326), text `'wants to develop an'` (produces `company_online` junction / unresolved pair)
  - `ent_1(company) -> ent_3(bookstore)`: `1:N` (0.6177), text `'wants to develop an'`
  - `ent_1(company) -> ent_5(book)`: `1:N` (0.5792), text `'wants to develop an'`
  - `ent_2(online) -> ent_3(bookstore)`: `UNKNOWN` (0.5326), text `'relates to'`
  - `ent_6(system) -> ent_7(author)`: `1:N` (0.5691), text `'should also allow'`
- **Attribute assignments:**
  - `orders -> ent_4(user)`
  - `payments -> ent_1(company)`
  - `inventory -> ent_3(bookstore)`
  - `customer details -> ent_3(bookstore)`
  - `order history -> ent_3(bookstore)`

---

## 3. Generalization Benchmark (Tests A–D) Baseline

To avoid overfitting to the bookstore paragraph, four contrasting prompts were tested:

1. **Test A — Contextual Requester & Platform vs. HR Entities:**
   - Extracted entities: `company`, `employee_management_platform`, `application`, `employee`, `department`, `employee_record`
   - Attributes: `('profiles', 'ent_4')`, `('attendance', 'ent_1')`, `('salary payments', 'ent_1')`
   - Relationships: `('application', 'employee', '1:N', 'should allow')`, `('department', 'employee_record', 'N:1', 'to manage')`, `('company', 'employee', '1:N', 'must track')`
   - Failure: `company`, `employee_management_platform`, and `application` leak into the schema; `attendance` and `salary payments` attach to `company`.
2. **Test B — Contextual Hospital Setting vs. Appointments:**
   - Extracted entities: `hospital`, `appointment_management`, `patient`, `appointment`, `doctor`
   - Attributes: `('patient records', 'ent_1')`, `('appointment history', 'ent_1')`
   - Relationships: `('patient', 'appointment', '1:N', 'can book')`, `('appointment', 'doctor', 'N:1', 'with')`
   - Failure: `hospital` (software requester: "A hospital wants to develop...") and `appointment_management` become entities and absorb `patient records` / `appointment history`. Note that in a different description where a hospital *employs* doctors and *runs* departments, `Hospital` is a valid managed entity.
3. **Test C — Genuine Company Entity Contrasted With Application:**
   - Extracted entities: `application`, `profile`, `company`, `employee`
   - Attributes: `('legal name', 'ent_3')`, `('registration number', 'ent_3')`, `('address', 'ent_3')`
   - Relationships: `('application', 'profile', '1:N', 'must maintain')`, `('profile', 'company', 'N:1', 'for multiple')`, `('company', 'employee', '1:N', 'can employ multiple')`
   - Finding: `company` MUST be preserved here because it has explicit attributes (`legal name`, `registration number`, `address`) and domain relationship (`employ multiple` employees), while `application` must be filtered out.
4. **Test D — Genuine Multi-Bookstore Marketplace Contrast:**
   - Extracted entities: `marketplace`, `bookstore`, `customer`, `book`
   - Attributes: `('address', 'ent_2')`, `('opening hours', 'ent_2')`, `('inventory', 'ent_2')`
   - Relationships: `('marketplace', 'bookstore', '1:N', 'manages multiple independent')`, `('customer', 'book', '1:N', 'can purchase')`, `('book', 'bookstore', 'N:1', 'from these')`
   - Finding: `bookstore` MUST be preserved here because multiple independent bookstores are stored with their own attributes (`address`, `opening hours`) and inventory relationship.

---

## 4. Root Causes Identified

1. **Token-level NER without syntactic/discourse role grounding:** `ner_distilbert_smoke` was trained on a small synthetic dataset (35 train docs) where entity tokens appeared primarily in canonical textbook templates. When faced with requirement-style prose ("A company wants to develop...", "The system should allow...", "online bookstore"), Model 1 labels adjectives (`online`), project-requester subjects (`company`, `hospital`), and software/meta nouns (`system`, `application`, `platform`) as `ENTITY`.
2. **Under-extraction of transactional entities (`Order`, `Payment`, `Booking`):** Action-object nouns (`place orders`, `make payments`) are tagged as `ATTR` with moderate confidence or dropped instead of promoted when the surrounding verb/object structure establishes transactional records, or when related attribute/summary phrases reference them.
3. **Lack of relationship semantic filtering:** Model 2 receives all same-clause/sentence entity pairs without checking whether the intervening predicate is a meta-requirement verb (`wants to develop`, `should allow`, `must support`) rather than a domain data relationship, leading to fabricated FKs/junctions like `company -> online` or `system -> author`.
4. **Composite/meta attribute leakage:** Summary phrases like `customer details` or `order history` attach to contextual containers instead of resolving cleanly or promoting/attaching to valid domain entities.
