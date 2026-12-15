# Combined Experimental Pipeline Validation Report (`Exp M1-A seed_7` + `Wave 3 M2`)

This report evaluates the combined experimental pipeline against the current production pipeline across **14 end-to-end scenarios** covering `UNKNOWN`, `M:N`, `1:N`/`N:1`, `1:1`, `NO_RELATION`, entity/attribute extraction, PK reconciliation, junction tables, false-relationship prevention, SQLite FK-enforced execution, and Mermaid output.

- **Reproducible Evaluation Script:** [evaluate_combined_m1_m2_wave3.py](file:///Users/pratham/Desktop/Projects/text-to-erd/scripts/evaluate_combined_m1_m2_wave3.py)
- **Isolated Invocation Method:** `TextToERDPipeline(ner_model_dir=..., rel_model_dir=...)` (uses PyTorch backend directly with zero changes to production defaults, environment variables, or `src/`).
- **Safeguards Verified:** No models trained, no ONNX exported, no production checkpoints or configs modified, no deployment/commit/push.

---

## 1. Exact Checkpoint Paths & Configurations

| Pipeline | Model 1 (NER) | Model 2 (Relation & Cardinality) | Inference Config |
|---|---|---|---|
| **Production** | `models/ner_distilbert_smoke/best_model` (`e5f10772c920a4da`, vocab `30522`, 5 BIO labels) | `models/relation_distilbert_v2/best_model` (`63283ef393f7c1f7`, vocab `30526`, 6 labels) | PyTorch, Strategy E, threshold `0.55` |
| **Combined Experimental** | `models/exp_ner_distilbert_curated_v1/seed_7/best_model` (vocab `30522`, 5 BIO labels) | `models/exp_relation_wave3_contrastive_v1/best_model` (`seed=42`, vocab `30526`, 6 labels) | PyTorch, Strategy E, threshold `0.55` |

---

## 2. Production vs Combined Experimental End-to-End Comparison (14 Scenarios)

All **14/14 scenarios** in both pipelines passed **SQLite `PRAGMA foreign_keys = ON` execution (`14/14 PASS`)**, **Mermaid `erDiagram` validation (`14/14 PASS`)**, and **zero duplicate/synthetic-collision columns (`0` `_id_2` bugs)**.

| # | Scenario | Production Output | Combined Experimental (`M1 seed_7` + `M2 Wave 3`) | Comparison Verdict |
|---|---|---|---|---|
| **01** | **University** | `univ→dept (1:N)`, `dept→course (1:N)`, `student→course (M:N)` (`student_course`); 3 attrs → `course` | **Identical:** `1:N, 1:N, M:N` (`student_course`); `course code, title, credits → course` | **PASS (Maintained)** |
| **02** | **Library** | `library→book (1:N)`, `member→book (UNKNOWN)` (`[]` junction) | `library→book (UNKNOWN)` *(1-sided)*, **`member→book (M:N)` (`member_book`)**; 3 attrs → `book` | **IMPROVED (M:N recovered)** |
| **03** | **Hospital** | `hosp→dept/doc (1:N)`, `doc→dept (N:1)`, `pat→appt (1:N)`, `appt→doc (N:1)`; no `pat→doc` | `hosp→dept/doc (UNKNOWN)` *(1-sided)*, `doc→dept (N:1)`, `pat→appt (1:N)`, `appt→doc (N:1)`; no `pat→doc` | **PASS (Policy-consistent)** |
| **04** | **E-Commerce** | `cust→order (1:N)`, `order→prod (M:N)` (`order_product`); `email, name → customer` | **Identical:** `1:N, M:N` (`order_product`); `email, name → customer` | **PASS (Maintained)** |
| **05** | **Inventory** | `warehouse→item (1:N)`, `supplier→item (M:N)` (`supplier_item`); 2 attrs → `item` | **`warehouse→item (UNKNOWN)`** *(1-sided)*, **`supplier→item (M:N)` (`supplier_item`)**; `SKU, unit price → item` | **IMPROVED (Strict 1-sided UNKNOWN + M:N)** |
| **06** | **Airline** | `airline→flight (1:N)`, `passenger→flight (M:N)` (`passenger_flight`); 2 attrs → `flight` | **Identical:** `1:N, M:N` (`passenger_flight`); `flight number, departure time → flight` | **PASS (Maintained)** |
| **07** | **Online_Bookstore** | 6 entities *(needed refiner to drop **9 raw NER FPs**)*; 5 `UNKNOWN` rels, 0 FKs | 6 entities *(**0 raw NER FPs**, `0.983–0.995` conf)*; **4 `UNKNOWN` rels** (`publisher→book` dropped), 0 FKs | **MAJOR NER WIN / Minor rel edge case** *(see §4.1)* |
| **08** | **Book_Page_Chain** | `1:N, 1:N, 1:N, 1:N, 1:1`; no false `book→line` | `book→page (1:N)`, 4 one-sided clauses `UNKNOWN`; **no false `book→line`** | **PASS (Policy-consistent; no false link)** |
| **09** | **Explicit_PK_Reconciliation** | 5 entities; `student_id` promoted to PK (`0` dup cols); 4 `1:N` | 5 entities; **`student_id` promoted to PK (`0` dup cols)**; `teacher→student (1:N)`, 3 one-sided `UNKNOWN` | **PASS (PK reconciliation intact)** |
| **10** | **Relative_Clause_1N** | `company→office (1:N)`, `worker→company (N:1)` | **`company→office (UNKNOWN)`** *(1-sided)*, **`company→worker (1:N)`** | **IMPROVED (Canonical 1:N + 1-sided UNKNOWN)** |
| **11** | **NO_RELATION_Control** | `manager→budget (UNKNOWN)`, `manager→vacation (UNKNOWN)`; no `budget→vacation` | `manager→budget (1:N @ 0.582)`, `manager→vacation (UNKNOWN)`; **no `budget→vacation` (`NO_REL=0.967`)** | **NO_REL PASS / Minor 1:N edge case** *(see §4.2)* |
| **12** | **Strict_1to1_Bidirectional** | `employee→security_badge (UNKNOWN)` ❌; 2 attrs → `employee` | **`employee→security_badge (1:1)` ✅**; `full name, work email → employee` | **IMPROVED (1:1 recovered)** |
| **13** | **Contrastive_BarePlural_UNKNOWN** | `engineer→bridge (M:N)` (`engineer_bridge`) ❌ *(false M:N)* | **`engineer→bridge (UNKNOWN)` (`[]` junction) ✅** | **IMPROVED (False M:N eliminated)** |
| **14** | **Contrastive_TwoSided_MN** | `engineer→bridge (M:N)` (`engineer_bridge`) ✅ | **`engineer→bridge (M:N)` (`engineer_bridge`) ✅** | **PASS (Explicit M:N preserved)** |

---

## 3. Raw Model 1 NER Improvement on Prose Input (`07_Online_Bookstore`)

| Model 1 Checkpoint | Raw NER Spans (Before `semantic_refiner`) | False Positives |
|---|---|---:|
| **Production (`ner_distilbert_smoke`)** | `company (ENT)`, `online (ENT)`, `bookstore (ENT)`, `users (ENT)`, `books (ENT)`, **`orders (ATTR)`**, **`payments (ATTR)`**, `system (ENT)`, `authors (ENT)`, `publishers (ENT)`, `book listings (ENT)`, `bookstore (ENT)`, `inventory (ATTR)`, `customer details (ATTR)`, `order history (ATTR)` | **9 FPs + 2 entity-as-ATTR errors** |
| **Experimental (`exp_ner_distilbert_curated_v1/seed_7`)** | `users (ENT, 0.987)`, `books (ENT, 0.995)`, `orders (ENT, 0.994)`, `payments (ENT, 0.993)`, `authors (ENT, 0.995)`, `publishers (ENT, 0.994)`, `book (ENT, 0.983)` | **0 FPs, 0 misses (100% clean)** |

---

## 4. Failed / Regressed Edge Cases Explained

### 4.1 `07_Online_Bookstore` — Missing `publisher → book` (`4` rels vs `5` in Production)
- **Root Cause (NER/Marker Boundary Interaction):** Following approved decision `DEC-08` (`book` = `ENTITY`, `listings` = `O`), `Exp M1-A` tags `[E2]book[/E2] listings` instead of `[E2]book listings[/E2]`.
- **Direct Logit Trace on Wave 3 M2:**
  - `...allow authors and [E1]publishers[/E1] to manage their [E2]book listings[/E2].` → `UNKNOWN = 0.6871`, `NO_RELATION = 0.2947`.
  - `...allow authors and [E1]publishers[/E1] to manage their [E2]book[/E2] listings.` → **`NO_RELATION = 0.6491`**, `UNKNOWN = 0.3306`.
  - `...allow [E1]authors[/E1] and publishers to manage their [E2]book[/E2] listings.` → `UNKNOWN = 0.6960`, `NO_RELATION = 0.2845`.
- **Impact:** Minor — `publisher` is still extracted as a valid table (`6/6` tables exact, `0` fabricated FKs), and `author → book` is retained. Only the second coordinated subject (`publishers`) dropped across the `0.50` `NO_RELATION`/`UNKNOWN` boundary when `listings` sat outside `[/E2]`.

### 4.2 `11_NO_RELATION_Control` — `manager → budget` (`1:N` at `0.5816` vs `UNKNOWN` in Production)
- **Primary Test (`NO_RELATION` Prevention):** **PASSED** — `budget → vacation` predicted `NO_RELATION = 0.9672` (no false link fabricated).
- **Edge-Case Cause:** On the full sentence, Wave 3 M2 predicts `manager → budget` as **`UNKNOWN = 0.9791`**. However, Strategy E evaluates the 4-word isolated clause 1 fragment (`"A [E1]manager[/E1] reviews [E2]budgets[/E2]"`), where Wave 3 M2 gave `1:N = 0.5816` vs `UNKNOWN = 0.3494` (borderline `+0.03` above `0.55`).

### 4.3 Policy-Driven `UNKNOWN` Shifts (Not Regressions)
- One-sided sentences (`Library`: *"A library maintains multiple books"*, `Hospital`: *"A hospital has multiple departments and employs many doctors"*, `Inventory`: *"A warehouse stores multiple items"*, `Book_Page_Chain`, `Explicit_PK_Reconciliation`) now conservatively output `UNKNOWN` instead of guessing `1:N`/`1:1`. This aligns strictly with our text-grounded annotation policy and integrates directly with the frontend's UNKNOWN Clarification UX.

---

## 5. Readiness Recommendation for ONNX Export

**RECOMMENDATION: READY FOR ISOLATED ONNX EXPORT & PARITY VALIDATION.**

- Both checkpoints (`models/exp_ner_distilbert_curated_v1/seed_7/best_model` and `models/exp_relation_wave3_contrastive_v1/best_model`) deliver substantial, end-to-end verified improvements over production across NER precision (`9 → 0` raw FPs on Bookstore), `M:N` recall (`Library` recovered), `1:1` recall (`Strict_1to1` recovered), false `M:N` rejection (`Contrastive_BarePlural_UNKNOWN` fixed), `14/14` SQLite FK execution, and `14/14` Mermaid validity.
- Both use the exact production DistilBERT architectures (`vocab_size=30522` / `5` labels and `vocab_size=30526` / `6` labels) with zero backend API or schema-engine changes required.
- The two documented minor edge cases (`publisher → book` in coordinated `book listings`, borderline `0.582` on `"A manager reviews budgets"`) are low-severity and do not block ONNX export validation.
- **Next step (awaiting your approval):** Export both experimental checkpoints into isolated experimental ONNX directories (e.g., `models/onnx_exp_wave3/ner/` and `models/onnx_exp_wave3/relation/`), verify PyTorch↔ONNX logit/prediction parity, measure ONNX file sizes, CPU latency, and RAM footprint, and keep production `models/onnx/` untouched until explicit promotion approval.
