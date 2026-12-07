# Entity Baseline Error Analysis (Dalpiaz RE24)

This report analyzes the **9-fold Leave-One-Project-Out (LOPO)** predictions of our `RandomForestClassifier` baseline (`models/entity_baseline/lopo_predictions.csv`), separate from the all-9-project model (`models/entity_baseline/rf_entity_baseline.joblib`).

---

## 1. Prediction-Level Summary

Across all **1,068** candidates in the 9 LOPO folds:
- **True Positives (`TP`):** 82
- **False Positives (`FP`):** 130
- **False Negatives (`FN`):** 64
- **True Negatives (`TN`):** 792
- **Macro-Average:** Precision `0.3965`, Recall `0.5857`, **F1 `0.4507`** (Majority Baseline F1: `0.0000`)

### Feature Means by Outcome
| Outcome | `n` | `count` | `subject` | `compound` | `part_of_frequent_ngram` | `user_role_freq` | `action_freq` | `benefit_freq` | `pred_proba` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TP** | 82 | 10.341 | 0.598 | 1.317 | 0.707 | 3.256 | 4.744 | 1.976 | 0.793 |
| **FP** | 130 | 3.969 | 0.246 | 0.762 | 0.408 | 0.500 | 2.485 | 0.908 | 0.725 |
| **FN** | 64 | 2.844 | 0.234 | 0.578 | 0.281 | 0.156 | 1.938 | 0.688 | 0.268 |
| **TN** | 792 | 1.896 | 0.082 | 0.551 | 0.154 | 0.415 | 0.864 | 0.587 | 0.216 |

*(Note: `gerund` is `0.0` across all rows because candidate extraction filters on `'NN' in token.tag_`.)*

---

## 2. Error Analysis (False Positives & False Negatives)

### 2.1 Per-Project Error Breakdown
- **`Camperplus`** (`FP=8`, `FN=14`):
  - *FPs:* `staff` (`p=0.98`), `emergency` (`0.84`), `worker` (`0.81`), `information` (`0.79`), `parents` (`0.77`), `report` (`0.75`), `workers` (`0.53`), `parent` (`0.51`).
  - *FNs:* `counselor` (`p=0.06, cnt=2`), `schedule` (`0.14, cnt=4`), `forms` (`0.20, cnt=7`), `activities` (`0.26, cnt=7`), plus 7 `cnt=1` concepts (`activity`, `facilities`, `payments`, `photos`, `positions`, `rules`, `supplies`), `camp workers` (`0.34`), `camp worker` (`0.40`), `form` (`0.44`).
- **`Fish&Chips`** (`FP=24`, `FN=3`):
  - *FPs:* `changes` (`0.91`), `ticket` (`0.89`), `kitchen` (`0.89`), `delivery address` (`0.85`), `customer` (`0.80`), `delivery` (`0.80`), `restaurant` (`0.77`), `overview` (`0.76`), `employees` (`0.74`), `type`, `price`, `statuses`, `screen`, `process`, `preparation`, `phone`, `phone number`, `number`, `options`, `revenue`, `misunderstanding`, `glance`, `tip`, `amount`.
  - *FNs:* `ordering` (`0.16, cnt=1`), `payment methods` (`0.22, cnt=1`), `products` (`0.50, cnt=10`).
- **`Grocery`** (`FP=13`, `FN=8`):
  - *FPs:* `application` (`0.99`), `scheduling process` (`0.98`), `statements` (`0.97`), `time` (`0.97`), `application notifications`, `notifications`, `statement`, `working`, `information`, `overview`, `salary`, `work`, `system`.
  - *FNs:* `salary statement` (`0.14, cnt=1`), `payment` (`0.17, cnt=6`), `certificates`, `contract`, `contracts`, `messages` (all `cnt=1`), `complaints` (`0.48, cnt=8`), `salary statements` (`0.49, cnt=3`).
- **`Planningpoker`** (`FP=10`, `FN=1`):
  - *FPs:* `list` (`0.88`), `timer` (`0.72`), `field`, `file`, `spreadsheet`, `url`, `minute`, `name`, `team`, `user`.
  - *FNs:* `games` (`0.09, cnt=2`).
- **`Recycling`** (`FP=18`, `FN=8`):
  - *FPs:* `websites` (`0.96`), `maps` (`0.96`), `map display` (`0.85`), `time` (`0.82`), `map` (`0.82`), `information` (`0.81`), `recycling` (`0.81`), `data`, `profile`, `code`, `locations`, `site`, `dashboard`, `type`, `ui`, `address`, `website`, `representative`.
  - *FNs:* `employee` (`0.18, cnt=3`), `recycling facility` (`0.27, cnt=1`), `questions` (`0.32`), `schedule` (`0.32`), `complaints` (`0.35, cnt=1`), `employees` (`0.35, cnt=1`), `schedules` (`0.35, cnt=1`), `recycling facilities` (`0.46, cnt=2`).
- **`School`** (`FP=17`, `FN=14`):
  - *FPs:* `dlm` (`0.97, cnt=22` — acronym for *digital learning modules*), `access` (`0.88`), `system` (`0.88`), `use`, `pages`, `view`, `date timetable`, `student s` (`0.74`), `account`, `details`, `password`, `period`, `homework`, `notification`, `files`, `changes`, `date`.
  - *FNs:* `grades` (`0.00, cnt=3`), `questions` (`0.05, cnt=1`), `classes` (`0.06, cnt=4`), `behavior` (`0.07, cnt=5`), `question` (`0.07, cnt=3`), `submission` (`0.09`), `messages` (`0.26`), `material`, `digital learning module`, `guardians`, `answer`, `grade`, `submissions`, `teachers`.
- **`Sports`** (`FP=8`, `FN=11`):
  - *FPs:* `shows` (`0.78`), `details`, `method`, `times`, `timeslot`, `type`, `system`, `sports`.
  - *FNs:* `person` (`0.01, cnt=2`), `book` (`0.05, cnt=1`), `schedule` (`0.07, cnt=2`), `training session`, `lessons`, `payment`, `subscription`, `customers`, `bookings`, `spot`, `spots`.
- **`Supermarket`** (`FP=11`, `FN=5`):
  - *FPs:* `product information` (`0.93`), `delivery service` (`0.91`), `delivery time` (`0.91`), `notifications` (`0.81`), `stock` (`0.81`), `groceries`, `item`, `selection`, `application`, `language`, `text`.
  - *FNs:* `recipe` (`0.14, cnt=3`), `loyalty card` (`0.20, cnt=1`), `shopping list` (`0.20, cnt=1`), `delivery` (`0.31, cnt=11`), `customers` (`0.47, cnt=8`).
- **`Ticket`** (`FP=21`, `FN=0`):
  - *FPs:* `search results` (`0.97`), `reselling process` (`0.94`), `ticket s` (`0.92`), `process` (`0.88`), `purchase` (`0.85`), `description`, `cents`, `page`, `visitors`, `fee`, `email`, `details`, `content`, `types`, `address`, `time`, `list`, `guest`, `service`, `service fee`, `user profile`.
  - *FNs:* None (`Recall = 1.000`).

### 2.2 Common Linguistic Patterns
1. **UI, Workflow, and Meta-System Nouns (Major FP Driver):** Words like `overview`, `screen`, `page`, `pages`, `view`, `dashboard`, `ui`, `list`, `field`, `file`, `url`, `system`, `application`, `process`, `details`, `information` appear frequently in `I want <action>` (`action_freq`), fooling the frequency-driven Random Forest into predicting them as domain classes.
2. **Attribute-Like Properties Misclassified as Entities (FP Driver):** `price`, `statuses`, `phone`, `phone number`, `delivery address`, `email`, `address`, `fee`, `service fee`, `password`, `date`, `time`, `name`, `amount` are classic database **attributes**, not entities—confirming that frequency/POS features cannot separate entities from attributes.
3. **Rare Domain Concepts Missed (Major FN Driver):** Of the 64 FNs, **26** have `count == 1` and **14** have `count == 2` (62.5% of all FNs have `count <= 2`). Because `TP` averages `count = 10.34` vs. `TN` `1.90`, rare domain concepts fall below the tree splits.
4. **Possessive & Acronym Artifacts:** Possessive `'s` creates `student s` (`School`) and `ticket s` (`Ticket`); acronyms like `dlm` (`School`, `cnt=22`) are not linked to `digital learning modules`.
5. **Singular/Plural Count Dilution:** Keeping singular and plural surface forms separate (`form` vs. `forms`, `grade` vs. `grades`, `camp worker` vs. `camp workers`) splits occurrence counts across two rows, pushing borderline positives below threshold.

---

## 3. Label Quality Audit: All 58 `stemmed_match` Cases

Inspecting all **58** rows where `label_match_type == "stemmed_match"`:
- **53 / 58 (91.4%)** are valid **singular/plural inflectional matches** (e.g., `campers → camper`, `employees → employee`, `students → student`, `tickets → ticket`, `estimates → estimate`, `schedules → schedule`).
- **5 / 58 (8.6%)** are **non-inflectional or semantically risky Porter-stemming collisions**:
  1. **`[Fish&Chips]` `ordering` → `orders`** (`pred=0, p=0.16`): Process/gerund noun (*"ordering process"*) matched to the `orders` entity.
  2. **`[Grocery]` `scheduling` → `schedule`** (`pred=1, p=0.78`): Action/gerund noun matched to the `schedule` entity.
  3. **`[Grocery]` `work hours` → `working hours`** (`pred=1, p=0.75`): Semantically equivalent, but `"work"` and `"working"` collapsed via stemming.
  4. **`[Sports]` `book` → `booking`** (`pred=0, p=0.05`): **Incorrect/ambiguous match** — `"book"` (verb/noun) is not equivalent to the `booking` entity; Porter stemming stripped `-ing` from `booking`.
  5. **`[Ticket]` `reselling` → `reseller`** (`pred=1, p=0.69`): **Incorrect match** — `"reselling"` is an action/process, whereas `reseller` is an actor/entity (both stem to `resell`).

*(Per instructions, no labels were automatically modified.)*

---

## 4. Evaluation Interpretation

1. **Why performance varies across projects:**
   - Projects with high `pos_rate` and strong entity repetition in `I want <action>` (`Planningpoker` F1 `0.667`, `Ticket` F1 `0.588`, `Sports` F1 `0.486`) separate cleanly.
   - Projects with very low `pos_rate` and many UI/workflow nouns (`Recycling` `pos_rate=6.0%`, F1 `0.188`; `Fish&Chips` `pos_rate=7.5%`, F1 `0.270`) suffer heavy false-positive inflation.
2. **What F1 `0.4507` tells us:**
   - The baseline learns real signal (repeated action-clause nouns are more likely to be domain classes than one-off nouns), beating the majority baseline (`0.0000`). However, `Precision = 0.3965` (~60% false positives) and `Recall = 0.5857` (~41% missed classes) are far too weak for schema generation.
3. **Why the majority-class baseline gets `0.0000` F1:**
   - Positives are the minority in every fold (`6.0%–25.6%`), so `DummyClassifier(strategy="most_frequent")` predicts `0` for every candidate (`TP = 0`), resulting in `Precision = 0`, `Recall = 0`, `F1 = 0`.
4. **Data leakage check:**
   - **No cross-project leakage:** Each LOPO fold trains `RandomForestClassifier` strictly on 8 projects and evaluates on 1 held-out project, with no feature scaling.
   - **Within-project assumption:** `part_of_frequent_ngram` and `count` aggregate across all ~50 stories of the held-out project, which assumes a multi-story backlog is available at inference time.
5. **Appropriateness for our future paragraph-based website:**
   - **Not appropriate for production.** Project-level aggregation (`count`, `user_role_freq`, `action_freq`, `benefit_freq`, `part_of_frequent_ngram`) depends on Connextra templates and 50+ story repetitions. A 3–8 sentence descriptive paragraph on our website has neither Connextra syntax nor backlog-scale frequency statistics.

---

## 5. Recommendations

1. **Candidate Extraction:**
   - Lemmatize possessive tokens cleanly (strip `'s` before noun grouping so `student s` / `ticket s` do not appear).
   - Group or link singular/plural inflections via **lemmatization** (not Porter stemming) to prevent count dilution while avoiding stem collisions.
2. **Feature Engineering (for Tabular Baselines Only):**
   - Add a lightweight stoplist/filter or indicator for generic UI/meta nouns (`page`, `screen`, `overview`, `dashboard`, `list`, `ui`, `system`, `process`, `details`).
   - Move to **contextual token embeddings** (Transformer NER) for the production website so `price`/`email`/`address` (`ATTR`) are separated from `customer`/`order` (`ENTITY`) regardless of frequency.
3. **Weak Label Quality:**
   - Replace Porter-stem fallback matching with **lemmatized exact matching** so `book ≠ booking`, `ordering ≠ orders`, `scheduling ≠ schedule`, and `reselling ≠ reseller`.
   - Do **not** use these conceptual-class labels to train `ENTITY` vs. `ATTRIBUTE`; build a dedicated span-annotated descriptive-paragraph dataset for Model 1.
4. **Evaluation Methodology:**
   - Keep **Leave-One-Project/Domain-Out** evaluation as our standard generalization test.
   - Add **Precision-Recall AUC (`PR-AUC`)** alongside F1 at `0.5` threshold, and report separate metrics for `ENTITY` vs. `ATTRIBUTE` once span-level annotations are introduced.
