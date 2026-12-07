# External Dataset Pre-Review & Triage Report (`docs/external-verification-report.md`)

**Date:** 2026-12-05  
**Proposed Review Files Created:**
- [`data/annotation/external_review/er2text_model2_proposed.jsonl`](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/external_review/er2text_model2_proposed.jsonl) (**29** ER2Text Model 2 candidates)
- [`data/annotation/external_review/er2text_model1_proposed.jsonl`](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/external_review/er2text_model1_proposed.jsonl) (**90** ER2Text Model 1 ungrounded items)
- [`data/annotation/external_review/mendeley_negatives_proposed.jsonl`](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/external_review/mendeley_negatives_proposed.jsonl) (**111** Mendeley unanimous `NO_RELATION` candidates)

*(Original datasets, training splits, checkpoints, and inference code remain untouched. Confidence scores reflect evidence-matching strength only and are never treated as automatic ground-truth approval.)*

---

## 1. Overall Triage Summary (230 Candidates)

| Candidate Pool | Total | `STRONG_EVIDENCE` | `NEEDS_HUMAN_REVIEW` | `UNSUPPORTED` (Exclude) |
| :--- | :---: | :---: | :---: | :---: |
| **ER2Text Model 2 (Grounded Rels)** | 29 | **11** | **17** | **1** |
| **ER2Text Model 1 (Ungrounded Ents/Attrs)** | 90 | **51** | **27** | **12** |
| **Mendeley `NO_RELATION` Negatives** | 111 | **53** | **0** | **58** |
| **Grand Total** | **230** | **115 (50.0%)** | **44 (19.1%)** | **71 (30.9%)** |

---

## 2. Task 1 — ER2Text Model 2 Audit (29 Candidates)

### Critical Finding: ER2Text Participation Notation vs. UML Multiplicity
ER2Text's `ER_model.txt` uses **entity-participation `min..max` notation** (e.g., `PROVIDE(USER: zero..many, MULTIMEDIA_CONTENT: one..one external)` means a `USER` participates `0..N` times and each `MULTIMEDIA_CONTENT` participates `1..1` times → `USER -> MULTIMEDIA_CONTENT` is **`1:N`**, not `N:1`). Our earlier automated extraction inverted `1:N` and `N:1`.  
In `er2text_model2_proposed.jsonl`, `original_source_label` is preserved untouched and `proposed_annotation` records the corrected `1:N` / `N:1` direction.

- **`STRONG_EVIDENCE` (11):** Sentence explicitly expresses singular/plural multiplicity matching `ER_model.txt` (`test02_rel01`, `test03_rel03`, `test04_rel02`, `test07_rel01`, `test08_rel01..03`, `test09_rel02`, `test11_rel01`, `test12_rel01`, `test13_rel05`).
- **`NEEDS_HUMAN_REVIEW` (17):** Entities co-occur in the sentence, but full cardinality or role disambiguation depends on surrounding sentences or `ER_model.txt` context (e.g., `test13_rel01` *"departure and arrival airport"*, `test09_rel05` *"To make purchases, store customers must register"*).
- **`UNSUPPORTED` (1):** `er2text_test13_rel02` duplicates the exact sentence and `FLIGHT -> AIRPORT` span of `er2text_test13_rel01`.

---

## 3. Task 2 — ER2Text Model 1 Audit (90 Ungrounded Items)

Inspected all `12` ungrounded entities and `78` ungrounded attributes without fabricating any character offsets:

- **`STRONG_EVIDENCE` (51):** Verified exact substring offsets (`raw_text[start_char:end_char] == text`) for natural-language equivalents (e.g., `UCode` → `"unique code"`, `Phone` → `"telephone number"`, `Surname` → `"last name"`, `PurchaseDate` → `"date of purchase"`, `Keywords` → `"keyworks"`).
- **`NEEDS_HUMAN_REVIEW` (27):** Items with multiple candidate spans in the same description (e.g., `"unique code"` for multiple entities in `test05`, `test08`, `test09`, `test10`, `test11`), descriptive subtype clauses (`"users who financially support the platform"`, `"boats that have cabins"`), or `test04` `(optional, multi)` parser-split base nouns.
- **`UNSUPPORTED` / `NOT_PRESENT` (12):** Concepts genuinely absent from `description.txt` (`TIME`, `TIME1`, `TIME2`, `SERIES_BOOK` entity span, `test03.CodM`, `test12.Email` where text says `"telephone number"`, `test10` `DataI`/`DateR`, `test05.StartTime`/`test07.StarTime` vs `"start time"`/`"start date and time"` mismatches, and `multi)` fragment).

---

## 4. Task 3 — Mendeley `NO_RELATION` Negatives (111 Candidates)

Inspected all `111` unanimous (`3/3` human annotators) co-occurring `NO_RELATION` pairs while preserving all raw `Tag_FD/AS/MB` and `New_FD/AS/MB` votes:

- **`STRONG_EVIDENCE` (53):** Both entities appear at **word boundaries** in the user story and all 3 human annotators agreed on `NO_RELATION`. Suitable as negative examples after quick spot-check.
- **`UNSUPPORTED` (58):** False co-occurrences caused by 4-character prefix substring collisions (e.g., `c` matching `"clojure"`, `r` matching `"researcher"`, `camp` matching `"camper"`). Excluded from sentence-level negative training.
