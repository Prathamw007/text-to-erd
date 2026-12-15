# Human Annotation Review & Cardinality Policy Cleanup Package

**Date:** 2026-12-12  
**Branch:** `feature/frontend-redesign` (read-only audit; zero existing dataset, checkpoint, ONNX, or source files modified)  
**Authoritative Policy:** [`docs/manual_review_guidelines.md`](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/manual_review_guidelines.md) & [`docs/manual_review_batch_002_guidelines.md`](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/manual_review_batch_002_guidelines.md)

---

## Executive Summary

- **Total `candidate_pending_human_review` relation records audited across `semantic_relation_v1/v2/v3` (`v1 ⊂ v2 ⊂ v3`):** **261** (`v1=102`, `v2=74`, `v3=85`; `train=192`, `validation=26`, `test=43`).
  - **Category A — Clearly Inconsistent Labels:** **38** (`19` one-sided `Each/Every A -> one B` mislabeled `N:1` + `19` bare-plural/unbounded/domain-assumed labels).
  - **Category B — Ambiguous Examples Requiring Human Judgment:** **54** (`46` one-sided `One/A/Each A -> many B` labeled `1:N` without stating `B -> A` + `8` borderline plural/mediated cases).
  - **Category C — Consistent With Policy:** **169** (`90` `NO_RELATION`, `57` `UNKNOWN`, `6` bidirectional `1:1`, `5` bidirectional `1:N`, `1` bidirectional `N:1`, `10` bidirectional `M:N`).
  - **Category D — Leakage / Near-Duplicate Flagged:** **8** representative records (driving **42** train-vs-test marked pairs with Jaccard `>= 0.50` in `semantic_relation_v3` and `1` unintentional within-train duplicate `sem3_tr_12_rel_1` vs `rel_exp_063`).
- **Total `candidate_pending_human_review` NER documents audited (`semantic_ner_v3`):** **59** (`42` train, `7` validation, `10` test). Found **1 severe span-offset bug** (`sem3_tr_09` tags `'task'` inside `'task tracker'` as `ENTITY` and leaves `'Each task'` as `O`), **3 orphan software-displayed `ATTR` docs**, and **4 boundary consistency issues**.

---

## 1. Critical Cardinality Analysis (`Batch 001` Degradation Cases)

Comparing [`data/annotation/manual_review_batch_001.csv`](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/manual_review_batch_001.csv) against `semantic_v2` and `semantic_v3` training data under [`docs/manual_review_guidelines.md`](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/manual_review_guidelines.md):

| Review ID | Description & Pair | Human Label (`Batch 001`) | Policy Check (Explicit vs. Missing Direction) | `sem_v2` Pred | `sem_v3` Pred | Conflicting `semantic_v3` Training Examples |
|---|---|---|---|---|---|---|
| **MRB001-04** | *"Chefs create signature dishes, and a dish can be co-created by multiple chefs."* (`chef → dish`) | `UNKNOWN` | **Explicit:** `dish → chef` is many (`co-created by multiple chefs`). **Missing:** `chef → dish` uses bare plurals (`Chefs create signature dishes`), which under Rule 1 does not establish whether one chef creates multiple dishes. **Required: `UNKNOWN`.** | `UNKNOWN` (0.93) | `M:N` (0.83) | `sem3_tr_06_rel_5` (`Listeners can follow many albums...`), `sem3_tr_08_rel_3` (`Trainees enroll in multiple workshops...`) + diluted ratio of `UNKNOWN` vs. directional/M:N additions. |
| **MRB001-23** | *"Pharmacists dispense prescribed medications, and a medication can be dispensed by several pharmacists."* (`pharmacist → medication`) | `UNKNOWN` | **Explicit:** `medication → pharmacist` is many (`dispensed by several pharmacists`). **Missing:** `pharmacist → medication` uses bare plurals (`Pharmacists dispense prescribed medications`). **Required: `UNKNOWN`.** | `UNKNOWN` (0.41) | `M:N` (0.98) | Same dilution + passive reciprocal `M:N` additions in `v3` (`sem3_tr_11_rel_2`, `sem3_tr_11_rel_3`, `sem3_tr_06_rel_5`). |
| **MRB001-13** | *"Film studios cast actors for upcoming productions, while actors may appear in films from multiple studios."* (`film studio → actor`) | `UNKNOWN` | **Explicit:** `actor → studio` is many (`multiple studios`). **Missing:** `studio → actor` uses bare plurals (`Film studios cast actors`). Adjudicated **`UNKNOWN`** in Guidelines §5. | `UNKNOWN` (0.51) | `1:N` (0.81) | `sem3_tr_07_rel_1` (`Dealers represent multiple collectors` → `1:N`), `sem3_tr_09_rel_1/2` (`Teams contain multiple milestones and many tasks` → `1:N`). |
| **MRB001-17** | *"Each solar inverter feeds power into a single microgrid."* (`solar inverter → microgrid`) | `UNKNOWN` | **Explicit:** `inverter → microgrid` is `<= 1` (`a single microgrid`). **Missing:** `microgrid → inverter` is completely unstated (could be 1 or many). Mirrors `MRB002-03` & `MRB002-21`. **Required: `UNKNOWN`.** | `UNKNOWN` (0.82) | `N:1` (0.75) | **Direct policy violation in `v3`:** `sem3_tr_05_rel_7` (`Every train is operated by a single conductor` → `N:1`), `sem3_tr_04_rel_2` (`Every deployment is triggered by a single engineer` → `N:1`), `sem3_tr_07_rel_4`, `sem3_tr_09_rel_4`, `sem3_tr_03_rel_4`, `sem3_tr_06_rel_1` (16 `v3` records labeled `N:1` without reverse bound!). |

### Contrast: Explicit vs. Inferred Cardinality
- *"Each inverter feeds one microgrid."* → Establishes only `inverter → microgrid <= 1`. Inverse `microgrid → inverter` is unstated (`1:1` vs. `N:1` cannot be distinguished without domain assumptions) → **`UNKNOWN`** under Guidelines Rule 3.
- *"Each inverter feeds one microgrid, and each microgrid receives power from many inverters."* → Establishes BOTH `inverter → microgrid <= 1` AND `microgrid → inverter = many` → **`N:1`** (`inverter → microgrid`) unambiguously.

---

## 2. Human-Review Inventory (All 261 Pending Relation Records)

### Category A — Clearly Inconsistent Labels (`38` Records)

| Dataset (Intro) | Split | Example ID | Existing Label | Proposed Label | Conf. | Original Marked Description | Explanation / Review Reason |
|---|---|---|---|---|---|---|---|
| `semantic_relation_v1` | `train` | `sem_log_02_rel_2` | `N:1` | **`UNKNOWN`** | High | Each [E1]courier[/E1] belongs to one [E2]warehouse[/E2], and each shipment carries multiple parcels. | Explicitly bounds A -> B to at most 1, but inverse B -> A (1 vs many) is unstated in the sentence. |
| `semantic_relation_v1` | `train` | `sem_ins_02_rel_1` | `1:N` | **`UNKNOWN`** | High | A [E1]broker[/E1] partners with multiple licensed [E2]insurers[/E2]. | 'A broker partners with multiple licensed insurers' is one-sided; in real domains insurers also partner with multiple brokers (M:N), so 1:N is unsupported. |
| `semantic_relation_v1` | `train` | `sem_ins_02_rel_3` | `N:1` | **`UNKNOWN`** | High | A policyholder can purchase multiple policies, and each [E1]policy[/E1] covers one [E2]vehicle[/E2]. | Explicitly bounds A -> B to at most 1, but inverse B -> A (1 vs many) is unstated in the sentence. |
| `semantic_relation_v1` | `train` | `sem_res_02_rel_3` | `N:1` | **`UNKNOWN`** | High | A traveler can book multiple reservations, and each [E1]reservation[/E1] includes one [E2]suite[/E2] and many amenities. | Explicitly bounds A -> B to at most 1, but inverse B -> A (1 vs many) is unstated in the sentence. |
| `semantic_relation_v1` | `train` | `sem_res_02_rel_4` | `1:N` | **`UNKNOWN`** | High | A traveler can book multiple reservations, and each [E1]reservation[/E1] includes one suite and many [E2]amenities[/E2]. | 'each reservation includes one suite and many amenities' omits whether an amenity can belong to multiple reservations (likely M:N, not 1:N). |
| `semantic_relation_v1` | `train` | `sem_fin_01_rel_2` | `1:N` | **`UNKNOWN`** | High | [E1]Customers[/E1] open mobile [E2]wallets[/E2], and each wallet belongs to one customer while tracking multiple transactions. | Bare plural 'Customers open mobile wallets' does not state one customer opens multiple wallets (same pattern as MRB001-04/23). |
| `semantic_relation_v2` | `train` | `sem2_tr_03_rel_6` | `N:1` | **`UNKNOWN`** | High | A shelter wants to develop a pet adoption portal where adopters schedule [E1]visits[/E1] with [E2]veterinarians[/E2] and receive reminders. | Bare plurals ('visits with veterinarians') without quantifiers on either side. |
| `semantic_relation_v2` | `train` | `sem2_tr_04_rel_3` | `N:1` | **`UNKNOWN`** | High | An application must maintain [E1]contracts[/E1] for multiple [E2]vendors[/E2]. | 'maintain contracts for multiple vendors' uses bare plural 'contracts' and omits whether one contract belongs to only one vendor. |
| `semantic_relation_v2` | `train` | `sem2_tr_05_rel_2` | `N:1` | **`UNKNOWN`** | High | A web portal must maintain [E1]rosters[/E1] for multiple [E2]schools[/E2]. | 'maintain rosters for multiple schools' omits whether each roster belongs to only one school. |
| `semantic_relation_v2` | `train` | `sem2_tr_07_rel_2` | `N:1` | **`UNKNOWN`** | High | A platform must maintain [E1]workspaces[/E1] for multiple [E2]organizations[/E2]. | 'maintain workspaces for multiple organizations' omits whether each workspace belongs to only one organization. |
| `semantic_relation_v2` | `train` | `sem2_tr_10_rel_4` | `N:1` | **`UNKNOWN`** | High | An enterprise plans to launch a candidate tracking portal where applicants browse openings, submit job applications, and book [E1]interviews[/E1] with [E2]recruiters[/E2]. | Bare plurals ('book interviews with recruiters') without quantifiers on either side. |
| `semantic_relation_v3` | `train` | `sem3_tr_01_rel_2` | `N:1` | **`UNKNOWN`** | High | We are building a discussion app where members publish threads, write [E1]replies[/E1] on [E2]threads[/E2], and follow moderators. | Bare plurals ('write replies on threads') without quantifiers on either side. |
| `semantic_relation_v3` | `train` | `sem3_tr_03_rel_4` | `N:1` | **`UNKNOWN`** | High | Each [E1]optician[/E1] works in one [E2]dispensary[/E2]. | Explicitly bounds A -> B to at most 1, but inverse B -> A (1 vs many) is unstated in the sentence. |
| `semantic_relation_v3` | `train` | `sem3_tr_03_rel_6` | `N:1` | **`UNKNOWN`** | High | One exam can require many [E1]lenses[/E1], and one [E2]optician[/E2] can fit many lenses. | 'one optician can fit many lenses' omits whether a lens type/item is limited to one optician; also overlaps with exam->lenses in the same sentence. |
| `semantic_relation_v3` | `train` | `sem3_tr_04_rel_2` | `N:1` | **`UNKNOWN`** | High | Every [E1]deployment[/E1] is triggered by a single [E2]engineer[/E2] and uses one API key. | Explicitly bounds A -> B to at most 1, but inverse B -> A (1 vs many) is unstated in the sentence. |
| `semantic_relation_v3` | `train` | `sem3_tr_04_rel_3` | `N:1` | **`UNKNOWN`** | High | Every [E1]deployment[/E1] is triggered by a single engineer and uses one [E2]API key[/E2]. | Explicitly bounds A -> B to at most 1, but inverse B -> A (1 vs many) is unstated in the sentence. |
| `semantic_relation_v3` | `train` | `sem3_tr_05_rel_4` | `N:1` | **`UNKNOWN`** | High | Each [E1]train[/E1] uses one [E2]locomotive[/E2] and departs from a depot. | Explicitly bounds A -> B to at most 1, but inverse B -> A (1 vs many) is unstated in the sentence. |
| `semantic_relation_v3` | `train` | `sem3_tr_05_rel_5` | `N:1` | **`UNKNOWN`** | High | Each [E1]train[/E1] uses one locomotive and departs from a [E2]depot[/E2]. | Explicitly bounds A -> B to at most 1, but inverse B -> A (1 vs many) is unstated in the sentence. |
| `semantic_relation_v3` | `train` | `sem3_tr_05_rel_7` | `N:1` | **`UNKNOWN`** | High | Every [E1]train[/E1] is operated by a single [E2]conductor[/E2]. | Explicitly bounds A -> B to at most 1, but inverse B -> A (1 vs many) is unstated in the sentence. |
| `semantic_relation_v3` | `train` | `sem3_tr_06_rel_1` | `N:1` | **`UNKNOWN`** | High | Each [E1]album[/E1] belongs to one [E2]producer[/E2] and can contain dozens of tracks. | Explicitly bounds A -> B to at most 1, but inverse B -> A (1 vs many) is unstated in the sentence. |
| `semantic_relation_v3` | `train` | `sem3_tr_07_rel_4` | `N:1` | **`UNKNOWN`** | High | Each [E1]artwork[/E1] has a title, medium, and reserve price, and is listed by one [E2]dealer[/E2]. | Explicitly bounds A -> B to at most 1, but inverse B -> A (1 vs many) is unstated in the sentence. |
| `semantic_relation_v3` | `train` | `sem3_tr_07_rel_6` | `N:1` | **`UNKNOWN`** | High | Bidders place bids on artworks, and each [E1]bid[/E1] belongs to one [E2]bidder[/E2] and one artwork. | Explicitly bounds A -> B to at most 1, but inverse B -> A (1 vs many) is unstated in the sentence. |
| `semantic_relation_v3` | `train` | `sem3_tr_07_rel_7` | `N:1` | **`UNKNOWN`** | High | Bidders place bids on artworks, and each [E1]bid[/E1] belongs to one bidder and one [E2]artwork[/E2]. | Explicitly bounds A -> B to at most 1, but inverse B -> A (1 vs many) is unstated in the sentence. |
| `semantic_relation_v3` | `train` | `sem3_tr_08_rel_4` | `1:N` | **`UNKNOWN`** | High | When a [E1]trainee[/E1] finishes a workshop, the trainee earns one [E2]diploma[/E2] with a unique diploma code and award date. | 'When a trainee finishes a workshop, the trainee earns one diploma' describes one completion event, not a global 1:N constraint in this sentence alone. |
| `semantic_relation_v3` | `train` | `sem3_tr_09_rel_4` | `N:1` | **`UNKNOWN`** | High | Each [E1]task[/E1] has a summary, priority, severity, and status, and is opened by one [E2]engineer[/E2]. | Explicitly bounds A -> B to at most 1, but inverse B -> A (1 vs many) is unstated in the sentence. |
| `semantic_relation_v3` | `train` | `sem3_tr_09_rel_7` | `N:1` | **`UNKNOWN`** | High | Engineers and testers can post [E1]notes[/E1] on [E2]tasks[/E2]. | Bare plurals ('post notes on tasks') without quantifiers on either side. |
| `semantic_relation_v3` | `train` | `sem3_tr_10_rel_5` | `1:N` | **`UNKNOWN`** | High | A [E1]musician[/E1] can perform in many [E2]recitals[/E2]. | 'A musician can perform in many recitals' is one-sided (and in the full paragraph recitals also have many musicians, i.e., M:N). |
| `semantic_relation_v3` | `train` | `sem3_tr_10_rel_7` | `N:1` | **`UNKNOWN`** | High | Each musician records many auditions, and each [E1]audition[/E1] is for one [E2]piece[/E2]. | Explicitly bounds A -> B to at most 1, but inverse B -> A (1 vs many) is unstated in the sentence. |
| `semantic_relation_v2` | `validation` | `sem2_val_02_rel_2` | `N:1` | **`UNKNOWN`** | High | A corporate system must maintain [E1]budgets[/E1] for multiple [E2]franchises[/E2]. | 'maintain budgets for multiple franchises' omits whether each budget belongs to only one franchise. |
| `semantic_relation_v3` | `validation` | `sem3_val_02_rel_4` | `N:1` | **`UNKNOWN`** | High | Each [E1]nurse[/E1] works at one [E2]center[/E2]. | Explicitly bounds A -> B to at most 1, but inverse B -> A (1 vs many) is unstated in the sentence. |
| `semantic_relation_v3` | `validation` | `sem3_val_02_rel_6` | `N:1` | **`UNKNOWN`** | High | One drive can collect many [E1]bags[/E1], and one [E2]nurse[/E2] can label many bags. | 'one nurse can label many bags' omits whether each bag can be labeled by at most one nurse. |
| `semantic_relation_v1` | `test` | `sem_test_02_rel_2` | `N:1` | **`UNKNOWN`** | High | An enterprise portal maintains [E1]retainers[/E1] for multiple [E2]law firms[/E2]. | 'maintains retainers for multiple law firms' omits whether each retainer belongs to only one law firm. |
| `semantic_relation_v1` | `test` | `sem_test_04_rel_1` | `1:N` | **`UNKNOWN`** | High | An online [E1]aggregator[/E1] partners with multiple [E2]airlines[/E2]. | 'An online aggregator partners with multiple airlines' is one-sided; airlines may partner with multiple aggregators, so 1:N is unsupported. |
| `semantic_relation_v2` | `test` | `sem2_test_06_rel_5` | `N:1` | **`UNKNOWN`** | High | A biotech lab wants to build a sample management system where researchers book [E1]assays[/E1] with [E2]technicians[/E2] and receive lab alerts. | Bare plurals ('book assays with technicians') without quantifiers on either side. |
| `semantic_relation_v2` | `test` | `sem2_test_07_rel_2` | `N:1` | **`UNKNOWN`** | High | A web application must maintain [E1]ledgers[/E1] for multiple [E2]credit unions[/E2]. | 'maintain ledgers for multiple credit unions' omits whether each ledger belongs to only one credit union. |
| `semantic_relation_v3` | `test` | `sem3_test_09_rel_4` | `N:1` | **`UNKNOWN`** | High | Each [E1]anchor[/E1] works in one [E2]studio[/E2], and each anchor holds exactly one FCC license while each FCC license belongs to one anchor. | Explicitly bounds A -> B to at most 1, but inverse B -> A (1 vs many) is unstated in the sentence. |
| `semantic_relation_v3` | `test` | `sem3_test_10_rel_3` | `N:1` | **`UNKNOWN`** | High | Every [E1]match[/E1] is refereed by a single [E2]referee[/E2] and uses one arena. | Explicitly bounds A -> B to at most 1, but inverse B -> A (1 vs many) is unstated in the sentence. |
| `semantic_relation_v3` | `test` | `sem3_test_10_rel_4` | `N:1` | **`UNKNOWN`** | High | Every [E1]match[/E1] is refereed by a single referee and uses one [E2]arena[/E2]. | Explicitly bounds A -> B to at most 1, but inverse B -> A (1 vs many) is unstated in the sentence. |

### Category B — Ambiguous Examples Requiring Human Judgment (`54` Records)

> **Note on Policy Decision #1 (`46` one-sided `1:N` records below):** Every human-reviewed `1:N` example in `Batch 001` & `Batch 002` (`11/11`) explicitly specifies BOTH directions (e.g., *"A marina leases multiple boat slips; every boat slip belongs to one marina"*). The `46` records below state only `One/A/Each A <verb> many/multiple B` without bounding `B -> A`. Under strict Guidelines Rule 3 these should become `UNKNOWN` **or** be rewritten with an explicit second clause (`and each B belongs to one A`) if intended as `1:N` training examples.

| Dataset (Intro) | Split | Example ID | Existing Label | Proposed Action | Conf. | Original Marked Description | Explanation / Review Reason |
|---|---|---|---|---|---|---|---|
| `semantic_relation_v1` | `train` | `sem_log_02_rel_1` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | A [E1]shipping firm[/E1] operates multiple [E2]warehouses[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v1` | `train` | `sem_log_02_rel_4` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | Each courier belongs to one warehouse, and each [E1]shipment[/E1] carries multiple [E2]parcels[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v1` | `train` | `sem_fit_02_rel_1` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | A [E1]fitness network[/E1] owns multiple independent [E2]gyms[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v1` | `train` | `sem_ins_02_rel_2` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | A [E1]policyholder[/E1] can purchase multiple [E2]policies[/E2], and each policy covers one vehicle. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v1` | `train` | `sem_ret_02_rel_1` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | A [E1]retail group[/E1] operates multiple [E2]storefronts[/E2], where each storefront has a store code and zip code. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v1` | `train` | `sem_ret_02_rel_2` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | Each [E1]shopper[/E1] can own many [E2]shopping carts[/E2], while an invoice records one subtotal and tax amount. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v1` | `train` | `sem_res_02_rel_1` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | A [E1]hospitality brand[/E1] runs several [E2]resorts[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v1` | `train` | `sem_res_02_rel_2` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | A [E1]traveler[/E1] can book multiple [E2]reservations[/E2], and each reservation includes one suite and many amenities. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v1` | `train` | `sem_aca_02_rel_1` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | A [E1]consortium[/E1] accredits multiple independent [E2]academies[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v1` | `train` | `sem_aca_02_rel_2` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | A [E1]mentor[/E1] supervises many [E2]interns[/E2], and an intern attends many workshops while each workshop hosts many interns. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v1` | `train` | `sem_aca_02_rel_3` | `M:N` | M:N | High | A mentor supervises many interns, and an [E1]intern[/E1] attends many [E2]workshops[/E2] while each workshop hosts many interns. | 'an intern attends many workshops while each workshop hosts many interns' — valid M:N, though 'an intern' is singular generic. |
| `semantic_relation_v1` | `train` | `sem_flt_01_rel_1` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | A [E1]service network[/E1] coordinates multiple regional [E2]garages[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v1` | `train` | `sem_fin_01_rel_1` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | A [E1]regulator[/E1] audits multiple [E2]financial platforms[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v1` | `train` | `sem_fin_01_rel_3` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | Customers open mobile wallets, and each [E1]wallet[/E1] belongs to one customer while tracking multiple [E2]transactions[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v1` | `train` | `sem_re_01_rel_5` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | Each [E1]landlord[/E1] owns multiple [E2]apartments[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v2` | `train` | `sem2_tr_03_rel_2` | `NO_RELATION` | NO_RELATION | High | A shelter wants to develop a pet adoption portal where [E1]adopters[/E1] schedule visits with [E2]veterinarians[/E2] and receive reminders. | 'adopters schedule visits with veterinarians' — follows Hospital demo invariant (no direct patient-doctor FK when appointment mediates). |
| `semantic_relation_v2` | `train` | `sem2_tr_04_rel_4` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | A [E1]vendor[/E1] can supply multiple [E2]parts[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v2` | `train` | `sem2_tr_05_rel_3` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | Each [E1]school[/E1] employs multiple [E2]teachers[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v2` | `train` | `sem2_tr_07_rel_3` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | An [E1]organization[/E1] can invite multiple [E2]collaborators[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v2` | `train` | `sem2_tr_08_rel_3` | `NO_RELATION` | NO_RELATION | High | [E1]Attendees[/E1] can attend sessions with [E2]speakers[/E2] and receive alerts. | 'Attendees can attend sessions with speakers' — mediated by session. |
| `semantic_relation_v2` | `train` | `sem2_tr_10_rel_3` | `NO_RELATION` | NO_RELATION | High | An enterprise plans to launch a candidate tracking portal where [E1]applicants[/E1] browse openings, submit job applications, and book interviews with [E2]recruiters[/E2]. | 'applicants ... book interviews with recruiters' — mediated by interview. |
| `semantic_relation_v3` | `train` | `sem3_tr_02_rel_1` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | One [E1]kitchen[/E1] can have many [E2]cooks[/E2] and many stations. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `train` | `sem3_tr_02_rel_2` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | One [E1]kitchen[/E1] can have many cooks and many [E2]stations[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `train` | `sem3_tr_03_rel_1` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | One [E1]dispensary[/E1] can have many [E2]opticians[/E2] and many visitors. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `train` | `sem3_tr_03_rel_2` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | One [E1]dispensary[/E1] can have many opticians and many [E2]visitors[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `train` | `sem3_tr_03_rel_5` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | One [E1]exam[/E1] can require many [E2]lenses[/E2], and one optician can fit many lenses. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `train` | `sem3_tr_03_rel_7` | `NO_RELATION` | NO_RELATION or UNKNOWN | Medium | One [E1]exam[/E1] can require many lenses, and one [E2]optician[/E2] can fit many lenses. | 'One exam can require many lenses, and one optician can fit many lenses' — no direct exam-optician link stated, but shared lens context. |
| `semantic_relation_v3` | `train` | `sem3_tr_05_rel_1` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | A [E1]railway[/E1] operates a fleet of [E2]locomotives[/E2] and runs multiple trains every day. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `train` | `sem3_tr_05_rel_2` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | A [E1]railway[/E1] operates a fleet of locomotives and runs multiple [E2]trains[/E2] every day. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `train` | `sem3_tr_06_rel_2` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | Each [E1]album[/E1] belongs to one producer and can contain dozens of [E2]tracks[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `train` | `sem3_tr_06_rel_5` | `M:N` | M:N or UNKNOWN | Medium | [E1]Listeners[/E1] can follow many [E2]albums[/E2], and each album can be followed by many listeners. | Plural subject 'Listeners can follow many albums, and each album can be followed by many listeners' matches MRB001-02/10/18 (plural + explicit 'many'), but stricter reading prefers 'Each listener'. |
| `semantic_relation_v3` | `train` | `sem3_tr_07_rel_1` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | [E1]Dealers[/E1] represent multiple [E2]collectors[/E2] and list artworks for sale. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `train` | `sem3_tr_08_rel_2` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | Each [E1]workshop[/E1] is divided into multiple [E2]modules[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `train` | `sem3_tr_08_rel_3` | `M:N` | M:N or UNKNOWN | Medium | [E1]Trainees[/E1] enroll in multiple [E2]workshops[/E2], and each workshop can have many trainees. | Plural subject 'Trainees enroll in multiple workshops, and each workshop can have many trainees' matches MRB001-02/10/18, but stricter reading prefers 'Each trainee'. |
| `semantic_relation_v3` | `train` | `sem3_tr_09_rel_1` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | [E1]Teams[/E1] contain multiple [E2]milestones[/E2] and many tasks. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `train` | `sem3_tr_09_rel_2` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | [E1]Teams[/E1] contain multiple milestones and many [E2]tasks[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `train` | `sem3_tr_10_rel_1` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | A [E1]maestro[/E1] teaches many [E2]recitals[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `train` | `sem3_tr_10_rel_2` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | A [E1]recital[/E1] has many [E2]pieces[/E2] and many musicians. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `train` | `sem3_tr_10_rel_3` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | A [E1]recital[/E1] has many pieces and many [E2]musicians[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `train` | `sem3_tr_10_rel_6` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | Each [E1]musician[/E1] records many [E2]auditions[/E2], and each audition is for one piece. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `train` | `sem3_tr_11_rel_1` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | A [E1]distributor[/E1] runs multiple [E2]depots[/E2], each with a depot code and region. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `train` | `sem3_tr_12_rel_2` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | Each [E1]NFC card[/E1] records multiple [E2]tap events[/E2] with a timestamp and fare amount. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v1` | `validation` | `sem_val_03_rel_1` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | A [E1]manufacturer[/E1] operates several [E2]plants[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v2` | `validation` | `sem2_val_02_rel_3` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | A [E1]franchise[/E1] employs multiple [E2]cashiers[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `validation` | `sem3_val_02_rel_1` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | One [E1]center[/E1] can have many [E2]nurses[/E2] and many donors. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `validation` | `sem3_val_02_rel_2` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | One [E1]center[/E1] can have many nurses and many [E2]donors[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `validation` | `sem3_val_02_rel_5` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | One [E1]drive[/E1] can collect many [E2]bags[/E2], and one nurse can label many bags. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v1` | `test` | `sem_test_02_rel_3` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | Each [E1]law firm[/E1] employs many [E2]attorneys[/E2], and each attorney can handle multiple cases. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v1` | `test` | `sem_test_02_rel_4` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | Each law firm employs many attorneys, and each [E1]attorney[/E1] can handle multiple [E2]cases[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v2` | `test` | `sem2_test_06_rel_2` | `NO_RELATION` | NO_RELATION | High | A biotech lab wants to build a sample management system where [E1]researchers[/E1] book assays with [E2]technicians[/E2] and receive lab alerts. | 'researchers book assays with technicians' — mediated by assay. |
| `semantic_relation_v2` | `test` | `sem2_test_07_rel_3` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | A [E1]credit union[/E1] can serve multiple [E2]depositors[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v2` | `test` | `sem2_test_08_rel_1` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | An [E1]entertainment group[/E1] manages multiple independent [E2]cinemas[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `test` | `sem3_test_09_rel_1` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | One [E1]station[/E1] can have many [E2]anchors[/E2] and many studios. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |
| `semantic_relation_v3` | `test` | `sem3_test_09_rel_2` | `1:N` | UNKNOWN (strict) or rewrite to explicit 2-sided 1:N | Medium | One [E1]station[/E1] can have many anchors and many [E2]studios[/E2]. | Establishes A -> B = many, but does not explicitly state whether each B belongs to at most one A. |

### Category C — Labels Consistent With Existing Policy (`169` Records)

Breakdown by label: `{'NO_RELATION': 90, 'UNKNOWN': 57, 'M:N': 10, '1:1': 6, '1:N': 5, 'N:1': 1}` — all `NO_RELATION` meta/sibling/disjoint-VP hard negatives, all unquantified `UNKNOWN` action pairs, all `6` explicit bidirectional `1:1` pairs, all `5` explicit bidirectional `1:N` pairs (`sem3_tr_02_rel_4`, `sem3_tr_02_rel_5`, `sem3_tr_06_rel_4`, `sem3_val_01_rel_3`, `sem3_test_09_rel_6`), `1` explicit bidirectional `N:1` pair (`sem3_tr_12_rel_3`), and `10` explicit bidirectional `M:N` pairs.

<details>
<summary>Full list of all 169 Category C consistent record IDs</summary>

| Dataset (Intro) | Split | Example ID | Existing Label | Pair |
|---|---|---|---|---|
| `semantic_relation_v1` | `train` | `sem_log_01_rel_1` | `NO_RELATION` | `firm -> digital` |
| `semantic_relation_v1` | `train` | `sem_log_01_rel_2` | `NO_RELATION` | `firm -> shipments` |
| `semantic_relation_v1` | `train` | `sem_log_01_rel_3` | `NO_RELATION` | `portal -> couriers` |
| `semantic_relation_v1` | `train` | `sem_log_01_rel_4` | `UNKNOWN` | `dispatchers -> shipments` |
| `semantic_relation_v1` | `train` | `sem_log_01_rel_5` | `UNKNOWN` | `dispatchers -> invoices` |
| `semantic_relation_v1` | `train` | `sem_log_02_rel_3` | `NO_RELATION` | `courier -> parcels` |
| `semantic_relation_v1` | `train` | `sem_log_03_rel_1` | `M:N` | `warehouse -> products` |
| `semantic_relation_v1` | `train` | `sem_log_03_rel_2` | `UNKNOWN` | `dispatchers -> bookings` |
| `semantic_relation_v1` | `train` | `sem_fit_01_rel_1` | `NO_RELATION` | `gym -> mobile` |
| `semantic_relation_v1` | `train` | `sem_fit_01_rel_2` | `NO_RELATION` | `application -> trainers` |
| `semantic_relation_v1` | `train` | `sem_fit_01_rel_3` | `UNKNOWN` | `athletes -> sessions` |
| `semantic_relation_v1` | `train` | `sem_fit_01_rel_4` | `UNKNOWN` | `athletes -> payments` |
| `semantic_relation_v1` | `train` | `sem_fit_02_rel_2` | `M:N` | `member -> classes` |
| `semantic_relation_v1` | `train` | `sem_fit_03_rel_1` | `1:1` | `athlete -> locker` |
| `semantic_relation_v1` | `train` | `sem_fit_03_rel_2` | `NO_RELATION` | `software -> trainers` |
| `semantic_relation_v1` | `train` | `sem_fit_03_rel_3` | `UNKNOWN` | `trainers -> training_plans` |
| `semantic_relation_v1` | `train` | `sem_ins_01_rel_1` | `NO_RELATION` | `insurer -> website` |
| `semantic_relation_v1` | `train` | `sem_ins_01_rel_2` | `NO_RELATION` | `system -> adjusters` |
| `semantic_relation_v1` | `train` | `sem_ins_01_rel_3` | `UNKNOWN` | `policyholders -> claims` |
| `semantic_relation_v1` | `train` | `sem_ins_01_rel_4` | `UNKNOWN` | `policyholders -> payouts` |
| `semantic_relation_v1` | `train` | `sem_ins_02_rel_4` | `NO_RELATION` | `policyholder -> vehicle` |
| `semantic_relation_v1` | `train` | `sem_ret_01_rel_1` | `NO_RELATION` | `merchant -> virtual` |
| `semantic_relation_v1` | `train` | `sem_ret_01_rel_2` | `NO_RELATION` | `website -> vendors` |
| `semantic_relation_v1` | `train` | `sem_ret_01_rel_3` | `UNKNOWN` | `shoppers -> catalogs` |
| `semantic_relation_v1` | `train` | `sem_ret_01_rel_4` | `UNKNOWN` | `shoppers -> orders` |
| `semantic_relation_v1` | `train` | `sem_ret_01_rel_5` | `UNKNOWN` | `shoppers -> payments` |
| `semantic_relation_v1` | `train` | `sem_ret_02_rel_3` | `NO_RELATION` | `shopper -> invoice` |
| `semantic_relation_v1` | `train` | `sem_res_01_rel_1` | `NO_RELATION` | `hotelier -> online` |
| `semantic_relation_v1` | `train` | `sem_res_01_rel_2` | `NO_RELATION` | `portal -> hosts` |
| `semantic_relation_v1` | `train` | `sem_res_01_rel_3` | `UNKNOWN` | `travelers -> suites` |
| `semantic_relation_v1` | `train` | `sem_res_01_rel_4` | `UNKNOWN` | `travelers -> payments` |
| `semantic_relation_v1` | `train` | `sem_aca_01_rel_1` | `NO_RELATION` | `academy -> website` |
| `semantic_relation_v1` | `train` | `sem_aca_01_rel_2` | `NO_RELATION` | `software -> mentors` |
| `semantic_relation_v1` | `train` | `sem_aca_01_rel_3` | `UNKNOWN` | `learners -> lectures` |
| `semantic_relation_v1` | `train` | `sem_aca_01_rel_4` | `UNKNOWN` | `learners -> assignments` |
| `semantic_relation_v1` | `train` | `sem_aca_01_rel_5` | `UNKNOWN` | `mentors -> exams` |
| `semantic_relation_v1` | `train` | `sem_tkt_01_rel_1` | `NO_RELATION` | `promoter -> electronic` |
| `semantic_relation_v1` | `train` | `sem_tkt_01_rel_2` | `NO_RELATION` | `tool -> venues` |
| `semantic_relation_v1` | `train` | `sem_tkt_01_rel_3` | `UNKNOWN` | `attendees -> concerts` |
| `semantic_relation_v1` | `train` | `sem_tkt_01_rel_4` | `UNKNOWN` | `attendees -> tickets` |
| `semantic_relation_v1` | `train` | `sem_tkt_01_rel_5` | `UNKNOWN` | `venues -> seating_charts` |
| `semantic_relation_v1` | `train` | `sem_flt_01_rel_2` | `UNKNOWN` | `mechanics -> inspections` |
| `semantic_relation_v1` | `train` | `sem_flt_01_rel_3` | `UNKNOWN` | `mechanics -> invoices` |
| `semantic_relation_v1` | `train` | `sem_re_01_rel_1` | `NO_RELATION` | `brokerage -> portal` |
| `semantic_relation_v1` | `train` | `sem_re_01_rel_2` | `NO_RELATION` | `portal -> landlords` |
| `semantic_relation_v1` | `train` | `sem_re_01_rel_3` | `UNKNOWN` | `tenants -> viewings` |
| `semantic_relation_v1` | `train` | `sem_re_01_rel_4` | `UNKNOWN` | `tenants -> rental_requests` |
| `semantic_relation_v1` | `train` | `sem_med_01_rel_1` | `M:N` | `subscriber -> series` |
| `semantic_relation_v1` | `train` | `sem_med_01_rel_2` | `NO_RELATION` | `interface -> creators` |
| `semantic_relation_v1` | `train` | `sem_med_01_rel_3` | `UNKNOWN` | `creators -> episodes` |
| `semantic_relation_v1` | `train` | `sem_rst_01_rel_1` | `NO_RELATION` | `bistro -> cloud` |
| `semantic_relation_v1` | `train` | `sem_rst_01_rel_2` | `UNKNOWN` | `diners -> menus` |
| `semantic_relation_v1` | `train` | `sem_rst_01_rel_3` | `UNKNOWN` | `diners -> orders` |
| `semantic_relation_v1` | `train` | `sem_rst_01_rel_4` | `UNKNOWN` | `diners -> bills` |
| `semantic_relation_v1` | `train` | `sem_rst_01_rel_5` | `UNKNOWN` | `waitstaff -> receipts` |
| `semantic_relation_v2` | `train` | `sem2_tr_01_rel_1` | `NO_RELATION` | `firm -> platform` |
| `semantic_relation_v2` | `train` | `sem2_tr_01_rel_2` | `NO_RELATION` | `software -> staff` |
| `semantic_relation_v2` | `train` | `sem2_tr_01_rel_3` | `NO_RELATION` | `refund_requests -> expense_reports` |
| `semantic_relation_v2` | `train` | `sem2_tr_01_rel_4` | `NO_RELATION` | `expense_reports -> benefit_plans` |
| `semantic_relation_v2` | `train` | `sem2_tr_01_rel_5` | `NO_RELATION` | `refund_requests -> benefit_plans` |
| `semantic_relation_v2` | `train` | `sem2_tr_01_rel_6` | `UNKNOWN` | `staff -> refund_requests` |
| `semantic_relation_v2` | `train` | `sem2_tr_02_rel_1` | `NO_RELATION` | `agency -> system` |
| `semantic_relation_v2` | `train` | `sem2_tr_02_rel_2` | `NO_RELATION` | `support_tickets -> attachments` |
| `semantic_relation_v2` | `train` | `sem2_tr_02_rel_3` | `NO_RELATION` | `support_tickets -> callbacks` |
| `semantic_relation_v2` | `train` | `sem2_tr_02_rel_4` | `NO_RELATION` | `attachments -> callbacks` |
| `semantic_relation_v2` | `train` | `sem2_tr_02_rel_5` | `NO_RELATION` | `system -> agents` |
| `semantic_relation_v2` | `train` | `sem2_tr_02_rel_6` | `UNKNOWN` | `agents -> incidents` |
| `semantic_relation_v2` | `train` | `sem2_tr_03_rel_1` | `NO_RELATION` | `shelter -> portal` |
| `semantic_relation_v2` | `train` | `sem2_tr_03_rel_3` | `NO_RELATION` | `visits -> reminders` |
| `semantic_relation_v2` | `train` | `sem2_tr_03_rel_4` | `NO_RELATION` | `veterinarians -> reminders` |
| `semantic_relation_v2` | `train` | `sem2_tr_03_rel_5` | `UNKNOWN` | `adopters -> visits` |
| `semantic_relation_v2` | `train` | `sem2_tr_03_rel_7` | `UNKNOWN` | `adopters -> reminders` |
| `semantic_relation_v2` | `train` | `sem2_tr_04_rel_1` | `NO_RELATION` | `application -> contracts` |
| `semantic_relation_v2` | `train` | `sem2_tr_04_rel_2` | `NO_RELATION` | `application -> vendors` |
| `semantic_relation_v2` | `train` | `sem2_tr_05_rel_1` | `NO_RELATION` | `web_portal -> rosters` |
| `semantic_relation_v2` | `train` | `sem2_tr_06_rel_1` | `NO_RELATION` | `campus -> software` |
| `semantic_relation_v2` | `train` | `sem2_tr_06_rel_2` | `NO_RELATION` | `maintenance_requests -> study_rooms` |
| `semantic_relation_v2` | `train` | `sem2_tr_06_rel_3` | `NO_RELATION` | `maintenance_requests -> utility_fees` |
| `semantic_relation_v2` | `train` | `sem2_tr_06_rel_4` | `NO_RELATION` | `study_rooms -> utility_fees` |
| `semantic_relation_v2` | `train` | `sem2_tr_06_rel_5` | `NO_RELATION` | `software -> technicians` |
| `semantic_relation_v2` | `train` | `sem2_tr_06_rel_6` | `UNKNOWN` | `technicians -> service_orders` |
| `semantic_relation_v2` | `train` | `sem2_tr_07_rel_1` | `NO_RELATION` | `platform -> workspaces` |
| `semantic_relation_v2` | `train` | `sem2_tr_08_rel_1` | `NO_RELATION` | `talk_proposals -> hotel_rooms` |
| `semantic_relation_v2` | `train` | `sem2_tr_08_rel_2` | `NO_RELATION` | `talk_proposals -> badges` |
| `semantic_relation_v2` | `train` | `sem2_tr_08_rel_4` | `NO_RELATION` | `sessions -> alerts` |
| `semantic_relation_v2` | `train` | `sem2_tr_08_rel_5` | `NO_RELATION` | `speakers -> alerts` |
| `semantic_relation_v2` | `train` | `sem2_tr_08_rel_6` | `UNKNOWN` | `attendees -> sessions` |
| `semantic_relation_v2` | `train` | `sem2_tr_09_rel_1` | `NO_RELATION` | `charity -> application` |
| `semantic_relation_v2` | `train` | `sem2_tr_09_rel_2` | `NO_RELATION` | `campaigns -> pledge_forms` |
| `semantic_relation_v2` | `train` | `sem2_tr_09_rel_3` | `NO_RELATION` | `pledge_forms -> donations` |
| `semantic_relation_v2` | `train` | `sem2_tr_09_rel_4` | `NO_RELATION` | `application -> coordinators` |
| `semantic_relation_v2` | `train` | `sem2_tr_09_rel_5` | `UNKNOWN` | `coordinators -> campaign_listings` |
| `semantic_relation_v2` | `train` | `sem2_tr_10_rel_1` | `NO_RELATION` | `enterprise -> portal` |
| `semantic_relation_v2` | `train` | `sem2_tr_10_rel_2` | `NO_RELATION` | `openings -> job_applications` |
| `semantic_relation_v2` | `train` | `sem2_tr_10_rel_5` | `UNKNOWN` | `applicants -> job_applications` |
| `semantic_relation_v3` | `train` | `sem3_tr_01_rel_1` | `UNKNOWN` | `members -> threads` |
| `semantic_relation_v3` | `train` | `sem3_tr_01_rel_3` | `NO_RELATION` | `threads -> moderators` |
| `semantic_relation_v3` | `train` | `sem3_tr_01_rel_4` | `M:N` | `thread -> labels` |
| `semantic_relation_v3` | `train` | `sem3_tr_02_rel_3` | `NO_RELATION` | `cooks -> stations` |
| `semantic_relation_v3` | `train` | `sem3_tr_02_rel_4` | `1:N` | `station -> cooks` |
| `semantic_relation_v3` | `train` | `sem3_tr_02_rel_5` | `1:N` | `cook -> recipes` |
| `semantic_relation_v3` | `train` | `sem3_tr_02_rel_6` | `M:N` | `recipe -> spices` |
| `semantic_relation_v3` | `train` | `sem3_tr_03_rel_3` | `NO_RELATION` | `opticians -> visitors` |
| `semantic_relation_v3` | `train` | `sem3_tr_04_rel_1` | `1:1` | `tenant -> sla_policy` |
| `semantic_relation_v3` | `train` | `sem3_tr_04_rel_4` | `NO_RELATION` | `engineer -> api_key` |
| `semantic_relation_v3` | `train` | `sem3_tr_04_rel_5` | `1:1` | `engineer -> mfa_token` |
| `semantic_relation_v3` | `train` | `sem3_tr_05_rel_3` | `NO_RELATION` | `locomotives -> trains` |
| `semantic_relation_v3` | `train` | `sem3_tr_05_rel_6` | `NO_RELATION` | `locomotive -> depot` |
| `semantic_relation_v3` | `train` | `sem3_tr_06_rel_3` | `NO_RELATION` | `producer -> tracks` |
| `semantic_relation_v3` | `train` | `sem3_tr_06_rel_4` | `1:N` | `coach -> bootcamps` |
| `semantic_relation_v3` | `train` | `sem3_tr_07_rel_2` | `UNKNOWN` | `dealers -> artworks` |
| `semantic_relation_v3` | `train` | `sem3_tr_07_rel_3` | `NO_RELATION` | `collectors -> artworks` |
| `semantic_relation_v3` | `train` | `sem3_tr_07_rel_5` | `UNKNOWN` | `bidders -> bids` |
| `semantic_relation_v3` | `train` | `sem3_tr_08_rel_1` | `UNKNOWN` | `tutors -> workshops` |
| `semantic_relation_v3` | `train` | `sem3_tr_09_rel_3` | `NO_RELATION` | `milestones -> tasks` |
| `semantic_relation_v3` | `train` | `sem3_tr_09_rel_5` | `NO_RELATION` | `engineers -> testers` |
| `semantic_relation_v3` | `train` | `sem3_tr_09_rel_6` | `UNKNOWN` | `engineers -> notes` |
| `semantic_relation_v3` | `train` | `sem3_tr_10_rel_4` | `NO_RELATION` | `pieces -> musicians` |
| `semantic_relation_v3` | `train` | `sem3_tr_11_rel_2` | `M:N` | `good -> producers` |
| `semantic_relation_v3` | `train` | `sem3_tr_11_rel_3` | `M:N` | `depot -> goods` |
| `semantic_relation_v3` | `train` | `sem3_tr_12_rel_1` | `1:1` | `commuter -> nfc_card` |
| `semantic_relation_v3` | `train` | `sem3_tr_12_rel_3` | `N:1` | `bus -> operator` |
| `semantic_relation_v1` | `validation` | `sem_val_01_rel_1` | `NO_RELATION` | `dental_clinic -> digital` |
| `semantic_relation_v1` | `validation` | `sem_val_01_rel_2` | `NO_RELATION` | `system -> hygienists` |
| `semantic_relation_v1` | `validation` | `sem_val_01_rel_3` | `UNKNOWN` | `patients -> checkups` |
| `semantic_relation_v1` | `validation` | `sem_val_01_rel_4` | `UNKNOWN` | `patients -> payments` |
| `semantic_relation_v1` | `validation` | `sem_val_01_rel_5` | `UNKNOWN` | `hygienists -> treatment_rooms` |
| `semantic_relation_v1` | `validation` | `sem_val_02_rel_1` | `UNKNOWN` | `publishers -> manuscripts` |
| `semantic_relation_v1` | `validation` | `sem_val_02_rel_2` | `M:N` | `editor -> manuscripts` |
| `semantic_relation_v1` | `validation` | `sem_val_03_rel_2` | `NO_RELATION` | `platform -> daily_output` |
| `semantic_relation_v1` | `validation` | `sem_val_03_rel_3` | `UNKNOWN` | `supervisor -> work_orders` |
| `semantic_relation_v2` | `validation` | `sem2_val_01_rel_1` | `NO_RELATION` | `operator -> application` |
| `semantic_relation_v2` | `validation` | `sem2_val_01_rel_2` | `NO_RELATION` | `desks -> access_requests` |
| `semantic_relation_v2` | `validation` | `sem2_val_01_rel_3` | `NO_RELATION` | `access_requests -> invoices` |
| `semantic_relation_v2` | `validation` | `sem2_val_01_rel_4` | `UNKNOWN` | `members -> desks` |
| `semantic_relation_v2` | `validation` | `sem2_val_02_rel_1` | `NO_RELATION` | `corporate_system -> budgets` |
| `semantic_relation_v3` | `validation` | `sem3_val_01_rel_1` | `UNKNOWN` | `readers -> reviews` |
| `semantic_relation_v3` | `validation` | `sem3_val_01_rel_2` | `NO_RELATION` | `reviews -> circles` |
| `semantic_relation_v3` | `validation` | `sem3_val_01_rel_3` | `1:N` | `moderator -> circles` |
| `semantic_relation_v3` | `validation` | `sem3_val_02_rel_3` | `NO_RELATION` | `nurses -> donors` |
| `semantic_relation_v1` | `test` | `sem_test_01_rel_1` | `NO_RELATION` | `pharmacy -> online` |
| `semantic_relation_v1` | `test` | `sem_test_01_rel_2` | `NO_RELATION` | `application -> clinics` |
| `semantic_relation_v1` | `test` | `sem_test_01_rel_3` | `UNKNOWN` | `patients -> pharmacists` |
| `semantic_relation_v1` | `test` | `sem_test_01_rel_4` | `UNKNOWN` | `patients -> orders` |
| `semantic_relation_v1` | `test` | `sem_test_01_rel_5` | `UNKNOWN` | `clinics -> prescriptions` |
| `semantic_relation_v1` | `test` | `sem_test_02_rel_1` | `NO_RELATION` | `portal -> retainers` |
| `semantic_relation_v1` | `test` | `sem_test_03_rel_1` | `NO_RELATION` | `museum -> digital` |
| `semantic_relation_v1` | `test` | `sem_test_03_rel_2` | `UNKNOWN` | `visitors -> passes` |
| `semantic_relation_v1` | `test` | `sem_test_03_rel_3` | `UNKNOWN` | `visitors -> reviews` |
| `semantic_relation_v1` | `test` | `sem_test_03_rel_4` | `UNKNOWN` | `curators -> exhibitions` |
| `semantic_relation_v1` | `test` | `sem_test_03_rel_5` | `M:N` | `exhibition -> artifacts` |
| `semantic_relation_v1` | `test` | `sem_test_04_rel_2` | `1:1` | `passport -> traveler` |
| `semantic_relation_v2` | `test` | `sem2_test_05_rel_1` | `NO_RELATION` | `harbor_authority -> platform` |
| `semantic_relation_v2` | `test` | `sem2_test_05_rel_2` | `NO_RELATION` | `slips -> fuel_orders` |
| `semantic_relation_v2` | `test` | `sem2_test_05_rel_3` | `NO_RELATION` | `fuel_orders -> docking_fees` |
| `semantic_relation_v2` | `test` | `sem2_test_05_rel_4` | `NO_RELATION` | `platform -> inspectors` |
| `semantic_relation_v2` | `test` | `sem2_test_05_rel_5` | `UNKNOWN` | `inspectors -> safety_reports` |
| `semantic_relation_v2` | `test` | `sem2_test_06_rel_1` | `NO_RELATION` | `biotech_lab -> system` |
| `semantic_relation_v2` | `test` | `sem2_test_06_rel_3` | `NO_RELATION` | `assays -> lab_alerts` |
| `semantic_relation_v2` | `test` | `sem2_test_06_rel_4` | `NO_RELATION` | `technicians -> lab_alerts` |
| `semantic_relation_v2` | `test` | `sem2_test_06_rel_6` | `UNKNOWN` | `researchers -> assays` |
| `semantic_relation_v2` | `test` | `sem2_test_07_rel_1` | `NO_RELATION` | `web_application -> ledgers` |
| `semantic_relation_v2` | `test` | `sem2_test_08_rel_2` | `M:N` | `film -> cinemas` |
| `semantic_relation_v3` | `test` | `sem3_test_09_rel_3` | `NO_RELATION` | `anchors -> studios` |
| `semantic_relation_v3` | `test` | `sem3_test_09_rel_5` | `1:1` | `anchor -> fcc_license` |
| `semantic_relation_v3` | `test` | `sem3_test_09_rel_6` | `1:N` | `anchor -> broadcasts` |
| `semantic_relation_v3` | `test` | `sem3_test_10_rel_1` | `UNKNOWN` | `players -> guilds` |
| `semantic_relation_v3` | `test` | `sem3_test_10_rel_2` | `NO_RELATION` | `guilds -> tournaments` |
| `semantic_relation_v3` | `test` | `sem3_test_10_rel_5` | `NO_RELATION` | `referee -> arena` |

</details>

---

## 3. NER Annotation Quality Report (`semantic_ner_v3`, 59 Pending Docs)

Audit of all `59` `candidate_pending_human_review` NER documents (`42` train, `7` validation, `10` test) across multi-word entities, attributes, contextual actors, application names, nominalized actions, and attribute-vs-entity boundaries:

| Severity | Doc ID(s) | Issue Category | Observed Annotation Defect | Recommended Correction |
|---|---|---|---|---|
| **High (Bug)** | `sem3_tr_09` (`v3`, train) | Span offset mismatch / Software modifier leak | `'task'` inside *"wants an internal **task** tracker"* is tagged `ENTITY` (occ #1), while *"Each **task** has a summary..."* in sentence 3 is tagged `O`! | Fix span tuple to `('task', 'ENTITY', 2)` so `'task tracker'` is `O` and `'Each task'` is `ENTITY`. |
| **Medium** | `sem_fit_03`, `sem_med_01`, `sem_val_03` (`v1`, train/val) | Orphan `ATTR` without owning entity | Attributes (`workout duration`, `calorie target`, `video resolution`, `bitrate`, `daily output`) appear only as objects of `software dashboard shows` / `app interface displays` / `engineering platform shows` with no owning domain entity in the sentence. | Either attach an explicit domain entity in the sentence (e.g., *"each workout records workout duration"*) or review whether unowned display metrics should be `O`. |
| **Medium** | `sem_fin_01` (`v1`, train) | Multi-word entity modifier inconsistency | Tagged `'financial platforms'` (`ADJ+NOUN`), while all other docs exclude leading adjectives (`independent gyms`→`gyms`, `licensed insurers`→`insurers`, `regional garages`→`garages`, `online aggregator`→`aggregator`). | Decide consistent boundary rule: recommend tagging bare head `'platforms'` (or clearly defining when domain-defining adjectives stay inside entity spans). |
| **Medium** | `sem2_tr_09` (`v2`, train) | Compound listing alias | Tags both `'campaigns'` and `'campaign listings'` as `ENTITY` in the same doc, while `semantic_refiner` collapses `*_listings` onto the base entity (`book listings`→`book`). | Confirm whether `campaign listings` should remain `ENTITY` (teaching NER to extract it so refiner can alias it) or tag only `'campaign'`. |
| **Low (Review)** | `sem_log_01`, `sem_fit_01`, `sem_ins_01`, `sem_ret_01`, `sem_res_01` (`v1`, train) | Omitted potential attributes/entities | `'delivery status'`, `'class schedules'`, `'case notes'`, `'product pricing'`, `'availability'` are left `O`, whereas `'seating charts'` (`sem_tkt_01`) and `'benefit plans'` (`sem2_tr_01`) are tagged `ENTITY`. | Human-review boundary between untagged action prose vs. domain `ENTITY`/`ATTR` spans. |
| **Low (Coverage)** | All 59 docs | Legitimate `Company` / `Bookstore` / `Platform` coverage | Only 1 doc (`sem_fin_01`) teaches `platform` as a genuine entity; `company`/`bookstore` are intentionally excluded to avoid leaking Tests C & D, represented via analogs (`vendor`, `organization`, `credit union`, `storefront`, `cinema`). | Acceptable for zero-leakage; optionally add 1–2 human-reviewed non-overlapping docs where `system`/`application` is a genuine managed IT asset. |
| **Low (Review)** | `sem_flt_01`, `sem_re_01`, `sem2_tr_02/03/10`, `sem3_tr_04/12` | Nominalized actions as `ENTITY` | `inspections`, `viewings`, `callbacks`, `visits`, `interviews`, `deployment`, `tap events` are tagged `ENTITY`. | Consistent with ER modeling (stored event records), confirm approval in review. |

---

## 4. Dataset Duplication, Template Similarity & Leakage Report

### 4.1 Exact Overlap & Domain Leakage Across Generations
| Dataset | Exact Cross-Split Duplicates | Train ∩ Test Domains | Train-vs-Test Pairs (`Jaccard >= 0.50`) | Max Train-vs-Test Jaccard | Within-Train Near-Dups (diff `doc_id`, `J >= 0.70`) |
|---|---:|---|---:|---:|---:|
| `semantic_ner_v1` / `v2` / `v3` | `0` | `[]` (none) | `0` | `0.365` | `0` |
| `semantic_relation_v1` | `0` | `['legal']` | `4` | `0.556` | `2` (intentional `Batch 002` contrasts) |
| `semantic_relation_v2` | `0` | `['legal']` | `12` | `0.556` | `2` (intentional `Batch 002` contrasts) |
| `semantic_relation_v3` | `0` | `['legal']` | **`42`** | **`0.643`** | **`3`** (`2` `Batch 002` contrasts + `1` true duplicate) |

### 4.2 Detailed Breakdown of Flagged Leakage & Duplicate Clusters (Category D)

| Cluster | Jaccard | Test / Pair A | Train / Pair B | Diagnosis | Recommended Action |
|---|---:|---|---|---|---|
| **1. Legal domain leak** | `0.556` | `sem_test_02` (*"Each law firm employs many attorneys, and each attorney can handle multiple cases."*) | `rel_exp_037` (legacy `v2` train: *"A law firm employs many attorneys, and each attorney practices at one law firm."*) | **Direct domain + entity + verb leakage** across train and test. | **Rewrite or exclude `sem_test_02`** from test using a non-overlapping domain & structure. |
| **2. Commuter card dup** | `0.714` | `sem3_tr_12_rel_1` (*"Each commuter holds exactly one NFC card, and each NFC card belongs to one commuter."*) | `rel_exp_063` (legacy `v2` train: *"Every commuter holds one transit card, and each transit card belongs to one commuter."*) | **Unintentional within-train duplicate** (`commuter` + `card`, `1:1`). | **Remove or rewrite** `sem3_tr_12` to a distinct domain/entity pair. |
| **3. 1:1 template clone** | `0.643` | `sem_test_04_rel_2` (*"Each passport belongs to exactly one traveler, and each traveler holds one passport."*) | `sem3_tr_12_rel_1` (`0.643`), `sem3_tr_04_rel_1` (`0.533`), `rel_exp_063` (`0.533`), `sem_fit_03_rel_1` (`0.500`) | **Template memorization** (`Each X holds/belongs to exactly one Y...`) inflates test score. | **Rewrite `sem_test_04_rel_2`** with varied 1:1 phrasing (e.g., active/subordinate/unique constraint). |
| **4. Coordinated-object template** | `0.538` | `sem3_test_09` (*"One station can have many anchors and many studios."*) | `sem3_tr_02` (*"One kitchen can have many cooks and many stations."*), `sem3_tr_03` (*"One dispensary can have many opticians and many visitors."*) | Exact slot-filled template across train and test (multiplies across 3 pairs/sentence). | **Rewrite `sem3_test_09`** into varied syntax so test does not reuse the exact training frame. |
| **5. Permission template** | `0.533` | `sem_test_01_rel_5` (*"The application should also allow clinics to verify prescriptions."*) | `sem2_tr_09_rel_5` (*"The application should also allow coordinators to manage campaign listings."*) | Identical boilerplate prefix across train and test. | **Rewrite `sem_test_01`** with distinct phrasing (*"Clinics can verify prescriptions online..."*). |
| **6. App-maintains template** | `0.533` | `sem2_test_07` (*"A web application must maintain ledgers for multiple credit unions."*) | `sem2_tr_05` (*"A web portal must maintain rosters for multiple schools."*) | Exact slot-filled template across train and test. | **Rewrite `sem2_test_07`** (and fix `N:1` → `UNKNOWN` per Category A2). |
| **7. Single-agent VP template** | `0.526` | `sem3_test_10` (*"Every match is refereed by a single referee and uses one arena."*) | `sem3_tr_04` (*"Every deployment is triggered by a single engineer and uses one API key."*) | Exact slot-filled template across train and test. | **Rewrite `sem3_test_10`** with distinct syntax (and fix `N:1` → `UNKNOWN` per Category A1). |
| **8. Batch 002 contrasts (KEEP)** | `0.786` / `0.812` | `MRB002-01` / `MRB002-15` (`UNKNOWN`) | `MRB002-02` / `MRB002-16` (`M:N`) | **Intentional human-reviewed minimal pairs** inside train. | **Keep untouched** — essential for teaching bare-plural vs. quantified contrast. |

---

## 5. Decisions Requiring User Approval

Before any labels are modified or any new training run is considered, please approve or adjudicate these **6 concrete decisions**:

1. **Policy Decision #1 — One-sided `A -> many B` (`46` Category B records):** Should one-sided statements like *"A shipping firm operates multiple warehouses"* or *"One clinic can have many pharmacists"* be **(a) strictly relabeled `UNKNOWN`** (matching `Batch 001/002` Guidelines Rule 3), **(b) rewritten with an explicit second clause** (`"...and each warehouse belongs to one shipping firm"`) when meant to teach `1:N`, or **(c) treated as `1:N` by exception** (note: option `(c)` conflicts with `docs/manual_review_guidelines.md` and requires updating the guidelines)? *(Recommended: `(b)` rewrite genuinely 1:N training examples to be explicitly two-sided, and `(a)` relabel truly unbounded ones like `broker->insurers` / `aggregator->airlines` as `UNKNOWN`.)*
2. **Policy Decision #2 — Approve all `38` Category A corrections (`19` one-sided `Each/Every A -> one B` `N:1 → UNKNOWN` + `19` bare-plural/unbounded `N:1`/`1:N` → `UNKNOWN`):** Restores 100% alignment with `MRB001-17`, `MRB002-03`, `MRB002-21`, and `Batch 001/002`.
3. **Policy Decision #3 — Approve `sem3_tr_09` NER span bug fix** (`'task'` inside `'task tracker'` → `O`, `'Each task'` → `ENTITY`) and decide on the `3` orphan software-displayed `ATTR` docs (`sem_fit_03`, `sem_med_01`, `sem_val_03`) + `'financial platforms'` modifier boundary (`sem_fin_01`).
4. **Policy Decision #4 — Approve leakage/duplication cleanup (Category D):** Exclude/rewrite `sem_test_02` (legal domain leak), remove/rewrite duplicate `sem3_tr_12_rel_1`, and paraphrase the `5` slot-filled test templates (`sem_test_01`, `sem_test_04`, `sem2_test_07`, `sem3_test_09`, `sem3_test_10`) so held-out test Jaccard stays `< 0.50`.
5. **Policy Decision #5 — Plural-subject + explicit-quantifier `M:N` (`sem3_tr_06_rel_5`, `sem3_tr_08_rel_3`):** Confirm whether plural subjects with explicit object quantifiers (*"Listeners can follow many albums, and each album can be followed by many listeners"*) remain `M:N` (consistent with `MRB001-02`/`10`/`18`) or should be tightened to *"Each listener..."*.
6. **Policy Decision #6 — Human review format:** Confirm whether you want these `38` Category A + `54` Category B records exported into a fresh human-review CSV worksheet (like `manual_review_batch_003.csv`) for your sign-off before building any cleaned training dataset.
