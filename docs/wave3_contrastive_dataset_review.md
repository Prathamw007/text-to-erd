# Wave 3 — Model 2 Contrastive Dataset Proposal & Audit Review

This report presents **14 minimal-contrast `UNKNOWN` vs `M:N` pairs (`28` examples)** designed to close the primary Model 2 weakness identified in Wave 2: distinguishing one-sided or bare-plural multiplicity (`UNKNOWN`) from explicitly established two-sided multiplicity (`M:N`).

**Status:** Proposal & audit only. No existing or curated datasets have been modified, no training has started, and no checkpoints/ONNX artifacts have been touched. Waiting for human approval before creating the Wave 3 training copy.

---

## 1. Motivation & Target Gap

- In `data/processed/semantic_relation_v3_curated/train.jsonl` (`655` pairs), `M:N` has `51` examples and `UNKNOWN` has `158` examples, **but only `3–4` examples** (`MRB002-01`, `MRB002-15`, `MRB002-28`, `rel_exp_007_s2`) directly contrast a one-sided/bare-plural clause paired with an explicit reverse-many clause (`UNKNOWN`) against two-sided `M:N`.
- Consequently, `M2-B1` (our best Wave 2 checkpoint) still produced `6` false `M:N` errors on `Batch 001` (`MRB001-04, 07, 23, 25, 28, 30`), all sharing that boundary.
- All 14 proposed pairs use **14 brand-new domains/scenario families** and **8+ distinct syntactic structures** (active/passive, semicolons, reversed clause order, indefinite singulars, relative clauses, subordinate `whereas`, and clause-2 marker placement for Strategy E order-invariance). None copy or paraphrase any `Batch 001` sentence.

---

## 2. All 14 Proposed Minimal-Contrast Pairs (`28` Examples)

Every pair strictly follows [manual_review_guidelines.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/manual_review_guidelines.md). Entity ordering (`E1 → E2`) matches left-to-right marker order in every example.

| Family ID | Domain & Split Role | Syntactic Pattern | Example ID | Label | Exact Marked Text (`[E1]` / `[E2]`) | Linguistic Evidence |
|---|---|---|---|---|---|---|
| **`W3-FAM-01`** | `marine_ecology` *(Train)* | Bare plural active + passive reciprocal | `W3C-01-UNK` | **`UNKNOWN`** | `[E1]Biologists[/E1] monitor [E2]reef zones[/E2], and each reef zone can be surveyed by several biologists.` | Clause 2 bounds `reef_zone → many biologists`, but bare plural clause 1 omits whether one biologist monitors multiple reef zones. |
| | | | `W3C-01-MN` | **`M:N`** | `Each [E1]biologist[/E1] monitors multiple [E2]reef zones[/E2], and each reef zone can be surveyed by several biologists.` | Explicit per-instance multiplicity in both directions (`each biologist → multiple`, `each reef zone → several`). |
| **`W3-FAM-02`** | `forestry_conservation` *(Train)* | Semicolon active + active reciprocal | `W3C-02-UNK` | **`UNKNOWN`** | `[E1]Rangers[/E1] patrol [E2]trail corridors[/E2]; every trail corridor welcomes multiple rangers throughout the season.` | Clause 2 gives `corridor → multiple rangers`; bare plural clause 1 omits `ranger → corridors`. |
| | | | `W3C-02-MN` | **`M:N`** | `Every [E1]ranger[/E1] patrols several [E2]trail corridors[/E2]; every trail corridor welcomes multiple rangers throughout the season.` | Explicit per-instance multiplicity in both semicolon-separated active clauses. |
| **`W3-FAM-03`** | `seismology` *(Train)* | Reversed order: explicit `E1→many E2` first + bare plural second | `W3C-03-UNK` | **`UNKNOWN`** | `Each [E1]fault segment[/E1] sends tremors to numerous [E2]seismic stations[/E2], while seismic stations record fault segments after quakes.` | Clause 1 gives `fault_segment → numerous stations`; bare plural clause 2 omits `station → fault_segments`. |
| | | | `W3C-03-MN` | **`M:N`** | `Each [E1]fault segment[/E1] sends tremors to numerous [E2]seismic stations[/E2], while a seismic station can record multiple fault segments after quakes.` | Both directions explicitly quantified (`each fault segment → numerous`, `a seismic station → multiple`). |
| **`W3-FAM-04`** | `investigative_journalism` *(Train)* | Passive bare plural first + explicit active second | `W3C-04-UNK` | **`UNKNOWN`** | `[E1]Dossiers[/E1] are annotated by [E2]reporters[/E2], and every reporter can contribute to multiple dossiers.` | Clause 2 gives `reporter → multiple dossiers`; passive bare plural clause 1 omits `dossier → reporters`. |
| | | | `W3C-04-MN` | **`M:N`** | `A single [E1]dossier[/E1] can be annotated by several [E2]reporters[/E2], and every reporter can contribute to multiple dossiers.` | Explicit multiplicity in both passive first clause (`several`) and active second clause (`multiple`). |
| **`W3-FAM-05`** | `bridge_inspection` *(Train)* | Indefinite singular (`An A ... a B`) + explicit reciprocal | `W3C-05-UNK` | **`UNKNOWN`** | `An [E1]inspector[/E1] certifies a [E2]viaduct[/E2], and each viaduct can be certified by more than one inspector.` | Clause 2 gives `viaduct → >1 inspector`; indefinite articles in clause 1 describe an instance, not `inspector → many viaducts` (Guideline #2). |
| | | | `W3C-05-MN` | **`M:N`** | `An [E1]inspector[/E1] can certify multiple [E2]viaducts[/E2], and each viaduct can be certified by more than one inspector.` | Both directions explicitly quantified (`multiple viaducts`, `more than one inspector`). |
| **`W3-FAM-06`** | `seed_breeding` *(Train)* | Relative clause (`that ...`) one-sided vs two-sided | `W3C-06-UNK` | **`UNKNOWN`** | `[E1]Agronomists[/E1] evaluate [E2]cultivars[/E2] that are tested by several agronomists across regional plots.` | Relative clause gives `cultivar → several agronomists`; bare plural main clause omits `agronomist → cultivars`. |
| | | | `W3C-06-MN` | **`M:N`** | `Each [E1]agronomist[/E1] evaluates multiple [E2]cultivars[/E2] that can each be tested by several agronomists across regional plots.` | Main clause gives `each agronomist → multiple` AND relative clause gives `each cultivar → several`. |
| **`W3-FAM-07`** | `geothermal_power` *(Train)* | One-sided `Each A ... multiple B` + context clause vs M:N | `W3C-07-UNK` | **`UNKNOWN`** | `Each [E1]substation[/E1] balances multiple [E2]feeder lines[/E2] whenever peak winter load spikes.` | States `substation → multiple feeder lines` only; omits whether a feeder line connects to one or multiple substations. |
| | | | `W3C-07-MN` | **`M:N`** | `Each [E1]substation[/E1] balances multiple [E2]feeder lines[/E2], and any feeder line can draw power from several substations during peak load.` | Both directions explicitly established (`multiple feeder lines`, `several substations`). |
| **`W3-FAM-08`** | `archaeological_digs` *(Train)* | Subordinate `whereas` + **clause-2 marker placement** | `W3C-08-UNK` | **`UNKNOWN`** | `Conservators restore artifact batches, whereas each [E1]artifact batch[/E1] can be handled by multiple [E2]conservators[/E2].` | Clause 2 (marked) gives `batch → multiple conservators`; bare plural clause 1 leaves `conservator → batch` unquantified. |
| | | | `W3C-08-MN` | **`M:N`** | `A conservator can restore several artifact batches, whereas each [E1]artifact batch[/E1] can be handled by multiple [E2]conservators[/E2].` | Both clauses quantified (`several`, `multiple`), with markers in clause 2 to teach Strategy E clause-2 order-invariance. |
| **`W3-FAM-09`** | `genomics_biobank` *(Train)* | Bare plural active + modal `may` + `various` reciprocal | `W3C-09-UNK` | **`UNKNOWN`** | `[E1]Geneticists[/E1] analyze [E2]cohorts[/E2], and a cohort may include findings from various geneticists.` | Clause 2 gives `cohort → various geneticists`; bare plural clause 1 omits `geneticist → cohorts`. |
| | | | `W3C-09-MN` | **`M:N`** | `A [E1]geneticist[/E1] may analyze several [E2]cohorts[/E2], and a cohort may include findings from various geneticists.` | Per-instance subjects + explicit plural quantifiers (`several`, `various`) on both sides. |
| **`W3-FAM-10`** | `firmware_security` *(Train)* | Semicolon passive-first + bare plural second | `W3C-10-UNK` | **`UNKNOWN`** | `Every [E1]firmware build[/E1] can be signed by multiple [E2]auditors[/E2]; auditors inspect firmware builds before release.` | Clause 1 gives `build → multiple auditors`; bare plural clause 2 omits `auditor → builds`. |
| | | | `W3C-10-MN` | **`M:N`** | `Every [E1]firmware build[/E1] can be signed by multiple [E2]auditors[/E2]; an individual auditor can inspect many firmware builds before release.` | Both sides explicitly quantified (`multiple auditors`, `many firmware builds`). |
| **`W3-FAM-11`** | `wildfire_dispatch` *(Train)* | Prepositional verb (`deploy to`) + passive reciprocal | `W3C-11-UNK` | **`UNKNOWN`** | `[E1]Fire crews[/E1] deploy to [E2]containment sectors[/E2], and each containment sector can be staffed by multiple fire crews.` | Clause 2 gives `sector → multiple crews`; bare plural clause 1 omits `crew → sectors`. |
| | | | `W3C-11-MN` | **`M:N`** | `One [E1]fire crew[/E1] can deploy to several [E2]containment sectors[/E2], and each containment sector can be staffed by multiple fire crews.` | Both sides explicitly quantified (`one fire crew → several`, `each sector → multiple`). |
| **`W3-FAM-12`** | `coastal_hydrography` *(Train)* | Explicit first + indefinite singular second | `W3C-12-UNK` | **`UNKNOWN`** | `Each [E1]survey vessel[/E1] calibrates multiple [E2]buoy stations[/E2], and a buoy station transmits readings to a survey vessel.` | Clause 1 gives `vessel → multiple buoys`; clause 2 uses indefinite `'a survey vessel'`, leaving `buoy → vessel` unbounded (Guideline #2/#3). |
| | | | `W3C-12-MN` | **`M:N`** | `Each [E1]survey vessel[/E1] calibrates multiple [E2]buoy stations[/E2], and a buoy station can transmit readings to multiple survey vessels.` | Both directions explicitly quantified (`multiple buoy stations`, `multiple survey vessels`). |
| **`W3-FAM-13`** | `chamber_music` *(Val Probe)* | Bare plural active + active `features several` | `W3C-13-UNK` | **`UNKNOWN`** | `[E1]Cellists[/E1] rehearse with [E2]ensembles[/E2], and every ensemble features several cellists during the winter festival.` | Clause 2 gives `ensemble → several cellists`; bare plural clause 1 omits `cellist → ensembles`. |
| | | | `W3C-13-MN` | **`M:N`** | `A [E1]cellist[/E1] can rehearse with multiple [E2]ensembles[/E2], and every ensemble features several cellists during the winter festival.` | Both directions explicitly quantified (`multiple ensembles`, `several cellists`). |
| **`W3-FAM-14`** | `customs_brokerage` *(Val Probe)* | Bare plural first + **clause-2 markers** passive | `W3C-14-UNK` | **`UNKNOWN`** | `Customs agents consult tariff schedules, and every [E1]tariff schedule[/E1] can be referenced by numerous [E2]customs agents[/E2].` | Clause 2 (marked) gives `schedule → numerous agents`; bare plural clause 1 omits `agent → schedules`. |
| | | | `W3C-14-MN` | **`M:N`** | `Each customs agent consults multiple tariff schedules, and every [E1]tariff schedule[/E1] can be referenced by numerous [E2]customs agents[/E2].` | Both directions explicitly quantified (`multiple`, `numerous`) with clause-2 marker placement. |

---

## 3. Automated Dataset & Leakage Audit Results

All `28` proposed examples (`14` pairs) were audited programmatically against every existing corpus and the production DistilBERT relation tokenizer (`models/relation_distilbert_v2/best_model`):

| Audit Check | Result | Details |
|---|---|---|
| **Guideline compliance (`docs/manual_review_guidelines.md`)** | **PASS (28/28)** | Every `UNKNOWN` lacks per-instance multiplicity in exactly one direction; every `M:N` explicitly quantifies both directions. |
| **Marker order & tokenization (`[E1]/[/E1]/[E2]/[/E2]`)** | **PASS (28/28)** | All 28 have valid left-to-right non-nested markers, all 4 special marker token IDs verified in `input_ids`, max length `< 128`. |
| **External overlap vs ALL existing datasets & Batch 001/002** | **PASS (0 hits ≥ 0.35)** | Checked against `curated_{train,val,test}`, `v2_{train,test}`, `Batch 001`, `Batch 002`: **max content-token Jaccard = `0.1818`**. Zero copied/paraphrased Batch 001 examples. |
| **Cross-family internal diversity (anti-template-cloning)** | **PASS (0 hits ≥ 0.35)** | **Max cross-family content-token Jaccard = `0.1176`**. Each family has distinct entities, verbs, and structure. |
| **Scenario-family train/val separation** | **PASS** | `W3-FAM-01`..`W3-FAM-12` (`24` examples) → new Wave 3 training copy; `W3-FAM-13`..`W3-FAM-14` (`4` examples) → separate unseen `contrastive_val_probe.jsonl`. Existing `curated/validation.jsonl` (`98` pairs) stays **100% untouched** for exact apples-to-apples comparison against `M2-B1`. |

---

## 4. Training Class Distribution Before & After Proposed Additions

Recommended split: **`12` families (`24` examples: `12 UNKNOWN` + `12 M:N`) added to a new Wave 3 training copy** (`2` families held out as an unseen contrastive validation probe).

| Class | Curated Train Before (`n=655`) | After +12 Pairs (`n=679`, Recommended) | After +14 Pairs (`n=683`, Alt) | Share Change (+12 Pairs) |
|---|---:|---:|---:|---:|
| `NO_RELATION` | 190 (`29.0%`) | 190 (`28.0%`) | 190 (`27.8%`) | `-1.0%` |
| `UNKNOWN` | 158 (`24.1%`) | 170 (`25.0%`) | 172 (`25.2%`) | `+0.9%` |
| `1:N` | 114 (`17.4%`) | 114 (`16.8%`) | 114 (`16.7%`) | `-0.6%` |
| `N:1` | 114 (`17.4%`) | 114 (`16.8%`) | 114 (`16.7%`) | `-0.6%` |
| `M:N` | 51 (`7.8%`) | 63 (`9.3%`) | 65 (`9.5%`) | `+1.5%` |
| `1:1` | 28 (`4.3%`) | 28 (`4.1%`) | 28 (`4.1%`) | `-0.2%` |
| **Total** | **655** | **679 (`+3.7%`)** | **683 (`+4.3%`)** | **Balanced — no excessive weighting** |

- **Weighting risk assessment:** Adding `24` examples (`3.5%` of the new training set) with identical `M2-B1` config (`batch002_weight=1.0`, sqrt-balanced class weights) does **not** over-weight this pattern: `UNKNOWN` share moves only `+0.9%` and `M:N` share improves slightly from `7.8% → 9.3%`.

---

## 5. Expected Training Impact & Next Steps (Awaiting Approval)

- **Expected gains:**
  - Directly teach DistilBERT to check *both* clauses for per-instance quantifiers before predicting `M:N`, targeting a substantial drop in `Batch 001` false `M:N` (`6 → ≤ 2`) and higher `Batch 001` `UNKNOWN` F1 (`0.556 → ≥ 0.70`).
  - Clause-2 marker pairs (`W3-FAM-08`, `W3-FAM-14`) reinforce Strategy E's second-clause evaluation so explicitly two-sided `M:N` (`Airline`, `Library`, `University`, `Inventory`, `E-Commerce`) stays rock-solid.
- **Potential risks:** Slight sensitivity on bare-plural `M:N` sentences from legacy `v2/test` (monitored explicitly on `v2/test` `M:N` recall and all 8 E2E scenarios).
- **Awaiting Your Approval:** Please confirm whether you approve:
  1. All **14 pairs** (`W3-FAM-01`..`W3-FAM-14`), or any edits/exclusions, and
  2. Our recommended split (**`12` families in Wave 3 training copy + `2` families in unseen `contrastive_val_probe.jsonl`**, keeping `semantic_relation_v3_curated/` untouched), before we proceed to **Step Four (training `models/exp_relation_wave3_contrastive_v1/` and evaluating against `M2-B1`)**.
