# Wave 3 — Semantic Consistency Audit & Revised Contrastive Dataset Proposal (v2)

This report audits all **14 proposed Wave 3 minimal-contrast pairs (`28` examples)** from [wave3_contrastive_dataset_review.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/wave3_contrastive_dataset_review.md) for **single-relationship semantic consistency**.

- **Finding:** **13 of 14 original pairs** used different predicates across the two clauses (e.g., `monitor` vs `survey`, `patrol` vs `welcome`, `signed` vs `inspect`, `calibrates` vs `transmits readings`), which risked introducing relationship-identity ambiguity. Only `W3-FAM-05` (`certify / certified by`) was already predicate-matched.
- **Correction:** All 13 mismatched pairs have been rewritten so **both clauses express the exact same underlying active/passive predicate**, while preserving all 14 domains, 8+ syntactic structures, marker validity (`28/28 PASS`), zero external leakage (max Jaccard `0.2000` vs all existing datasets + Batch 001/002), and zero internal template cloning (max cross-family Jaccard `0.1333`).
- **Status:** Review only. No datasets modified; no training started. Waiting for your approval.

---

## 1. Per-Pair Semantic Consistency Audit (All 14 Pairs)

### `W3-FAM-01` (`marine_ecology`, Split: Train) — Aligned Predicate: `monitor / monitored by`
- **Original (`UNK` / `M:N`):**
  - `UNK`: `[E1]Biologists[/E1] monitor [E2]reef zones[/E2], and each reef zone can be surveyed by several biologists.`
  - `M:N`: `Each [E1]biologist[/E1] monitors multiple [E2]reef zones[/E2], and each reef zone can be surveyed by several biologists.`
- **Semantic Audit:** Original used two different verbs (`monitor` vs `surveyed by`).
- **Revised (`UNK` / `M:N`):**
  - `W3C-01-UNK` (**`UNKNOWN`**): `[E1]Biologists[/E1] monitor [E2]reef zones[/E2], and each reef zone can be monitored by several biologists.`
  - `W3C-01-MN` (**`M:N`**): `Each [E1]biologist[/E1] monitors multiple [E2]reef zones[/E2], and each reef zone can be monitored by several biologists.`
- **UNKNOWN explanation:** Clause 2 establishes `reef_zone → many biologists`, while bare plural clause 1 (`Biologists monitor reef zones`) does not establish whether one biologist monitors multiple reef zones.
- **M:N explanation:** Explicit per-instance multiplicity in both directions for the single `monitor` relationship (`each biologist → multiple`, `each reef zone → several`).
- **Same underlying relationship in revised version?** **Yes (`monitor / monitored by`).**
- **Recommendation:** **APPROVE** *(revised)*.

---

### `W3-FAM-02` (`forestry_conservation`, Split: Train) — Aligned Predicate: `patrol / patrolled by`
- **Original (`UNK` / `M:N`):**
  - `UNK`: `[E1]Rangers[/E1] patrol [E2]trail corridors[/E2]; every trail corridor welcomes multiple rangers throughout the season.`
  - `M:N`: `Every [E1]ranger[/E1] patrols several [E2]trail corridors[/E2]; every trail corridor welcomes multiple rangers throughout the season.`
- **Semantic Audit:** Original mismatched `patrol` vs `welcomes`.
- **Revised (`UNK` / `M:N`):**
  - `W3C-02-UNK` (**`UNKNOWN`**): `[E1]Rangers[/E1] patrol [E2]trail corridors[/E2]; every trail corridor is patrolled by multiple rangers throughout the season.`
  - `W3C-02-MN` (**`M:N`**): `Every [E1]ranger[/E1] patrols several [E2]trail corridors[/E2]; every trail corridor is patrolled by multiple rangers throughout the season.`
- **UNKNOWN explanation:** Semicolon clause 2 establishes `trail_corridor → multiple rangers`; bare plural clause 1 omits `ranger → trail_corridors`.
- **M:N explanation:** Both semicolon clauses state per-instance multiplicity on `patrol` (`every ranger → several`, `every trail corridor → multiple`).
- **Same underlying relationship in revised version?** **Yes (`patrol / patrolled by`).**
- **Recommendation:** **APPROVE** *(revised)*.

---

### `W3-FAM-03` (`seismology`, Split: Train) — Aligned Predicate: `measured by / measure`
- **Original (`UNK` / `M:N`):**
  - `UNK`: `Each [E1]fault segment[/E1] sends tremors to numerous [E2]seismic stations[/E2], while seismic stations record fault segments after quakes.`
  - `M:N`: `Each [E1]fault segment[/E1] sends tremors to numerous [E2]seismic stations[/E2], while a seismic station can record multiple fault segments after quakes.`
- **Semantic Audit:** Original mismatched `sends tremors to` vs `record`.
- **Revised (`UNK` / `M:N`):**
  - `W3C-03-UNK` (**`UNKNOWN`**): `Each [E1]fault segment[/E1] is measured by numerous [E2]seismic stations[/E2], while seismic stations measure fault segments after quakes.`
  - `W3C-03-MN` (**`M:N`**): `Each [E1]fault segment[/E1] is measured by numerous [E2]seismic stations[/E2], while a seismic station can measure multiple fault segments after quakes.`
- **UNKNOWN explanation:** Reversed-order clause 1 establishes `fault_segment → numerous seismic stations`; bare plural clause 2 (`seismic stations measure fault segments`) omits how many segments one station measures.
- **M:N explanation:** Explicit multiplicity in both directions (`each fault segment → numerous`, `a seismic station → multiple`) on `measure`.
- **Same underlying relationship in revised version?** **Yes (`measured by / measure`).**
- **Recommendation:** **APPROVE** *(revised)*.

---

### `W3-FAM-04` (`investigative_journalism`, Split: Train) — Aligned Predicate: `annotated by / annotate`
- **Original (`UNK` / `M:N`):**
  - `UNK`: `[E1]Dossiers[/E1] are annotated by [E2]reporters[/E2], and every reporter can contribute to multiple dossiers.`
  - `M:N`: `A single [E1]dossier[/E1] can be annotated by several [E2]reporters[/E2], and every reporter can contribute to multiple dossiers.`
- **Semantic Audit:** Original mismatched `annotated by` vs `contribute to`.
- **Revised (`UNK` / `M:N`):**
  - `W3C-04-UNK` (**`UNKNOWN`**): `[E1]Dossiers[/E1] are annotated by [E2]reporters[/E2], and every reporter can annotate multiple dossiers.`
  - `W3C-04-MN` (**`M:N`**): `A single [E1]dossier[/E1] can be annotated by several [E2]reporters[/E2], and every reporter can annotate multiple dossiers.`
- **UNKNOWN explanation:** Clause 2 establishes `reporter → multiple dossiers`; passive bare plural clause 1 (`Dossiers are annotated by reporters`) omits `dossier → reporters`.
- **M:N explanation:** Passive first clause (`a single dossier → several`) and active second clause (`every reporter → multiple`) both specify `annotate`.
- **Same underlying relationship in revised version?** **Yes (`annotated by / annotate`).**
- **Recommendation:** **APPROVE** *(revised)*.

---

### `W3-FAM-05` (`bridge_inspection`, Split: Train) — Aligned Predicate: `certify / certified by`
- **Original (`UNK` / `M:N`):**
  - `W3C-05-UNK` (**`UNKNOWN`**): `An [E1]inspector[/E1] certifies a [E2]viaduct[/E2], and each viaduct can be certified by more than one inspector.`
  - `W3C-05-MN` (**`M:N`**): `An [E1]inspector[/E1] can certify multiple [E2]viaducts[/E2], and each viaduct can be certified by more than one inspector.`
- **Semantic Audit:** Already uses the exact same predicate (`certifies / certified by`). No revision needed.
- **UNKNOWN explanation:** Clause 2 establishes `viaduct → more than one inspector`; clause 1 uses indefinite articles (`An inspector certifies a viaduct`), describing an instance rather than global multiplicity (Guideline #2).
- **M:N explanation:** Both clauses establish explicit multiplicity (`multiple viaducts`, `more than one inspector`) on `certify`.
- **Same underlying relationship?** **Yes (`certify / certified by`).**
- **Recommendation:** **APPROVE** *(unchanged)*.

---

### `W3-FAM-06` (`seed_breeding`, Split: Train) — Aligned Predicate: `evaluate / evaluated by`
- **Original (`UNK` / `M:N`):**
  - `UNK`: `[E1]Agronomists[/E1] evaluate [E2]cultivars[/E2] that are tested by several agronomists across regional plots.`
  - `M:N`: `Each [E1]agronomist[/E1] evaluates multiple [E2]cultivars[/E2] that can each be tested by several agronomists across regional plots.`
- **Semantic Audit:** Original mismatched `evaluate` vs `tested by`.
- **Revised (`UNK` / `M:N`):**
  - `W3C-06-UNK` (**`UNKNOWN`**): `[E1]Agronomists[/E1] evaluate [E2]cultivars[/E2] that can be evaluated by several agronomists across regional plots.`
  - `W3C-06-MN` (**`M:N`**): `Each [E1]agronomist[/E1] evaluates multiple [E2]cultivars[/E2] that can each be evaluated by several agronomists across regional plots.`
- **UNKNOWN explanation:** Relative clause establishes `cultivar → several agronomists`; bare plural main clause (`Agronomists evaluate cultivars`) omits `agronomist → cultivars`.
- **M:N explanation:** Main clause (`each agronomist → multiple`) and relative clause (`each cultivar → several`) both quantify `evaluate`.
- **Same underlying relationship in revised version?** **Yes (`evaluate / evaluated by`).**
- **Recommendation:** **APPROVE** *(revised)*.

---

### `W3-FAM-07` (`geothermal_power`, Split: Train) — Aligned Predicate: `balance / balanced by`
- **Original (`UNK` / `M:N`):**
  - `UNK`: `Each [E1]substation[/E1] balances multiple [E2]feeder lines[/E2] whenever peak winter load spikes.`
  - `M:N`: `Each [E1]substation[/E1] balances multiple [E2]feeder lines[/E2], and any feeder line can draw power from several substations during peak load.`
- **Semantic Audit:** Original mismatched `balances` vs `draw power from` and varied the temporal phrase.
- **Revised (`UNK` / `M:N`):**
  - `W3C-07-UNK` (**`UNKNOWN`**): `Each [E1]substation[/E1] balances multiple [E2]feeder lines[/E2] during peak winter load.`
  - `W3C-07-MN` (**`M:N`**): `Each [E1]substation[/E1] balances multiple [E2]feeder lines[/E2], and any feeder line can be balanced by several substations during peak winter load.`
- **UNKNOWN explanation:** States only `substation → multiple feeder lines`; omits whether each feeder line is balanced by one or several substations.
- **M:N explanation:** Adds explicit inverse clause (`any feeder line → several substations`) using the identical `balance` relationship and modifier.
- **Same underlying relationship in revised version?** **Yes (`balance / balanced by`).**
- **Recommendation:** **APPROVE** *(revised)*.

---

### `W3-FAM-08` (`archaeological_digs`, Split: Train) — Aligned Predicate: `restore / restored by`
- **Original (`UNK` / `M:N`):**
  - `UNK`: `Conservators restore artifact batches, whereas each [E1]artifact batch[/E1] can be handled by multiple [E2]conservators[/E2].`
  - `M:N`: `A conservator can restore several artifact batches, whereas each [E1]artifact batch[/E1] can be handled by multiple [E2]conservators[/E2].`
- **Semantic Audit:** Original mismatched `restore` vs `handled by`.
- **Revised (`UNK` / `M:N`):**
  - `W3C-08-UNK` (**`UNKNOWN`**): `Conservators restore artifact batches, whereas each [E1]artifact batch[/E1] can be restored by multiple [E2]conservators[/E2].`
  - `W3C-08-MN` (**`M:N`**): `A conservator can restore several artifact batches, whereas each [E1]artifact batch[/E1] can be restored by multiple [E2]conservators[/E2].`
- **UNKNOWN explanation:** Marked clause 2 establishes `artifact_batch → multiple conservators`; bare plural clause 1 (`Conservators restore artifact batches`) leaves `conservator → artifact_batch` unquantified.
- **M:N explanation:** Both `whereas` clauses establish multiplicity (`several`, `multiple`) on `restore`, with markers in clause 2 for Strategy E order-invariance.
- **Same underlying relationship in revised version?** **Yes (`restore / restored by`).**
- **Recommendation:** **APPROVE** *(revised)*.

---

### `W3-FAM-09` (`genomics_biobank`, Split: Train) — Aligned Predicate: `analyze / analyzed by`
- **Original (`UNK` / `M:N`):**
  - `UNK`: `[E1]Geneticists[/E1] analyze [E2]cohorts[/E2], and a cohort may include findings from various geneticists.`
  - `M:N`: `A [E1]geneticist[/E1] may analyze several [E2]cohorts[/E2], and a cohort may include findings from various geneticists.`
- **Semantic Audit:** Original mismatched `analyze` vs `include findings from`.
- **Revised (`UNK` / `M:N`):**
  - `W3C-09-UNK` (**`UNKNOWN`**): `[E1]Geneticists[/E1] analyze [E2]cohorts[/E2], and a cohort may be analyzed by various geneticists.`
  - `W3C-09-MN` (**`M:N`**): `A [E1]geneticist[/E1] may analyze several [E2]cohorts[/E2], and a cohort may be analyzed by various geneticists.`
- **UNKNOWN explanation:** Clause 2 gives `cohort → various geneticists`; bare plural clause 1 omits `geneticist → cohorts`.
- **M:N explanation:** Both clauses use per-instance subjects + explicit quantifiers (`several`, `various`) on `analyze`.
- **Same underlying relationship in revised version?** **Yes (`analyze / analyzed by`).**
- **Recommendation:** **APPROVE** *(revised)*.

---

### `W3-FAM-10` (`firmware_security`, Split: Train) — Aligned Predicate: `signed by / sign`
- **Original (`UNK` / `M:N`):**
  - `UNK`: `Every [E1]firmware build[/E1] can be signed by multiple [E2]auditors[/E2]; auditors inspect firmware builds before release.`
  - `M:N`: `Every [E1]firmware build[/E1] can be signed by multiple [E2]auditors[/E2]; an individual auditor can inspect many firmware builds before release.`
- **Semantic Audit:** Original mismatched `signed by` vs `inspect` (distinct actions).
- **Revised (`UNK` / `M:N`):**
  - `W3C-10-UNK` (**`UNKNOWN`**): `Every [E1]firmware build[/E1] can be signed by multiple [E2]auditors[/E2]; auditors sign firmware builds before release.`
  - `W3C-10-MN` (**`M:N`**): `Every [E1]firmware build[/E1] can be signed by multiple [E2]auditors[/E2]; an individual auditor can sign many firmware builds before release.`
- **UNKNOWN explanation:** Clause 1 establishes `firmware_build → multiple auditors`; bare plural clause 2 (`auditors sign firmware builds`) omits `auditor → builds`.
- **M:N explanation:** Explicit multiplicity in both passive-first (`multiple auditors`) and active-second (`many firmware builds`) clauses on `sign`.
- **Same underlying relationship in revised version?** **Yes (`signed by / sign`).**
- **Recommendation:** **APPROVE** *(revised)*.

---

### `W3-FAM-11` (`wildfire_dispatch`, Split: Train) — Aligned Predicate: `defend / defended by`
- **Original (`UNK` / `M:N`):**
  - `UNK`: `[E1]Fire crews[/E1] deploy to [E2]containment sectors[/E2], and each containment sector can be staffed by multiple fire crews.`
  - `M:N`: `One [E1]fire crew[/E1] can deploy to several [E2]containment sectors[/E2], and each containment sector can be staffed by multiple fire crews.`
- **Semantic Audit:** Original mismatched `deploy to` vs `staffed by`.
- **Revised (`UNK` / `M:N`):**
  - `W3C-11-UNK` (**`UNKNOWN`**): `[E1]Fire crews[/E1] defend [E2]containment sectors[/E2], and each containment sector can be defended by multiple fire crews.`
  - `W3C-11-MN` (**`M:N`**): `One [E1]fire crew[/E1] can defend several [E2]containment sectors[/E2], and each containment sector can be defended by multiple fire crews.`
- **UNKNOWN explanation:** Clause 2 gives `containment_sector → multiple fire crews`; bare plural clause 1 omits `fire_crew → containment_sectors`.
- **M:N explanation:** Explicit multiplicity on both sides (`one fire crew → several`, `each containment sector → multiple`) for `defend`.
- **Same underlying relationship in revised version?** **Yes (`defend / defended by`).**
- **Recommendation:** **APPROVE** *(revised)*.

---

### `W3-FAM-12` (`coastal_hydrography`, Split: Train) — Aligned Predicate: `calibrate / calibrated by`
- **Original (`UNK` / `M:N`):**
  - `UNK`: `Each [E1]survey vessel[/E1] calibrates multiple [E2]buoy stations[/E2], and a buoy station transmits readings to a survey vessel.`
  - `M:N`: `Each [E1]survey vessel[/E1] calibrates multiple [E2]buoy stations[/E2], and a buoy station can transmit readings to multiple survey vessels.`
- **Semantic Audit:** Original mismatched `calibrates` vs `transmits readings to` (two completely distinct relationships).
- **Revised (`UNK` / `M:N`):**
  - `W3C-12-UNK` (**`UNKNOWN`**): `Each [E1]survey vessel[/E1] calibrates multiple [E2]buoy stations[/E2], and a buoy station can be calibrated by a survey vessel.`
  - `W3C-12-MN` (**`M:N`**): `Each [E1]survey vessel[/E1] calibrates multiple [E2]buoy stations[/E2], and a buoy station can be calibrated by multiple survey vessels.`
- **UNKNOWN explanation:** Clause 1 establishes `survey_vessel → multiple buoy stations`; clause 2 (`a buoy station can be calibrated by a survey vessel`) uses an indefinite article with neither an upper bound (`only one`) nor a plural quantifier (`multiple`), leaving `buoy_station → survey_vessel` undetermined (Guideline #2/#3).
- **M:N explanation:** Explicit multiplicity on both sides (`multiple buoy stations`, `multiple survey vessels`) for `calibrate`.
- **Same underlying relationship in revised version?** **Yes (`calibrate / calibrated by`).**
- **Recommendation:** **APPROVE** *(revised)*.

---

### `W3-FAM-13` (`chamber_music`, Split: Val Probe) — Aligned Predicate: `rehearse with / rehearses with`
- **Original (`UNK` / `M:N`):**
  - `UNK`: `[E1]Cellists[/E1] rehearse with [E2]ensembles[/E2], and every ensemble features several cellists during the winter festival.`
  - `M:N`: `A [E1]cellist[/E1] can rehearse with multiple [E2]ensembles[/E2], and every ensemble features several cellists during the winter festival.`
- **Semantic Audit:** Original mismatched `rehearse with` vs `features`.
- **Revised (`UNK` / `M:N`):**
  - `W3C-13-UNK` (**`UNKNOWN`**): `[E1]Cellists[/E1] rehearse with [E2]ensembles[/E2], and every ensemble rehearses with several cellists during the winter festival.`
  - `W3C-13-MN` (**`M:N`**): `A [E1]cellist[/E1] can rehearse with multiple [E2]ensembles[/E2], and every ensemble rehearses with several cellists during the winter festival.`
- **UNKNOWN explanation:** Clause 2 gives `ensemble → several cellists`; bare plural clause 1 (`Cellists rehearse with ensembles`) omits `cellist → ensembles`.
- **M:N explanation:** Active symmetric phrasing explicitly quantifies both directions (`multiple ensembles`, `several cellists`) on `rehearse with`.
- **Same underlying relationship in revised version?** **Yes (`rehearse with / rehearses with`).**
- **Recommendation:** **APPROVE** *(revised)*.

---

### `W3-FAM-14` (`customs_brokerage`, Split: Val Probe) — Aligned Predicate: `consult / consulted by`
- **Original (`UNK` / `M:N`):**
  - `UNK`: `Customs agents consult tariff schedules, and every [E1]tariff schedule[/E1] can be referenced by numerous [E2]customs agents[/E2].`
  - `M:N`: `Each customs agent consults multiple tariff schedules, and every [E1]tariff schedule[/E1] can be referenced by numerous [E2]customs agents[/E2].`
- **Semantic Audit:** Original mismatched `consult` vs `referenced by`.
- **Revised (`UNK` / `M:N`):**
  - `W3C-14-UNK` (**`UNKNOWN`**): `Customs agents consult tariff schedules, and every [E1]tariff schedule[/E1] can be consulted by numerous [E2]customs agents[/E2].`
  - `W3C-14-MN` (**`M:N`**): `Each customs agent consults multiple tariff schedules, and every [E1]tariff schedule[/E1] can be consulted by numerous [E2]customs agents[/E2].`
- **UNKNOWN explanation:** Marked clause 2 gives `tariff_schedule → numerous customs agents`; bare plural clause 1 omits `customs_agent → tariff_schedules`.
- **M:N explanation:** Both clauses quantify `consult` (`multiple`, `numerous`) with clause-2 marker placement.
- **Same underlying relationship in revised version?** **Yes (`consult / consulted by`).**
- **Recommendation:** **APPROVE** *(revised)*.

---

## 2. Re-Audit Verification Summary

| Check | Result |
|---|---|
| Pairs expressing the exact same underlying relationship in both clauses | **14 / 14 (`100%`)** (`13` revised, `1` unchanged) |
| Only meaningful difference between paired `UNK` and `M:N` is cardinality evidence | **14 / 14 (`100%`)** |
| Marker order & DistilBERT relation tokenization (`[E1]/[/E1]/[E2]/[/E2]`) | **28 / 28 PASS** |
| External leakage vs all existing datasets + Batch 001/002 | **PASS** — max content-token Jaccard **`0.2000`** (`0` hits `≥ 0.35`) |
| Cross-family internal diversity | **PASS** — max cross-family Jaccard **`0.1333`** |
| Recommended split | `W3-FAM-01`..`W3-FAM-12` (`24` examples) → new Wave 3 training copy (`655 → 679`); `W3-FAM-13`..`W3-FAM-14` (`4` examples) → unseen `contrastive_val_probe.jsonl`; `semantic_relation_v3_curated/` untouched. |

Awaiting your approval of these 14 revised pairs before creating the Wave 3 training dataset copy and running the controlled `M2-B1` vs `wave3_contrastive_v1` comparison.
