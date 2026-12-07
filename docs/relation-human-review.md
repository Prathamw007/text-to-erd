# Relation & Cardinality Human-Review Worksheet (`docs/relation-human-review.md`)

**Date:** 2026-12-07 (Updated with Consolidated Human Review Decisions Q1–Q31)  
**Total Examples Reviewed:** **31** (`VERIFIED: 26`, `NEEDS_ADJUDICATION: 5`, `NOT_REVIEWED: 0`)

## Review Summary

- **Status Counts:** `VERIFIED = 26`, `NEEDS_ADJUDICATION = 5`, `NOT_REVIEWED = 0`
- **Original Annotation Correct?:** `YES = 15`, `NO = 11`, `NEEDS_ADJUDICATION = 5`
- **Model Prediction Correct?:** `YES = 3`, `NO = 23`, `NEEDS_ADJUDICATION = 5`

---

## Example 01: `pilot_002_s0_ent_1_ent_3`

- **Domain:** `hospital`
- **Original paragraph:** A hospital employs many doctors, and each doctor belongs to one medical department. A patient can book multiple appointments with doctors, and each appointment has an appointment date and notes.
- **Relevant evidence sentence:** A [E1]hospital[/E1] employs many doctors, and each doctor belongs to one [E2]medical department[/E2].
- **Entity E1:** `hospital`
- **Entity E2:** `medical department`
- **Original ground-truth label:** `NO_RELATION`
- **Model prediction:** `1:N` (top probability: `0.3475`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.1915, `1:1`: 0.0683, `1:N`: 0.3475, `N:1`: 0.3315, `M:N`: 0.0414, `UNKNOWN`: 0.0198
- **Reason the prediction may be incorrect:** Intervening entity `doctors` mediates `hospital -> medical_department`; model may have latched onto `employs many` / `one`.

### Human Review Outcome
- **Human-verified relationship:** `NO`
- **Human-verified cardinality:** `NO_RELATION`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `YES`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `NO`
- **Reviewer comments:** No direct relationship; doctor mediates hospital and medical department.

---

## Example 02: `pilot_002_s3_ent_4_ent_2`

- **Domain:** `hospital`
- **Original paragraph:** A hospital employs many doctors, and each doctor belongs to one medical department. A patient can book multiple appointments with doctors, and each appointment has an appointment date and notes.
- **Relevant evidence sentence:** A [E1]patient[/E1] can book multiple appointments with [E2]doctors[/E2], and each appointment has an appointment date and notes.
- **Entity E1:** `patient`
- **Entity E2:** `doctor`
- **Original ground-truth label:** `NO_RELATION`
- **Model prediction:** `1:N` (top probability: `0.6710`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.1709, `1:1`: 0.0320, `1:N`: 0.6710, `N:1`: 0.0403, `M:N`: 0.0762, `UNKNOWN`: 0.0095
- **Reason the prediction may be incorrect:** Intervening associative entity `appointments` mediates `patient -> doctors`; model may have latched onto `can book multiple`.

### Human Review Outcome
- **Human-verified relationship:** `NO`
- **Human-verified cardinality:** `NO_RELATION`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `YES`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `NO`
- **Reviewer comments:** No direct relationship; appointment is the intermediary.

---

## Example 03: `pilot_002_s3_ent_5_ent_2`

- **Domain:** `hospital`
- **Original paragraph:** A hospital employs many doctors, and each doctor belongs to one medical department. A patient can book multiple appointments with doctors, and each appointment has an appointment date and notes.
- **Relevant evidence sentence:** A patient can book multiple [E1]appointments[/E1] with [E2]doctors[/E2], and each appointment has an appointment date and notes.
- **Entity E1:** `appointment`
- **Entity E2:** `doctor`
- **Original ground-truth label:** `N:1`
- **Model prediction:** `1:N` (top probability: `0.3925`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.2746, `1:1`: 0.0747, `1:N`: 0.3925, `N:1`: 0.1337, `M:N`: 0.1139, `UNKNOWN`: 0.0106
- **Reason the prediction may be incorrect:** `book multiple [E1]appointments[/E1] with [E2]doctors[/E2]` lacks `one doctor` quantifier; `appointments` plural pulled toward `1:N`.

### Human Review Outcome
- **Human-verified relationship:** `YES`
- **Human-verified cardinality:** `UNKNOWN`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `NO`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `YES`
- **Reviewer comments:** Relationship exists ('appointments with doctors'), but sentence does not specify one doctor per appointment.

---

## Example 04: `pilot_009_s0_ent_1_ent_4`

- **Domain:** `hospital`
- **Original paragraph:** Pharmacists fulfill prescriptions for patients at a clinic. A prescription lists one or more medications, and each medication has a drug code, generic name, and dosage.
- **Relevant evidence sentence:** [E1]Pharmacists[/E1] fulfill prescriptions for patients at a [E2]clinic[/E2].
- **Entity E1:** `pharmacist`
- **Entity E2:** `clinic`
- **Original ground-truth label:** `N:1`
- **Model prediction:** `NO_RELATION` (top probability: `0.7198`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.7198, `1:1`: 0.0228, `1:N`: 0.1190, `N:1`: 0.0906, `M:N`: 0.0356, `UNKNOWN`: 0.0122
- **Reason the prediction may be incorrect:** `Pharmacists ... at a clinic` spans 2 intervening entities (`prescriptions`, `patients`), looking like `NO_RELATION` (`0.7198`).

### Human Review Outcome
- **Human-verified relationship:** `NO`
- **Human-verified cardinality:** `NO_RELATION`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `NO`
- **Model prediction correct?:** `YES`
- **Ambiguity present?:** `NO`
- **Reviewer comments:** No direct relationship between pharmacist and clinic established in text.

---

## Example 05: `pilot_009_s0_ent_2_ent_3`

- **Domain:** `hospital`
- **Original paragraph:** Pharmacists fulfill prescriptions for patients at a clinic. A prescription lists one or more medications, and each medication has a drug code, generic name, and dosage.
- **Relevant evidence sentence:** Pharmacists fulfill [E1]prescriptions[/E1] for [E2]patients[/E2] at a clinic.
- **Entity E1:** `prescription`
- **Entity E2:** `patient`
- **Original ground-truth label:** `N:1`
- **Model prediction:** `1:N` (top probability: `0.3638`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.3230, `1:1`: 0.0241, `1:N`: 0.3638, `N:1`: 0.1416, `M:N`: 0.1386, `UNKNOWN`: 0.0088
- **Reason the prediction may be incorrect:** `fulfill [E1]prescriptions[/E1] for [E2]patients[/E2]` lacks `one patient` quantifier; predicted `1:N` (`0.3638`) over `NO_RELATION` (`0.3230`).

### Human Review Outcome
- **Human-verified relationship:** `YES`
- **Human-verified cardinality:** `UNKNOWN`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `NO`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `YES`
- **Reviewer comments:** Relationship exists ('prescriptions for patients'), but cardinality is not stated.

---

## Example 06: `pilot_009_s0_ent_2_ent_4`

- **Domain:** `hospital`
- **Original paragraph:** Pharmacists fulfill prescriptions for patients at a clinic. A prescription lists one or more medications, and each medication has a drug code, generic name, and dosage.
- **Relevant evidence sentence:** Pharmacists fulfill [E1]prescriptions[/E1] for patients at a [E2]clinic[/E2].
- **Entity E1:** `prescription`
- **Entity E2:** `clinic`
- **Original ground-truth label:** `NO_RELATION`
- **Model prediction:** `N:1` (top probability: `0.5073`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.3630, `1:1`: 0.0198, `1:N`: 0.0614, `N:1`: 0.5073, `M:N`: 0.0387, `UNKNOWN`: 0.0099
- **Reason the prediction may be incorrect:** Model keyed on `at a [E2]clinic[/E2]` (`N:1`) across intervening `patients`.

### Human Review Outcome
- **Human-verified relationship:** `NO`
- **Human-verified cardinality:** `NO_RELATION`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `YES`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `NO`
- **Reviewer comments:** No direct relationship between prescription and clinic.

---

## Example 07: `pilot_009_s0_ent_3_ent_4`

- **Domain:** `hospital`
- **Original paragraph:** Pharmacists fulfill prescriptions for patients at a clinic. A prescription lists one or more medications, and each medication has a drug code, generic name, and dosage.
- **Relevant evidence sentence:** Pharmacists fulfill prescriptions for [E1]patients[/E1] at a [E2]clinic[/E2].
- **Entity E1:** `patient`
- **Entity E2:** `clinic`
- **Original ground-truth label:** `NO_RELATION`
- **Model prediction:** `N:1` (top probability: `0.7628`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.1586, `1:1`: 0.0204, `1:N`: 0.0227, `N:1`: 0.7628, `M:N`: 0.0216, `UNKNOWN`: 0.0140
- **Reason the prediction may be incorrect:** Model keyed on `for [E1]patients[/E1] at a [E2]clinic[/E2]` (`N:1`); ambiguous whether direct clinic-patient link is intended.

### Human Review Outcome
- **Human-verified relationship:** `NEEDS_ADJUDICATION`
- **Human-verified cardinality:** `NEEDS_ADJUDICATION`
- **Human decision status:** `NEEDS_ADJUDICATION`
- **Annotation correct?:** `NEEDS_ADJUDICATION`
- **Model prediction correct?:** `NEEDS_ADJUDICATION`
- **Ambiguity present?:** `YES`
- **Reviewer comments:** Ambiguous whether 'patients at a clinic' establishes a direct relationship.

---

## Example 08: `pilot_009_s2_ent_2_ent_5`

- **Domain:** `hospital`
- **Original paragraph:** Pharmacists fulfill prescriptions for patients at a clinic. A prescription lists one or more medications, and each medication has a drug code, generic name, and dosage.
- **Relevant evidence sentence:** A [E1]prescription[/E1] lists one or more [E2]medications[/E2], and each medication has a drug code, generic name, and dosage.
- **Entity E1:** `prescription`
- **Entity E2:** `medication`
- **Original ground-truth label:** `M:N`
- **Model prediction:** `1:N` (top probability: `0.7836`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.0831, `1:1`: 0.0448, `1:N`: 0.7836, `N:1`: 0.0287, `M:N`: 0.0491, `UNKNOWN`: 0.0107
- **Reason the prediction may be incorrect:** Text only states `A prescription lists one or more medications` (`1:N` surface form); `M:N` label assumes unstated reuse across prescriptions.

### Human Review Outcome
- **Human-verified relationship:** `YES`
- **Human-verified cardinality:** `1:N`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `NO`
- **Model prediction correct?:** `YES`
- **Ambiguity present?:** `NO`
- **Reviewer comments:** Text states 'A prescription lists one or more medications'; original M:N label relied on unstated world knowledge.

---

## Example 09: `rel_exp_001_s0_ent_1_ent_2`

- **Domain:** `ride_sharing`
- **Original paragraph:** A driver operates exactly one active vehicle, and each vehicle is registered to a single driver. A passenger requests multiple rides, and each ride is assigned to one driver. Each ride produces one receipt, and each receipt corresponds to a single ride.
- **Relevant evidence sentence:** A [E1]driver[/E1] operates exactly one active [E2]vehicle[/E2], and each vehicle is registered to a single driver.
- **Entity E1:** `driver`
- **Entity E2:** `vehicle`
- **Original ground-truth label:** `1:1`
- **Model prediction:** `1:N` (top probability: `0.4895`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.0635, `1:1`: 0.3496, `1:N`: 0.4895, `N:1`: 0.0441, `M:N`: 0.0311, `UNKNOWN`: 0.0223
- **Reason the prediction may be incorrect:** `operates exactly one ... registered to a single` predicted `1:N` (`0.4895`) over `1:1` (`0.3496`).

### Human Review Outcome
- **Human-verified relationship:** `YES`
- **Human-verified cardinality:** `1:1`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `YES`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `NO`
- **Reviewer comments:** Explicitly 1:1 ('operates exactly one active vehicle, and each vehicle is registered to a single driver').

---

## Example 10: `rel_exp_001_s1_ent_3_ent_1`

- **Domain:** `ride_sharing`
- **Original paragraph:** A driver operates exactly one active vehicle, and each vehicle is registered to a single driver. A passenger requests multiple rides, and each ride is assigned to one driver. Each ride produces one receipt, and each receipt corresponds to a single ride.
- **Relevant evidence sentence:** A [E1]passenger[/E1] requests multiple rides, and each ride is assigned to one [E2]driver[/E2].
- **Entity E1:** `passenger`
- **Entity E2:** `driver`
- **Original ground-truth label:** `NO_RELATION`
- **Model prediction:** `1:N` (top probability: `0.4755`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.2267, `1:1`: 0.0891, `1:N`: 0.4755, `N:1`: 0.1528, `M:N`: 0.0409, `UNKNOWN`: 0.0150
- **Reason the prediction may be incorrect:** Intervening entity `rides` mediates `passenger -> driver`; model latched onto `requests multiple`.

### Human Review Outcome
- **Human-verified relationship:** `NO`
- **Human-verified cardinality:** `NO_RELATION`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `YES`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `NO`
- **Reviewer comments:** No direct relationship; ride is the intermediary.

---

## Example 11: `rel_exp_002_s0_ent_1_ent_3`

- **Domain:** `ride_sharing`
- **Original paragraph:** Drivers and passengers submit support tickets through dispatchers. Fleet managers oversee many drivers, while each driver belongs to one fleet zone.
- **Relevant evidence sentence:** [E1]Drivers[/E1] and passengers submit [E2]support tickets[/E2] through dispatchers.
- **Entity E1:** `driver`
- **Entity E2:** `support_ticket`
- **Original ground-truth label:** `1:N`
- **Model prediction:** `NO_RELATION` (top probability: `0.4301`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.4301, `1:1`: 0.0155, `1:N`: 0.1948, `N:1`: 0.0562, `M:N`: 0.2918, `UNKNOWN`: 0.0117
- **Reason the prediction may be incorrect:** `[E1]Drivers[/E1] and passengers submit [E2]support tickets[/E2] through dispatchers` predicted `NO_RELATION` (`0.4301`) due to coordinated noun + `through`.

### Human Review Outcome
- **Human-verified relationship:** `YES`
- **Human-verified cardinality:** `UNKNOWN`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `NO`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `YES`
- **Reviewer comments:** Relationship exists ('Drivers ... submit support tickets'), but cardinality is not stated.

---

## Example 12: `rel_exp_002_s0_ent_2_ent_3`

- **Domain:** `ride_sharing`
- **Original paragraph:** Drivers and passengers submit support tickets through dispatchers. Fleet managers oversee many drivers, while each driver belongs to one fleet zone.
- **Relevant evidence sentence:** Drivers and [E1]passengers[/E1] submit [E2]support tickets[/E2] through dispatchers.
- **Entity E1:** `passenger`
- **Entity E2:** `support_ticket`
- **Original ground-truth label:** `1:N`
- **Model prediction:** `M:N` (top probability: `0.4702`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.2624, `1:1`: 0.0132, `1:N`: 0.1880, `N:1`: 0.0542, `M:N`: 0.4702, `UNKNOWN`: 0.0120
- **Reason the prediction may be incorrect:** Plural `passengers submit support tickets` predicted `M:N` instead of `1:N` (no explicit `each ticket belongs to one passenger`).

### Human Review Outcome
- **Human-verified relationship:** `YES`
- **Human-verified cardinality:** `UNKNOWN`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `NO`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `YES`
- **Reviewer comments:** Relationship exists ('passengers submit support tickets'), but cardinality is not stated.

---

## Example 13: `rel_exp_002_s0_ent_3_ent_4`

- **Domain:** `ride_sharing`
- **Original paragraph:** Drivers and passengers submit support tickets through dispatchers. Fleet managers oversee many drivers, while each driver belongs to one fleet zone.
- **Relevant evidence sentence:** Drivers and passengers submit [E1]support tickets[/E1] through [E2]dispatchers[/E2].
- **Entity E1:** `support_ticket`
- **Entity E2:** `dispatcher`
- **Original ground-truth label:** `N:1`
- **Model prediction:** `NO_RELATION` (top probability: `0.3469`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.3469, `1:1`: 0.0174, `1:N`: 0.0872, `N:1`: 0.2618, `M:N`: 0.2761, `UNKNOWN`: 0.0106
- **Reason the prediction may be incorrect:** `submit [E1]support tickets[/E1] through [E2]dispatchers[/E2]` predicted `NO_RELATION` (`0.3469`) with flat probs across `NO_RELATION`/`M:N`/`N:1`.

### Human Review Outcome
- **Human-verified relationship:** `YES`
- **Human-verified cardinality:** `UNKNOWN`
- **Human decision status:** `NEEDS_ADJUDICATION`
- **Annotation correct?:** `NEEDS_ADJUDICATION`
- **Model prediction correct?:** `NEEDS_ADJUDICATION`
- **Ambiguity present?:** `YES`
- **Reviewer comments:** Relationship exists, cardinality UNKNOWN; flag interpretation of 'through dispatchers' for adjudication.

---

## Example 14: `rel_exp_002_s1_ent_5_ent_1`

- **Domain:** `ride_sharing`
- **Original paragraph:** Drivers and passengers submit support tickets through dispatchers. Fleet managers oversee many drivers, while each driver belongs to one fleet zone.
- **Relevant evidence sentence:** [E1]Fleet managers[/E1] oversee many [E2]drivers[/E2], while each driver belongs to one fleet zone.
- **Entity E1:** `fleet_manager`
- **Entity E2:** `driver`
- **Original ground-truth label:** `1:N`
- **Model prediction:** `M:N` (top probability: `0.4569`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.1147, `1:1`: 0.0160, `1:N`: 0.3759, `N:1`: 0.0250, `M:N`: 0.4569, `UNKNOWN`: 0.0114
- **Reason the prediction may be incorrect:** Two-clause structure (`oversee many ... while each ...`) triggered `M:N` (`0.4569`) over `1:N` (`0.3759`).

### Human Review Outcome
- **Human-verified relationship:** `YES`
- **Human-verified cardinality:** `1:N`
- **Human decision status:** `NEEDS_ADJUDICATION`
- **Annotation correct?:** `NEEDS_ADJUDICATION`
- **Model prediction correct?:** `NEEDS_ADJUDICATION`
- **Ambiguity present?:** `YES`
- **Reviewer comments:** Reviewer proposed YES, 1:N; flag cardinality for adjudication because text does not explicitly establish one manager per driver.

---

## Example 15: `rel_exp_002_s1_ent_5_ent_6`

- **Domain:** `ride_sharing`
- **Original paragraph:** Drivers and passengers submit support tickets through dispatchers. Fleet managers oversee many drivers, while each driver belongs to one fleet zone.
- **Relevant evidence sentence:** [E1]Fleet managers[/E1] oversee many drivers, while each driver belongs to one [E2]fleet zone[/E2].
- **Entity E1:** `fleet_manager`
- **Entity E2:** `fleet_zone`
- **Original ground-truth label:** `NO_RELATION`
- **Model prediction:** `N:1` (top probability: `0.7233`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.1527, `1:1`: 0.0469, `1:N`: 0.0386, `N:1`: 0.7233, `M:N`: 0.0224, `UNKNOWN`: 0.0161
- **Reason the prediction may be incorrect:** Intervening `drivers` mediates `fleet_manager -> fleet_zone`; model latched onto `belongs to one [E2]fleet zone[/E2]`.

### Human Review Outcome
- **Human-verified relationship:** `NO`
- **Human-verified cardinality:** `NO_RELATION`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `YES`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `NO`
- **Reviewer comments:** No direct relationship; driver is the intermediary.

---

## Example 16: `rel_exp_004_s0_ent_1_ent_2`

- **Domain:** `ride_sharing`
- **Original paragraph:** Every trip uses one promo code at most, while a promo code can apply to many trips. A city hub manages many charging stations, and each charging station serves multiple scooters.
- **Relevant evidence sentence:** Every [E1]trip[/E1] uses one [E2]promo code[/E2] at most, while a promo code can apply to many trips.
- **Entity E1:** `trip`
- **Entity E2:** `promo_code`
- **Original ground-truth label:** `N:1`
- **Model prediction:** `1:1` (top probability: `0.6730`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.0526, `1:1`: 0.6730, `1:N`: 0.1650, `N:1`: 0.0467, `M:N`: 0.0473, `UNKNOWN`: 0.0155
- **Reason the prediction may be incorrect:** `Every trip uses one promo code at most` triggered `1:1` (`0.6730`), ignoring `while a promo code can apply to many trips`.

### Human Review Outcome
- **Human-verified relationship:** `YES`
- **Human-verified cardinality:** `N:1`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `YES`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `NO`
- **Reviewer comments:** Trip -> Promo Code is N:1 ('Every trip uses one promo code at most, while a promo code can apply to many trips').

---

## Example 17: `rel_exp_004_s1_ent_3_ent_5`

- **Domain:** `ride_sharing`
- **Original paragraph:** Every trip uses one promo code at most, while a promo code can apply to many trips. A city hub manages many charging stations, and each charging station serves multiple scooters.
- **Relevant evidence sentence:** A [E1]city hub[/E1] manages many charging stations, and each charging station serves multiple [E2]scooters[/E2].
- **Entity E1:** `city_hub`
- **Entity E2:** `scooter`
- **Original ground-truth label:** `NO_RELATION`
- **Model prediction:** `1:N` (top probability: `0.7569`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.1025, `1:1`: 0.0249, `1:N`: 0.7569, `N:1`: 0.0243, `M:N`: 0.0816, `UNKNOWN`: 0.0099
- **Reason the prediction may be incorrect:** Intervening `charging stations` mediates `city_hub -> scooter`; model latched onto `manages many` / `serves multiple`.

### Human Review Outcome
- **Human-verified relationship:** `NO`
- **Human-verified cardinality:** `NO_RELATION`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `YES`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `NO`
- **Reviewer comments:** No direct relationship; charging station is the intermediary.

---

## Example 18: `rel_exp_006_s2_ent_3_ent_5`

- **Domain:** `music_streaming`
- **Original paragraph:** A record label signs many artists, while each artist belongs to one record label. Listeners follow many podcasts, and each podcast can be followed by many listeners. Listeners stream tracks through smart speakers.
- **Relevant evidence sentence:** [E1]Listeners[/E1] stream [E2]tracks[/E2] through smart speakers.
- **Entity E1:** `listener`
- **Entity E2:** `track`
- **Original ground-truth label:** `M:N`
- **Model prediction:** `1:N` (top probability: `0.4103`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.2378, `1:1`: 0.0152, `1:N`: 0.4103, `N:1`: 0.0377, `M:N`: 0.2829, `UNKNOWN`: 0.0161
- **Reason the prediction may be incorrect:** `Listeners stream tracks through smart speakers` lacks explicit quantifiers; predicted `1:N` instead of `M:N`.

### Human Review Outcome
- **Human-verified relationship:** `YES`
- **Human-verified cardinality:** `UNKNOWN`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `NO`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `YES`
- **Reviewer comments:** Relationship exists ('Listeners stream tracks'), but cardinality is not stated.

---

## Example 19: `rel_exp_006_s2_ent_5_ent_6`

- **Domain:** `music_streaming`
- **Original paragraph:** A record label signs many artists, while each artist belongs to one record label. Listeners follow many podcasts, and each podcast can be followed by many listeners. Listeners stream tracks through smart speakers.
- **Relevant evidence sentence:** Listeners stream [E1]tracks[/E1] through [E2]smart speakers[/E2].
- **Entity E1:** `track`
- **Entity E2:** `smart_speaker`
- **Original ground-truth label:** `UNKNOWN`
- **Model prediction:** `M:N` (top probability: `0.3420`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.2550, `1:1`: 0.0205, `1:N`: 0.1028, `N:1`: 0.2584, `M:N`: 0.3420, `UNKNOWN`: 0.0212
- **Reason the prediction may be incorrect:** Multi-entity sentence `Listeners stream tracks through smart speakers` caused `UNKNOWN` (`0.0212`) to collapse into `M:N`/`N:1`.

### Human Review Outcome
- **Human-verified relationship:** `NEEDS_ADJUDICATION`
- **Human-verified cardinality:** `NEEDS_ADJUDICATION`
- **Human decision status:** `NEEDS_ADJUDICATION`
- **Annotation correct?:** `NEEDS_ADJUDICATION`
- **Model prediction correct?:** `NEEDS_ADJUDICATION`
- **Ambiguity present?:** `YES`
- **Reviewer comments:** Initially considered YES, UNKNOWN; strict direct-relationship interpretation suggests NO_RELATION because smart speaker is the medium.

---

## Example 20: `rel_exp_007_s2_ent_5_ent_1`

- **Domain:** `music_streaming`
- **Original paragraph:** Each track is assigned a single master recording, and each master recording represents one track. Multiple episodes are hosted by one podcast. Curators tag tracks with moods, and a mood can describe many tracks.
- **Relevant evidence sentence:** [E1]Curators[/E1] tag [E2]tracks[/E2] with moods, and a mood can describe many tracks.
- **Entity E1:** `curator`
- **Entity E2:** `track`
- **Original ground-truth label:** `UNKNOWN`
- **Model prediction:** `1:N` (top probability: `0.5073`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.0813, `1:1`: 0.0153, `1:N`: 0.5073, `N:1`: 0.0221, `M:N`: 0.3583, `UNKNOWN`: 0.0157
- **Reason the prediction may be incorrect:** `Curators tag tracks with moods...` predicted `1:N` (`0.5073`) instead of `UNKNOWN` (`0.0157`).

### Human Review Outcome
- **Human-verified relationship:** `YES`
- **Human-verified cardinality:** `UNKNOWN`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `YES`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `YES`
- **Reviewer comments:** Relationship exists ('Curators tag tracks'), but cardinality is not stated.

---

## Example 21: `rel_exp_007_s2_ent_5_ent_6`

- **Domain:** `music_streaming`
- **Original paragraph:** Each track is assigned a single master recording, and each master recording represents one track. Multiple episodes are hosted by one podcast. Curators tag tracks with moods, and a mood can describe many tracks.
- **Relevant evidence sentence:** [E1]Curators[/E1] tag tracks with [E2]moods[/E2], and a mood can describe many tracks.
- **Entity E1:** `curator`
- **Entity E2:** `mood`
- **Original ground-truth label:** `NO_RELATION`
- **Model prediction:** `M:N` (top probability: `0.5745`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.2049, `1:1`: 0.0122, `1:N`: 0.1621, `N:1`: 0.0332, `M:N`: 0.5745, `UNKNOWN`: 0.0131
- **Reason the prediction may be incorrect:** Intervening `tracks` mediates `curator -> mood`; model latched onto `many tracks` in second clause.

### Human Review Outcome
- **Human-verified relationship:** `NO`
- **Human-verified cardinality:** `NO_RELATION`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `YES`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `NO`
- **Reviewer comments:** No direct relationship; track is the intermediary.

---

## Example 22: `rel_exp_008_s0_ent_1_ent_2`

- **Domain:** `music_streaming`
- **Original paragraph:** Producers and sound engineers collaborate on many sessions, and each session involves multiple producers. Every user account is linked to one subscription tier.
- **Relevant evidence sentence:** [E1]Producers[/E1] and [E2]sound engineers[/E2] collaborate on many sessions, and each session involves multiple producers.
- **Entity E1:** `producer`
- **Entity E2:** `sound_engineer`
- **Original ground-truth label:** `NO_RELATION`
- **Model prediction:** `M:N` (top probability: `0.4891`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.2617, `1:1`: 0.0180, `1:N`: 0.1762, `N:1`: 0.0395, `M:N`: 0.4891, `UNKNOWN`: 0.0156
- **Reason the prediction may be incorrect:** Coordinated subjects `Producers and sound engineers` predicted `M:N` due to `collaborate on many`.

### Human Review Outcome
- **Human-verified relationship:** `YES`
- **Human-verified cardinality:** `UNKNOWN`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `NO`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `YES`
- **Reviewer comments:** Relationship exists ('Producers and sound engineers collaborate'), but cardinality is not stated.

---

## Example 23: `rel_exp_009_s2_ent_4_ent_5`

- **Domain:** `smart_agriculture`
- **Original paragraph:** A farm operates multiple greenhouses, and each greenhouse belongs to a single farm. Each greenhouse is controlled by one climate unit, and each climate unit serves only one greenhouse. Sensors record many telemetry readings, and each telemetry reading originates from one sensor.
- **Relevant evidence sentence:** [E1]Sensors[/E1] record many [E2]telemetry readings[/E2], and each telemetry reading originates from one sensor.
- **Entity E1:** `sensor`
- **Entity E2:** `telemetry_reading`
- **Original ground-truth label:** `1:N`
- **Model prediction:** `M:N` (top probability: `0.6566`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.0969, `1:1`: 0.0206, `1:N`: 0.1874, `N:1`: 0.0260, `M:N`: 0.6566, `UNKNOWN`: 0.0125
- **Reason the prediction may be incorrect:** Two-clause `Sensors record many ... and each ... one sensor` misread as `M:N` (`0.6566`) despite explicit `one sensor`.

### Human Review Outcome
- **Human-verified relationship:** `YES`
- **Human-verified cardinality:** `1:N`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `YES`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `NO`
- **Reviewer comments:** Explicitly 1:N ('Sensors record many telemetry readings, and each telemetry reading originates from one sensor').

---

## Example 24: `rel_exp_012_s0_ent_1_ent_2`

- **Domain:** `smart_agriculture`
- **Original paragraph:** A greenhouse grows multiple crop varieties, while each crop variety can be grown in many greenhouses. Each weather station logs many daily forecasts.
- **Relevant evidence sentence:** A [E1]greenhouse[/E1] grows multiple [E2]crop varieties[/E2], while each crop variety can be grown in many greenhouses.
- **Entity E1:** `greenhouse`
- **Entity E2:** `crop_variety`
- **Original ground-truth label:** `M:N`
- **Model prediction:** `1:N` (top probability: `0.7781`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.0606, `1:1`: 0.0260, `1:N`: 0.7781, `N:1`: 0.0204, `M:N`: 0.1039, `UNKNOWN`: 0.0109
- **Reason the prediction may be incorrect:** Singular subject `A greenhouse grows multiple crop varieties` dominated over second clause `grown in many greenhouses`, yielding `1:N`.

### Human Review Outcome
- **Human-verified relationship:** `YES`
- **Human-verified cardinality:** `M:N`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `YES`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `NO`
- **Reviewer comments:** Explicitly M:N ('greenhouse grows multiple crop varieties, while each crop variety can be grown in many greenhouses').

---

## Example 25: `rel_exp_014_s2_ent_4_ent_1`

- **Domain:** `podcast_publishing`
- **Original paragraph:** Each episode belongs to one podcast. Guests appear on many episodes, and an episode can feature multiple guests. Sponsors fund episodes through ad campaigns.
- **Relevant evidence sentence:** [E1]Sponsors[/E1] fund [E2]episodes[/E2] through ad campaigns.
- **Entity E1:** `sponsor`
- **Entity E2:** `episode`
- **Original ground-truth label:** `M:N`
- **Model prediction:** `1:N` (top probability: `0.4362`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.3290, `1:1`: 0.0251, `1:N`: 0.4362, `N:1`: 0.0416, `M:N`: 0.1513, `UNKNOWN`: 0.0168
- **Reason the prediction may be incorrect:** `Sponsors fund episodes through ad campaigns` lacks explicit quantifiers; predicted `1:N` instead of `M:N`.

### Human Review Outcome
- **Human-verified relationship:** `YES`
- **Human-verified cardinality:** `UNKNOWN`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `NO`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `YES`
- **Reviewer comments:** Relationship exists ('Sponsors fund episodes'), but cardinality is not stated.

---

## Example 26: `rel_exp_014_s2_ent_4_ent_5`

- **Domain:** `podcast_publishing`
- **Original paragraph:** Each episode belongs to one podcast. Guests appear on many episodes, and an episode can feature multiple guests. Sponsors fund episodes through ad campaigns.
- **Relevant evidence sentence:** [E1]Sponsors[/E1] fund episodes through [E2]ad campaigns[/E2].
- **Entity E1:** `sponsor`
- **Entity E2:** `ad_campaign`
- **Original ground-truth label:** `1:N`
- **Model prediction:** `NO_RELATION` (top probability: `0.4343`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.4343, `1:1`: 0.0223, `1:N`: 0.2640, `N:1`: 0.0483, `M:N`: 0.2167, `UNKNOWN`: 0.0145
- **Reason the prediction may be incorrect:** `[E1]Sponsors[/E1] fund episodes through [E2]ad campaigns[/E2]` predicted `NO_RELATION` (`0.4343`) across intervening `episodes`.

### Human Review Outcome
- **Human-verified relationship:** `NO`
- **Human-verified cardinality:** `NO_RELATION`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `NO`
- **Model prediction correct?:** `YES`
- **Ambiguity present?:** `NO`
- **Reviewer comments:** No direct relationship; ad campaign is the means/intermediary rather than a direct sponsor->ad_campaign schema rule.

---

## Example 27: `rel_exp_014_s2_ent_1_ent_5`

- **Domain:** `podcast_publishing`
- **Original paragraph:** Each episode belongs to one podcast. Guests appear on many episodes, and an episode can feature multiple guests. Sponsors fund episodes through ad campaigns.
- **Relevant evidence sentence:** Sponsors fund [E1]episodes[/E1] through [E2]ad campaigns[/E2].
- **Entity E1:** `episode`
- **Entity E2:** `ad_campaign`
- **Original ground-truth label:** `N:1`
- **Model prediction:** `M:N` (top probability: `0.3516`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.2590, `1:1`: 0.0214, `1:N`: 0.2664, `N:1`: 0.0883, `M:N`: 0.3516, `UNKNOWN`: 0.0133
- **Reason the prediction may be incorrect:** `Sponsors fund [E1]episodes[/E1] through [E2]ad campaigns[/E2]` lacks explicit `one ad campaign` quantifier; predicted `M:N`.

### Human Review Outcome
- **Human-verified relationship:** `NEEDS_ADJUDICATION`
- **Human-verified cardinality:** `NEEDS_ADJUDICATION`
- **Human decision status:** `NEEDS_ADJUDICATION`
- **Annotation correct?:** `NEEDS_ADJUDICATION`
- **Model prediction correct?:** `NEEDS_ADJUDICATION`
- **Ambiguity present?:** `YES`
- **Reviewer comments:** Initially considered YES, UNKNOWN; strict direct-relationship interpretation suggests NO_RELATION because ad campaign is the means through which sponsors fund episodes.

---

## Example 28: `rel_exp_018_s1_ent_3_ent_4`

- **Domain:** `fitness_gym`
- **Original paragraph:** Every member belongs to one home club. Trainers lead many workout sessions, and each workout session is led by one trainer. Members and trainers use cardio machines.
- **Relevant evidence sentence:** [E1]Trainers[/E1] lead many [E2]workout sessions[/E2], and each workout session is led by one trainer.
- **Entity E1:** `trainer`
- **Entity E2:** `workout_session`
- **Original ground-truth label:** `1:N`
- **Model prediction:** `M:N` (top probability: `0.6944`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.0693, `1:1`: 0.0168, `1:N`: 0.1858, `N:1`: 0.0217, `M:N`: 0.6944, `UNKNOWN`: 0.0120
- **Reason the prediction may be incorrect:** Two-clause `Trainers lead many ... and each ... led by one trainer` misread as `M:N` (`0.6944`).

### Human Review Outcome
- **Human-verified relationship:** `YES`
- **Human-verified cardinality:** `1:N`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `YES`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `NO`
- **Reviewer comments:** Explicitly 1:N ('Trainers lead many workout sessions, and each workout session is led by one trainer').

---

## Example 29: `rel_exp_018_s2_ent_1_ent_5`

- **Domain:** `fitness_gym`
- **Original paragraph:** Every member belongs to one home club. Trainers lead many workout sessions, and each workout session is led by one trainer. Members and trainers use cardio machines.
- **Relevant evidence sentence:** [E1]Members[/E1] and trainers use [E2]cardio machines[/E2].
- **Entity E1:** `member`
- **Entity E2:** `cardio_machine`
- **Original ground-truth label:** `UNKNOWN`
- **Model prediction:** `M:N` (top probability: `0.4047`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.3199, `1:1`: 0.0118, `1:N`: 0.1893, `N:1`: 0.0600, `M:N`: 0.4047, `UNKNOWN`: 0.0143
- **Reason the prediction may be incorrect:** Coordinated subject `Members and trainers use cardio machines` predicted `M:N` (`0.4047`) instead of `UNKNOWN` (`0.0143`).

### Human Review Outcome
- **Human-verified relationship:** `YES`
- **Human-verified cardinality:** `UNKNOWN`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `YES`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `YES`
- **Reviewer comments:** Relationship exists ('Members ... use cardio machines'), but cardinality is not stated.

---

## Example 30: `rel_exp_018_s2_ent_3_ent_5`

- **Domain:** `fitness_gym`
- **Original paragraph:** Every member belongs to one home club. Trainers lead many workout sessions, and each workout session is led by one trainer. Members and trainers use cardio machines.
- **Relevant evidence sentence:** Members and [E1]trainers[/E1] use [E2]cardio machines[/E2].
- **Entity E1:** `trainer`
- **Entity E2:** `cardio_machine`
- **Original ground-truth label:** `UNKNOWN`
- **Model prediction:** `M:N` (top probability: `0.3918`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.1726, `1:1`: 0.0189, `1:N`: 0.2299, `N:1`: 0.1541, `M:N`: 0.3918, `UNKNOWN`: 0.0329
- **Reason the prediction may be incorrect:** Second subject in `Members and trainers use cardio machines` predicted `M:N` (`0.3918`) instead of `UNKNOWN` (`0.0329`).

### Human Review Outcome
- **Human-verified relationship:** `YES`
- **Human-verified cardinality:** `UNKNOWN`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `YES`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `YES`
- **Reviewer comments:** Relationship exists ('trainers use cardio machines'), but cardinality is not stated.

---

## Example 31: `rel_exp_019_s1_ent_3_ent_4`

- **Domain:** `fitness_gym`
- **Original paragraph:** Each membership plan covers one member at a time, and each member has one active membership plan. Nutritionists design meal plans for many members, and a member can follow multiple meal plans.
- **Relevant evidence sentence:** [E1]Nutritionists[/E1] design [E2]meal plans[/E2] for many members, and a member can follow multiple meal plans.
- **Entity E1:** `nutritionist`
- **Entity E2:** `meal_plan`
- **Original ground-truth label:** `1:N`
- **Model prediction:** `M:N` (top probability: `0.4419`)
- **Model confidence/probabilities:** `NO_RELATION`: 0.0950, `1:1`: 0.0170, `1:N`: 0.4084, `N:1`: 0.0229, `M:N`: 0.4419, `UNKNOWN`: 0.0147
- **Reason the prediction may be incorrect:** `Nutritionists design meal plans for many members` confused `1:N` (`0.4084`) with `M:N` (`0.4419`) due to `many`/`multiple` in second clause.

### Human Review Outcome
- **Human-verified relationship:** `YES`
- **Human-verified cardinality:** `UNKNOWN`
- **Human decision status:** `VERIFIED`
- **Annotation correct?:** `NO`
- **Model prediction correct?:** `NO`
- **Ambiguity present?:** `YES`
- **Reviewer comments:** Verb 'design' establishes connection, but paragraph does not establish cardinality.

---
