# Model 2 v2 Unseen-Domain Error Analysis (`docs/relation-v2-error-analysis.md`)

**Date:** 2026-12-05  
**Checkpoint Evaluated:** `models/relation_distilbert_v2_unseen_eval/best_model`  
**Holdout Test Set:** `data/processed/relation_transformer_v2_unseen_domain/test.jsonl` (**89 pairs** across **6 held-out domains**: `hospital`, `ride_sharing`, `music_streaming`, `smart_agriculture`, `podcast_publishing`, `fitness_gym`)  
**Overall:** **58/89 correct** (`accuracy = 0.6517`), **31/89 incorrect**, `macro_f1 = 0.6603`, `loss = 1.0598`.

> [!NOTE]
> Experimental draft smoke-test evaluation (`draft_unverified`). No models were retrained, and no checkpoints or thresholds were modified.

## 1. Per-Class Metrics & Confusion Matrix (Unseen Domains)

| Class | Precision | Recall | F1 | Support |
| :--- | :---: | :---: | :---: | :---: |
| `NO_RELATION` | `0.6364` | `0.4375` | `0.5185` | 16 |
| `1:1` | `0.9091` | `0.9091` | `0.9091` | 11 |
| `1:N` | `0.5556` | `0.6818` | `0.6122` | 22 |
| `N:1` | `0.8000` | `0.6667` | `0.7273` | 18 |
| `M:N` | `0.5000` | `0.7333` | `0.5946` | 15 |
| `UNKNOWN` | `1.0000` | `0.4286` | `0.6000` | 7 |

**Confusion Matrix** (rows = true, cols = predicted: `NO_RELATION, 1:1, 1:N, N:1, M:N, UNKNOWN`):

```text
[7, 0, 4, 3, 2, 0]
[0, 10, 1, 0, 0, 0]
[2, 0, 15, 0, 5, 0]
[2, 1, 2, 12, 1, 0]
[0, 0, 4, 0, 11, 0]
[0, 0, 1, 0, 3, 3]
```

## 2. Most Frequent Error Patterns

1. **`NO_RELATION` False Positives in 3+ Entity Sentences (9/31 errors):** Model latches onto local quantifiers (`many`, `one`, `at a`) between non-adjacent entities mediated by an associative entity (`patient -> doctors` via `appointments`, `city_hub -> scooter` via `charging stations`).
2. **`1:N` vs. `M:N` Boundary Confusion (9/31 errors):** Two-clause `1:N` sentences (`Sensors record many ..., and each ... one sensor`) are confused with `M:N` templates, while bare plural sentences (`Sponsors fund episodes`, `A prescription lists one or more medications`) are annotated `M:N` via world knowledge rather than explicit text quantifiers.
3. **`UNKNOWN` Collapse in Multi-Entity Sentences (4/31 errors):** All 3 standalone 2-entity `UNKNOWN` pairs succeeded, while 0/4 `UNKNOWN` pairs inside 3-entity sentences succeeded.
4. **`N:1` / `1:N` / `1:1` Quantifier & Direction Confusion (6/31 errors):** Missing `one` quantifiers (`appointments with doctors`) and two-clause asymmetric rules (`Every trip uses one promo code at most, while a promo code can apply to many trips`).
5. **Prepositional `through` / Multi-Subject `NO_RELATION` False Negatives (3/31 errors):** Pairs separated by `and` or `through` (`Drivers ... submit support tickets`, `Sponsors ... through ad campaigns`).

## 3. Representative Correctly Classified Examples

| Class | Pair ID | Entity Pair (`E1 -> E2`) | Confidence | Sentence |
| :--- | :--- | :--- | :---: | :--- |
| `NO_RELATION` | `pilot_009_s0_ent_1_ent_3` | `pharmacist -> patient` | `0.5792` | [E1]Pharmacists[/E1] fulfill prescriptions for [E2]patients[/E2] at a clinic. |
| `NO_RELATION` | `rel_exp_002_s0_ent_1_ent_2` | `driver -> passenger` | `0.6281` | [E1]Drivers[/E1] and [E2]passengers[/E2] submit support tickets through dispatchers. |
| `1:1` | `rel_exp_001_s2_ent_4_ent_5` | `ride -> receipt` | `0.8847` | Each [E1]ride[/E1] produces one [E2]receipt[/E2], and each receipt corresponds to a single ride. |
| `1:1` | `rel_exp_003_s0_ent_1_ent_2` | `vehicle -> insurance_policy` | `0.7890` | Each [E1]vehicle[/E1] holds a single [E2]insurance policy[/E2], and that policy covers only that vehicle. |
| `1:N` | `pilot_002_s0_ent_1_ent_2` | `hospital -> doctor` | `0.8149` | A [E1]hospital[/E1] employs many [E2]doctors[/E2], and each doctor belongs to one medical department. |
| `1:N` | `pilot_002_s3_ent_4_ent_5` | `patient -> appointment` | `0.7925` | A [E1]patient[/E1] can book multiple [E2]appointments[/E2] with doctors, and each appointment has an appointment date and notes. |
| `N:1` | `pilot_002_s0_ent_2_ent_3` | `doctor -> medical department` | `0.5544` | A hospital employs many [E1]doctors[/E1], and each doctor belongs to one [E2]medical department[/E2]. |
| `N:1` | `rel_exp_001_s1_ent_4_ent_1` | `ride -> driver` | `0.4799` | A passenger requests multiple [E1]ride[/E1]s, and each ride is assigned to one [E2]driver[/E2]. |
| `M:N` | `rel_exp_003_s1_ent_3_ent_4` | `passenger -> favorite_location` | `0.7743` | [E1]Passengers[/E1] can save multiple [E2]favorite locations[/E2], and a favorite location can be saved by many passengers. |
| `M:N` | `rel_exp_005_s1_ent_3_ent_4` | `playlist -> track` | `0.7261` | [E1]Playlists[/E1] can contain many [E2]tracks[/E2], and each track can appear in multiple playlists. |
| `UNKNOWN` | `rel_exp_003_s2_ent_5_ent_6` | `driver -> safety_inspection` | `0.5794` | [E1]Drivers[/E1] complete [E2]safety inspections[/E2]. |
| `UNKNOWN` | `rel_exp_010_s2_ent_5_ent_6` | `technician -> drone` | `0.8446` | [E1]Technicians[/E1] calibrate [E2]drones[/E2]. |

## 4. All 31 Incorrect Predictions (Grouped by Category)

### A. NO_RELATION False Positives (Multi-Entity Sentences) (9 errors)

#### `pilot_002_s0_ent_1_ent_3` (`hospital`)
- **Original Paragraph:** A hospital employs many doctors, and each doctor belongs to one medical department. A patient can book multiple appointments with doctors, and each appointment has an appointment date and notes.
- **Marked Sentence:** A [E1]hospital[/E1] employs many doctors, and each doctor belongs to one [E2]medical department[/E2].
- **Entity Pair:** `E1 = hospital` -> `E2 = medical department`
- **Ground Truth:** `NO_RELATION` | **Predicted:** `1:N`
- **Class Probabilities:** `NO_RELATION`: 0.1915, `1:1`: 0.0683, `1:N`: 0.3475, `N:1`: 0.3315, `M:N`: 0.0414, `UNKNOWN`: 0.0198
- **Why It Failed:** Intervening entity `doctors` mediates `hospital -> medical_department`; model latched onto `employs many` / `one`.
- **Error Origin:** **Model limitation**

#### `pilot_002_s3_ent_4_ent_2` (`hospital`)
- **Original Paragraph:** A hospital employs many doctors, and each doctor belongs to one medical department. A patient can book multiple appointments with doctors, and each appointment has an appointment date and notes.
- **Marked Sentence:** A [E1]patient[/E1] can book multiple appointments with [E2]doctors[/E2], and each appointment has an appointment date and notes.
- **Entity Pair:** `E1 = patient` -> `E2 = doctor`
- **Ground Truth:** `NO_RELATION` | **Predicted:** `1:N`
- **Class Probabilities:** `NO_RELATION`: 0.1709, `1:1`: 0.0320, `1:N`: 0.6710, `N:1`: 0.0403, `M:N`: 0.0762, `UNKNOWN`: 0.0095
- **Why It Failed:** Intervening associative entity `appointments` mediates `patient -> doctors`; model latched onto `can book multiple`.
- **Error Origin:** **Model limitation**

#### `pilot_009_s0_ent_2_ent_4` (`hospital`)
- **Original Paragraph:** Pharmacists fulfill prescriptions for patients at a clinic. A prescription lists one or more medications, and each medication has a drug code, generic name, and dosage.
- **Marked Sentence:** Pharmacists fulfill [E1]prescriptions[/E1] for patients at a [E2]clinic[/E2].
- **Entity Pair:** `E1 = prescription` -> `E2 = clinic`
- **Ground Truth:** `NO_RELATION` | **Predicted:** `N:1`
- **Class Probabilities:** `NO_RELATION`: 0.3630, `1:1`: 0.0198, `1:N`: 0.0614, `N:1`: 0.5073, `M:N`: 0.0387, `UNKNOWN`: 0.0099
- **Why It Failed:** Model keyed on `at a [E2]clinic[/E2]` (`N:1`) across intervening `patients`.
- **Error Origin:** **Model limitation**

#### `pilot_009_s0_ent_3_ent_4` (`hospital`)
- **Original Paragraph:** Pharmacists fulfill prescriptions for patients at a clinic. A prescription lists one or more medications, and each medication has a drug code, generic name, and dosage.
- **Marked Sentence:** Pharmacists fulfill prescriptions for [E1]patients[/E1] at a [E2]clinic[/E2].
- **Entity Pair:** `E1 = patient` -> `E2 = clinic`
- **Ground Truth:** `NO_RELATION` | **Predicted:** `N:1`
- **Class Probabilities:** `NO_RELATION`: 0.1586, `1:1`: 0.0204, `1:N`: 0.0227, `N:1`: 0.7628, `M:N`: 0.0216, `UNKNOWN`: 0.0140
- **Why It Failed:** Model keyed on `for [E1]patients[/E1] at a [E2]clinic[/E2]` (`N:1` `0.7628`) without `clinic` owning `patient` in schema.
- **Error Origin:** **Model limitation / Linguistic ambiguity**

#### `rel_exp_001_s1_ent_3_ent_1` (`ride_sharing`)
- **Original Paragraph:** A driver operates exactly one active vehicle, and each vehicle is registered to a single driver. A passenger requests multiple rides, and each ride is assigned to one driver. Each ride produces one receipt, and each receipt corresponds to a single ride.
- **Marked Sentence:** A [E1]passenger[/E1] requests multiple rides, and each ride is assigned to one [E2]driver[/E2].
- **Entity Pair:** `E1 = passenger` -> `E2 = driver`
- **Ground Truth:** `NO_RELATION` | **Predicted:** `1:N`
- **Class Probabilities:** `NO_RELATION`: 0.2267, `1:1`: 0.0891, `1:N`: 0.4755, `N:1`: 0.1528, `M:N`: 0.0409, `UNKNOWN`: 0.0150
- **Why It Failed:** Intervening entity `rides` mediates `passenger -> driver`; model latched onto `requests multiple`.
- **Error Origin:** **Model limitation**

#### `rel_exp_002_s1_ent_5_ent_6` (`ride_sharing`)
- **Original Paragraph:** Drivers and passengers submit support tickets through dispatchers. Fleet managers oversee many drivers, while each driver belongs to one fleet zone.
- **Marked Sentence:** [E1]Fleet managers[/E1] oversee many drivers, while each driver belongs to one [E2]fleet zone[/E2].
- **Entity Pair:** `E1 = fleet_manager` -> `E2 = fleet_zone`
- **Ground Truth:** `NO_RELATION` | **Predicted:** `N:1`
- **Class Probabilities:** `NO_RELATION`: 0.1527, `1:1`: 0.0469, `1:N`: 0.0386, `N:1`: 0.7233, `M:N`: 0.0224, `UNKNOWN`: 0.0161
- **Why It Failed:** Intervening `drivers` mediates `fleet_manager -> fleet_zone`; model latched onto `belongs to one [E2]fleet zone[/E2]`.
- **Error Origin:** **Model limitation**

#### `rel_exp_004_s1_ent_3_ent_5` (`ride_sharing`)
- **Original Paragraph:** Every trip uses one promo code at most, while a promo code can apply to many trips. A city hub manages many charging stations, and each charging station serves multiple scooters.
- **Marked Sentence:** A [E1]city hub[/E1] manages many charging stations, and each charging station serves multiple [E2]scooters[/E2].
- **Entity Pair:** `E1 = city_hub` -> `E2 = scooter`
- **Ground Truth:** `NO_RELATION` | **Predicted:** `1:N`
- **Class Probabilities:** `NO_RELATION`: 0.1025, `1:1`: 0.0249, `1:N`: 0.7569, `N:1`: 0.0243, `M:N`: 0.0816, `UNKNOWN`: 0.0099
- **Why It Failed:** Intervening `charging stations` mediates `city_hub -> scooter`; model latched onto `manages many` / `serves multiple`.
- **Error Origin:** **Model limitation**

#### `rel_exp_007_s2_ent_5_ent_6` (`music_streaming`)
- **Original Paragraph:** Each track is assigned a single master recording, and each master recording represents one track. Multiple episodes are hosted by one podcast. Curators tag tracks with moods, and a mood can describe many tracks.
- **Marked Sentence:** [E1]Curators[/E1] tag tracks with [E2]moods[/E2], and a mood can describe many tracks.
- **Entity Pair:** `E1 = curator` -> `E2 = mood`
- **Ground Truth:** `NO_RELATION` | **Predicted:** `M:N`
- **Class Probabilities:** `NO_RELATION`: 0.2049, `1:1`: 0.0122, `1:N`: 0.1621, `N:1`: 0.0332, `M:N`: 0.5745, `UNKNOWN`: 0.0131
- **Why It Failed:** Intervening `tracks` mediates `curator -> mood`; model latched onto `many tracks` in second clause.
- **Error Origin:** **Model limitation**

#### `rel_exp_008_s0_ent_1_ent_2` (`music_streaming`)
- **Original Paragraph:** Producers and sound engineers collaborate on many sessions, and each session involves multiple producers. Every user account is linked to one subscription tier.
- **Marked Sentence:** [E1]Producers[/E1] and [E2]sound engineers[/E2] collaborate on many sessions, and each session involves multiple producers.
- **Entity Pair:** `E1 = producer` -> `E2 = sound_engineer`
- **Ground Truth:** `NO_RELATION` | **Predicted:** `M:N`
- **Class Probabilities:** `NO_RELATION`: 0.2617, `1:1`: 0.0180, `1:N`: 0.1762, `N:1`: 0.0395, `M:N`: 0.4891, `UNKNOWN`: 0.0156
- **Why It Failed:** Coordinated subjects `Producers and sound engineers` predicted `M:N` due to `collaborate on many`.
- **Error Origin:** **Model limitation**

### B. 1:N vs. M:N Boundary Confusion (9 errors)

#### `pilot_009_s2_ent_2_ent_5` (`hospital`)
- **Original Paragraph:** Pharmacists fulfill prescriptions for patients at a clinic. A prescription lists one or more medications, and each medication has a drug code, generic name, and dosage.
- **Marked Sentence:** A [E1]prescription[/E1] lists one or more [E2]medications[/E2], and each medication has a drug code, generic name, and dosage.
- **Entity Pair:** `E1 = prescription` -> `E2 = medication`
- **Ground Truth:** `M:N` | **Predicted:** `1:N`
- **Class Probabilities:** `NO_RELATION`: 0.0831, `1:1`: 0.0448, `1:N`: 0.7836, `N:1`: 0.0287, `M:N`: 0.0491, `UNKNOWN`: 0.0107
- **Why It Failed:** Text only states `A prescription lists one or more medications` (`1:N` surface form); `M:N` label assumes unstated reuse across prescriptions.
- **Error Origin:** **Annotation quality / Linguistic ambiguity**

#### `rel_exp_002_s0_ent_2_ent_3` (`ride_sharing`)
- **Original Paragraph:** Drivers and passengers submit support tickets through dispatchers. Fleet managers oversee many drivers, while each driver belongs to one fleet zone.
- **Marked Sentence:** Drivers and [E1]passengers[/E1] submit [E2]support tickets[/E2] through dispatchers.
- **Entity Pair:** `E1 = passenger` -> `E2 = support_ticket`
- **Ground Truth:** `1:N` | **Predicted:** `M:N`
- **Class Probabilities:** `NO_RELATION`: 0.2624, `1:1`: 0.0132, `1:N`: 0.1880, `N:1`: 0.0542, `M:N`: 0.4702, `UNKNOWN`: 0.0120
- **Why It Failed:** Plural `passengers submit support tickets` predicted `M:N` instead of `1:N` (missing explicit `each ticket belongs to one passenger`).
- **Error Origin:** **Linguistic ambiguity / Model limitation**

#### `rel_exp_002_s1_ent_5_ent_1` (`ride_sharing`)
- **Original Paragraph:** Drivers and passengers submit support tickets through dispatchers. Fleet managers oversee many drivers, while each driver belongs to one fleet zone.
- **Marked Sentence:** [E1]Fleet managers[/E1] oversee many [E2]drivers[/E2], while each driver belongs to one fleet zone.
- **Entity Pair:** `E1 = fleet_manager` -> `E2 = driver`
- **Ground Truth:** `1:N` | **Predicted:** `M:N`
- **Class Probabilities:** `NO_RELATION`: 0.1147, `1:1`: 0.0160, `1:N`: 0.3759, `N:1`: 0.0250, `M:N`: 0.4569, `UNKNOWN`: 0.0114
- **Why It Failed:** Two-clause structure (`oversee many ... while each ...`) triggered `M:N` (`0.4569`) over `1:N` (`0.3759`).
- **Error Origin:** **Cardinality confusion / Model limitation**

#### `rel_exp_006_s2_ent_3_ent_5` (`music_streaming`)
- **Original Paragraph:** A record label signs many artists, while each artist belongs to one record label. Listeners follow many podcasts, and each podcast can be followed by many listeners. Listeners stream tracks through smart speakers.
- **Marked Sentence:** [E1]Listeners[/E1] stream [E2]tracks[/E2] through smart speakers.
- **Entity Pair:** `E1 = listener` -> `E2 = track`
- **Ground Truth:** `M:N` | **Predicted:** `1:N`
- **Class Probabilities:** `NO_RELATION`: 0.2378, `1:1`: 0.0152, `1:N`: 0.4103, `N:1`: 0.0377, `M:N`: 0.2829, `UNKNOWN`: 0.0161
- **Why It Failed:** `Listeners stream tracks through smart speakers` lacks explicit quantifiers; predicted `1:N` instead of `M:N`.
- **Error Origin:** **Annotation quality / Linguistic ambiguity**

#### `rel_exp_009_s2_ent_4_ent_5` (`smart_agriculture`)
- **Original Paragraph:** A farm operates multiple greenhouses, and each greenhouse belongs to a single farm. Each greenhouse is controlled by one climate unit, and each climate unit serves only one greenhouse. Sensors record many telemetry readings, and each telemetry reading originates from one sensor.
- **Marked Sentence:** [E1]Sensors[/E1] record many [E2]telemetry readings[/E2], and each telemetry reading originates from one sensor.
- **Entity Pair:** `E1 = sensor` -> `E2 = telemetry_reading`
- **Ground Truth:** `1:N` | **Predicted:** `M:N`
- **Class Probabilities:** `NO_RELATION`: 0.0969, `1:1`: 0.0206, `1:N`: 0.1874, `N:1`: 0.0260, `M:N`: 0.6566, `UNKNOWN`: 0.0125
- **Why It Failed:** Two-clause `Sensors record many ... and each ... one sensor` misread as `M:N` (`0.6566`) despite explicit `one sensor`.
- **Error Origin:** **Model limitation / Cardinality confusion**

#### `rel_exp_012_s0_ent_1_ent_2` (`smart_agriculture`)
- **Original Paragraph:** A greenhouse grows multiple crop varieties, while each crop variety can be grown in many greenhouses. Each weather station logs many daily forecasts.
- **Marked Sentence:** A [E1]greenhouse[/E1] grows multiple [E2]crop varieties[/E2], while each crop variety can be grown in many greenhouses.
- **Entity Pair:** `E1 = greenhouse` -> `E2 = crop_variety`
- **Ground Truth:** `M:N` | **Predicted:** `1:N`
- **Class Probabilities:** `NO_RELATION`: 0.0606, `1:1`: 0.0260, `1:N`: 0.7781, `N:1`: 0.0204, `M:N`: 0.1039, `UNKNOWN`: 0.0109
- **Why It Failed:** Singular subject `A greenhouse grows multiple crop varieties` dominated over second clause `grown in many greenhouses`, yielding `1:N` (`0.7781`).
- **Error Origin:** **Model limitation / Cardinality confusion**

#### `rel_exp_014_s2_ent_4_ent_1` (`podcast_publishing`)
- **Original Paragraph:** Each episode belongs to one podcast. Guests appear on many episodes, and an episode can feature multiple guests. Sponsors fund episodes through ad campaigns.
- **Marked Sentence:** [E1]Sponsors[/E1] fund [E2]episodes[/E2] through ad campaigns.
- **Entity Pair:** `E1 = sponsor` -> `E2 = episode`
- **Ground Truth:** `M:N` | **Predicted:** `1:N`
- **Class Probabilities:** `NO_RELATION`: 0.3290, `1:1`: 0.0251, `1:N`: 0.4362, `N:1`: 0.0416, `M:N`: 0.1513, `UNKNOWN`: 0.0168
- **Why It Failed:** `Sponsors fund episodes through ad campaigns` lacks explicit quantifiers; predicted `1:N` instead of `M:N`.
- **Error Origin:** **Annotation quality / Linguistic ambiguity**

#### `rel_exp_018_s1_ent_3_ent_4` (`fitness_gym`)
- **Original Paragraph:** Every member belongs to one home club. Trainers lead many workout sessions, and each workout session is led by one trainer. Members and trainers use cardio machines.
- **Marked Sentence:** [E1]Trainers[/E1] lead many [E2]workout sessions[/E2], and each workout session is led by one trainer.
- **Entity Pair:** `E1 = trainer` -> `E2 = workout_session`
- **Ground Truth:** `1:N` | **Predicted:** `M:N`
- **Class Probabilities:** `NO_RELATION`: 0.0693, `1:1`: 0.0168, `1:N`: 0.1858, `N:1`: 0.0217, `M:N`: 0.6944, `UNKNOWN`: 0.0120
- **Why It Failed:** Two-clause `Trainers lead many ... and each ... led by one trainer` misread as `M:N` (`0.6944`).
- **Error Origin:** **Model limitation / Cardinality confusion**

#### `rel_exp_019_s1_ent_3_ent_4` (`fitness_gym`)
- **Original Paragraph:** Each membership plan covers one member at a time, and each member has one active membership plan. Nutritionists design meal plans for many members, and a member can follow multiple meal plans.
- **Marked Sentence:** [E1]Nutritionists[/E1] design [E2]meal plans[/E2] for many members, and a member can follow multiple meal plans.
- **Entity Pair:** `E1 = nutritionist` -> `E2 = meal_plan`
- **Ground Truth:** `1:N` | **Predicted:** `M:N`
- **Class Probabilities:** `NO_RELATION`: 0.0950, `1:1`: 0.0170, `1:N`: 0.4084, `N:1`: 0.0229, `M:N`: 0.4419, `UNKNOWN`: 0.0147
- **Why It Failed:** `Nutritionists design meal plans for many members` confused `1:N` (`0.4084`) with `M:N` (`0.4419`) due to `many`/`multiple` in second clause.
- **Error Origin:** **Cardinality confusion / Model limitation**

### C. UNKNOWN Misclassified in Multi-Entity Sentences (4 errors)

#### `rel_exp_006_s2_ent_5_ent_6` (`music_streaming`)
- **Original Paragraph:** A record label signs many artists, while each artist belongs to one record label. Listeners follow many podcasts, and each podcast can be followed by many listeners. Listeners stream tracks through smart speakers.
- **Marked Sentence:** Listeners stream [E1]tracks[/E1] through [E2]smart speakers[/E2].
- **Entity Pair:** `E1 = track` -> `E2 = smart_speaker`
- **Ground Truth:** `UNKNOWN` | **Predicted:** `M:N`
- **Class Probabilities:** `NO_RELATION`: 0.2550, `1:1`: 0.0205, `1:N`: 0.1028, `N:1`: 0.2584, `M:N`: 0.3420, `UNKNOWN`: 0.0212
- **Why It Failed:** Multi-entity sentence `Listeners stream tracks through smart speakers` caused `UNKNOWN` (`0.0212`) to collapse into `M:N`/`N:1`; all `UNKNOWN` training examples were 2-entity sentences.
- **Error Origin:** **Model limitation (training distribution)**

#### `rel_exp_007_s2_ent_5_ent_1` (`music_streaming`)
- **Original Paragraph:** Each track is assigned a single master recording, and each master recording represents one track. Multiple episodes are hosted by one podcast. Curators tag tracks with moods, and a mood can describe many tracks.
- **Marked Sentence:** [E1]Curators[/E1] tag [E2]tracks[/E2] with moods, and a mood can describe many tracks.
- **Entity Pair:** `E1 = curator` -> `E2 = track`
- **Ground Truth:** `UNKNOWN` | **Predicted:** `1:N`
- **Class Probabilities:** `NO_RELATION`: 0.0813, `1:1`: 0.0153, `1:N`: 0.5073, `N:1`: 0.0221, `M:N`: 0.3583, `UNKNOWN`: 0.0157
- **Why It Failed:** `Curators tag tracks with moods...` predicted `1:N` (`0.5073`) instead of `UNKNOWN` (`0.0157`).
- **Error Origin:** **Model limitation (training distribution)**

#### `rel_exp_018_s2_ent_1_ent_5` (`fitness_gym`)
- **Original Paragraph:** Every member belongs to one home club. Trainers lead many workout sessions, and each workout session is led by one trainer. Members and trainers use cardio machines.
- **Marked Sentence:** [E1]Members[/E1] and trainers use [E2]cardio machines[/E2].
- **Entity Pair:** `E1 = member` -> `E2 = cardio_machine`
- **Ground Truth:** `UNKNOWN` | **Predicted:** `M:N`
- **Class Probabilities:** `NO_RELATION`: 0.3199, `1:1`: 0.0118, `1:N`: 0.1893, `N:1`: 0.0600, `M:N`: 0.4047, `UNKNOWN`: 0.0143
- **Why It Failed:** Coordinated subject `Members and trainers use cardio machines` predicted `M:N` (`0.4047`) instead of `UNKNOWN` (`0.0143`).
- **Error Origin:** **Model limitation (training distribution)**

#### `rel_exp_018_s2_ent_3_ent_5` (`fitness_gym`)
- **Original Paragraph:** Every member belongs to one home club. Trainers lead many workout sessions, and each workout session is led by one trainer. Members and trainers use cardio machines.
- **Marked Sentence:** Members and [E1]trainers[/E1] use [E2]cardio machines[/E2].
- **Entity Pair:** `E1 = trainer` -> `E2 = cardio_machine`
- **Ground Truth:** `UNKNOWN` | **Predicted:** `M:N`
- **Class Probabilities:** `NO_RELATION`: 0.1726, `1:1`: 0.0189, `1:N`: 0.2299, `N:1`: 0.1541, `M:N`: 0.3918, `UNKNOWN`: 0.0329
- **Why It Failed:** Second subject in `Members and trainers use cardio machines` predicted `M:N` (`0.3918`) instead of `UNKNOWN` (`0.0329`).
- **Error Origin:** **Model limitation (training distribution)**

### D. N:1 / 1:N / 1:1 Direction & Quantifier Confusion (6 errors)

#### `pilot_002_s3_ent_5_ent_2` (`hospital`)
- **Original Paragraph:** A hospital employs many doctors, and each doctor belongs to one medical department. A patient can book multiple appointments with doctors, and each appointment has an appointment date and notes.
- **Marked Sentence:** A patient can book multiple [E1]appointments[/E1] with [E2]doctors[/E2], and each appointment has an appointment date and notes.
- **Entity Pair:** `E1 = appointment` -> `E2 = doctor`
- **Ground Truth:** `N:1` | **Predicted:** `1:N`
- **Class Probabilities:** `NO_RELATION`: 0.2746, `1:1`: 0.0747, `1:N`: 0.3925, `N:1`: 0.1337, `M:N`: 0.1139, `UNKNOWN`: 0.0106
- **Why It Failed:** `book multiple [E1]appointments[/E1] with [E2]doctors[/E2]` lacks `one doctor` quantifier; `appointments` plural pulled toward `1:N` (`0.3925`).
- **Error Origin:** **Linguistic ambiguity**

#### `pilot_009_s0_ent_1_ent_4` (`hospital`)
- **Original Paragraph:** Pharmacists fulfill prescriptions for patients at a clinic. A prescription lists one or more medications, and each medication has a drug code, generic name, and dosage.
- **Marked Sentence:** [E1]Pharmacists[/E1] fulfill prescriptions for patients at a [E2]clinic[/E2].
- **Entity Pair:** `E1 = pharmacist` -> `E2 = clinic`
- **Ground Truth:** `N:1` | **Predicted:** `NO_RELATION`
- **Class Probabilities:** `NO_RELATION`: 0.7198, `1:1`: 0.0228, `1:N`: 0.1190, `N:1`: 0.0906, `M:N`: 0.0356, `UNKNOWN`: 0.0122
- **Why It Failed:** `Pharmacists ... at a clinic` spans 2 intervening entities (`prescriptions`, `patients`), looking like `NO_RELATION` (`0.7198`).
- **Error Origin:** **Annotation quality / Long-distance ambiguity**

#### `pilot_009_s0_ent_2_ent_3` (`hospital`)
- **Original Paragraph:** Pharmacists fulfill prescriptions for patients at a clinic. A prescription lists one or more medications, and each medication has a drug code, generic name, and dosage.
- **Marked Sentence:** Pharmacists fulfill [E1]prescriptions[/E1] for [E2]patients[/E2] at a clinic.
- **Entity Pair:** `E1 = prescription` -> `E2 = patient`
- **Ground Truth:** `N:1` | **Predicted:** `1:N`
- **Class Probabilities:** `NO_RELATION`: 0.3230, `1:1`: 0.0241, `1:N`: 0.3638, `N:1`: 0.1416, `M:N`: 0.1386, `UNKNOWN`: 0.0088
- **Why It Failed:** `fulfill [E1]prescriptions[/E1] for [E2]patients[/E2]` lacks `one patient` quantifier; predicted `1:N` (`0.3638`) over `NO_RELATION` (`0.3230`).
- **Error Origin:** **Linguistic ambiguity**

#### `rel_exp_001_s0_ent_1_ent_2` (`ride_sharing`)
- **Original Paragraph:** A driver operates exactly one active vehicle, and each vehicle is registered to a single driver. A passenger requests multiple rides, and each ride is assigned to one driver. Each ride produces one receipt, and each receipt corresponds to a single ride.
- **Marked Sentence:** A [E1]driver[/E1] operates exactly one active [E2]vehicle[/E2], and each vehicle is registered to a single driver.
- **Entity Pair:** `E1 = driver` -> `E2 = vehicle`
- **Ground Truth:** `1:1` | **Predicted:** `1:N`
- **Class Probabilities:** `NO_RELATION`: 0.0635, `1:1`: 0.3496, `1:N`: 0.4895, `N:1`: 0.0441, `M:N`: 0.0311, `UNKNOWN`: 0.0223
- **Why It Failed:** `operates exactly one ... registered to a single` predicted `1:N` (`0.4895`) over `1:1` (`0.3496`).
- **Error Origin:** **Model limitation**

#### `rel_exp_004_s0_ent_1_ent_2` (`ride_sharing`)
- **Original Paragraph:** Every trip uses one promo code at most, while a promo code can apply to many trips. A city hub manages many charging stations, and each charging station serves multiple scooters.
- **Marked Sentence:** Every [E1]trip[/E1] uses one [E2]promo code[/E2] at most, while a promo code can apply to many trips.
- **Entity Pair:** `E1 = trip` -> `E2 = promo_code`
- **Ground Truth:** `N:1` | **Predicted:** `1:1`
- **Class Probabilities:** `NO_RELATION`: 0.0526, `1:1`: 0.6730, `1:N`: 0.1650, `N:1`: 0.0467, `M:N`: 0.0473, `UNKNOWN`: 0.0155
- **Why It Failed:** `Every trip uses one promo code at most` triggered `1:1` (`0.6730`), ignoring `while a promo code can apply to many trips`.
- **Error Origin:** **Cardinality confusion / Model limitation**

#### `rel_exp_014_s2_ent_1_ent_5` (`podcast_publishing`)
- **Original Paragraph:** Each episode belongs to one podcast. Guests appear on many episodes, and an episode can feature multiple guests. Sponsors fund episodes through ad campaigns.
- **Marked Sentence:** Sponsors fund [E1]episodes[/E1] through [E2]ad campaigns[/E2].
- **Entity Pair:** `E1 = episode` -> `E2 = ad_campaign`
- **Ground Truth:** `N:1` | **Predicted:** `M:N`
- **Class Probabilities:** `NO_RELATION`: 0.2590, `1:1`: 0.0214, `1:N`: 0.2664, `N:1`: 0.0883, `M:N`: 0.3516, `UNKNOWN`: 0.0133
- **Why It Failed:** `Sponsors fund [E1]episodes[/E1] through [E2]ad campaigns[/E2]` lacks explicit `one ad campaign` quantifier; predicted `M:N` (`0.3516`).
- **Error Origin:** **Annotation quality / Linguistic ambiguity**

### E. Multi-Subject / Prepositional `through` False NO_RELATION (3 errors)

#### `rel_exp_002_s0_ent_1_ent_3` (`ride_sharing`)
- **Original Paragraph:** Drivers and passengers submit support tickets through dispatchers. Fleet managers oversee many drivers, while each driver belongs to one fleet zone.
- **Marked Sentence:** [E1]Drivers[/E1] and passengers submit [E2]support tickets[/E2] through dispatchers.
- **Entity Pair:** `E1 = driver` -> `E2 = support_ticket`
- **Ground Truth:** `1:N` | **Predicted:** `NO_RELATION`
- **Class Probabilities:** `NO_RELATION`: 0.4301, `1:1`: 0.0155, `1:N`: 0.1948, `N:1`: 0.0562, `M:N`: 0.2918, `UNKNOWN`: 0.0117
- **Why It Failed:** `[E1]Drivers[/E1] and passengers submit [E2]support tickets[/E2] through dispatchers` predicted `NO_RELATION` (`0.4301`) due to intervening coordinated noun + `through`.
- **Error Origin:** **Model limitation**

#### `rel_exp_002_s0_ent_3_ent_4` (`ride_sharing`)
- **Original Paragraph:** Drivers and passengers submit support tickets through dispatchers. Fleet managers oversee many drivers, while each driver belongs to one fleet zone.
- **Marked Sentence:** Drivers and passengers submit [E1]support tickets[/E1] through [E2]dispatchers[/E2].
- **Entity Pair:** `E1 = support_ticket` -> `E2 = dispatcher`
- **Ground Truth:** `N:1` | **Predicted:** `NO_RELATION`
- **Class Probabilities:** `NO_RELATION`: 0.3469, `1:1`: 0.0174, `1:N`: 0.0872, `N:1`: 0.2618, `M:N`: 0.2761, `UNKNOWN`: 0.0106
- **Why It Failed:** `submit [E1]support tickets[/E1] through [E2]dispatchers[/E2]` predicted `NO_RELATION` (`0.3469`) with flat probs across `NO_RELATION`/`M:N`/`N:1`.
- **Error Origin:** **Model limitation / Linguistic ambiguity**

#### `rel_exp_014_s2_ent_4_ent_5` (`podcast_publishing`)
- **Original Paragraph:** Each episode belongs to one podcast. Guests appear on many episodes, and an episode can feature multiple guests. Sponsors fund episodes through ad campaigns.
- **Marked Sentence:** [E1]Sponsors[/E1] fund episodes through [E2]ad campaigns[/E2].
- **Entity Pair:** `E1 = sponsor` -> `E2 = ad_campaign`
- **Ground Truth:** `1:N` | **Predicted:** `NO_RELATION`
- **Class Probabilities:** `NO_RELATION`: 0.4343, `1:1`: 0.0223, `1:N`: 0.2640, `N:1`: 0.0483, `M:N`: 0.2167, `UNKNOWN`: 0.0145
- **Why It Failed:** `[E1]Sponsors[/E1] fund episodes through [E2]ad campaigns[/E2]` predicted `NO_RELATION` (`0.4343`) across intervening `episodes`.
- **Error Origin:** **Model limitation**
