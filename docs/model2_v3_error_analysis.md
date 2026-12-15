# Model 2 v3 Candidate A — Focused Error Analysis

This report compares production **Model 2 v2** (`models/relation_distilbert_v2/best_model`), **`v3_cand_a`** (`models/relation_distilbert_v3_cand_a/best_model`, Batch 002 weight `1.0`), and **`v3_cand_b`** (`models/relation_distilbert_v3_cand_b/best_model`, Batch 002 weight `4.0`).

---

## 1. Investigation of Candidate A Regressions

### 1.1 Airline (`passenger → flight`): `M:N` → `1:N` *(Genuine Classification Error)*
- **Sentence:** `"A passenger can book multiple flights, and each flight can carry many passengers."`
- **Strategy E pairs:**
  - Clause 0 (`forward`): `"A [E1]passenger[/E1] can book multiple [E2]flights[/E2], and each flight can carry many passengers."`
  - Clause 1 (`reverse`): `"A passenger can book multiple flights, and each [E1]flight[/E1] can carry many [E2]passengers[/E2]."`
- **Probabilities & Predictions (`0.55` threshold):**

| Model | Clause | Raw Top (Conf) | `NO_REL` | `1:1` | `1:N` | `N:1` | `M:N` | `UNKNOWN` | Strategy E (Pre → Final) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `v2` | 0 `[fwd]` | `1:N` (`0.5944`) | 0.0458 | 0.0132 | 0.5944 | 0.0081 | 0.3284 | 0.0101 | `M:N` → **`M:N` (`0.6498`)** |
| `v2` | 1 `[rev]` | `M:N` (`0.6498`) | 0.1870 | 0.0152 | 0.0362 | 0.0998 | 0.6498 | 0.0119 | |
| `v3_cand_a` | 0 `[fwd]` | `1:N` (`0.7186`) | 0.0240 | 0.0090 | 0.7186 | 0.0047 | 0.2267 | 0.0170 | `1:N` → **`1:N` (`0.7186`)** |
| `v3_cand_a` | 1 `[rev]` | **`NO_REL` (`0.5838`)** | **0.5838** | 0.0128 | 0.0723 | 0.0166 | 0.2934 | 0.0211 | |
| `v3_cand_b` | 0 `[fwd]` | `1:N` (`0.5095`) | 0.0754 | 0.0178 | 0.5095 | 0.0200 | 0.3339 | 0.0435 | `M:N` → **`M:N` (`0.6943`)** |
| `v3_cand_b` | 1 `[rev]` | `M:N` (`0.6943`) | 0.0812 | 0.0175 | 0.1370 | 0.0387 | 0.6943 | 0.0314 | |

- **Origin:** **Classification error** in `v3_cand_a` on Clause 1 (`M:N 0.6498` → `NO_RELATION 0.5838`), leaving only Clause 0's `1:N (0.7186)`. Orientation and Strategy E reconciliation behaved correctly.

### 1.2 Book–Page–Line (`line → word`): `1:N` → `UNKNOWN` *(Strict Text-Groundedness Shift)*
- **Marked input:** `"A [E1]line[/E1] has many [E2]words[/E2]."` (single clause, `forward`)
- **Probabilities:**
  - `v2`: `1:N (0.8394)` (`UNKNOWN: 0.0275`) → Pre `1:N` → Final **`1:N` (`0.8394`)**
  - `v3_cand_a`: **`UNKNOWN (0.4753)`** (`1:N: 0.4108`, `NO_REL: 0.0173`, `M:N: 0.0622`) → Pre `UNKNOWN` → Final **`UNKNOWN` (`0.4753`)**
  - `v3_cand_b`: **`UNKNOWN (0.6067)`** (`1:N: 0.2115`) → Pre `UNKNOWN` → Final **`UNKNOWN` (`0.6067`)**
- **Origin:** Model classification shift **before** thresholding (`argmax` itself became `UNKNOWN`). Under strict text-groundedness (Batch 002 `MRB002-19`: *"A vineyard cultivates multiple grape parcels"* → `UNKNOWN`), `"A line has many words."` omits whether a word belongs to one or many lines, so `UNKNOWN` is actually policy-consistent—even though the demo prompt implicitly assumes `1:N`.

### 1.3 Book–Page–Line (`word → token`): `1:1` → `UNKNOWN` *(Strict Text-Groundedness Shift)*
- **Marked input:** `"A [E1]word[/E1] has only one [E2]token[/E2]."` (single clause, `forward`)
- **Probabilities:**
  - `v2`: `1:1 (0.6576)` (`1:N: 0.1240`, `N:1: 0.0887`, `UNKNOWN: 0.0508`) → Pre `1:1` → Final **`1:1` (`0.6576`)**
  - `v3_cand_a`: **`UNKNOWN (0.5336)`** (`1:1: 0.3076`, `1:N: 0.0837`) → Pre `UNKNOWN` → Final **`UNKNOWN` (`0.5336`)**
  - `v3_cand_b`: **`UNKNOWN (0.4268)`** (`1:1: 0.3005`) → Pre `UNKNOWN` → Final **`UNKNOWN` (`0.4268`)**
- **Origin:** Model classification shift **before** thresholding (`argmax` became `UNKNOWN`), driven by Batch 002's one-sided-constraint `UNKNOWN` examples (`MRB002-03`, `MRB002-21`).

---

## 2. Investigation of Candidate A Improvements

- **Library (`member → book`):** `v2` (`UNKNOWN` `0.5473` from `1:N 0.5473` / `M:N 0.4089`) → `v3_cand_a` (**`M:N 0.8376`**: Clause 0 `M:N 0.6209`, Clause 1 `M:N 0.8376`). Plausibly explained by Batch 002's `5` clean bidirectional `M:N` examples (`MRB002-02`, `08`, `10`, `16`, `23`).
- **Batch 001 `UNKNOWN` recognition (`0/12 → 3/12`, `Precision = 1.000`):** Batch 002 more than doubled `UNKNOWN` training examples (`8 → 18`) and introduced unquantified-verb and one-sided-constraint `UNKNOWN` patterns.
- **Reduced directional errors (`v2_test`: `13 → 3`; `v2_val`: `10 → 8`; Batch 001: `5 → 4`) & Macro F1 gains (`Batch 001`: `0.5734 → 0.7114`, `v2_val`: `0.7226 → 0.7254`, `v2_test`: `0.7338 → 0.7471`):** Batch 002's contrastive `1:N` / `N:1` / `1:1` / `M:N` pairs sharpened directional boundaries (`1:1` reached `3/3` on Batch 001; `M:N` F1 rose from `0.571 → 0.800` on `v2_val`).

---

## 3. v3 Training Distribution & Conflicts

| Class | `v2_train` (`434`) | `Batch 002` (`30`) | `v3_train` (`464`) |
|---|---:|---:|---:|
| `NO_RELATION` | 117 | 3 | 120 |
| `N:1` | 109 | 4 | 113 |
| `1:N` | 106 | 5 | 111 |
| `M:N` | 72 | 5 | 77 |
| `1:1` | 22 | 3 | 25 |
| `UNKNOWN` | 8 | 10 | 18 |

- **Effective contribution:** In `v3_cand_a` (`weight=1.0`), Batch 002 is `30/464` (`6.5%`) of examples, but accounts for `10/18` (`55.6%`) of `UNKNOWN` examples. In `v3_cand_b` (`weight=4.0`), Batch 002 represents `120/554` (`21.7%`) of effective loss weight.
- **`sqrt_balanced` × `sample_weight` interaction:** Because `UNKNOWN` has the smallest support (`18/464`), `sqrt_balanced` already gives `UNKNOWN` the highest class weight (`~2.07` vs. `NO_RELATION ~0.80`). Multiplying by `4.0` in `v3_cand_b` gives Batch 002 `UNKNOWN` rows an `~8.3x` gradient multiplier, collapsing confidence across directional classes.
- **Direct label conflict with `v2` synthetic drafts:** **`36 / 72` (`50.0%`)** of `v2_train`'s `M:N` rows lack any explicit quantifier (e.g., *"Analysts investigate [E1]incidents[/E1] across [E2]endpoints[/E2]."*), directly contradicting Batch 002's strict text-grounded `UNKNOWN` policy. This explains why `6` bare-plural `UNKNOWN` rows in Batch 001 are still predicted as `M:N`.

---

## 4. Ranked Next Experiments & Trade-Offs

1. **Targeted label cleaning / re-adjudication of conflicting `v2` synthetic draft rows (Highest Priority):**
   - *Why:* Resolving the `36` unquantified `M:N` rows (and similar unquantified `1:N` rows) in `v2_train` removes the label contradiction causing `6` false `M:N` predictions on Batch 001 without needing aggressive sample weighting.
   - *Trade-off:* Requires manual review/filtering of `v2_train`, but yields clean supervision.
2. **Additional human-verified contrastive batches (Batch 003+) at `1.0x` weight (High Priority):**
   - *Why:* `30` human examples (`10` `UNKNOWN`) is still small; adding `60–100` human-verified examples (including `1:N` and `1:1` vs. `UNKNOWN` and passive reciprocal `M:N`) naturally outnumbers noisy drafts without distorting confidence.
   - *Trade-off:* Annotation effort, zero risk of `4.0x` confidence collapse.
3. **Intermediate sample weighting (`1.5x–2.0x`) without `4.0x` spike (Low–Medium Priority):**
   - *Why:* Might recover a bit more `UNKNOWN` recall than `1.0x` without `4.0x`'s collapse, **but** cannot fix the `36` contradictory `v2` `M:N` rows.
4. **Strategy E model-specific adjustment (Not Recommended now):**
   - Strategy E's logic (`_reconcile_clause_predictions`, `0.55` threshold) worked as designed on every case; the `Airline` regression was a Model 2 Clause 1 `NO_RELATION` prediction, not a Strategy E bug.

---

## 5. Final Decision

**Keep `v2` as the production default model.** `v3_cand_a` is **ready for further controlled testing** (and is strictly preferable to `v3_cand_b`), but should **not** replace `v2` in production until (a) the `Airline` Clause 1 `NO_RELATION` regression is resolved, (b) conflicting bare-plural `v2` draft labels are cleaned, and (c) the product team decides whether one-sided sentences like `"A line has many words."` should be treated as `UNKNOWN` (strict text-groundedness + interactive clarification per `docs/unknown-cardinality-ux-requirements.md`) or `1:N`.
