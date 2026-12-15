# Audit of the Remaining 20 Legacy `M:N` Records (`v2/train.jsonl`)

This report inspects the **20** unreviewed flagged `M:N` records in `data/processed/relation_transformer_v2/train.jsonl` (excluding the **16** records already reviewed and adjudicated as `UNKNOWN` in `data/annotation/m2_mn_legacy_audit.csv`).

---

## 1. Category Summary

| Audit Group | Count |
|---|---:|
| **Clearly `UNKNOWN` under agreed policy** | **20** |
| **Potentially valid `M:N`** | **0** |
| **Needs further adjudication** | **0** |

---

## 2. Complete Inspection of All 20 Remaining Records

| # | `pair_id` | Original Sentence | `entity_a → entity_b` | Relationship Established? | `A → B` Evidence | `B → A` Evidence | Justified `M:N`? | Assessment |
|---:|---|---|---|---|---|---|---|---|
| 1 | `rel_exp_084_s0_ent_1_ent_3` | Donors and sponsors contribute through pledge drives. | `donor → pledge_drive` | Yes (`contribute through`) | None (bare plurals) | None | No | Clearly `UNKNOWN` |
| 2 | `rel_exp_084_s0_ent_2_ent_3` | Donors and sponsors contribute through pledge drives. | `sponsor → pledge_drive` | Yes (`contribute through`) | None (bare plurals) | None | No | Clearly `UNKNOWN` |
| 3 | `rel_exp_092_s0_ent_1_ent_3` | Directors and cinematographers collaborate on scenes. | `director → scene` | Yes (`collaborate on`) | None (bare plurals) | None | No | Clearly `UNKNOWN` |
| 4 | `rel_exp_092_s0_ent_2_ent_3` | Directors and cinematographers collaborate on scenes. | `cinematographer → scene` | Yes (`collaborate on`) | None (bare plurals) | None | No | Clearly `UNKNOWN` |
| 5 | `exp_023_s0_ent_1_ent_2` | Maintenance crews withdraw spare parts from stockrooms for repair jobs. | `maintenance crew → spare part` | Yes (`withdraw`) | None (bare plurals) | None | No | Clearly `UNKNOWN` |
| 6 | `exp_023_s0_ent_2_ent_4` | Maintenance crews withdraw spare parts from stockrooms for repair jobs. | `spare part → repair job` | Yes (`for repair jobs`) | None (bare plurals) | None | No | Clearly `UNKNOWN` |
| 7 | `rel_exp_032_s0_ent_1_ent_3` | Streamers and viewers donate to charity campaigns. | `streamer → charity_campaign` | Yes (`donate to`) | None (bare plurals) | None | No | Clearly `UNKNOWN` |
| 8 | `rel_exp_032_s0_ent_2_ent_3` | Streamers and viewers donate to charity campaigns. | `viewer → charity_campaign` | Yes (`donate to`) | None (bare plurals) | None | No | Clearly `UNKNOWN` |
| 9 | `exp_007_s0_ent_2_ent_3` | Dispatchers assign ambulances to emergency calls received from callers. | `ambulance → emergency call` | Yes (`assign ... to`) | None (bare plurals) | None | No | Clearly `UNKNOWN` |
| 10 | `exp_032_s2_ent_5_ent_2` | Chefs prepare catering platters for catering events, tracking a platter name and serving size. | `catering platter → catering event` | Yes (`for`) | None (bare plurals) | None | No | Clearly `UNKNOWN` |
| 11 | `exp_038_s2_ent_6_ent_2` | Attendees register for tech conferences with a badge ID and ticket tier. | `attendee → tech conference` | Yes (`register for`) | None (bare plurals) | None | No | Clearly `UNKNOWN` |
| 12 | `exp_020_s0_ent_1_ent_2` | Members book hot desks and meeting rooms across coworking locations. | `member → hot desk` | Yes (`book`) | None (bare plurals) | None | No | Clearly `UNKNOWN` |
| 13 | `exp_020_s0_ent_1_ent_3` | Members book hot desks and meeting rooms across coworking locations. | `member → meeting room` | Yes (`book`) | None (bare plurals) | None | No | Clearly `UNKNOWN` |
| 14 | `exp_015_s0_ent_2_ent_3` | Partner libraries exchange rare volumes through interlibrary transfers. | `rare volume → interlibrary transfer` | Yes (`exchange ... through`) | None (bare plurals) | None | No | Clearly `UNKNOWN` |
| 15 | `rel_exp_044_s0_ent_1_ent_3` | Reporters and photographers cover stories for editors. | `reporter → story` | Yes (`cover`) | None (bare plurals) | None | No | Clearly `UNKNOWN` |
| 16 | `rel_exp_044_s0_ent_2_ent_3` | Reporters and photographers cover stories for editors. | `photographer → story` | Yes (`cover`) | None (bare plurals) | None | No | Clearly `UNKNOWN` |
| 17 | `rel_exp_028_s0_ent_1_ent_3` | Buyers and sellers sign closing documents through escrow agents. | `buyer → closing_document` | Yes (`sign`) | None (bare plurals) | None | No | Clearly `UNKNOWN` |
| 18 | `rel_exp_028_s0_ent_2_ent_3` | Buyers and sellers sign closing documents through escrow agents. | `seller → closing_document` | Yes (`sign`) | None (bare plurals) | None | No | Clearly `UNKNOWN` |
| 19 | `exp_039_s0_ent_3_ent_4` | Promoters book concert venues for live concerts by bands. | `live concert → band` | Yes (`by`) | None (bare plurals) | None | No | Clearly `UNKNOWN` |
| 20 | `exp_018_s0_ent_2_ent_3` | Tour operators publish guided tours led by certified guides. | `guided tour → guide` | Yes (`led by`) | None (bare plurals) | None | No | Clearly `UNKNOWN` |

---

## 3. Recommendation

- **All 20 remaining records can safely be changed from `M:N` to `UNKNOWN`** in a future cleaned `v3` dataset build (leaving the original `v2/train.jsonl` untouched).
- **Exceptions requiring further human judgment:** **None (`0/20`)** — every record uses bare generic plurals with no per-instance quantifiers in either direction, matching the exact pattern already adjudicated as `UNKNOWN` in `m2_mn_legacy_audit.csv`, Batch 001, and Batch 002.
