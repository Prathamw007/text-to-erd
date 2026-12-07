"""Feature set definitions for Model 2 (Mendeley relationship existence baseline)."""

from __future__ import annotations

LOCAL_COOCCURRENCE_FEATURES: list[str] = [
    "appear_a",
    "apepar_b",  # Original column spelling in Mendeley CSVs
    "both",
    "sum",
    "both_a",
    "both_b",
    "both_a_b",
    "window_3",
    "window_5",
]

LOCAL_SYNTAX_ROLE_FEATURES: list[str] = [
    "actor_a",
    "actor_b",
    "action_a",
    "action_b",
    "benefit_a",
    "benefit_b",
    "sub_obj",
    "obj_sub",
    "obj_obj",
    "sub_sub",
    "and_or_btw",
    "common_firends",  # Original column spelling in Mendeley CSVs
]

LOCAL_FEATURES: list[str] = LOCAL_COOCCURRENCE_FEATURES + LOCAL_SYNTAX_ROLE_FEATURES

EMBEDDING_FEATURES: list[str] = [
    "similarity_a",  # Project-local Word2Vec cosine similarity
    "similarity_b",  # Pretrained spaCy en_core_web_lg vector similarity
]

EXTERNAL_GRAPH_FEATURES: list[str] = [
    "similarity_prev_1",
    "similarity_prev_2",
    "similarity_prev_3",
    "sim_a_prev_1",
    "sim_b_prev_1",
    "sim_a_prev_2",
    "sim_b_prev_2",
    "sim_a_prev_3",
    "sim_b_prev_3",
    "sim_avg_3_rel",
]

FULL_FEATURES: list[str] = (
    LOCAL_FEATURES + EMBEDDING_FEATURES + EXTERNAL_GRAPH_FEATURES
)

FEATURE_SETS: dict[str, list[str]] = {
    "local": LOCAL_FEATURES,
    "full": FULL_FEATURES,
}
