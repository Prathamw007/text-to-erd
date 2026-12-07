"""Weak binary label generation from Gold standard - Classes.xlsx."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import openpyxl
import pandas as pd

from .preprocessing import PROJECT_SPECS, normalize_phrase, stem_phrase


def load_gold_standard_classes(xlsx_path: Path) -> dict[str, list[str]]:
    """Load per-project gold-standard conceptual class names from Excel (read-only)."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()

    if not rows:
        return {}

    headers = [str(h).strip() if h is not None else "" for h in rows[0]]
    col_to_project: dict[int, str] = {}
    for project, spec in PROJECT_SPECS.items():
        excel_col = spec["excel_col"]
        if excel_col in headers:
            col_to_project[headers.index(excel_col)] = project

    gold: dict[str, list[str]] = {p: [] for p in PROJECT_SPECS}
    for row in rows[1:]:
        for col_idx, project in col_to_project.items():
            if col_idx < len(row) and row[col_idx] is not None:
                val = str(row[col_idx]).strip()
                if val:
                    gold[project].append(val)
    return gold


def detect_stem_collisions(phrases: list[str]) -> dict[str, list[str]]:
    """Identify distinct normalized phrases that collapse to the same Porter stem."""
    by_stem: dict[str, set[str]] = defaultdict(set)
    for phrase in phrases:
        norm = normalize_phrase(phrase)
        stem = stem_phrase(phrase)
        if norm and stem:
            by_stem[stem].add(norm)
    return {
        stem: sorted(norms)
        for stem, norms in sorted(by_stem.items())
        if len(norms) > 1
    }


def assign_weak_labels(
    df: pd.DataFrame, gold_classes_by_project: dict[str, list[str]]
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Assign weak binary labels (1 = matched in gold class list, 0 = unmatched).

    Matching priority:
      1. Exact normalized phrase match (`exact_normalized`)
      2. Porter-stemmed phrase fallback (`stemmed_match`)
      3. Otherwise 0 (`unmatched`)

    Returns the labeled DataFrame and an audit dict documenting stemming collisions.
    """
    labeled = df.copy()
    targets: list[int] = []
    match_types: list[str] = []
    matched_gold_terms: list[str] = []

    gold_lookup: dict[str, tuple[dict[str, str], dict[str, list[str]]]] = {}
    gold_stem_collisions: dict[str, dict[str, list[str]]] = {}

    for project, raw_terms in gold_classes_by_project.items():
        norm_map: dict[str, str] = {}
        stem_map: dict[str, list[str]] = defaultdict(list)
        for term in raw_terms:
            norm = normalize_phrase(term)
            stem = stem_phrase(term)
            if norm:
                norm_map[norm] = term
            if stem:
                stem_map[stem].append(term)
        gold_lookup[project] = (norm_map, dict(stem_map))
        collisions = detect_stem_collisions(raw_terms)
        if collisions:
            gold_stem_collisions[project] = collisions

    candidate_stem_collisions: dict[str, dict[str, list[str]]] = {}
    for project, group in labeled.groupby("project"):
        collisions = detect_stem_collisions(group["normalized_phrase"].tolist())
        if collisions:
            candidate_stem_collisions[str(project)] = collisions

    for _, row in labeled.iterrows():
        project = str(row["project"])
        norm = str(row["normalized_phrase"])
        stem = str(row["stemmed_phrase"])
        norm_map, stem_map = gold_lookup.get(project, ({}, {}))

        if norm in norm_map:
            targets.append(1)
            match_types.append("exact_normalized")
            matched_gold_terms.append(norm_map[norm])
        elif stem in stem_map:
            targets.append(1)
            match_types.append("stemmed_match")
            matched_gold_terms.append("; ".join(stem_map[stem]))
        else:
            targets.append(0)
            match_types.append("unmatched")
            matched_gold_terms.append("")

    labeled["target"] = targets
    labeled["label_match_type"] = match_types
    labeled["matched_gold_term"] = matched_gold_terms

    audit = {
        "gold_stem_collisions": gold_stem_collisions,
        "candidate_stem_collisions": candidate_stem_collisions,
        "match_type_counts": labeled["label_match_type"].value_counts().to_dict(),
    }
    return labeled, audit
