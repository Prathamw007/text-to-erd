"""Read-only Mendeley dataset loader and reconciled ground-truth label builder."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .features import FULL_FEATURES

DEFAULT_MENDELEY_ROOT = Path(
    "data/raw/Experimental Material - From User Stories to Domain Models Recommending Relationships between Entities"
)

MENDELEY_PROJECT_SPECS: dict[str, dict[str, str]] = {
    "camperplus": {
        "dataset": "Datasets/camperplus.csv",
        "entities": "Entities/Campers_tags.csv",
        "taggings": "Taggings/_Class Diagram tagging V2 - Camperplus.csv",
        "entity1_col": "aaEntity_1",
    },
    "datahub": {
        "dataset": "Datasets/datahub.csv",
        "entities": "Entities/datahub_tags.csv",
        "taggings": "Taggings/_Class Diagram tagging V2 - Datahub.csv",
        "entity1_col": "aaEntity_1",
    },
    "frictionless": {
        "dataset": "Datasets/frictionless.csv",
        "entities": "Entities/frictionless_tags.csv",
        "taggings": "Taggings/_Class Diagram tagging V2 - frictionless.csv",
        "entity1_col": "aEntity_1",
    },
    "planningpoker": {
        "dataset": "Datasets/planingpoker.csv",
        "entities": "Entities/planingpoker_tags.csv",
        "taggings": "Taggings/_Class Diagram tagging V2 - Planning Poker.csv",
        "entity1_col": "aaEntity_1",
    },
    "recycling": {
        "dataset": "Datasets/recycling.csv",
        "entities": "Entities/recycling_tags.csv",
        "taggings": "Taggings/_Class Diagram tagging V2 - Recyling.csv",
        "entity1_col": "aaEntity_1",
    },
    "unibath": {
        "dataset": "Datasets/unibath.csv",
        "entities": "Entities/unibath_tags.csv",
        "taggings": "Taggings/_Class Diagram tagging V2 - unibath.csv",
        "entity1_col": "aEntity_1",
    },
    "zooniverse": {
        "dataset": "Datasets/zooniverse.csv",
        "entities": "Entities/zooniverse_tags.csv",
        "taggings": "Taggings/_Class Diagram tagging V2 - Zooniverse.csv",
        "entity1_col": "aaEntity_1",
    },
}


def load_mendeley_pairs(
    mendeley_root: Path = DEFAULT_MENDELEY_ROOT,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load all 730 Mendeley entity pairs with both csv_target and reconciled annotator targets."""
    frames: list[pd.DataFrame] = []
    per_project_audit: dict[str, dict[str, int]] = {}
    diff_examples: list[dict[str, object]] = []

    for project in sorted(MENDELEY_PROJECT_SPECS):
        spec = MENDELEY_PROJECT_SPECS[project]
        ds_path = mendeley_root / spec["dataset"]
        tag_path = mendeley_root / spec["taggings"]
        e1_col = spec["entity1_col"]

        ds = pd.read_csv(ds_path)
        tag = pd.read_csv(tag_path)

        tag_lookup: dict[tuple[str, str], pd.Series] = {}
        for _, trow in tag.iterrows():
            a = str(trow[e1_col]).strip()
            b = str(trow["Entity_2"]).strip()
            tag_lookup[(a, b)] = trow
            tag_lookup[(b, a)] = trow

        rows: list[dict[str, object]] = []
        n_diffs = 0
        for row_idx, r in ds.iterrows():
            name_a = str(r["name_a"]).strip()
            name_b = str(r["name_b"]).strip()
            pair = (name_a, name_b)
            if pair not in tag_lookup:
                raise KeyError(f"Pair {pair} in {ds_path} not found in {tag_path}")

            trow = tag_lookup[pair]
            annot_mean = float(trow["Target"])
            csv_target = int(r["target"])
            broad_target = int(annot_mean <= 2.0)
            strict_target = int(annot_mean < 1.2)

            if csv_target != broad_target:
                n_diffs += 1
                diff_examples.append(
                    {
                        "project": project,
                        "name_a": name_a,
                        "name_b": name_b,
                        "csv_target": csv_target,
                        "annotator_target_mean": round(annot_mean, 6),
                        "target_reconciled_broad": broad_target,
                        "target_reconciled_strict": strict_target,
                    }
                )

            rec: dict[str, object] = {
                "project": project,
                "source_dataset_file": str(ds_path),
                "source_taggings_file": str(tag_path),
                "pair_index": int(row_idx),
                "name_a": name_a,
                "name_b": name_b,
                "csv_target": csv_target,
                "annotator_target_mean": round(annot_mean, 6),
                "target_reconciled_broad": broad_target,
                "target_reconciled_strict": strict_target,
                "tag_fd": trow.get("Tag_FD"),
                "tag_as": trow.get("Tag_AS"),
                "tag_mb": trow.get("Tag_MB"),
                "new_fd": trow.get("New_FD"),
                "new_as": trow.get("New_AS"),
                "new_mb": trow.get("New_MB"),
            }
            for col in FULL_FEATURES:
                rec[col] = float(r[col])
            rows.append(rec)

        proj_df = pd.DataFrame(rows)
        frames.append(proj_df)
        per_project_audit[project] = {
            "total_pairs": int(len(proj_df)),
            "csv_target_pos": int(proj_df["csv_target"].sum()),
            "broad_target_pos": int(proj_df["target_reconciled_broad"].sum()),
            "strict_target_pos": int(proj_df["target_reconciled_strict"].sum()),
            "csv_vs_broad_diffs": int(n_diffs),
        }

    all_df = pd.concat(frames, ignore_index=True)
    audit: dict[str, object] = {
        "total_pairs": int(len(all_df)),
        "total_csv_target_pos": int(all_df["csv_target"].sum()),
        "total_broad_target_pos": int(all_df["target_reconciled_broad"].sum()),
        "total_strict_target_pos": int(all_df["target_reconciled_strict"].sum()),
        "total_csv_vs_broad_diffs": int(len(diff_examples)),
        "per_project": per_project_audit,
        "csv_vs_broad_diff_examples": diff_examples,
    }
    return all_df, audit


def save_processed_relation_dataset(
    all_df: pd.DataFrame,
    audit: dict[str, object],
    output_dir: Path = Path("data/processed/relation_pairs"),
) -> Path:
    """Write the unified relation dataset and label audit to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "all_pairs.csv"
    all_df.to_csv(csv_path, index=False)
    (output_dir / "label_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    return csv_path
