#!/usr/bin/env python3
"""Derive the crystal-isolated dataset1+dataset2 split from frozen data123.

Filtering the already frozen data123 split preserves every dataset1/dataset2
crystal group's original train/validation assignment.  This makes DATA12 and
DATA123 experiments directly comparable while retaining zero crystal leakage.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = (
    PROJECT_ROOT / "data" / "splits" / "CRYSTAL_ISOLATED_DATA123_90_10_SEED42"
)
OUTPUT_ROOT = (
    PROJECT_ROOT / "data" / "splits" / "CRYSTAL_ISOLATED_DATA12_90_10_SEED42"
)
DATASET_IDS = {"dataset1", "dataset2"}


def write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def main() -> None:
    labels = pd.read_csv(SOURCE_ROOT / "all_labels.csv")
    structures = pd.read_csv(SOURCE_ROOT / "structures.csv")
    labels = labels[labels["dataset_id"].isin(DATASET_IDS)].copy()
    structures = structures[structures["dataset_id"].isin(DATASET_IDS)].copy()
    groups_present = set(labels["crystal_group_id"])
    structures = structures[structures["crystal_group_id"].isin(groups_present)].copy()

    if set(labels["dataset_id"]) != DATASET_IDS:
        raise ValueError("The source split does not contain both dataset1 and dataset2")
    if set(labels["split"]) != {"train", "validation"}:
        raise ValueError("Unexpected split labels after DATA12 filtering")
    if set(labels["structure_key"]) != set(structures["structure_key"]):
        raise ValueError("DATA12 label and structure manifests do not align")

    group_rows: list[dict[str, object]] = []
    for group_id, frame in structures.groupby("crystal_group_id", sort=True):
        members = sorted(frame["structure_key"].astype(str))
        datasets = sorted(frame["dataset_id"].astype(str).unique())
        splits = frame["split"].astype(str).unique()
        if len(splits) != 1:
            raise ValueError(f"Crystal group spans splits: {group_id}")
        group_rows.append(
            {
                "crystal_group_id": group_id,
                "representative_structure_key": members[0],
                "member_count": len(members),
                "member_structure_keys": ";".join(members),
                "datasets": ";".join(datasets),
                "cross_dataset_match": len(datasets) > 1,
                "split": splits[0],
            }
        )
    groups = pd.DataFrame(group_rows)

    train = labels[labels["split"] == "train"].copy()
    validation = labels[labels["split"] == "validation"].copy()
    group_overlap = set(train["crystal_group_id"]) & set(validation["crystal_group_id"])
    structure_overlap = set(train["structure_key"]) & set(validation["structure_key"])
    if group_overlap or structure_overlap:
        raise ValueError("Crystal-isolation audit failed for DATA12")

    def split_counts(frame: pd.DataFrame) -> dict[str, object]:
        return {
            "labels": int(len(frame)),
            "expanded_graphs": int(frame["equivalent_atom_count"].sum()),
            "source_structures": int(frame["structure_key"].nunique()),
            "crystal_groups": int(frame["crystal_group_id"].nunique()),
            "by_dataset_labels": {
                str(key): int(value)
                for key, value in frame.groupby("dataset_id").size().items()
            },
            "by_dataset_graphs": {
                str(key): int(value)
                for key, value in frame.groupby("dataset_id")["equivalent_atom_count"]
                .sum()
                .items()
            },
        }

    summary = {
        "name": "CRYSTAL_ISOLATED_DATA12_90_10_SEED42",
        "derived_from": str(SOURCE_ROOT),
        "derivation": "filter frozen DATA123 split to dataset1 and dataset2",
        "seed": 42,
        "validation_fraction_by_crystal_group": 0.1,
        "label_count": int(len(labels)),
        "expanded_graph_count": int(labels["equivalent_atom_count"].sum()),
        "source_structure_count": int(len(structures)),
        "crystal_group_count": int(len(groups)),
        "cross_dataset_group_count": int(groups["cross_dataset_match"].sum()),
        "leakage_audit": {
            "passed": True,
            "crystal_group_overlap_count": 0,
            "source_structure_overlap_count": 0,
        },
        "split_counts": {
            "train": split_counts(train),
            "validation": split_counts(validation),
        },
    }

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    labels.to_csv(OUTPUT_ROOT / "all_labels.csv", index=False)
    train.to_csv(OUTPUT_ROOT / "train.csv", index=False)
    validation.to_csv(OUTPUT_ROOT / "validation.csv", index=False)
    structures.to_csv(OUTPUT_ROOT / "structures.csv", index=False)
    groups.to_csv(OUTPUT_ROOT / "crystal_groups.csv", index=False)
    write_json(OUTPUT_ROOT / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
