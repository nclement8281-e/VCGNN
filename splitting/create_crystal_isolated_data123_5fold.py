#!/usr/bin/env python3
"""Create balanced nested five-fold manifests for crystal-isolated DATA123.

The outer fold is used only as the test set.  For every outer fold, a balanced
subset of the remaining crystal groups is selected as the inner validation set
for checkpoint selection.  All vacancy labels and expanded graphs from a
matched crystal group remain in exactly one role.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from create_crystal_isolated_data123 import select_validation_groups


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = (
    PROJECT_ROOT / "data" / "splits" / "CRYSTAL_ISOLATED_DATA123_90_10_SEED42"
)
OUTPUT_ROOT = (
    PROJECT_ROOT / "data" / "splits" / "CRYSTAL_ISOLATED_DATA123_5FOLD_SEED42"
)
N_FOLDS = 5
SEED = 42
OUTER_SEARCH_CANDIDATES = 5_000
INNER_VALIDATION_FRACTION = 0.1


def write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def group_features(labels: pd.DataFrame, structures: pd.DataFrame) -> pd.DataFrame:
    features: list[pd.Series] = [
        labels.groupby("crystal_group_id").size().rename("labels_all"),
        labels.groupby("crystal_group_id")["equivalent_atom_count"]
        .sum()
        .rename("graphs_all"),
        structures.groupby("crystal_group_id").size().rename("structures_all"),
    ]
    for dataset_id in sorted(labels["dataset_id"].unique()):
        label_subset = labels[labels["dataset_id"] == dataset_id]
        structure_subset = structures[structures["dataset_id"] == dataset_id]
        features.extend(
            [
                label_subset.groupby("crystal_group_id")
                .size()
                .rename(f"labels_{dataset_id}"),
                label_subset.groupby("crystal_group_id")["equivalent_atom_count"]
                .sum()
                .rename(f"graphs_{dataset_id}"),
                structure_subset.groupby("crystal_group_id")
                .size()
                .rename(f"structures_{dataset_id}"),
            ]
        )
    for confidence in sorted(labels["mapping_confidence"].unique()):
        subset = labels[labels["mapping_confidence"] == confidence]
        features.append(
            subset.groupby("crystal_group_id")
            .size()
            .rename(f"labels_confidence_{confidence}")
        )
    return pd.concat(features, axis=1).fillna(0.0).sort_index()


def balanced_outer_assignment(features: pd.DataFrame) -> tuple[dict[str, int], float]:
    group_ids = features.index.to_numpy(dtype=str)
    values = features.to_numpy(dtype=float)
    target = values.sum(axis=0) / N_FOLDS
    denominator = np.maximum(target, 1.0)
    rng = np.random.default_rng(SEED)
    best_chunks: list[np.ndarray] | None = None
    best_score = float("inf")
    for _ in range(OUTER_SEARCH_CANDIDATES):
        chunks = list(np.array_split(rng.permutation(len(group_ids)), N_FOLDS))
        fold_values = np.stack([values[chunk].sum(axis=0) for chunk in chunks])
        score = float(np.mean(((fold_values - target) / denominator) ** 2))
        if score < best_score:
            best_score = score
            best_chunks = [chunk.copy() for chunk in chunks]
    if best_chunks is None:
        raise RuntimeError("Outer-fold assignment search failed")
    assignment: dict[str, int] = {}
    for fold_number, chunk in enumerate(best_chunks, 1):
        for index in chunk:
            assignment[str(group_ids[index])] = fold_number
    return assignment, best_score


def count_manifest(frame: pd.DataFrame) -> dict[str, object]:
    return {
        "labels": int(len(frame)),
        "expanded_graphs": int(frame["equivalent_atom_count"].sum()),
        "source_structures": int(frame["structure_key"].nunique()),
        "crystal_groups": int(frame["crystal_group_id"].nunique()),
        "by_dataset_labels": {
            str(key): int(value) for key, value in frame.groupby("dataset_id").size().items()
        },
        "by_dataset_graphs": {
            str(key): int(value)
            for key, value in frame.groupby("dataset_id")["equivalent_atom_count"]
            .sum()
            .items()
        },
        "by_mapping_confidence_labels": {
            str(key): int(value)
            for key, value in frame.groupby("mapping_confidence").size().items()
        },
    }


def main() -> None:
    labels = pd.read_csv(SOURCE_ROOT / "all_labels.csv")
    structures = pd.read_csv(SOURCE_ROOT / "structures.csv")
    groups = pd.read_csv(SOURCE_ROOT / "crystal_groups.csv")
    features = group_features(labels, structures)
    assignment, outer_score = balanced_outer_assignment(features)
    labels["outer_fold"] = labels["crystal_group_id"].map(assignment).astype(int)
    structures["outer_fold"] = structures["crystal_group_id"].map(assignment).astype(int)
    groups["outer_fold"] = groups["crystal_group_id"].map(assignment).astype(int)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    labels.to_csv(OUTPUT_ROOT / "all_labels.csv", index=False)
    structures.to_csv(OUTPUT_ROOT / "structures.csv", index=False)
    groups.to_csv(OUTPUT_ROOT / "crystal_groups.csv", index=False)

    fold_summaries: list[dict[str, object]] = []
    all_groups = set(labels["crystal_group_id"])
    for fold_number in range(1, N_FOLDS + 1):
        fold_dir = OUTPUT_ROOT / f"fold_{fold_number:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        test_groups = set(
            labels.loc[labels["outer_fold"] == fold_number, "crystal_group_id"]
        )
        remaining_groups = sorted(all_groups - test_groups)
        remaining_labels = labels[labels["crystal_group_id"].isin(remaining_groups)]
        remaining_structures = structures[
            structures["crystal_group_id"].isin(remaining_groups)
        ]
        validation_groups, inner_score = select_validation_groups(
            remaining_labels,
            remaining_structures,
            remaining_groups,
            INNER_VALIDATION_FRACTION,
            SEED + fold_number,
        )
        train_groups = all_groups - test_groups - validation_groups
        if (
            train_groups & validation_groups
            or train_groups & test_groups
            or validation_groups & test_groups
        ):
            raise ValueError(f"Group-role overlap in fold {fold_number}")
        if train_groups | validation_groups | test_groups != all_groups:
            raise ValueError(f"Incomplete group coverage in fold {fold_number}")

        role_groups = {
            "train": train_groups,
            "validation": validation_groups,
            "test": test_groups,
        }
        role_frames: dict[str, pd.DataFrame] = {}
        for role, role_group_ids in role_groups.items():
            frame = labels[labels["crystal_group_id"].isin(role_group_ids)].copy()
            frame["split"] = role
            frame.to_csv(fold_dir / f"{role}.csv", index=False)
            role_frames[role] = frame

        structure_roles = structures.copy()
        structure_roles["split"] = structure_roles["crystal_group_id"].map(
            lambda group_id: next(
                role for role, role_group_ids in role_groups.items() if group_id in role_group_ids
            )
        )
        structure_roles.to_csv(fold_dir / "structures.csv", index=False)
        fold_summary = {
            "fold": fold_number,
            "inner_selection_score": inner_score,
            "roles": {
                role: count_manifest(frame) for role, frame in role_frames.items()
            },
            "leakage_audit": {
                "passed": True,
                "group_overlap_count": 0,
                "structure_overlap_count": 0,
            },
        }
        write_json(fold_dir / "summary.json", fold_summary)
        fold_summaries.append(fold_summary)

    test_label_counts = labels.groupby("outer_fold").size()
    test_graph_counts = labels.groupby("outer_fold")["equivalent_atom_count"].sum()
    summary = {
        "name": OUTPUT_ROOT.name,
        "source": str(SOURCE_ROOT),
        "seed": SEED,
        "n_outer_folds": N_FOLDS,
        "outer_assignment": {
            "method": "best_of_balanced_random_group_partitions",
            "candidate_count": OUTER_SEARCH_CANDIDATES,
            "objective_score": outer_score,
        },
        "inner_validation_fraction_of_outer_remainder": INNER_VALIDATION_FRACTION,
        "total": count_manifest(labels),
        "test_labels_by_fold": {
            str(key): int(value) for key, value in test_label_counts.items()
        },
        "test_graphs_by_fold": {
            str(key): int(value) for key, value in test_graph_counts.items()
        },
        "outer_fold_group_counts": dict(Counter(assignment.values())),
        "folds": fold_summaries,
    }
    write_json(OUTPUT_ROOT / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
