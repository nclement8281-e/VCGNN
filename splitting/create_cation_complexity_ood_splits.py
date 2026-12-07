#!/usr/bin/env python3
"""Create crystal-isolated cation-complexity OOD splits from DATA123."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pymatgen.core import Composition

from create_crystal_isolated_data123 import select_validation_groups


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = (
    PROJECT_ROOT / "data" / "splits" / "CRYSTAL_ISOLATED_DATA123_90_10_SEED42"
)
OUTPUT_ROOT = (
    PROJECT_ROOT / "data" / "splits" / "CATION_COMPLEXITY_OOD_DATA123_SEED42"
)
SCENARIOS = {
    "train_cation12_test_cation3": {
        "train_cation_counts": [1, 2],
        "test_cation_count": 3,
        "inner_seed": 142,
    },
    "train_cation123_test_cation4": {
        "train_cation_counts": [1, 2, 3],
        "test_cation_count": 4,
        "inner_seed": 242,
    },
}
INNER_VALIDATION_FRACTION = 0.1


def write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def cation_count(formula: str) -> int:
    composition = Composition(formula)
    return len([element for element in composition.elements if element.symbol != "O"])


def counts(frame: pd.DataFrame) -> dict[str, object]:
    return {
        "labels": int(len(frame)),
        "expanded_graphs": int(frame["equivalent_atom_count"].sum()),
        "source_structures": int(frame["structure_key"].nunique()),
        "crystal_groups": int(frame["crystal_group_id"].nunique()),
        "by_cation_count_labels": {
            str(key): int(value) for key, value in frame.groupby("cation_count").size().items()
        },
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
    structures["cation_count"] = structures["reduced_formula"].map(cation_count)
    structure_counts = structures.set_index("structure_key")["cation_count"]
    labels["cation_count"] = labels["structure_key"].map(structure_counts)
    if labels["cation_count"].isna().any():
        raise ValueError("At least one label has no cation-count assignment")
    labels["cation_count"] = labels["cation_count"].astype(int)
    per_group_counts = labels.groupby("crystal_group_id")["cation_count"].nunique()
    if int(per_group_counts.max()) != 1:
        raise ValueError("A matched crystal group spans multiple cation-count classes")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    labels.to_csv(OUTPUT_ROOT / "all_labels_with_cation_count.csv", index=False)
    structures.to_csv(OUTPUT_ROOT / "structures_with_cation_count.csv", index=False)
    scenario_summaries: list[dict[str, object]] = []
    for scenario_name, configuration in SCENARIOS.items():
        scenario_dir = OUTPUT_ROOT / scenario_name
        scenario_dir.mkdir(parents=True, exist_ok=True)
        source_labels = labels[
            labels["cation_count"].isin(configuration["train_cation_counts"])
        ].copy()
        source_structures = structures[
            structures["cation_count"].isin(configuration["train_cation_counts"])
        ].copy()
        ood_test = labels[
            labels["cation_count"] == configuration["test_cation_count"]
        ].copy()
        source_groups = sorted(source_labels["crystal_group_id"].unique())
        ood_groups = set(ood_test["crystal_group_id"])
        if set(source_groups) & ood_groups:
            raise ValueError(f"Source/OOD crystal overlap in {scenario_name}")

        validation_groups, selection_score = select_validation_groups(
            source_labels,
            source_structures,
            source_groups,
            INNER_VALIDATION_FRACTION,
            int(configuration["inner_seed"]),
        )
        validation = source_labels[
            source_labels["crystal_group_id"].isin(validation_groups)
        ].copy()
        train = source_labels[
            ~source_labels["crystal_group_id"].isin(validation_groups)
        ].copy()
        role_frames = {
            "train": train,
            "validation": validation,
            "ood_test": ood_test,
        }
        group_sets = {
            role: set(frame["crystal_group_id"]) for role, frame in role_frames.items()
        }
        if any(
            group_sets[left] & group_sets[right]
            for left, right in (
                ("train", "validation"),
                ("train", "ood_test"),
                ("validation", "ood_test"),
            )
        ):
            raise ValueError(f"Crystal-group leakage in {scenario_name}")
        for role, frame in role_frames.items():
            frame = frame.copy()
            frame["split"] = role
            frame.to_csv(scenario_dir / f"{role}.csv", index=False)

        summary = {
            "scenario": scenario_name,
            "train_cation_counts": configuration["train_cation_counts"],
            "ood_test_cation_count": configuration["test_cation_count"],
            "inner_validation_fraction": INNER_VALIDATION_FRACTION,
            "inner_validation_seed": configuration["inner_seed"],
            "inner_selection_score": selection_score,
            "roles": {role: counts(frame) for role, frame in role_frames.items()},
            "leakage_audit": {
                "passed": True,
                "crystal_group_overlap_count": 0,
                "source_structure_overlap_count": 0,
            },
        }
        write_json(scenario_dir / "summary.json", summary)
        scenario_summaries.append(summary)

    write_json(
        OUTPUT_ROOT / "summary.json",
        {
            "name": OUTPUT_ROOT.name,
            "source": str(SOURCE_ROOT),
            "cation_count_definition": "number of unique non-oxygen elements in pymatgen Composition",
            "scenarios": scenario_summaries,
        },
    )
    print(json.dumps(scenario_summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
