#!/usr/bin/env python3
"""Create full-source cation-complexity training/generalization splits."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pymatgen.core import Composition


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = (
    PROJECT_ROOT / "data" / "splits" / "CRYSTAL_ISOLATED_DATA123_90_10_SEED42"
)
OUTPUT_ROOT = (
    PROJECT_ROOT / "data" / "splits" / "CATION_COMPLEXITY_GENERALIZATION_DATA123"
)
SCENARIOS = {
    "train_cation12_validate_cation3": {
        "train_cation_counts": [1, 2],
        "validation_cation_count": 3,
        "fixed_epochs": 199,
    },
    "train_cation123_validate_cation4": {
        "train_cation_counts": [1, 2, 3],
        "validation_cation_count": 4,
        "fixed_epochs": 185,
    },
}


def write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def cation_count(formula: str) -> int:
    return len(
        [element for element in Composition(formula).elements if element.symbol != "O"]
    )


def counts(frame: pd.DataFrame) -> dict[str, object]:
    return {
        "labels": int(len(frame)),
        "expanded_graphs": int(frame["equivalent_atom_count"].sum()),
        "source_structures": int(frame["structure_key"].nunique()),
        "crystal_groups": int(frame["crystal_group_id"].nunique()),
        "by_cation_count_labels": {
            str(key): int(value)
            for key, value in frame.groupby("cation_count").size().items()
        },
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


def main() -> None:
    labels = pd.read_csv(SOURCE_ROOT / "all_labels.csv")
    structures = pd.read_csv(SOURCE_ROOT / "structures.csv")
    structures["cation_count"] = structures["reduced_formula"].map(cation_count)
    labels["cation_count"] = labels["structure_key"].map(
        structures.set_index("structure_key")["cation_count"]
    )
    if labels["cation_count"].isna().any():
        raise ValueError("At least one label has no cation-count assignment")
    labels["cation_count"] = labels["cation_count"].astype(int)
    if int(labels.groupby("crystal_group_id")["cation_count"].nunique().max()) != 1:
        raise ValueError("A crystal group spans multiple cation-count classes")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    labels.to_csv(OUTPUT_ROOT / "all_labels_with_cation_count.csv", index=False)
    structures.to_csv(OUTPUT_ROOT / "structures_with_cation_count.csv", index=False)
    summaries: list[dict[str, object]] = []
    for scenario, configuration in SCENARIOS.items():
        scenario_dir = OUTPUT_ROOT / scenario
        scenario_dir.mkdir(parents=True, exist_ok=True)
        train = labels[
            labels["cation_count"].isin(configuration["train_cation_counts"])
        ].copy()
        validation = labels[
            labels["cation_count"] == configuration["validation_cation_count"]
        ].copy()
        train["split"] = "train"
        validation["split"] = "validation"
        train_groups = set(train["crystal_group_id"].astype(str))
        validation_groups = set(validation["crystal_group_id"].astype(str))
        train_structures = set(train["structure_key"].astype(str))
        validation_structures = set(validation["structure_key"].astype(str))
        group_overlap = train_groups & validation_groups
        structure_overlap = train_structures & validation_structures
        if group_overlap or structure_overlap:
            raise ValueError(f"Train/validation leakage in {scenario}")
        train.to_csv(scenario_dir / "train.csv", index=False)
        validation.to_csv(scenario_dir / "validation.csv", index=False)
        summary = {
            "scenario": scenario,
            "train_cation_counts": configuration["train_cation_counts"],
            "validation_cation_count": configuration["validation_cation_count"],
            "fixed_epochs": configuration["fixed_epochs"],
            "roles": {"train": counts(train), "validation": counts(validation)},
            "leakage_audit": {
                "passed": True,
                "crystal_group_overlap_count": 0,
                "source_structure_overlap_count": 0,
            },
        }
        write_json(scenario_dir / "summary.json", summary)
        summaries.append(summary)
    write_json(
        OUTPUT_ROOT / "summary.json",
        {
            "name": OUTPUT_ROOT.name,
            "source": str(SOURCE_ROOT),
            "cation_count_definition": "number of unique non-oxygen elements in pymatgen Composition",
            "fixed_epoch_origin": "source-only inner-validation experiment; target generalization validation was not used",
            "scenarios": summaries,
        },
    )
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
