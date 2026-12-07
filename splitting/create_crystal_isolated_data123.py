#!/usr/bin/env python3
"""Create a cross-dataset crystal-isolated data123 train/validation split.

All vacancy labels and expanded target-oxygen graphs belonging to one crystal
group remain on one side.  Structures with different source names are also
placed in the same group when pymatgen StructureMatcher identifies them as the
same crystal (within one reduced composition).
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
OUTPUT_ROOT = DATA_ROOT / "splits" / "CRYSTAL_ISOLATED_DATA123_90_10_SEED42"
SPLIT_SEARCH_CANDIDATES = 20_000


def load_structure(path: Path) -> Structure:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Structure.from_file(path)


def legacy_dataset_id(formula: str) -> str:
    return "dataset2" if "-dataset2-" in formula else "dataset1"


def build_manifest() -> tuple[pd.DataFrame, dict[str, Structure], list[dict[str, object]]]:
    labels12 = pd.read_csv(DATA_ROOT / "labels.csv")
    labels3 = pd.read_csv(DATA_ROOT / "dataset3" / "labels.csv")
    structures: dict[str, Structure] = {}
    structure_rows: dict[str, dict[str, object]] = {}
    label_rows: list[dict[str, object]] = []

    for source_index, row in labels12.iterrows():
        formula = str(row["formula"])
        dataset_id = legacy_dataset_id(formula)
        structure_key = f"{dataset_id}::{formula}"
        cif_relative = f"data/cifs/{formula}.cif"
        graph_relative = f"data/graphs/{row['full_name']}.json"
        if structure_key not in structures:
            structure = load_structure(PROJECT_ROOT / cif_relative)
            structures[structure_key] = structure
            structure_rows[structure_key] = {
                "structure_key": structure_key,
                "dataset_id": dataset_id,
                "source_structure_id": formula,
                "source_formula": formula,
                "reduced_formula": structure.composition.reduced_formula,
                "composition_key": structure.composition.reduced_composition.alphabetical_formula,
                "num_atoms": len(structure),
                "cif_file": cif_relative,
            }
        graph_path = PROJECT_ROOT / graph_relative
        with graph_path.open("r", encoding="utf-8") as handle:
            expanded_count = len(json.load(handle))
        label_rows.append(
            {
                "unified_label_index": len(label_rows),
                "dataset_id": dataset_id,
                "structure_key": structure_key,
                "source_label_index": int(row.iloc[0]),
                "source_formula": formula,
                "reduced_formula": structures[structure_key].composition.reduced_formula,
                "full_name": str(row["full_name"]),
                "vacancy_site_label": str(row["full_name"]).split("_Va_", 1)[-1],
                "vacancy_formation_energy_eV": float(row["vacancy_formation_energy"]),
                "equivalent_atom_count": expanded_count,
                "mapping_confidence": "source_exact",
                "cif_file": cif_relative,
                "graph_file": graph_relative,
            }
        )

    for _, row in labels3.iterrows():
        pristine_id = int(row["pristine_id"])
        structure_key = f"dataset3::{pristine_id}"
        cif_relative = str(row["cif_file"])
        if structure_key not in structures:
            structure = load_structure(PROJECT_ROOT / cif_relative)
            structures[structure_key] = structure
            structure_rows[structure_key] = {
                "structure_key": structure_key,
                "dataset_id": "dataset3",
                "source_structure_id": pristine_id,
                "source_formula": str(row["formula"]),
                "reduced_formula": structure.composition.reduced_formula,
                "composition_key": structure.composition.reduced_composition.alphabetical_formula,
                "num_atoms": len(structure),
                "cif_file": cif_relative,
            }
        label_rows.append(
            {
                "unified_label_index": len(label_rows),
                "dataset_id": "dataset3",
                "structure_key": structure_key,
                "source_label_index": int(row["row_id"]),
                "source_formula": str(row["formula"]),
                "reduced_formula": structures[structure_key].composition.reduced_formula,
                "full_name": str(row["full_name"]),
                "vacancy_site_label": str(row["vacancy_site_label"]),
                "vacancy_formation_energy_eV": float(row["vacancy_formation_energy"]),
                "equivalent_atom_count": int(row["equivalent_atom_count"]),
                "mapping_confidence": str(row["mapping_confidence"]),
                "cif_file": cif_relative,
                "graph_file": str(row["graph_file"]),
            }
        )
    return pd.DataFrame(label_rows), structures, list(structure_rows.values())


def group_equivalent_crystals(
    structures: dict[str, Structure], structure_rows: list[dict[str, object]]
) -> tuple[dict[str, str], list[dict[str, object]]]:
    by_composition: dict[str, list[str]] = defaultdict(list)
    row_by_key = {str(row["structure_key"]): row for row in structure_rows}
    for key in sorted(structures):
        by_composition[str(row_by_key[key]["composition_key"])].append(key)

    matcher = StructureMatcher(
        ltol=0.2,
        stol=0.3,
        angle_tol=5,
        primitive_cell=True,
        scale=True,
        attempt_supercell=True,
    )
    clusters: list[list[str]] = []
    for composition_key in sorted(by_composition):
        composition_clusters: list[list[str]] = []
        for structure_key in by_composition[composition_key]:
            placed = False
            for cluster in composition_clusters:
                try:
                    matches = bool(
                        matcher.fit(structures[cluster[0]], structures[structure_key])
                    )
                except Exception:
                    matches = False
                if matches:
                    cluster.append(structure_key)
                    placed = True
                    break
            if not placed:
                composition_clusters.append([structure_key])
        clusters.extend(composition_clusters)

    key_to_group: dict[str, str] = {}
    group_rows: list[dict[str, object]] = []
    for group_number, members in enumerate(clusters, 1):
        group_id = f"crystal_group_{group_number:06d}"
        datasets = sorted({str(row_by_key[key]["dataset_id"]) for key in members})
        for key in members:
            key_to_group[key] = group_id
        group_rows.append(
            {
                "crystal_group_id": group_id,
                "representative_structure_key": members[0],
                "member_count": len(members),
                "member_structure_keys": ";".join(members),
                "datasets": ";".join(datasets),
                "cross_dataset_match": len(datasets) > 1,
            }
        )
    return key_to_group, group_rows


def select_validation_groups(
    manifest: pd.DataFrame,
    structures: pd.DataFrame,
    group_ids: list[str],
    validation_fraction: float,
    seed: int,
) -> tuple[set[str], float]:
    """Select whole groups while balancing every source and confidence class.

    A plain group shuffle can accidentally put very few labels from a smaller
    source in validation.  We search deterministic random group subsets and
    retain the one closest to the requested fraction for label, graph and
    structure counts.  No structure is split by this balancing step.
    """
    feature_frames: list[pd.Series] = []
    feature_frames.append(manifest.groupby("crystal_group_id").size().rename("labels_all"))
    feature_frames.append(
        manifest.groupby("crystal_group_id")["equivalent_atom_count"].sum().rename("graphs_all")
    )
    feature_frames.append(
        structures.groupby("crystal_group_id").size().rename("structures_all")
    )
    for dataset_id in sorted(manifest["dataset_id"].unique()):
        subset = manifest[manifest["dataset_id"] == dataset_id]
        feature_frames.append(
            subset.groupby("crystal_group_id").size().rename(f"labels_{dataset_id}")
        )
        feature_frames.append(
            subset.groupby("crystal_group_id")["equivalent_atom_count"]
            .sum()
            .rename(f"graphs_{dataset_id}")
        )
        structure_subset = structures[structures["dataset_id"] == dataset_id]
        feature_frames.append(
            structure_subset.groupby("crystal_group_id")
            .size()
            .rename(f"structures_{dataset_id}")
        )
    for confidence in sorted(manifest["mapping_confidence"].unique()):
        subset = manifest[manifest["mapping_confidence"] == confidence]
        feature_frames.append(
            subset.groupby("crystal_group_id").size().rename(f"labels_confidence_{confidence}")
        )

    features = pd.concat(feature_frames, axis=1).fillna(0.0).reindex(group_ids)
    values = features.to_numpy(dtype=float)
    target = values.sum(axis=0) * validation_fraction
    # Relative deviations make dataset2 and the two dataset3 confidence classes
    # matter instead of being swamped by the larger aggregate counts.
    denominator = np.maximum(target, 1.0)
    validation_group_count = max(1, int(round(validation_fraction * len(group_ids))))
    rng = np.random.default_rng(seed)
    best_indices: np.ndarray | None = None
    best_score = float("inf")
    for _ in range(SPLIT_SEARCH_CANDIDATES):
        indices = rng.choice(len(group_ids), size=validation_group_count, replace=False)
        actual = values[indices].sum(axis=0)
        score = float(np.mean(((actual - target) / denominator) ** 2))
        if score < best_score:
            best_score = score
            best_indices = indices.copy()
    if best_indices is None:
        raise RuntimeError("Validation group selection failed")
    return {group_ids[index] for index in best_indices}, best_score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    args = parser.parse_args()
    if args.seed != 42 or not abs(args.validation_fraction - 0.1) < 1e-12:
        raise ValueError(f"Output path is frozen for seed=42 and validation_fraction=0.1: {OUTPUT_ROOT}")

    manifest, structures, structure_rows = build_manifest()
    key_to_group, group_rows = group_equivalent_crystals(structures, structure_rows)
    manifest["crystal_group_id"] = manifest["structure_key"].map(key_to_group)
    if manifest["crystal_group_id"].isna().any():
        raise ValueError("At least one label has no crystal group")

    group_ids = sorted(set(key_to_group.values()))
    structure_frame = pd.DataFrame(structure_rows)
    structure_frame["crystal_group_id"] = structure_frame["structure_key"].map(key_to_group)
    validation_groups, selection_score = select_validation_groups(
        manifest, structure_frame, group_ids, args.validation_fraction, args.seed
    )
    manifest["split"] = manifest["crystal_group_id"].map(
        lambda value: "validation" if value in validation_groups else "train"
    )

    structure_frame["split"] = structure_frame["crystal_group_id"].map(
        lambda value: "validation" if value in validation_groups else "train"
    )
    group_frame = pd.DataFrame(group_rows)
    group_frame["split"] = group_frame["crystal_group_id"].map(
        lambda value: "validation" if value in validation_groups else "train"
    )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(OUTPUT_ROOT / "all_labels.csv", index=False)
    manifest[manifest["split"] == "train"].to_csv(OUTPUT_ROOT / "train.csv", index=False)
    manifest[manifest["split"] == "validation"].to_csv(
        OUTPUT_ROOT / "validation.csv", index=False
    )
    structure_frame.to_csv(OUTPUT_ROOT / "structures.csv", index=False)
    group_frame.to_csv(OUTPUT_ROOT / "crystal_groups.csv", index=False)

    summary: dict[str, object] = {
        "name": "CRYSTAL_ISOLATED_DATA123_90_10_SEED42",
        "seed": args.seed,
        "validation_fraction_by_crystal_group": args.validation_fraction,
        "split_selection": {
            "method": "best_of_deterministic_random_group_subsets",
            "candidate_count": SPLIT_SEARCH_CANDIDATES,
            "balance_dimensions": "labels, expanded graphs and structures by dataset; labels by mapping confidence",
            "objective_score": selection_score,
        },
        "structure_matcher": {
            "ltol": 0.2,
            "stol": 0.3,
            "angle_tol": 5,
            "primitive_cell": True,
            "scale": True,
            "attempt_supercell": True,
        },
        "label_count": len(manifest),
        "expanded_graph_count": int(manifest["equivalent_atom_count"].sum()),
        "source_structure_count": len(structure_frame),
        "crystal_group_count": len(group_frame),
        "cross_dataset_group_count": int(group_frame["cross_dataset_match"].sum()),
        "split_counts": {},
    }
    split_counts: dict[str, object] = {}
    for split_name in ("train", "validation"):
        subset = manifest[manifest["split"] == split_name]
        split_counts[split_name] = {
            "labels": len(subset),
            "expanded_graphs": int(subset["equivalent_atom_count"].sum()),
            "source_structures": int(subset["structure_key"].nunique()),
            "crystal_groups": int(subset["crystal_group_id"].nunique()),
            "by_dataset_labels": dict(Counter(subset["dataset_id"])),
            "by_dataset_graphs": {
                key: int(value)
                for key, value in subset.groupby("dataset_id")["equivalent_atom_count"].sum().items()
            },
        }
    summary["split_counts"] = split_counts
    with (OUTPUT_ROOT / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
