"""Validate dataset3 mappings, expanded sites, graph JSON, and splits."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import pandas as pd
from pymatgen.core import Structure


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data" / "dataset3"
SPLIT_ROOT = PROJECT_ROOT / "data" / "splits"


def check_graph(record, expected_atom: int, expected_energy: float, structure: Structure) -> None:
    node_features = record["node_features"]
    edges = record["edges"]
    edge_attr = record["edge_attr"]
    assert len(node_features) == len(structure)
    assert all(len(features) == 32 for features in node_features)
    assert all(math.isfinite(float(value)) for features in node_features for value in features)
    targets = [index for index, features in enumerate(node_features) if float(features[12]) == 1.0]
    assert targets == [expected_atom]
    assert structure[expected_atom].specie.symbol == "O"
    assert int(record["Oxy_site_index"]) == expected_atom
    assert math.isclose(
        float(record["Oxy_vacancy_formation_energy"]), expected_energy, rel_tol=0.0, abs_tol=1e-10
    )
    assert len(edges) == len(edge_attr)
    for (source, target), (distance, target_flag) in zip(edges, edge_attr):
        assert 0 <= int(source) < len(structure)
        assert 0 <= int(target) < len(structure)
        # The original dataset1/2 builder uses Structure.get_distance(i, j)
        # without IsayevNN's periodic image.  A periodic neighbor that maps to
        # the same atom index is consequently encoded as 0.0; dataset3 keeps
        # that legacy behavior so all three datasets share one representation.
        assert float(distance) >= 0.0 and math.isfinite(float(distance))
        assert int(target_flag) == int(source == expected_atom or target == expected_atom)


def check_split(name: str, expected_labels: pd.DataFrame) -> tuple[int, int]:
    root = SPLIT_ROOT / name
    train = pd.read_csv(root / "train.csv")
    validation = pd.read_csv(root / "validation.csv")
    train_ids = set(train["pristine_id"].dropna().astype(int))
    validation_ids = set(validation["pristine_id"].dropna().astype(int))
    assert train_ids.isdisjoint(validation_ids)
    combined_rows = set(train["full_name"]) | set(validation["full_name"])
    assert combined_rows == set(expected_labels["full_name"])
    assert len(train) + len(validation) == len(expected_labels)
    return len(train), len(validation)


def main() -> None:
    summary = json.loads((DATA_ROOT / "summary.json").read_text(encoding="utf-8"))
    structures = pd.read_csv(DATA_ROOT / "structures.csv")
    mappings = pd.read_csv(DATA_ROOT / "mapping_all.csv")
    labels = pd.read_csv(DATA_ROOT / "labels.csv")
    sites = pd.read_csv(DATA_ROOT / "sites.csv")
    strict_labels = pd.read_csv(DATA_ROOT / "labels_strict.csv")
    strict_sites = pd.read_csv(DATA_ROOT / "sites_strict.csv")

    assert len(structures) == summary["source_structures"] == 1157
    assert int(structures["composition_valid"].sum()) == summary["composition_valid_structures"] == 1103
    assert len(mappings) == summary["source_csv_rows"] == 2677
    assert len(labels) == summary["included_labels"] == 2191
    assert len(sites) == summary["included_expanded_graphs"] == 7973
    assert len(strict_labels) == summary["strict_labels"] == 447
    assert len(strict_sites) == summary["strict_expanded_graphs"] == 2586
    assert set(labels["mapping_confidence"]) == {
        "strict_unique",
        "descriptor_matched_nonunique",
    }
    assert set(strict_labels["mapping_confidence"]) == {"strict_unique"}
    assert set(strict_labels["full_name"]).issubset(labels["full_name"])

    graph_paths = {path.stem: path for path in (DATA_ROOT / "graphs").glob("*.json")}
    assert set(graph_paths) == set(labels["full_name"])
    site_groups = sites.groupby("sample_id", sort=False)
    structure_cache: dict[int, Structure] = {}
    graph_count = 0
    for row in labels.itertuples(index=False):
        pristine_id = int(row.pristine_id)
        if pristine_id not in structure_cache:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                structure_cache[pristine_id] = Structure.from_file(
                    DATA_ROOT / "cifs" / f"{pristine_id}.cif"
                )
        structure = structure_cache[pristine_id]
        expected_sites = site_groups.get_group(row.full_name).sort_values(
            "equivalent_instance_index_one_based"
        )
        expected_atoms = expected_sites["target_atom_index_zero_based"].astype(int).tolist()
        manifest_atoms = [int(value) for value in row.target_atom_indices_zero_based.split(";")]
        assert expected_atoms == manifest_atoms
        assert len(expected_atoms) == int(row.equivalent_atom_count)
        records = json.loads(graph_paths[row.full_name].read_text(encoding="utf-8"))
        assert len(records) == len(expected_atoms)
        for record, atom_index in zip(records, expected_atoms):
            check_graph(record, atom_index, float(row.vacancy_formation_energy), structure)
            graph_count += 1
    assert graph_count == len(sites)

    # A Hungarian one-to-one assignment must never map two labels of one
    # pristine crystal to the same symmetry orbit.
    included_mapping = mappings[mappings["mapping_status"].isin(["strict", "review_nonunique"])]
    assert not included_mapping.duplicated(["pristine_id", "orbit_index_one_based"]).any()

    matched_split = check_split("dataset3_matched_random_holdout90_10_seed42", labels)
    strict_split = check_split("dataset3_strict_random_holdout90_10_seed42", strict_labels)
    print(
        f"validated structures={len(structures)}, labels={len(labels)}, "
        f"expanded_graphs={graph_count}, strict_labels={len(strict_labels)}"
    )
    print(f"matched train/validation labels={matched_split[0]}/{matched_split[1]}")
    print(f"strict train/validation labels={strict_split[0]}/{strict_split[1]}")
    print("dataset3 validation passed")


if __name__ == "__main__":
    main()
