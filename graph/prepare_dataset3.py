#!/usr/bin/env python3
"""Prepare an auditable CAGNN dataset from the OQMD oxygen-vacancy dataset.

The source CSV identifies a vacancy as ``<OQMD id>_vN`` but the pristine CIFs
do not contain those v labels.  This script therefore never equates vN with
the N-th oxygen atom.  It:

1. validates each pristine CIF against the composition fields in Data.csv;
2. groups oxygen atoms into symmetry-equivalent orbits;
3. assigns CSV rows to orbits with the paper's three local descriptors;
4. separates unique assignments from descriptor-matched non-unique ones;
5. writes every decision and residual to mapping_all.csv for inspection; and
6. optionally creates the same retained-target-oxygen CAGNN graphs as datasets
   1 and 2 (32 node features, IsayevNN edges, target flags on nodes/edges).

The defect CIF would be the strongest possible evidence, but it is not needed
for rows that pass the strict descriptor and uniqueness checks below.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from pymatgen.analysis.bond_valence import BVAnalyzer
from pymatgen.analysis.local_env import CrystalNN, IsayevNN
from pymatgen.core import Element, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from scipy.optimize import linear_sum_assignment


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
SOURCE_ROOT = REPO_ROOT / "dataset" / "dataset3"
SOURCE_CSV = SOURCE_ROOT / "Data.csv"
SOURCE_CIF_ROOT = SOURCE_ROOT / "pristine"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "dataset3"
ELEMENT_PROPERTIES_PATH = PROJECT_ROOT / "data" / "metadata" / "element_properties.csv"

SYMPREC_GRID = (
    0.0005,
    0.001,
    0.002,
    0.003,
    0.005,
    0.0075,
    0.01,
    0.015,
    0.02,
    0.03,
    0.05,
    0.075,
    0.1,
    0.15,
    0.2,
)

# Table S2 of the paper: unrelaxed oxygen-vacancy formation energy of the
# ground-state binary oxide.  Keys are (element, formal oxidation state).
BINARY_EVF = {
    ("Ag", 1): 2.3, ("Cs", 1): 4.4, ("Cu", 1): 4.0, ("Hg", 1): 1.0,
    ("K", 1): 5.4, ("Li", 1): 7.2, ("Na", 1): 5.5, ("Rb", 1): 4.0,
    ("Tl", 1): 2.5,
    ("Ag", 2): 1.6, ("Ba", 2): 6.5, ("Be", 2): 7.8, ("Ca", 2): 7.3,
    ("Cd", 2): 2.8, ("Co", 2): 4.8, ("Cr", 2): 5.3, ("Cu", 2): 2.5,
    ("Eu", 2): 7.9, ("Fe", 2): 5.1, ("Hg", 2): 2.1, ("Mg", 2): 7.2,
    ("Mn", 2): 5.1, ("Ni", 2): 5.3, ("Pb", 2): 3.7, ("Sr", 2): 7.0,
    ("V", 2): 5.5, ("Yb", 2): 8.2, ("Zn", 2): 4.3,
    ("Al", 3): 7.0, ("Bi", 3): 3.8, ("Ce", 3): 6.8, ("Co", 3): 2.8,
    ("Cr", 3): 5.7, ("Dy", 3): 7.1, ("Er", 3): 7.2, ("Fe", 3): 3.6,
    ("Ga", 3): 5.1, ("Gd", 3): 7.1, ("Ho", 3): 7.1, ("In", 3): 4.2,
    ("La", 3): 7.0, ("Lu", 3): 7.2, ("Mn", 3): 3.6, ("Nb", 3): 5.1,
    ("Nd", 3): 6.9, ("Ni", 3): 1.6, ("Pd", 3): 2.4, ("Pr", 3): 6.8,
    ("Rh", 3): 3.3, ("Ru", 3): 3.7, ("Sc", 3): 6.9, ("Sm", 3): 7.0,
    ("Tb", 3): 7.1, ("Ti", 3): 6.2, ("Tl", 3): 1.9, ("Tm", 3): 7.2,
    ("V", 3): 5.7, ("Y", 3): 7.0,
    ("Co", 4): 1.8, ("Cr", 4): 3.1, ("Fe", 4): 1.8, ("Ge", 4): 4.9,
    ("Hf", 4): 7.1, ("Ir", 4): 3.9, ("Mn", 4): 2.9, ("Mo", 4): 5.6,
    ("Nb", 4): 6.2, ("Ni", 4): 1.9, ("Pb", 4): 1.7, ("Pd", 4): 1.9,
    ("Re", 4): 5.0, ("Rh", 4): 3.0, ("Ru", 4): 3.9, ("Si", 4): 6.5,
    ("Sn", 4): 4.3, ("Ta", 4): 6.5, ("Ti", 4): 5.4, ("V", 4): 4.7,
    ("Zr", 4): 6.4,
    ("As", 5): 3.0, ("Bi", 5): 1.1, ("Ir", 5): 3.2, ("Mo", 5): 5.3,
    ("Nb", 5): 6.0, ("Re", 5): 5.3, ("Ru", 5): 3.0, ("Sb", 5): 3.2,
    ("Ta", 5): 6.9, ("V", 5): 3.8, ("W", 5): 6.2,
    ("Ir", 6): 2.6, ("Mo", 6): 4.7, ("Re", 6): 4.6, ("Ru", 6): 2.1,
    ("Te", 6): 2.5, ("W", 6): 5.3,
}

INCLUDED_MAPPING_STATUSES = {"strict", "review_nonunique"}

ID_PATTERN = re.compile(r"^(?P<pid>\d+)_v(?P<v>\d+)$")


@dataclass(frozen=True)
class LocalSignature:
    nn_binary: float
    nn_binary_bl: float
    electronegativity: float
    neighbor_count: int
    method: str


@dataclass(frozen=True)
class PairFit:
    cost: float
    nn_residual: float
    bl_residual: float
    electronegativity_residual: float
    signature: LocalSignature


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_source_ids(data: pd.DataFrame) -> pd.DataFrame:
    extracted = data["OQMD_ID_pristine"].str.extract(ID_PATTERN)
    if extracted.isna().any().any():
        bad = data.loc[extracted.isna().any(axis=1), "OQMD_ID_pristine"].tolist()
        raise ValueError(f"Invalid OQMD_ID_pristine values: {bad[:5]}")
    result = data.copy()
    result["pristine_id"] = extracted["pid"].astype(int)
    result["v_number"] = extracted["v"].astype(int)
    result["source_row_index"] = np.arange(len(result), dtype=int)
    return result


def _reduced_counts(structure: Structure) -> tuple[float, float, float, float, float]:
    composition, factor = structure.composition.get_reduced_composition_and_factor()
    oxygen = float(composition.get_atomic_fraction("O") * composition.num_atoms)
    atoms = float(composition.num_atoms)
    electrons = float(sum(element.Z * amount for element, amount in composition.items()))
    fraction_o_atoms = oxygen / atoms
    fraction_o_electrons = oxygen * Element("O").Z / electrons
    return oxygen, atoms, electrons, fraction_o_atoms, fraction_o_electrons


def validate_composition(structure: Structure, row: pd.Series) -> tuple[bool, str]:
    observed = _reduced_counts(structure)
    expected = (
        float(row["n_O_atoms"]),
        float(row["tot_n_atoms"]),
        float(row["tot_n_electrons"]),
        float(row["fraction_O_atoms"]),
        float(row["fraction_O_electrons"]),
    )
    names = (
        "n_O_atoms",
        "tot_n_atoms",
        "tot_n_electrons",
        "fraction_O_atoms",
        "fraction_O_electrons",
    )
    mismatches = [
        f"{name}:observed={actual:.12g},csv={wanted:.12g}"
        for name, actual, wanted in zip(names, observed, expected)
        if not math.isclose(actual, wanted, rel_tol=0.0, abs_tol=1e-8)
    ]
    return not mismatches, ";".join(mismatches)


def oxygen_partition(structure: Structure, max_v: int) -> tuple[list[list[int]], dict[str, object]]:
    oxygen_indices = [i for i, site in enumerate(structure) if site.specie.symbol == "O"]
    candidates: dict[tuple[tuple[int, ...], ...], list[float]] = defaultdict(list)
    errors: list[str] = []
    for symprec in SYMPREC_GRID:
        try:
            dataset = SpacegroupAnalyzer(
                structure, symprec=symprec, angle_tolerance=5
            ).get_symmetry_dataset()
            equivalent = dataset.equivalent_atoms
            groups: dict[int, list[int]] = defaultdict(list)
            for atom_index in oxygen_indices:
                groups[int(equivalent[atom_index])].append(atom_index)
            partition = tuple(
                sorted((tuple(indices) for indices in groups.values()), key=lambda item: item[0])
            )
            if len(partition) >= max_v:
                candidates[partition].append(symprec)
        except Exception as error:  # spglib can fail for a few loose tolerances
            errors.append(f"{symprec:g}:{type(error).__name__}")
    if not candidates:
        partition = tuple((index,) for index in oxygen_indices)
        candidates[partition].append(0.0)

    # Prefer the coarsest admissible grouping (fewest groups).  For a tie,
    # prefer the partition stable over the most tested tolerances, then the one
    # observed closest to the conventional 0.01 Å tolerance.
    partition, supported = min(
        candidates.items(),
        key=lambda item: (
            len(item[0]),
            -len(item[1]),
            min(abs(math.log10(value) - math.log10(0.01)) for value in item[1] if value > 0)
            if any(value > 0 for value in item[1])
            else math.inf,
        ),
    )
    support_sorted = sorted(supported)
    metadata = {
        "oxygen_atom_count": len(oxygen_indices),
        "oxygen_orbit_count": len(partition),
        "symprec_min": support_sorted[0],
        "symprec_max": support_sorted[-1],
        "symprec_support_count": len(support_sorted),
        "symmetry_errors": ";".join(errors),
    }
    return [list(group) for group in partition], metadata


def decorate_oxidation_states(structure: Structure) -> tuple[Structure | None, str]:
    try:
        return BVAnalyzer().get_oxi_state_decorated_structure(structure), ""
    except Exception as error:
        return None, f"{type(error).__name__}: {error}"


def _binary_value(site) -> float | None:
    specie = site.specie
    oxidation = getattr(specie, "oxi_state", None)
    if oxidation is None or not math.isclose(oxidation, round(oxidation), abs_tol=1e-6):
        return None
    return BINARY_EVF.get((specie.symbol, int(round(oxidation))))


def _signature_from_neighbors(
    structure: Structure,
    oxygen_index: int,
    neighbors: Iterable[tuple[int, float]],
    method: str,
) -> LocalSignature | None:
    values: list[tuple[float, float, str]] = []
    for neighbor_index, distance in neighbors:
        site = structure[neighbor_index]
        if site.specie.symbol == "O":
            continue
        binary_value = _binary_value(site)
        if binary_value is None:
            return None
        values.append((binary_value, float(distance), site.specie.symbol))
    if not values:
        return None
    minimum_energy = min(value for value, _, _ in values)
    minimum_distance = min(distance for _, distance, _ in values)
    energy_weights = [1.0 / (1.0 + value - minimum_energy) for value, _, _ in values]
    nn_binary = sum(value * weight for (value, _, _), weight in zip(values, energy_weights)) / sum(
        energy_weights
    )
    # The paper's bond-length variant multiplies the energy weight by
    # 1 / (1 + d_i - d_min).  This reproduces the released CSV values.
    length_weights = [
        weight / (1.0 + distance - minimum_distance)
        for weight, (_, distance, _) in zip(energy_weights, values)
    ]
    nn_binary_bl = sum(value * weight for (value, _, _), weight in zip(values, length_weights)) / sum(
        length_weights
    )
    closest_distance = min(distance for _, distance, _ in values)
    closest_elements = {
        element for _, distance, element in values if abs(distance - closest_distance) <= 0.03
    }
    electronegativities = [Element(symbol).X for symbol in closest_elements]
    if any(value is None for value in electronegativities):
        return None
    electronegativity = min(float(value) for value in electronegativities) - float(Element("O").X)
    return LocalSignature(
        nn_binary=float(nn_binary),
        nn_binary_bl=float(nn_binary_bl),
        electronegativity=electronegativity,
        neighbor_count=len(values),
        method=method,
    )


def local_signatures(structure: Structure, oxygen_index: int) -> list[LocalSignature]:
    signatures: list[LocalSignature] = []
    seen: set[tuple[int, int, int, int]] = set()

    def add(signature: LocalSignature | None) -> None:
        if signature is None:
            return
        key = (
            round(signature.nn_binary * 1e6),
            round(signature.nn_binary_bl * 1e6),
            round(signature.electronegativity * 1e6),
            signature.neighbor_count,
        )
        if key not in seen:
            seen.add(key)
            signatures.append(signature)

    try:
        info = CrystalNN().get_nn_info(structure, oxygen_index)
        crystal_neighbors = [
            (int(item["site_index"]), structure.get_distance(oxygen_index, int(item["site_index"])))
            for item in info
            if item["site"].specie.symbol != "O"
        ]
        add(_signature_from_neighbors(structure, oxygen_index, crystal_neighbors, "CrystalNN"))
    except Exception:
        pass

    # Pymatgen/CrystalNN versions and the rounded downloaded coordinates can
    # disagree at the edge of a coordination shell.  Enumerating complete
    # distance prefixes lets the released descriptor values identify which
    # shell the paper used, while retaining a strict numerical audit.
    periodic_neighbors = sorted(
        (
            (int(neighbor.index), float(neighbor.nn_distance))
            for neighbor in structure.get_neighbors(structure[oxygen_index], 4.0)
            if neighbor.specie.symbol != "O"
        ),
        key=lambda item: item[1],
    )
    for count in range(1, min(12, len(periodic_neighbors)) + 1):
        # Do not cut an effectively degenerate shell in half.
        if count < len(periodic_neighbors):
            current = periodic_neighbors[count - 1][1]
            following = periodic_neighbors[count][1]
            if following - current < 0.02:
                continue
        add(
            _signature_from_neighbors(
                structure,
                oxygen_index,
                periodic_neighbors[:count],
                f"distance_prefix_{count}",
            )
        )
    return signatures


def pair_fit(row: pd.Series, signatures: Iterable[LocalSignature]) -> PairFit | None:
    best: PairFit | None = None
    for signature in signatures:
        nn_residual = abs(signature.nn_binary - float(row["NN_binary_Evf_avg_weighted"]))
        bl_residual = abs(signature.nn_binary_bl - float(row["NN_binary_Evf_avg_weighted_bl"]))
        en_residual = abs(signature.electronegativity - float(row["electronegativity_1stNN"]))
        # Squared normalized residual.  The absolute acceptance checks below
        # remain authoritative; this cost selects among acceptable candidates.
        cost = (nn_residual / 0.04) ** 2 + (bl_residual / 0.08) ** 2 + (en_residual / 0.08) ** 2
        # Prefer the direct CrystalNN result when fits are numerically tied.
        if signature.method != "CrystalNN":
            cost += 1e-6
        fit = PairFit(cost, nn_residual, bl_residual, en_residual, signature)
        if best is None or fit.cost < best.cost:
            best = fit
    return best


def _assignment_with_forbidden(cost: np.ndarray, forbidden: tuple[int, int] | None = None):
    adjusted = cost.copy()
    if forbidden is not None:
        adjusted[forbidden] = 1e12
    row_indices, column_indices = linear_sum_assignment(adjusted)
    total = float(adjusted[row_indices, column_indices].sum())
    return row_indices, column_indices, total


def assign_rows_to_orbits(
    rows: pd.DataFrame,
    decorated: Structure,
    orbits: list[list[int]],
) -> list[dict[str, object]]:
    orbit_signatures: list[list[LocalSignature]] = []
    for orbit in orbits:
        signatures: list[LocalSignature] = []
        for atom_index in orbit:
            signatures.extend(local_signatures(decorated, atom_index))
        orbit_signatures.append(signatures)

    fits: list[list[PairFit | None]] = []
    cost = np.full((len(rows), len(orbits)), 1e9, dtype=float)
    for row_position, (_, row) in enumerate(rows.iterrows()):
        row_fits: list[PairFit | None] = []
        for orbit_position, signatures in enumerate(orbit_signatures):
            fit = pair_fit(row, signatures)
            row_fits.append(fit)
            if fit is not None:
                cost[row_position, orbit_position] = fit.cost
        fits.append(row_fits)

    assigned_rows, assigned_orbits, best_total = _assignment_with_forbidden(cost)
    assignment = dict(zip(assigned_rows.tolist(), assigned_orbits.tolist()))
    decisions: list[dict[str, object]] = []
    for row_position, (_, row) in enumerate(rows.iterrows()):
        orbit_position = assignment.get(row_position)
        if orbit_position is None:
            decisions.append({"mapping_status": "unresolved_no_assignment"})
            continue
        fit = fits[row_position][orbit_position]
        if fit is None:
            decisions.append({"mapping_status": "unresolved_missing_descriptor"})
            continue
        _, _, alternate_total = _assignment_with_forbidden(cost, (row_position, orbit_position))
        assignment_margin = alternate_total - best_total
        absolute_match = (
            fit.nn_residual <= 0.04
            and fit.bl_residual <= 0.12
            and fit.electronegativity_residual <= 0.18
        )
        unique_match = assignment_margin >= 4.0
        mapping_status = "strict" if absolute_match and unique_match else (
            "review_nonunique" if absolute_match else "review_descriptor_mismatch"
        )
        decisions.append(
            {
                "mapping_status": mapping_status,
                "orbit_index_one_based": orbit_position + 1,
                "target_atom_indices_zero_based": ";".join(map(str, orbits[orbit_position])),
                "equivalent_atom_count": len(orbits[orbit_position]),
                "descriptor_cost": fit.cost,
                "assignment_margin": assignment_margin,
                "nn_binary_observed": fit.signature.nn_binary,
                "nn_binary_residual": fit.nn_residual,
                "nn_binary_bl_observed": fit.signature.nn_binary_bl,
                "nn_binary_bl_residual": fit.bl_residual,
                "electronegativity_observed": fit.signature.electronegativity,
                "electronegativity_residual": fit.electronegativity_residual,
                "neighbor_count": fit.signature.neighbor_count,
                "neighbor_method": fit.signature.method,
            }
        )
    return decisions


def _base_node_features(structure: Structure, properties: pd.DataFrame) -> list[list[float]]:
    orbital_order = [
        "1s", "2s", "2p", "3s", "3p", "4s", "3d", "4p", "5s", "4d",
        "5p", "6s", "4f", "5d", "6p", "7s", "5f", "6d", "7p",
    ]
    result: list[list[float]] = []
    for site in structure:
        row = properties.iloc[site.specie.Z - 1]
        features = list(row.iloc[[0, 2, 3, 4, 5, 6, 7, 9, 15, 16, 19, 21]].values)
        features.append(0.0)
        orbital_values = json.loads(str(row.iloc[14]).replace("'", '"'))
        features.extend(float(orbital_values.get(orbital, 0.0)) for orbital in orbital_order)
        array = np.asarray(features, dtype=float)
        if len(array) != 32 or not np.isfinite(array).all():
            raise ValueError(f"Invalid node features for {site.specie}")
        result.append(array.tolist())
    return result


def _base_edges(structure: Structure) -> list[tuple[int, int, float]]:
    nearest_neighbor = IsayevNN()
    edges: list[tuple[int, int, float]] = []
    for source in range(len(structure)):
        for neighbor in nearest_neighbor.get_nn_info(structure, source):
            target = int(neighbor["site_index"])
            edges.append((source, target, float(structure.get_distance(source, target))))
    return edges


def build_graph_records(
    structure: Structure,
    target_indices: list[int],
    source_row_index: int,
    pristine_id: int,
    vacancy_label: str,
    energy: float,
    properties: pd.DataFrame,
    base_features: list[list[float]] | None = None,
    base_edges: list[tuple[int, int, float]] | None = None,
) -> list[dict[str, object]]:
    base_features = base_features or _base_node_features(structure, properties)
    base_edges = base_edges or _base_edges(structure)
    records: list[dict[str, object]] = []
    for target_index in target_indices:
        node_features = [features.copy() for features in base_features]
        node_features[target_index][12] = 1.0
        records.append(
            {
                "crystal_index": source_row_index + 1,
                "crystal_name": str(pristine_id),
                "Oxy_site_label": vacancy_label,
                "Oxy_site_index": target_index,
                "Oxy_vacancy_formation_energy": energy,
                "node_features": node_features,
                "edges": [[source, target] for source, target, _ in base_edges],
                "edge_attr": [
                    [distance, int(source == target_index or target == target_index)]
                    for source, target, distance in base_edges
                ],
            }
        )
    return records


def prepare(build_graphs: bool, overwrite: bool) -> dict[str, int]:
    if not SOURCE_CSV.is_file():
        raise FileNotFoundError(SOURCE_CSV)
    data = parse_source_ids(pd.read_csv(SOURCE_CSV))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    cif_output = OUTPUT_ROOT / "cifs"
    graph_output = OUTPUT_ROOT / "graphs"
    cif_output.mkdir(exist_ok=True)
    if build_graphs:
        graph_output.mkdir(exist_ok=True)
    properties = pd.read_csv(ELEMENT_PROPERTIES_PATH) if build_graphs else None

    structure_rows: list[dict[str, object]] = []
    mapping_rows: list[dict[str, object]] = []
    selected_label_rows: list[dict[str, object]] = []
    selected_site_rows: list[dict[str, object]] = []
    strict_label_rows: list[dict[str, object]] = []
    strict_site_rows: list[dict[str, object]] = []
    status_counts: Counter[str] = Counter()

    grouped = data.groupby("pristine_id", sort=True)
    for sequence, (pristine_id, rows) in enumerate(grouped, 1):
        cif_path = SOURCE_CIF_ROOT / f"{pristine_id}.cif"
        base_mapping = {
            "dataset_id": "dataset3",
            "pristine_id": pristine_id,
        }
        if not cif_path.is_file():
            for _, row in rows.iterrows():
                mapping_rows.append(
                    {
                        **base_mapping,
                        "source_row_index": int(row["source_row_index"]),
                        "source_label": row["OQMD_ID_pristine"],
                        "vacancy_site_label": f"v{int(row['v_number'])}",
                        "mapping_status": "invalid_missing_cif",
                    }
                )
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                structure = Structure.from_file(cif_path)
        except Exception as error:
            for _, row in rows.iterrows():
                mapping_rows.append(
                    {
                        **base_mapping,
                        "source_row_index": int(row["source_row_index"]),
                        "source_label": row["OQMD_ID_pristine"],
                        "vacancy_site_label": f"v{int(row['v_number'])}",
                        "mapping_status": "invalid_cif_parse",
                        "mapping_note": f"{type(error).__name__}: {error}",
                    }
                )
            continue

        valid_composition, composition_note = validate_composition(structure, rows.iloc[0])
        structure_record: dict[str, object] = {
            **base_mapping,
            "formula": structure.composition.reduced_formula,
            "num_atoms": len(structure),
            "num_oxygen_atoms": sum(site.specie.symbol == "O" for site in structure),
            "num_csv_labels": len(rows),
            "max_v_number": int(rows["v_number"].max()),
            "composition_valid": valid_composition,
            "composition_note": composition_note,
            "source_cif": cif_path.relative_to(REPO_ROOT).as_posix(),
            "source_cif_sha256": sha256(cif_path),
        }
        if not valid_composition:
            structure_record["structure_status"] = "invalid_composition"
            structure_rows.append(structure_record)
            for _, row in rows.iterrows():
                mapping_rows.append(
                    {
                        **base_mapping,
                        "source_row_index": int(row["source_row_index"]),
                        "source_label": row["OQMD_ID_pristine"],
                        "vacancy_site_label": f"v{int(row['v_number'])}",
                        "mapping_status": "invalid_composition",
                        "mapping_note": composition_note,
                    }
                )
            continue

        destination_cif = cif_output / f"{pristine_id}.cif"
        if overwrite or not destination_cif.exists():
            shutil.copy2(cif_path, destination_cif)
        orbits, symmetry_metadata = oxygen_partition(structure, int(rows["v_number"].max()))
        structure_record.update(symmetry_metadata)
        decorated, oxidation_error = decorate_oxidation_states(structure)
        structure_record["oxidation_state_error"] = oxidation_error
        if decorated is None:
            decisions = [{"mapping_status": "unresolved_oxidation_states"} for _ in range(len(rows))]
            structure_record["structure_status"] = "valid_unresolved"
        else:
            decisions = assign_rows_to_orbits(rows, decorated, orbits)
            structure_record["structure_status"] = (
                "valid_all_strict"
                if all(decision["mapping_status"] == "strict" for decision in decisions)
                else "valid_partly_resolved"
            )
        structure_rows.append(structure_record)

        graph_base_features: list[list[float]] | None = None
        graph_base_edges: list[tuple[int, int, float]] | None = None

        for (_, row), decision in zip(rows.iterrows(), decisions):
            vacancy_label = f"v{int(row['v_number'])}"
            sample_id = f"d3_{pristine_id}__{vacancy_label}"
            record = {
                **base_mapping,
                "sample_id": sample_id,
                "source_row_index": int(row["source_row_index"]),
                "source_label": row["OQMD_ID_pristine"],
                "vacancy_site_label": vacancy_label,
                "oqmd_defect_id": row["OQMD_ID_defect"],
                "vacancy_formation_energy_eV": float(row["evf"]),
                "oxygen_orbit_count": symmetry_metadata["oxygen_orbit_count"],
                "symprec_min": symmetry_metadata["symprec_min"],
                "symprec_max": symmetry_metadata["symprec_max"],
                **decision,
            }
            mapping_rows.append(record)
            status_counts[str(decision["mapping_status"])] += 1
            if decision["mapping_status"] not in INCLUDED_MAPPING_STATUSES:
                continue

            target_indices = [int(value) for value in str(decision["target_atom_indices_zero_based"]).split(";")]
            graph_file = f"data/dataset3/graphs/{sample_id}.json"
            confidence = "strict_unique" if decision["mapping_status"] == "strict" else "descriptor_matched_nonunique"
            label_record = {
                "row_id": int(row["source_row_index"]),
                "formula": structure.composition.reduced_formula,
                "full_name": sample_id,
                "dataset_id": "dataset3",
                "pristine_id": pristine_id,
                "vacancy_site_label": vacancy_label,
                "vacancy_formation_energy": float(row["evf"]),
                "equivalent_atom_count": len(target_indices),
                "target_atom_indices_zero_based": ";".join(map(str, target_indices)),
                "cif_file": f"data/dataset3/cifs/{pristine_id}.cif",
                "graph_file": graph_file,
                "mapping_confidence": confidence,
            }
            selected_label_rows.append(label_record)
            if decision["mapping_status"] == "strict":
                strict_label_rows.append(label_record.copy())
            for instance, atom_index in enumerate(target_indices, 1):
                site_record = {
                    "dataset_id": "dataset3",
                    "site_sample_id": f"{sample_id}__atom{atom_index:04d}",
                    "sample_id": sample_id,
                    "pristine_id": pristine_id,
                    "vacancy_site_label": vacancy_label,
                    "equivalent_instance_index_one_based": instance,
                    "target_atom_index_zero_based": atom_index,
                    "target_atom_index_one_based": atom_index + 1,
                    "vacancy_formation_energy_eV": float(row["evf"]),
                    "cif_file": f"data/dataset3/cifs/{pristine_id}.cif",
                    "mapping_confidence": confidence,
                }
                selected_site_rows.append(site_record)
                if decision["mapping_status"] == "strict":
                    strict_site_rows.append(site_record.copy())
            if build_graphs:
                graph_path = graph_output / f"{sample_id}.json"
                if overwrite or not graph_path.exists():
                    assert properties is not None
                    if graph_base_features is None:
                        graph_base_features = _base_node_features(structure, properties)
                    if graph_base_edges is None:
                        graph_base_edges = _base_edges(structure)
                    records = build_graph_records(
                        structure,
                        target_indices,
                        int(row["source_row_index"]),
                        pristine_id,
                        vacancy_label,
                        float(row["evf"]),
                        properties,
                        graph_base_features,
                        graph_base_edges,
                    )
                    with graph_path.open("w", encoding="utf-8") as handle:
                        json.dump(records, handle, ensure_ascii=False, separators=(",", ":"))

        if sequence % 100 == 0:
            print(f"processed {sequence}/{len(grouped)} structures", flush=True)

    structures = pd.DataFrame(structure_rows)
    mappings = pd.DataFrame(mapping_rows)
    selected_labels = pd.DataFrame(selected_label_rows)
    selected_sites = pd.DataFrame(selected_site_rows)
    labels = pd.DataFrame(strict_label_rows)
    sites = pd.DataFrame(strict_site_rows)
    structures.to_csv(OUTPUT_ROOT / "structures.csv", index=False)
    mappings.to_csv(OUTPUT_ROOT / "mapping_all.csv", index=False)
    selected_labels.to_csv(OUTPUT_ROOT / "labels.csv", index=False)
    selected_sites.to_csv(OUTPUT_ROOT / "sites.csv", index=False)
    labels.to_csv(OUTPUT_ROOT / "labels_strict.csv", index=False)
    sites.to_csv(OUTPUT_ROOT / "sites_strict.csv", index=False)

    def split_by_structure(frame: pd.DataFrame, destination: Path):
        """Write a deterministic 90/10 split and return its two frames."""
        destination.mkdir(parents=True, exist_ok=True)
        structure_ids = np.asarray(sorted(frame["pristine_id"].unique()), dtype=int)
        rng = np.random.default_rng(42)
        rng.shuffle(structure_ids)
        validation_count = max(1, int(round(0.1 * len(structure_ids))))
        validation_ids = set(structure_ids[:validation_count].tolist())
        train = frame[~frame["pristine_id"].isin(validation_ids)].copy()
        validation = frame[frame["pristine_id"].isin(validation_ids)].copy()
        train.to_csv(destination / "train.csv", index=False)
        validation.to_csv(destination / "validation.csv", index=False)
        return train, validation

    # Split by pristine structure, never by expanded graph, so all v labels and
    # equivalent target atoms of a crystal remain on one side.
    split_base = PROJECT_ROOT / "data" / "splits"
    dataset3_train, dataset3_validation = split_by_structure(
        selected_labels, split_base / "dataset3_matched_random_holdout90_10_seed42"
    )
    strict_train, strict_validation = split_by_structure(
        labels, split_base / "dataset3_strict_random_holdout90_10_seed42"
    )

    # A ready-to-use data1+data2+strict-data3 split.  Existing data1/2 split
    # membership is preserved, while dataset3 retains its structure grouping.
    data12_root = PROJECT_ROOT / "data" / "splits" / "random_holdout90_10_seed42"
    for suffix, train, validation in (
        ("matched", dataset3_train, dataset3_validation),
        ("strict", strict_train, strict_validation),
    ):
        combined_root = PROJECT_ROOT / "data" / "splits" / f"data123_{suffix}_random_holdout90_10_seed42"
        combined_root.mkdir(parents=True, exist_ok=True)
        for split_name, dataset3_split in (("train", train), ("validation", validation)):
            data12_split = pd.read_csv(data12_root / f"{split_name}.csv")
            pd.concat([data12_split, dataset3_split], ignore_index=True, sort=False).to_csv(
                combined_root / f"{split_name}.csv", index=False
            )

    summary = {
        "source_csv_rows": len(data),
        "source_structures": data["pristine_id"].nunique(),
        "composition_valid_structures": int(structures["composition_valid"].sum()),
        "included_labels": len(selected_labels),
        "included_expanded_graphs": len(selected_sites),
        "included_structures": int(selected_labels["pristine_id"].nunique()),
        "strict_labels": len(labels),
        "strict_expanded_graphs": len(sites),
        "included_train_labels": len(dataset3_train),
        "included_validation_labels": len(dataset3_validation),
        "included_train_structures": int(dataset3_train["pristine_id"].nunique()),
        "included_validation_structures": int(dataset3_validation["pristine_id"].nunique()),
        "strict_train_labels": len(strict_train),
        "strict_validation_labels": len(strict_validation),
        "mapping_status_counts": dict(Counter(mappings["mapping_status"])),
        "graphs_built": build_graphs,
    }
    with (OUTPUT_ROOT / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-graphs",
        action="store_true",
        help="Also build strict CAGNN graph JSON files (the mapping audit is always built).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace copied CIFs and graph JSON files.")
    args = parser.parse_args()
    summary = prepare(args.build_graphs, args.overwrite)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
