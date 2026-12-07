"""Validate the standalone CAGNN dataset layout without modifying files."""

import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"


def main():
    labels_path = DATA_ROOT / "labels.csv"
    cif_root = DATA_ROOT / "cifs"
    graph_root = DATA_ROOT / "graphs"

    with labels_path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    expected_cifs = {f"{row['formula']}.cif" for row in rows}
    expected_graphs = {f"{row['full_name']}.json" for row in rows}
    actual_cifs = {path.name for path in cif_root.glob("*.cif")}
    actual_graphs = {path.name for path in graph_root.glob("*.json")}

    assert len(rows) == 2540, f"unexpected label count: {len(rows)}"
    assert expected_cifs == actual_cifs, "CIF manifest does not match labels.csv"
    assert expected_graphs == actual_graphs, "graph manifest does not match labels.csv"

    sample_path = graph_root / sorted(expected_graphs)[0]
    with sample_path.open("r", encoding="utf-8") as file:
        records = json.load(file)
    assert records, f"empty graph file: {sample_path.name}"
    for record in records:
        assert len(record["node_features"][0]) == 32
        assert len(record["edge_attr"][0]) == 2
        assert len(record["edges"]) == len(record["edge_attr"])

    print(f"labels={len(rows)}, cifs={len(actual_cifs)}, graphs={len(actual_graphs)}")
    print("data validation passed")


if __name__ == "__main__":
    main()
