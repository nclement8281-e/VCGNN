# _with_dataset2

import json
import pandas as pd
import torch
from pathlib import Path
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRAPH_DATA_PATH = PROJECT_ROOT / "data" / "graphs"
SPLIT_DATA_PATH = PROJECT_ROOT / "data" / "splits"

RANDOM_HOLDOUT_SPLITS = {
    "data12": SPLIT_DATA_PATH / "random_holdout90_10_seed42",
    "data3": SPLIT_DATA_PATH / "dataset3_matched_random_holdout90_10_seed42",
    "data3_strict": SPLIT_DATA_PATH / "dataset3_strict_random_holdout90_10_seed42",
    "data123": SPLIT_DATA_PATH / "data123_matched_random_holdout90_10_seed42",
    "data123_strict": SPLIT_DATA_PATH / "data123_strict_random_holdout90_10_seed42",
}


def random_holdout_paths(dataset="data12"):
    """Return the prepared train/validation CSVs for a dataset selection."""
    try:
        split_root = RANDOM_HOLDOUT_SPLITS[dataset]
    except KeyError as error:
        raise ValueError(f"Unknown dataset selection: {dataset}") from error
    train_path = split_root / "train.csv"
    validation_path = split_root / "validation.csv"
    if not train_path.is_file() or not validation_path.is_file():
        raise FileNotFoundError(f"Missing prepared split for {dataset}: {split_root}")
    return train_path, validation_path


def _graph_path(vacancy_data, columns):
    """Resolve either a legacy dataset1/2 graph or an explicit graph_file."""
    if "graph_file" in columns:
        graph_file = vacancy_data[columns.index("graph_file")]
        if pd.notna(graph_file) and str(graph_file).strip():
            return PROJECT_ROOT / str(graph_file)
    return GRAPH_DATA_PATH / f"{vacancy_data[2]}.json"


def read_graph_data_from_file(batch_size=2,ov_0_x_csvpath_list=None,ov_0_y_csvpath_list=None):
    ov_0_x_csvpath_list = ov_0_x_csvpath_list or []
    ov_0_y_csvpath_list = ov_0_y_csvpath_list or []
    print("waiting for loading csv data......")
    dft_dataframe_x = pd.concat([pd.read_csv(file, index_col=None, header=0) for file in ov_0_x_csvpath_list])
    dft_dataframe_y = pd.concat([pd.read_csv(file, index_col=None, header=0) for file in ov_0_y_csvpath_list])
    
    train_dataset = []
    #为下面的循环添加tqdm进度条
    x_columns = list(dft_dataframe_x.columns)
    for vacancy_data in tqdm(dft_dataframe_x.values,colour="green",desc="Loading x data"):
        with open(_graph_path(vacancy_data, x_columns), 'r', encoding='utf-8') as file:
            this_vacancy_graphdata_list = json.load(file)
        for site_graph_data in this_vacancy_graphdata_list:
            """
            print("x, crystal_name:",site_graph_data["crystal_name"], 
                  "Oxy_site_label:",site_graph_data["Oxy_site_label"],
                  "Oxy_site_index:",site_graph_data["Oxy_site_index"],
                  "vacancy_formation_energy:",site_graph_data["Oxy_vacancy_formation_energy"])
            """
            y = torch.tensor(site_graph_data["Oxy_vacancy_formation_energy"], dtype=torch.float)
            x = torch.tensor(site_graph_data["node_features"], dtype=torch.float)
            source_nodes = [edge[0] for edge in site_graph_data["edges"]]
            target_nodes = [edge[1] for edge in site_graph_data["edges"]]
            edge_index = torch.tensor([source_nodes, target_nodes], dtype=torch.long)
            edge_attr = torch.tensor(site_graph_data["edge_attr"], dtype=torch.float)
            data = Data(x=x, y=y, edge_index=edge_index, edge_attr=edge_attr)
            train_dataset.append(data)

    test_dataset = []
    y_columns = list(dft_dataframe_y.columns)
    for vacancy_data in tqdm(dft_dataframe_y.values,colour="green",desc="Loading y data"):
        with open(_graph_path(vacancy_data, y_columns), 'r', encoding='utf-8') as file:
            this_vacancy_graphdata_list = json.load(file)
        for site_graph_data in this_vacancy_graphdata_list:
            """
            print("y, crystal_name:",site_graph_data["crystal_name"], 
                  "Oxy_site_label:",site_graph_data["Oxy_site_label"],
                  "Oxy_site_index:",site_graph_data["Oxy_site_index"],
                  "vacancy_formation_energy:",site_graph_data["Oxy_vacancy_formation_energy"])
            """
            y = torch.tensor(site_graph_data["Oxy_vacancy_formation_energy"], dtype=torch.float)
            x = torch.tensor(site_graph_data["node_features"], dtype=torch.float)
            source_nodes = [edge[0] for edge in site_graph_data["edges"]]
            target_nodes = [edge[1] for edge in site_graph_data["edges"]]
            edge_index = torch.tensor([source_nodes, target_nodes], dtype=torch.long)
            edge_attr = torch.tensor(site_graph_data["edge_attr"], dtype=torch.float)
            data = Data(x=x, y=y, edge_index=edge_index, edge_attr=edge_attr)
            test_dataset.append(data)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader,test_loader



def test():
    ov_0_x_csvpath_list=[SPLIT_DATA_PATH / "split_by_vacancies" / f"dft_data_subset_{i}.csv" for i in range(1, 5)]
    ov_0_y_csvpath_list=[SPLIT_DATA_PATH / "split_by_vacancies" / "dft_data_subset_0.csv"]
    dft_dataframe_x = pd.concat([pd.read_csv(file, index_col=None, header=0) for file in ov_0_x_csvpath_list])
    dft_dataframe_y = pd.concat([pd.read_csv(file, index_col=None, header=0) for file in ov_0_y_csvpath_list])
    print(len(dft_dataframe_x.values))
    print(len(dft_dataframe_y.values))
    print(dft_dataframe_x.values[0,2])  #KNaLaNbO5_Va_O1


if __name__ == "__main__":
    ov_0_x_csvpath_list=[SPLIT_DATA_PATH / "split_by_vacancies" / f"dft_data_subset_{i}.csv" for i in range(1, 5)]
    ov_0_y_csvpath_list=[SPLIT_DATA_PATH / "split_by_vacancies" / "dft_data_subset_0.csv"]
    train_loader,test_loader=read_graph_data_from_file(2,ov_0_x_csvpath_list,ov_0_y_csvpath_list)
    print(len(train_loader))
    print(len(test_loader))
