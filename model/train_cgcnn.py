"""Train the RBF32 CGCNN baseline with two BN + Softplus conv blocks."""

import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.nn import CGConv, global_mean_pool

from data_loader import random_holdout_paths, read_graph_data_from_file
from train_cagnn import GaussianRBF, evaluate, fit, set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "cgcnn"
    / "baseline_rbf32_bn_softplus_2layers_seed42"
)


class CGCNN(torch.nn.Module):
    """Linear encoder -> 2 CGConv(BN) + Softplus -> global mean."""

    def __init__(
        self,
        num_node_features=32,
        hidden_dim=64,
        num_rbf=32,
        cutoff=6.0,
    ):
        super().__init__()
        self.rbf = GaussianRBF(num_rbf, cutoff)
        edge_dim = num_rbf + 1
        self.node_encoder = Linear(num_node_features, hidden_dim)
        self.convs = torch.nn.ModuleList(
            [
                CGConv(
                    hidden_dim,
                    dim=edge_dim,
                    aggr="add",
                    batch_norm=True,
                )
                for _ in range(2)
            ]
        )
        self.fc = Linear(hidden_dim, 1)

    def expand_edge_attr(self, edge_attr):
        return torch.cat([self.rbf(edge_attr[:, 0]), edge_attr[:, 1:2]], dim=-1)

    def forward(self, data):
        x = self.node_encoder(data.x)
        edge_attr = self.expand_edge_attr(data.edge_attr)
        for conv in self.convs:
            x = F.softplus(conv(x, data.edge_index, edge_attr))
        return self.fc(global_mean_pool(x, data.batch))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", choices=("data12", "data3", "data3_strict", "data123", "data123_strict"), default="data12")
    args = parser.parse_args()

    set_seed(args.seed)
    train_csv, validation_csv = random_holdout_paths(args.dataset)
    train_loader, validation_loader = read_graph_data_from_file(
        args.batch_size, [train_csv], [validation_csv]
    )
    model = CGCNN()
    result_dir = RESULT_DIR if args.dataset == "data12" else RESULT_DIR.parent / f"{RESULT_DIR.name}_{args.dataset}"
    best_epoch, metrics = fit(model, train_loader, validation_loader, result_dir, args.epochs)
    summary = {
        "model": "CGCNN",
        "architecture": "RBF32-Linear64-2xCGConv(BN+Softplus)-global_mean",
        "seed": args.seed,
        "dataset": args.dataset,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "parameters": sum(p.numel() for p in model.parameters()),
        **metrics,
    }
    pd.DataFrame([summary]).to_csv(result_dir / "summary.csv", index=False)
    print(summary)


if __name__ == "__main__":
    main()
