"""Train the official vacancy-centered RBF32 VCGNN baseline."""

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.nn import Dropout, LayerNorm, Linear, Sequential, SiLU
from torch_geometric.nn import MessagePassing, global_add_pool, global_mean_pool

from data_loader import random_holdout_paths, read_graph_data_from_file
from train_cagnn import GaussianRBF, fit, set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "vcgnn"
    / "baseline_rbf32_target_global_3layers_seed42"
)


class ResidualEdgeBlock(MessagePassing):
    def __init__(self, hidden_dim=64, dropout=0.2):
        super().__init__(aggr="add", node_dim=0)
        self.message_mlp = Sequential(
            Linear(hidden_dim * 3, hidden_dim * 2),
            SiLU(),
            Linear(hidden_dim * 2, hidden_dim),
        )
        self.update_mlp = Sequential(
            Linear(hidden_dim * 2, hidden_dim * 2),
            SiLU(),
            Linear(hidden_dim * 2, hidden_dim),
        )
        self.dropout = Dropout(dropout)
        self.norm = LayerNorm(hidden_dim)

    def forward(self, x, edge_index, edge_embedding):
        aggregated = self.propagate(
            edge_index, x=x, edge_embedding=edge_embedding
        )
        update = self.update_mlp(torch.cat([x, aggregated], dim=-1))
        return self.norm(x + self.dropout(update))

    def message(self, x_i, x_j, edge_embedding):
        return self.message_mlp(torch.cat([x_i, x_j, edge_embedding], dim=-1))


class VCGNN(torch.nn.Module):
    """Three residual edge blocks with target/global vacancy-centered readout."""

    def __init__(
        self,
        num_node_features=32,
        hidden_dim=64,
        message_layers=3,
        num_rbf=32,
        cutoff=6.0,
        dropout=0.2,
        target_feature_index=12,
    ):
        super().__init__()
        self.target_feature_index = target_feature_index
        self.node_encoder = Sequential(
            Linear(num_node_features, hidden_dim),
            SiLU(),
            LayerNorm(hidden_dim),
        )
        self.rbf = GaussianRBF(num_rbf, cutoff)
        self.edge_encoder = Sequential(
            Linear(num_rbf + 1, hidden_dim),
            SiLU(),
            Linear(hidden_dim, hidden_dim),
            LayerNorm(hidden_dim),
        )
        self.blocks = torch.nn.ModuleList([
            ResidualEdgeBlock(hidden_dim, dropout)
            for _ in range(message_layers)
        ])
        self.readout = Sequential(
            LayerNorm(hidden_dim * 2),
            Linear(hidden_dim * 2, hidden_dim * 2),
            SiLU(),
            Dropout(dropout),
            Linear(hidden_dim * 2, hidden_dim),
            SiLU(),
            Dropout(dropout),
            Linear(hidden_dim, 1),
        )

    def forward(self, data):
        target_mask = data.x[:, self.target_feature_index] > 0.5
        target_counts = global_add_pool(
            target_mask.to(data.x.dtype).unsqueeze(-1), data.batch
        ).view(-1)
        if not bool(torch.all(target_counts == 1).item()):
            raise ValueError("Each graph must contain exactly one target oxygen")

        x = self.node_encoder(data.x)
        edge_embedding = self.edge_encoder(
            torch.cat([self.rbf(data.edge_attr[:, 0]), data.edge_attr[:, 1:2]], dim=-1)
        )
        for block in self.blocks:
            x = block(x, data.edge_index, edge_embedding)

        num_graphs = int(data.batch.max().item()) + 1
        target_readout = global_add_pool(
            x[target_mask], data.batch[target_mask], size=num_graphs
        )
        global_readout = global_mean_pool(x, data.batch, size=num_graphs)
        return self.readout(torch.cat([target_readout, global_readout], dim=-1))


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
    model = VCGNN()
    result_dir = RESULT_DIR if args.dataset == "data12" else RESULT_DIR.parent / f"{RESULT_DIR.name}_{args.dataset}"
    best_epoch, metrics = fit(model, train_loader, validation_loader, result_dir, args.epochs)
    summary = {
        "model": "VCGNN",
        "architecture": "RBF32-3xResidualEdge-target_global",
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
