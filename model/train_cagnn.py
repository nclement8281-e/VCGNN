"""Train the official RBF32 CAGNN baseline."""

import argparse
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn import Linear, ReLU, Sequential
from torch_geometric.nn import BatchNorm, GATConv, NNConv, global_mean_pool
from tqdm import tqdm

from data_loader import random_holdout_paths, read_graph_data_from_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "results" / "cagnn" / "baseline_rbf32_seed42"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class GaussianRBF(torch.nn.Module):
    """Expand scalar distances over fixed Gaussian radial basis functions."""

    def __init__(self, num_rbf=32, cutoff=6.0):
        super().__init__()
        if num_rbf < 2 or cutoff <= 0.0:
            raise ValueError("num_rbf must be >=2 and cutoff must be positive")
        centers = torch.linspace(0.0, cutoff, num_rbf)
        spacing = float(centers[1] - centers[0])
        self.register_buffer("centers", centers)
        self.gamma = 0.5 / (spacing * spacing)
        self.cutoff = cutoff

    def forward(self, distance):
        distance = distance.view(-1, 1)
        basis = torch.exp(-self.gamma * (distance - self.centers) ** 2)
        scaled = torch.clamp(distance / self.cutoff, min=0.0, max=1.0)
        envelope = 0.5 * (torch.cos(math.pi * scaled) + 1.0)
        envelope = envelope * (distance <= self.cutoff)
        return basis * envelope


class CAGNN(torch.nn.Module):
    """NNConv -> GATConv -> global mean baseline with RBF32 edge input."""

    def __init__(
        self,
        num_node_features=32,
        hidden_dim=64,
        heads=4,
        num_rbf=32,
        cutoff=6.0,
        dropout=0.3,
        batchnorm_momentum=0.03,
    ):
        super().__init__()
        self.dropout = dropout
        self.rbf = GaussianRBF(num_rbf, cutoff)
        edge_dim = num_rbf + 1
        weight_dim = hidden_dim * num_node_features
        self.edge_net = Sequential(
            Linear(edge_dim, weight_dim),
            ReLU(),
            Linear(weight_dim, weight_dim),
        )
        self.conv1 = NNConv(
            num_node_features,
            hidden_dim,
            self.edge_net,
            aggr="add",
        )
        self.norm1 = BatchNorm(hidden_dim, momentum=batchnorm_momentum)
        self.conv2 = GATConv(
            hidden_dim,
            hidden_dim // heads,
            heads=heads,
            concat=True,
        )
        self.norm2 = BatchNorm(hidden_dim, momentum=batchnorm_momentum)
        self.lin = Linear(hidden_dim, 1)

    def expand_edge_attr(self, edge_attr):
        return torch.cat([self.rbf(edge_attr[:, 0]), edge_attr[:, 1:2]], dim=-1)

    def forward(self, data):
        edge_attr = self.expand_edge_attr(data.edge_attr)
        x = self.conv1(data.x, data.edge_index, edge_attr)
        x = F.dropout(self.norm1(F.relu(x)), self.dropout, self.training)
        x = self.conv2(x, data.edge_index)
        x = F.dropout(self.norm2(F.relu(x)), self.dropout, self.training)
        return self.lin(global_mean_pool(x, data.batch))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    targets, predictions = [], []
    for batch in loader:
        batch = batch.to(device)
        targets.extend(batch.y.view(-1).cpu().tolist())
        predictions.extend(model(batch).view(-1).cpu().tolist())
    target = np.asarray(targets, dtype=float)
    prediction = np.asarray(predictions, dtype=float)
    residual = prediction - target
    denominator = np.sum((target - target.mean()) ** 2)
    return {
        "mae_eV": float(np.mean(np.abs(residual))),
        "rmse_eV": float(np.sqrt(np.mean(residual**2))),
        "r2": float(1.0 - np.sum(residual**2) / denominator),
    }


def fit(model, train_loader, validation_loader, result_dir, epochs=200):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        threshold=0.001,
        threshold_mode="abs",
        min_lr=0.0001,
        patience=5,
    )
    result_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_mae, best_epoch = float("inf"), 0
    for epoch in tqdm(range(1, epochs + 1), desc="Epoch"):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = F.l1_loss(model(batch), batch.y.view(-1, 1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        train_loss = total_loss / len(train_loader)
        metrics = evaluate(model, validation_loader, device)
        if metrics["mae_eV"] < best_mae:
            best_mae = metrics["mae_eV"]
            best_epoch = epoch
            torch.save(model.state_dict(), result_dir / "best_modeldict.pth")
        learning_rate = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": epoch,
            "train_mae_eV": train_loss,
            "validation_mae_eV": metrics["mae_eV"],
            "learning_rate": learning_rate,
        })
        tqdm.write(
            f"Epoch {epoch}: train={train_loss:.4f}, val={metrics['mae_eV']:.4f}, "
            f"best={best_mae:.4f}@{best_epoch}, lr={learning_rate:g}"
        )
        scheduler.step(train_loss)
    pd.DataFrame(history).to_csv(result_dir / "history.csv", index=False)
    model.load_state_dict(
        torch.load(result_dir / "best_modeldict.pth", map_location=device, weights_only=True)
    )
    return best_epoch, evaluate(model, validation_loader, device)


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
    model = CAGNN()
    result_dir = RESULT_DIR if args.dataset == "data12" else RESULT_DIR.parent / f"{RESULT_DIR.name}_{args.dataset}"
    best_epoch, metrics = fit(model, train_loader, validation_loader, result_dir, args.epochs)
    summary = {
        "model": "CAGNN",
        "architecture": "RBF32-NNConv-GAT-global_mean",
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
