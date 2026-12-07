#!/usr/bin/env python3
"""Train CGCNN, CAGNN and VCGNN on one crystal-isolated frozen split.

The experiment exports graph-level and vacancy-label-level predictions plus
plot-ready histories and grouped metrics.  All models use the identical frozen
train/validation manifests and random seed.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch_geometric
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT_ROOT / "model"
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

from train_cagnn import CAGNN, set_seed  # noqa: E402
from train_cgcnn import CGCNN  # noqa: E402
from train_vcgnn import VCGNN  # noqa: E402


SPLIT_ROOT = (
    PROJECT_ROOT / "data" / "splits" / "CRYSTAL_ISOLATED_DATA123_90_10_SEED42"
)
DEFAULT_RESULT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "CRYSTAL_ISOLATED_DATA123__CGCNN_CAGNN_VCGNN__SEED42"
)
MODEL_FACTORIES: dict[str, Callable[[], torch.nn.Module]] = {
    "CGCNN": CGCNN,
    "CAGNN": CAGNN,
    "VCGNN": VCGNN,
}
ARCHITECTURES = {
    "CGCNN": "RBF32-Linear64-2xCGConv(BN+Softplus)-global_mean",
    "CAGNN": "RBF32-NNConv64-GAT4heads-global_mean",
    "VCGNN": "RBF32-3xResidualEdge64-target_global",
}
ENERGY_BIN_EDGES = [-math.inf, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, math.inf]


def write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def load_expanded_graphs(manifest_path: Path) -> tuple[list[Data], pd.DataFrame]:
    manifest = pd.read_csv(manifest_path)
    graphs: list[Data] = []
    metadata: list[dict[str, object]] = []
    for row in tqdm(
        manifest.to_dict(orient="records"),
        desc=f"Loading {manifest_path.stem}",
        colour="green",
    ):
        graph_path = PROJECT_ROOT / str(row["graph_file"])
        with graph_path.open("r", encoding="utf-8") as handle:
            expanded = json.load(handle)
        expected_count = int(row["equivalent_atom_count"])
        if len(expanded) != expected_count:
            raise ValueError(
                f"Graph count mismatch for {row['full_name']}: "
                f"manifest={expected_count}, JSON={len(expanded)}"
            )
        manifest_energy = float(row["vacancy_formation_energy_eV"])
        for graph_index, item in enumerate(expanded):
            graph_energy = float(item["Oxy_vacancy_formation_energy"])
            if not math.isclose(graph_energy, manifest_energy, abs_tol=1e-5):
                raise ValueError(
                    f"Energy mismatch for {row['full_name']} graph {graph_index}: "
                    f"manifest={manifest_energy}, JSON={graph_energy}"
                )
            source_nodes = [edge[0] for edge in item["edges"]]
            target_nodes = [edge[1] for edge in item["edges"]]
            graphs.append(
                Data(
                    x=torch.tensor(item["node_features"], dtype=torch.float32),
                    y=torch.tensor(graph_energy, dtype=torch.float32),
                    edge_index=torch.tensor(
                        [source_nodes, target_nodes], dtype=torch.long
                    ),
                    edge_attr=torch.tensor(item["edge_attr"], dtype=torch.float32),
                )
            )
            metadata.append(
                {
                    "graph_uid": f"u{int(row['unified_label_index']):05d}_g{graph_index:03d}",
                    "unified_label_index": int(row["unified_label_index"]),
                    "expanded_graph_index": graph_index,
                    "dataset_id": str(row["dataset_id"]),
                    "split": str(row["split"]),
                    "crystal_group_id": str(row["crystal_group_id"]),
                    "structure_key": str(row["structure_key"]),
                    "source_label_index": int(row["source_label_index"]),
                    "source_formula": str(row["source_formula"]),
                    "reduced_formula": str(row["reduced_formula"]),
                    "full_name": str(row["full_name"]),
                    "vacancy_site_label": str(row["vacancy_site_label"]),
                    "mapping_confidence": str(row["mapping_confidence"]),
                    "graph_crystal_name": str(item["crystal_name"]),
                    "graph_oxygen_site_label": str(item["Oxy_site_label"]),
                    "target_atom_index": int(item["Oxy_site_index"]),
                    "y_true_eV": graph_energy,
                }
            )
    metadata_frame = pd.DataFrame(metadata)
    if len(graphs) != int(manifest["equivalent_atom_count"].sum()):
        raise AssertionError("Expanded graph total does not match manifest")
    if metadata_frame["graph_uid"].duplicated().any():
        raise AssertionError("graph_uid is not unique")
    return graphs, metadata_frame


def regression_metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    target = np.asarray(target, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    residual = prediction - target
    abs_error = np.abs(residual)
    denominator = float(np.sum((target - target.mean()) ** 2))
    r2 = float(1.0 - np.sum(residual**2) / denominator) if denominator > 0 else float("nan")
    if len(target) > 1 and np.std(target) > 0 and np.std(prediction) > 0:
        pearson_r = float(np.corrcoef(target, prediction)[0, 1])
    else:
        pearson_r = float("nan")
    return {
        "n": int(len(target)),
        "mae_eV": float(abs_error.mean()),
        "rmse_eV": float(np.sqrt(np.mean(residual**2))),
        "r2": r2,
        "pearson_r": pearson_r,
        "bias_eV": float(residual.mean()),
        "median_absolute_error_eV": float(np.median(abs_error)),
        "max_absolute_error_eV": float(abs_error.max()),
        "mean_true_eV": float(target.mean()),
        "std_true_eV": float(target.std(ddof=0)),
        "mean_prediction_eV": float(prediction.mean()),
        "std_prediction_eV": float(prediction.std(ddof=0)),
    }


def finite_json_metrics(metrics: dict[str, float | int]) -> dict[str, float | int | None]:
    return {
        key: (None if isinstance(value, float) and not math.isfinite(value) else value)
        for key, value in metrics.items()
    }


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    predictions: list[np.ndarray] = []
    for batch in loader:
        batch = batch.to(device)
        predictions.append(model(batch).view(-1).detach().cpu().numpy())
    return np.concatenate(predictions).astype(float)


def add_prediction_columns(metadata: pd.DataFrame, prediction: np.ndarray) -> pd.DataFrame:
    if len(metadata) != len(prediction):
        raise ValueError("Prediction count does not match metadata")
    result = metadata.copy()
    result["y_pred_eV"] = prediction
    result["residual_pred_minus_true_eV"] = result["y_pred_eV"] - result["y_true_eV"]
    result["absolute_error_eV"] = result["residual_pred_minus_true_eV"].abs()
    result["squared_error_eV2"] = result["residual_pred_minus_true_eV"] ** 2
    return result


def aggregate_by_vacancy_label(predictions: pd.DataFrame) -> pd.DataFrame:
    identity = [
        "unified_label_index",
        "dataset_id",
        "split",
        "crystal_group_id",
        "structure_key",
        "source_label_index",
        "source_formula",
        "reduced_formula",
        "full_name",
        "vacancy_site_label",
        "mapping_confidence",
        "y_true_eV",
    ]
    result = (
        predictions.groupby(identity, dropna=False, sort=False)["y_pred_eV"]
        .agg(
            equivalent_graph_count="size",
            y_pred_eV="mean",
            y_pred_std_across_equivalent_sites_eV="std",
            y_pred_min_eV="min",
            y_pred_max_eV="max",
        )
        .reset_index()
    )
    result["y_pred_std_across_equivalent_sites_eV"] = result[
        "y_pred_std_across_equivalent_sites_eV"
    ].fillna(0.0)
    result["residual_pred_minus_true_eV"] = result["y_pred_eV"] - result["y_true_eV"]
    result["absolute_error_eV"] = result["residual_pred_minus_true_eV"].abs()
    result["squared_error_eV2"] = result["residual_pred_minus_true_eV"] ** 2
    return result


def grouped_metric_rows(
    predictions: pd.DataFrame, model_name: str, evaluation_unit: str
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    def append(grouping: str, group_value: str, frame: pd.DataFrame) -> None:
        rows.append(
            {
                "model": model_name,
                "evaluation_unit": evaluation_unit,
                "split": str(frame["split"].iloc[0]),
                "grouping": grouping,
                "group_value": group_value,
                **regression_metrics(frame["y_true_eV"].to_numpy(), frame["y_pred_eV"].to_numpy()),
            }
        )

    for split_name, split_frame in predictions.groupby("split", sort=True):
        append("overall", "all", split_frame)
        for dataset_id, frame in split_frame.groupby("dataset_id", sort=True):
            append("dataset_id", str(dataset_id), frame)
        for confidence, frame in split_frame.groupby("mapping_confidence", sort=True):
            append("mapping_confidence", str(confidence), frame)
        energy_bins = pd.cut(
            split_frame["y_true_eV"],
            bins=ENERGY_BIN_EDGES,
            right=False,
            include_lowest=True,
        )
        for energy_bin, frame in split_frame.groupby(energy_bins, observed=True, sort=True):
            append("true_energy_bin_eV", str(energy_bin), frame)
    return rows


def error_quantiles(
    predictions: pd.DataFrame, model_name: str, evaluation_unit: str
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    quantiles = [0.0, 0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
    for split_name, frame in predictions.groupby("split", sort=True):
        values = frame["absolute_error_eV"].to_numpy()
        for quantile, value in zip(quantiles, np.quantile(values, quantiles)):
            rows.append(
                {
                    "model": model_name,
                    "evaluation_unit": evaluation_unit,
                    "split": split_name,
                    "quantile": quantile,
                    "absolute_error_eV": float(value),
                }
            )
    return pd.DataFrame(rows)


def train_one_model(
    model_name: str,
    train_graphs: list[Data],
    validation_graphs: list[Data],
    train_metadata: pd.DataFrame,
    validation_metadata: pd.DataFrame,
    result_dir: Path,
    batch_size: int,
    epochs: int,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    set_seed(seed)
    model = MODEL_FACTORIES[model_name]().to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    train_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_graphs,
        batch_size=batch_size,
        shuffle=True,
        generator=train_generator,
    )
    validation_loader = DataLoader(validation_graphs, batch_size=batch_size, shuffle=False)
    train_prediction_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=False)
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
    checkpoint = result_dir / "best_model_state.pth"
    history: list[dict[str, object]] = []
    best_mae = float("inf")
    best_epoch = 0
    training_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        absolute_error_sum = 0.0
        graph_count = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(batch).view(-1)
            target = batch.y.view(-1)
            loss = F.l1_loss(output, target)
            loss.backward()
            optimizer.step()
            absolute_error_sum += float(torch.abs(output.detach() - target).sum().item())
            graph_count += int(target.numel())
        train_optimization_mae = absolute_error_sum / graph_count
        validation_prediction = predict(model, validation_loader, device)
        validation_metrics = regression_metrics(
            validation_metadata["y_true_eV"].to_numpy(), validation_prediction
        )
        validation_mae = float(validation_metrics["mae_eV"])
        improved = validation_mae < best_mae
        if improved:
            best_mae = validation_mae
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint)
        current_lr = float(optimizer.param_groups[0]["lr"])
        epoch_seconds = time.perf_counter() - epoch_start
        history.append(
            {
                "model": model_name,
                "epoch": epoch,
                "optimization_train_mae_eV": train_optimization_mae,
                "validation_mae_eV": validation_metrics["mae_eV"],
                "validation_rmse_eV": validation_metrics["rmse_eV"],
                "validation_r2": validation_metrics["r2"],
                "validation_pearson_r": validation_metrics["pearson_r"],
                "best_validation_mae_eV_so_far": best_mae,
                "best_epoch_so_far": best_epoch,
                "learning_rate": current_lr,
                "epoch_seconds": epoch_seconds,
                "gpu_peak_memory_MiB": (
                    float(torch.cuda.max_memory_allocated(device) / 1024**2)
                    if device.type == "cuda"
                    else 0.0
                ),
            }
        )
        scheduler.step(train_optimization_mae)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"[{model_name}] epoch {epoch:03d}/{epochs}: "
                f"train={train_optimization_mae:.4f}, val={validation_mae:.4f}, "
                f"best={best_mae:.4f}@{best_epoch}, lr={current_lr:g}, "
                f"time={epoch_seconds:.1f}s",
                flush=True,
            )

    history_frame = pd.DataFrame(history)
    history_frame.to_csv(result_dir / "training_history.csv", index=False)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    train_predictions = add_prediction_columns(
        train_metadata, predict(model, train_prediction_loader, device)
    )
    validation_predictions = add_prediction_columns(
        validation_metadata, predict(model, validation_loader, device)
    )
    all_graph_predictions = pd.concat(
        [train_predictions, validation_predictions], ignore_index=True
    )
    all_label_predictions = aggregate_by_vacancy_label(all_graph_predictions)

    train_predictions.to_csv(result_dir / "predictions_train_graph_level.csv", index=False)
    validation_predictions.to_csv(
        result_dir / "predictions_validation_graph_level.csv", index=False
    )
    for split_name in ("train", "validation"):
        all_label_predictions[all_label_predictions["split"] == split_name].to_csv(
            result_dir / f"predictions_{split_name}_vacancy_label_level.csv", index=False
        )

    metric_rows = grouped_metric_rows(all_graph_predictions, model_name, "expanded_graph")
    metric_rows.extend(
        grouped_metric_rows(all_label_predictions, model_name, "vacancy_label")
    )
    metrics_frame = pd.DataFrame(metric_rows)
    metrics_frame.to_csv(result_dir / "metrics_grouped.csv", index=False)
    quantile_frame = pd.concat(
        [
            error_quantiles(all_graph_predictions, model_name, "expanded_graph"),
            error_quantiles(all_label_predictions, model_name, "vacancy_label"),
        ],
        ignore_index=True,
    )
    quantile_frame.to_csv(result_dir / "absolute_error_quantiles.csv", index=False)

    validation_graph_metrics = regression_metrics(
        validation_predictions["y_true_eV"].to_numpy(),
        validation_predictions["y_pred_eV"].to_numpy(),
    )
    validation_labels = all_label_predictions[all_label_predictions["split"] == "validation"]
    validation_label_metrics = regression_metrics(
        validation_labels["y_true_eV"].to_numpy(),
        validation_labels["y_pred_eV"].to_numpy(),
    )
    summary: dict[str, object] = {
        "model": model_name,
        "architecture": ARCHITECTURES[model_name],
        "parameters": parameter_count,
        "seed": seed,
        "epochs_requested": epochs,
        "best_epoch": best_epoch,
        "training_seconds": time.perf_counter() - training_start,
        "batch_size": batch_size,
        "optimizer": "Adam(lr=0.001, weight_decay=0.0001)",
        "scheduler": "ReduceLROnPlateau(train_MAE, factor=0.5, patience=5, min_lr=0.0001)",
        "validation_graph_level": finite_json_metrics(validation_graph_metrics),
        "validation_vacancy_label_level": finite_json_metrics(validation_label_metrics),
    }
    write_json(result_dir / "summary.json", summary)
    pd.DataFrame(
        [
            {
                "model": model_name,
                "architecture": ARCHITECTURES[model_name],
                "parameters": parameter_count,
                "best_epoch": best_epoch,
                "training_seconds": summary["training_seconds"],
                **{f"graph_{key}": value for key, value in validation_graph_metrics.items()},
                **{f"label_{key}": value for key, value in validation_label_metrics.items()},
            }
        ]
    ).to_csv(result_dir / "summary.csv", index=False)
    return summary, history_frame, validation_predictions


def audit_split(split_root: Path) -> dict[str, object]:
    train = pd.read_csv(split_root / "train.csv")
    validation = pd.read_csv(split_root / "validation.csv")
    group_overlap = sorted(set(train["crystal_group_id"]) & set(validation["crystal_group_id"]))
    structure_overlap = sorted(set(train["structure_key"]) & set(validation["structure_key"]))
    if group_overlap or structure_overlap:
        raise ValueError("Crystal-isolation audit failed")
    return {
        "passed": True,
        "train_crystal_groups": int(train["crystal_group_id"].nunique()),
        "validation_crystal_groups": int(validation["crystal_group_id"].nunique()),
        "crystal_group_overlap_count": len(group_overlap),
        "source_structure_overlap_count": len(structure_overlap),
        "train_expanded_graphs": int(train["equivalent_atom_count"].sum()),
        "validation_expanded_graphs": int(validation["equivalent_atom_count"].sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--models", nargs="+", choices=tuple(MODEL_FACTORIES), default=list(MODEL_FACTORIES)
    )
    parser.add_argument(
        "--split-root",
        type=Path,
        default=SPLIT_ROOT,
        help="Frozen crystal-isolated split containing train.csv and validation.csv.",
    )
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    args = parser.parse_args()
    if args.seed != 42:
        raise ValueError("The frozen split and iconic result directory are defined for seed 42")

    split_root = args.split_root.resolve()
    result_root = args.result_root.resolve()
    result_root.mkdir(parents=True, exist_ok=True)
    split_export = result_root / "00_DATA_SPLIT"
    split_export.mkdir(exist_ok=True)
    for name in (
        "summary.json",
        "train.csv",
        "validation.csv",
        "structures.csv",
        "crystal_groups.csv",
    ):
        shutil.copy2(split_root / name, split_export / name)

    split_audit = audit_split(split_root)
    write_json(split_export / "leakage_audit.json", split_audit)
    train_graphs, train_metadata = load_expanded_graphs(split_root / "train.csv")
    validation_graphs, validation_metadata = load_expanded_graphs(
        split_root / "validation.csv"
    )
    if len(train_graphs) != split_audit["train_expanded_graphs"]:
        raise AssertionError("Loaded train graph count failed split audit")
    if len(validation_graphs) != split_audit["validation_expanded_graphs"]:
        raise AssertionError("Loaded validation graph count failed split audit")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "device": str(device),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    run_config = {
        "experiment": result_root.name,
        "models": args.models,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "split_root": str(split_root),
        "result_root": str(result_root),
        "split_audit": split_audit,
        "environment": environment,
    }
    write_json(result_root / "run_config.json", run_config)

    summaries: list[dict[str, object]] = []
    histories: list[pd.DataFrame] = []
    validation_predictions_by_model: dict[str, pd.DataFrame] = {}
    for model_name in args.models:
        model_result_dir = result_root / model_name
        print(f"\nStarting {model_name} -> {model_result_dir}", flush=True)
        summary, history, validation_predictions = train_one_model(
            model_name=model_name,
            train_graphs=train_graphs,
            validation_graphs=validation_graphs,
            train_metadata=train_metadata,
            validation_metadata=validation_metadata,
            result_dir=model_result_dir,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            device=device,
        )
        summaries.append(summary)
        histories.append(history)
        validation_predictions_by_model[model_name] = validation_predictions
        write_json(result_root / "experiment_status.json", {"completed_models": [x["model"] for x in summaries]})

    comparison_rows: list[dict[str, object]] = []
    for summary in summaries:
        comparison_rows.append(
            {
                "model": summary["model"],
                "architecture": summary["architecture"],
                "parameters": summary["parameters"],
                "best_epoch": summary["best_epoch"],
                "training_seconds": summary["training_seconds"],
                **{
                    f"validation_graph_{key}": value
                    for key, value in summary["validation_graph_level"].items()
                },
                **{
                    f"validation_label_{key}": value
                    for key, value in summary["validation_vacancy_label_level"].items()
                },
            }
        )
    comparison = pd.DataFrame(comparison_rows).sort_values("validation_graph_mae_eV")
    comparison.to_csv(result_root / "MODEL_COMPARISON.csv", index=False)
    pd.concat(histories, ignore_index=True).to_csv(
        result_root / "ALL_MODELS_TRAINING_HISTORY.csv", index=False
    )

    first_model = args.models[0]
    combined = validation_predictions_by_model[first_model][
        [
            "graph_uid",
            "dataset_id",
            "crystal_group_id",
            "structure_key",
            "full_name",
            "vacancy_site_label",
            "mapping_confidence",
            "target_atom_index",
            "y_true_eV",
        ]
    ].copy()
    for model_name in args.models:
        frame = validation_predictions_by_model[model_name]
        if not np.array_equal(combined["graph_uid"].to_numpy(), frame["graph_uid"].to_numpy()):
            raise AssertionError("Validation graph ordering differs between models")
        combined[f"y_pred_{model_name}_eV"] = frame["y_pred_eV"].to_numpy()
        combined[f"absolute_error_{model_name}_eV"] = frame["absolute_error_eV"].to_numpy()
    combined.to_csv(result_root / "VALIDATION_PREDICTIONS_ALL_MODELS.csv", index=False)

    validation_table_rows = "\n".join(
        "| {model} | {best_epoch} | {mae:.6f} | {rmse:.6f} | {r2:.6f} |".format(
            model=summary["model"],
            best_epoch=summary["best_epoch"],
            mae=summary["validation_vacancy_label_level"]["mae_eV"],
            rmse=summary["validation_vacancy_label_level"]["rmse_eV"],
            r2=summary["validation_vacancy_label_level"]["r2"],
        )
        for summary in summaries
    )
    readme = f"""# {result_root.name}

- Fixed split: 90/10 by pymatgen-matched crystal group, seed {args.seed}
- Frozen split source: `{split_root}`
- Train: {split_audit['train_crystal_groups']} crystal groups, {split_audit['train_expanded_graphs']} expanded graphs
- Validation: {split_audit['validation_crystal_groups']} crystal groups, {split_audit['validation_expanded_graphs']} expanded graphs
- Leakage audit: zero shared crystal groups and zero shared source structures
- Models: {', '.join(args.models)}
- Epochs: {args.epochs}; batch size: {args.batch_size}

## Vacancy-label-level validation metrics

| Model | Best epoch | MAE (eV) | RMSE (eV) | R² |
|---|---:|---:|---:|---:|
{validation_table_rows}

`MODEL_COMPARISON.csv` and `VALIDATION_PREDICTIONS_ALL_MODELS.csv` are the main
cross-model plotting tables. Each model directory contains full epoch history,
graph-level predictions, vacancy-label-level predictions, grouped metrics,
error quantiles, configuration summary and the best checkpoint.
"""
    (result_root / "README.md").write_text(readme, encoding="utf-8")
    write_json(
        result_root / "experiment_status.json",
        {"completed_models": args.models, "complete": True},
    )
    print("\nExperiment complete")
    print(comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
