#!/usr/bin/env python3
"""Train VCGNN for strict cation-complexity out-of-domain evaluation."""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch_geometric
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT_ROOT / "model"
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

from train_cagnn import set_seed  # noqa: E402
from train_vcgnn import VCGNN  # noqa: E402

from train_crystal_isolated_three_models import (  # noqa: E402
    add_prediction_columns,
    aggregate_by_vacancy_label,
    error_quantiles,
    finite_json_metrics,
    grouped_metric_rows,
    load_expanded_graphs,
    predict,
    regression_metrics,
    write_json,
)


DEFAULT_SPLIT_ROOT = (
    PROJECT_ROOT / "data" / "splits" / "CATION_COMPLEXITY_OOD_DATA123_SEED42"
)
DEFAULT_RESULT_ROOT = (
    PROJECT_ROOT / "results" / "CATION_COMPLEXITY_OOD_DATA123__VCGNN__SEED42"
)
SCENARIOS = (
    "train_cation12_test_cation3",
    "train_cation123_test_cation4",
)
MODEL_NAME = "VCGNN"
ARCHITECTURE = "RBF32-3xResidualEdge64-target_global"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-root", type=Path, default=DEFAULT_SPLIT_ROOT)
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-resamples", type=int, default=5000)
    return parser.parse_args()


def role_subset(
    graphs: list[Data],
    metadata: pd.DataFrame,
    label_ids: set[int],
    role: str,
    cation_count_by_label: dict[int, int],
) -> tuple[list[Data], pd.DataFrame]:
    mask = metadata["unified_label_index"].astype(int).isin(label_ids).to_numpy()
    indices = np.flatnonzero(mask)
    subset_graphs = [graphs[int(index)] for index in indices]
    subset_metadata = metadata.iloc[indices].copy().reset_index(drop=True)
    subset_metadata["split"] = role
    subset_metadata["cation_count"] = (
        subset_metadata["unified_label_index"].astype(int).map(cation_count_by_label)
    )
    if not subset_graphs or subset_metadata["cation_count"].isna().any():
        raise ValueError(f"Invalid or empty {role} subset")
    subset_metadata["cation_count"] = subset_metadata["cation_count"].astype(int)
    return subset_graphs, subset_metadata


def cluster_bootstrap_intervals(
    predictions: pd.DataFrame,
    resamples: int,
    seed: int,
) -> dict[str, object]:
    """Percentile CIs from resampling independent crystal groups."""
    grouped_indices = [
        frame.index.to_numpy(dtype=int)
        for _, frame in predictions.reset_index(drop=True).groupby(
            "crystal_group_id", sort=True
        )
    ]
    rng = np.random.default_rng(seed)
    mae_values: list[float] = []
    r2_values: list[float] = []
    group_count = len(grouped_indices)
    target = predictions["y_true_eV"].to_numpy(dtype=float)
    prediction = predictions["y_pred_eV"].to_numpy(dtype=float)
    for _ in range(resamples):
        sampled_groups = rng.integers(0, group_count, size=group_count)
        sampled_indices = np.concatenate([grouped_indices[index] for index in sampled_groups])
        metrics = regression_metrics(target[sampled_indices], prediction[sampled_indices])
        mae_values.append(float(metrics["mae_eV"]))
        r2 = float(metrics["r2"])
        if math.isfinite(r2):
            r2_values.append(r2)

    def interval(values: list[float]) -> dict[str, float | int]:
        array = np.asarray(values, dtype=float)
        return {
            "valid_resamples": int(len(array)),
            "bootstrap_mean": float(array.mean()),
            "confidence_interval_95_low": float(np.quantile(array, 0.025)),
            "confidence_interval_95_high": float(np.quantile(array, 0.975)),
        }

    return {
        "method": "percentile cluster bootstrap by crystal_group_id",
        "requested_resamples": resamples,
        "seed": seed,
        "crystal_group_count": group_count,
        "mae_eV": interval(mae_values),
        "r2": interval(r2_values),
    }


def evaluate_role(
    model: torch.nn.Module,
    graphs: list[Data],
    metadata: pd.DataFrame,
    batch_size: int,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    graph_predictions = add_prediction_columns(metadata, predict(model, loader, device))
    label_predictions = aggregate_by_vacancy_label(graph_predictions)
    label_predictions["cation_count"] = int(metadata["cation_count"].iloc[0]) if metadata["cation_count"].nunique() == 1 else label_predictions["unified_label_index"].map(
        metadata.drop_duplicates("unified_label_index").set_index("unified_label_index")["cation_count"]
    )
    label_predictions["cation_count"] = label_predictions["cation_count"].astype(int)
    return graph_predictions, label_predictions


def train_scenario(
    scenario: str,
    role_data: dict[str, tuple[list[Data], pd.DataFrame]],
    result_dir: Path,
    epochs: int,
    batch_size: int,
    seed: int,
    bootstrap_resamples: int,
    device: torch.device,
) -> dict[str, object]:
    set_seed(seed)
    model = VCGNN().to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    train_graphs, train_metadata = role_data["train"]
    validation_graphs, validation_metadata = role_data["validation"]
    train_loader = DataLoader(
        train_graphs,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_loader = DataLoader(
        validation_graphs, batch_size=batch_size, shuffle=False
    )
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
        train_mae = absolute_error_sum / graph_count
        validation_prediction = predict(model, validation_loader, device)
        validation_metrics = regression_metrics(
            validation_metadata["y_true_eV"].to_numpy(), validation_prediction
        )
        validation_mae = float(validation_metrics["mae_eV"])
        if validation_mae < best_mae:
            best_mae = validation_mae
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint)
        current_lr = float(optimizer.param_groups[0]["lr"])
        epoch_seconds = time.perf_counter() - epoch_start
        history.append(
            {
                "scenario": scenario,
                "model": MODEL_NAME,
                "epoch": epoch,
                "optimization_train_mae_eV": train_mae,
                "validation_mae_eV": validation_metrics["mae_eV"],
                "validation_rmse_eV": validation_metrics["rmse_eV"],
                "validation_r2": validation_metrics["r2"],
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
        scheduler.step(train_mae)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"[{scenario}] epoch {epoch:03d}/{epochs}: "
                f"train={train_mae:.4f}, inner-val={validation_mae:.4f}, "
                f"best={best_mae:.4f}@{best_epoch}, lr={current_lr:g}, "
                f"time={epoch_seconds:.1f}s",
                flush=True,
            )

    history_frame = pd.DataFrame(history)
    history_frame.to_csv(result_dir / "training_history.csv", index=False)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    graph_frames: list[pd.DataFrame] = []
    label_frames: list[pd.DataFrame] = []
    role_metrics: dict[str, object] = {}
    for role in ("train", "validation", "ood_test"):
        graph_predictions, label_predictions = evaluate_role(
            model, *role_data[role], batch_size, device
        )
        graph_predictions.to_csv(
            result_dir / f"predictions_{role}_graph_level.csv", index=False
        )
        label_predictions.to_csv(
            result_dir / f"predictions_{role}_vacancy_label_level.csv", index=False
        )
        graph_frames.append(graph_predictions)
        label_frames.append(label_predictions)
        role_metrics[role] = {
            "graph_level": finite_json_metrics(
                regression_metrics(
                    graph_predictions["y_true_eV"], graph_predictions["y_pred_eV"]
                )
            ),
            "vacancy_label_level": finite_json_metrics(
                regression_metrics(
                    label_predictions["y_true_eV"], label_predictions["y_pred_eV"]
                )
            ),
        }

    all_graph_predictions = pd.concat(graph_frames, ignore_index=True)
    all_label_predictions = pd.concat(label_frames, ignore_index=True)
    metric_rows = grouped_metric_rows(all_graph_predictions, MODEL_NAME, "expanded_graph")
    metric_rows.extend(
        grouped_metric_rows(all_label_predictions, MODEL_NAME, "vacancy_label")
    )
    pd.DataFrame(metric_rows).to_csv(result_dir / "metrics_grouped.csv", index=False)
    pd.concat(
        [
            error_quantiles(all_graph_predictions, MODEL_NAME, "expanded_graph"),
            error_quantiles(all_label_predictions, MODEL_NAME, "vacancy_label"),
        ],
        ignore_index=True,
    ).to_csv(result_dir / "absolute_error_quantiles.csv", index=False)

    ood_label_predictions = label_frames[-1]
    bootstrap = cluster_bootstrap_intervals(
        ood_label_predictions, bootstrap_resamples, seed + 1000
    )
    summary: dict[str, object] = {
        "scenario": scenario,
        "model": MODEL_NAME,
        "architecture": ARCHITECTURE,
        "parameters": parameter_count,
        "seed": seed,
        "epochs_requested": epochs,
        "best_epoch": best_epoch,
        "training_seconds": time.perf_counter() - training_start,
        "batch_size": batch_size,
        "selection_set": "source-domain inner validation",
        "final_evaluation_set": "held-out cation-count OOD test",
        "metrics": role_metrics,
        "ood_test_vacancy_label_cluster_bootstrap": bootstrap,
    }
    write_json(result_dir / "summary.json", summary)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def main() -> None:
    args = parse_args()
    if min(args.epochs, args.batch_size, args.bootstrap_resamples) <= 0:
        raise ValueError("epochs, batch size and bootstrap resamples must be positive")
    split_root = args.split_root.expanduser().resolve()
    result_root = args.result_root.expanduser().resolve()
    result_root.mkdir(parents=True, exist_ok=True)
    all_labels = pd.read_csv(split_root / "all_labels_with_cation_count.csv")
    all_graphs, all_metadata = load_expanded_graphs(
        split_root / "all_labels_with_cation_count.csv"
    )
    cation_count_by_label = dict(
        zip(
            all_labels["unified_label_index"].astype(int),
            all_labels["cation_count"].astype(int),
        )
    )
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
    write_json(
        result_root / "run_config.json",
        {
            "experiment": result_root.name,
            "model": MODEL_NAME,
            "architecture": ARCHITECTURE,
            "scenarios": list(SCENARIOS),
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "bootstrap_resamples": args.bootstrap_resamples,
            "split_root": str(split_root),
            "checkpoint_selection": "source-domain inner validation only",
            "environment": environment,
        },
    )

    summaries: list[dict[str, object]] = []
    for scenario_index, scenario in enumerate(SCENARIOS, start=1):
        manifest_dir = split_root / scenario
        manifests = {
            role: pd.read_csv(manifest_dir / f"{role}.csv")
            for role in ("train", "validation", "ood_test")
        }
        label_sets = {
            role: set(frame["unified_label_index"].astype(int))
            for role, frame in manifests.items()
        }
        group_sets = {
            role: set(frame["crystal_group_id"].astype(str))
            for role, frame in manifests.items()
        }
        pairs = (("train", "validation"), ("train", "ood_test"), ("validation", "ood_test"))
        if any(group_sets[left] & group_sets[right] for left, right in pairs):
            raise ValueError(f"Crystal-group leakage in {scenario}")
        role_data = {
            role: role_subset(
                all_graphs,
                all_metadata,
                label_ids,
                role,
                cation_count_by_label,
            )
            for role, label_ids in label_sets.items()
        }
        print(
            f"\nStarting scenario {scenario_index}/{len(SCENARIOS)} {scenario}: "
            f"train={len(role_data['train'][0])}, "
            f"inner-val={len(role_data['validation'][0])}, "
            f"OOD-test={len(role_data['ood_test'][0])}",
            flush=True,
        )
        summary = train_scenario(
            scenario,
            role_data,
            result_root / scenario,
            args.epochs,
            args.batch_size,
            args.seed,
            args.bootstrap_resamples,
            device,
        )
        summaries.append(summary)
        write_json(
            result_root / "experiment_status.json",
            {"completed_scenarios": [value["scenario"] for value in summaries], "complete": False},
        )

    comparison_rows: list[dict[str, object]] = []
    for summary in summaries:
        metric = summary["metrics"]["ood_test"]["vacancy_label_level"]
        bootstrap = summary["ood_test_vacancy_label_cluster_bootstrap"]
        comparison_rows.append(
            {
                "scenario": summary["scenario"],
                "best_epoch": summary["best_epoch"],
                **metric,
                "crystal_group_count": bootstrap["crystal_group_count"],
                "mae_ci95_low_eV": bootstrap["mae_eV"]["confidence_interval_95_low"],
                "mae_ci95_high_eV": bootstrap["mae_eV"]["confidence_interval_95_high"],
                "r2_ci95_low": bootstrap["r2"]["confidence_interval_95_low"],
                "r2_ci95_high": bootstrap["r2"]["confidence_interval_95_high"],
            }
        )
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(result_root / "SCENARIO_COMPARISON.csv", index=False)
    write_json(
        result_root / "summary.json",
        {
            "experiment": result_root.name,
            "model": MODEL_NAME,
            "checkpoint_selection": "source-domain inner validation only",
            "scenarios": summaries,
        },
    )
    readme_rows = "\n".join(
        "| {scenario} | {n:,} | {groups:,} | {mae:.6f} [{mae_low:.6f}, {mae_high:.6f}] | {r2:.6f} [{r2_low:.6f}, {r2_high:.6f}] |".format(
            scenario=row["scenario"], n=int(row["n"]), groups=int(row["crystal_group_count"]),
            mae=float(row["mae_eV"]), mae_low=float(row["mae_ci95_low_eV"]), mae_high=float(row["mae_ci95_high_eV"]),
            r2=float(row["r2"]), r2_low=float(row["r2_ci95_low"]), r2_high=float(row["r2_ci95_high"]),
        )
        for row in comparison_rows
    )
    readme = f"""# VCGNN cation-complexity OOD generalization

The target cation-count domain is never used for training, checkpoint selection,
or scheduler decisions. Best checkpoints are selected only on a crystal-isolated
10% inner validation subset of the source domain.

| Scenario | OOD labels | OOD crystal groups | MAE (eV), 95% cluster-bootstrap CI | R², 95% cluster-bootstrap CI |
|---|---:|---:|---:|---:|
{readme_rows}

Confidence intervals use {args.bootstrap_resamples:,} percentile bootstrap
resamples of independent crystal groups. The four-cation scenario has only 27
labels from 11 crystal groups and must therefore be interpreted cautiously.
"""
    (result_root / "README.md").write_text(readme, encoding="utf-8")
    write_json(
        result_root / "experiment_status.json",
        {"completed_scenarios": list(SCENARIOS), "complete": True},
    )
    print("\nCation-complexity OOD experiment complete", flush=True)
    print(comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
