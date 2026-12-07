#!/usr/bin/env python3
"""Train VCGNN on every source-cation sample and validate generalization."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch_geometric
from torch_geometric.loader import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT_ROOT / "model"
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

from train_cagnn import set_seed  # noqa: E402
from train_vcgnn import VCGNN  # noqa: E402

from train_crystal_isolated_three_models import (  # noqa: E402
    error_quantiles,
    finite_json_metrics,
    grouped_metric_rows,
    load_expanded_graphs,
    regression_metrics,
    write_json,
)
from train_vcgnn_cation_complexity_ood import (  # noqa: E402
    cluster_bootstrap_intervals,
    evaluate_role,
    role_subset,
)


DEFAULT_SPLIT_ROOT = (
    PROJECT_ROOT / "data" / "splits" / "CATION_COMPLEXITY_GENERALIZATION_DATA123"
)
DEFAULT_RESULT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "CATION_COMPLEXITY_GENERALIZATION_DATA123__VCGNN__SEED42"
)
SCENARIOS = (
    "train_cation12_validate_cation3",
    "train_cation123_validate_cation4",
)
MODEL_NAME = "VCGNN"
ARCHITECTURE = "RBF32-3xResidualEdge64-target_global"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-root", type=Path, default=DEFAULT_SPLIT_ROOT)
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--epochs-cation3", type=int, default=199)
    parser.add_argument("--epochs-cation4", type=int, default=185)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-resamples", type=int, default=5000)
    return parser.parse_args()


def train_fixed_epochs(
    scenario: str,
    role_data: dict[str, tuple[list, pd.DataFrame]],
    result_dir: Path,
    epochs: int,
    batch_size: int,
    seed: int,
    bootstrap_resamples: int,
    device: torch.device,
) -> dict[str, object]:
    """Fit without consulting the target-cation validation set."""
    set_seed(seed)
    model = VCGNN().to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    train_graphs, _ = role_data["train"]
    train_loader = DataLoader(
        train_graphs,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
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
    history: list[dict[str, object]] = []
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
        current_lr = float(optimizer.param_groups[0]["lr"])
        epoch_seconds = time.perf_counter() - epoch_start
        history.append(
            {
                "scenario": scenario,
                "model": MODEL_NAME,
                "epoch": epoch,
                "optimization_train_mae_eV": train_mae,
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
                f"train={train_mae:.4f}, lr={current_lr:g}, time={epoch_seconds:.1f}s",
                flush=True,
            )

    pd.DataFrame(history).to_csv(result_dir / "training_history.csv", index=False)
    checkpoint = result_dir / "model_state_after_fixed_epochs.pth"
    torch.save(model.state_dict(), checkpoint)
    graph_frames: list[pd.DataFrame] = []
    label_frames: list[pd.DataFrame] = []
    role_metrics: dict[str, object] = {}
    for role in ("train", "validation"):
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
    bootstrap = cluster_bootstrap_intervals(
        label_frames[-1], bootstrap_resamples, seed + 2000
    )
    summary: dict[str, object] = {
        "scenario": scenario,
        "model": MODEL_NAME,
        "architecture": ARCHITECTURE,
        "parameters": parameter_count,
        "seed": seed,
        "fixed_epochs": epochs,
        "fixed_epoch_rationale": "preselected using source-only inner validation; target-cation validation was not consulted",
        "training_seconds": time.perf_counter() - training_start,
        "batch_size": batch_size,
        "metrics": role_metrics,
        "validation_vacancy_label_cluster_bootstrap": bootstrap,
    }
    write_json(result_dir / "summary.json", summary)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def main() -> None:
    args = parse_args()
    if min(
        args.epochs_cation3,
        args.epochs_cation4,
        args.batch_size,
        args.bootstrap_resamples,
    ) <= 0:
        raise ValueError("Epochs, batch size and bootstrap resamples must be positive")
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
    scenario_epochs = {
        SCENARIOS[0]: args.epochs_cation3,
        SCENARIOS[1]: args.epochs_cation4,
    }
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
            "fixed_epochs": scenario_epochs,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "bootstrap_resamples": args.bootstrap_resamples,
            "split_root": str(split_root),
            "target_validation_usage": "final generalization evaluation only",
            "environment": environment,
        },
    )
    summaries: list[dict[str, object]] = []
    for scenario_index, scenario in enumerate(SCENARIOS, start=1):
        manifest_dir = split_root / scenario
        manifests = {
            role: pd.read_csv(manifest_dir / f"{role}.csv")
            for role in ("train", "validation")
        }
        group_sets = {
            role: set(frame["crystal_group_id"].astype(str))
            for role, frame in manifests.items()
        }
        if group_sets["train"] & group_sets["validation"]:
            raise ValueError(f"Crystal-group leakage in {scenario}")
        role_data = {
            role: role_subset(
                all_graphs,
                all_metadata,
                set(frame["unified_label_index"].astype(int)),
                role,
                cation_count_by_label,
            )
            for role, frame in manifests.items()
        }
        print(
            f"\nStarting scenario {scenario_index}/{len(SCENARIOS)} {scenario}: "
            f"train={len(role_data['train'][0])}, "
            f"generalization-validation={len(role_data['validation'][0])}, "
            f"fixed-epochs={scenario_epochs[scenario]}",
            flush=True,
        )
        summary = train_fixed_epochs(
            scenario,
            role_data,
            result_root / scenario,
            scenario_epochs[scenario],
            args.batch_size,
            args.seed,
            args.bootstrap_resamples,
            device,
        )
        summaries.append(summary)
        write_json(
            result_root / "experiment_status.json",
            {
                "completed_scenarios": [value["scenario"] for value in summaries],
                "complete": False,
            },
        )
    comparison_rows: list[dict[str, object]] = []
    for summary in summaries:
        metric = summary["metrics"]["validation"]["vacancy_label_level"]
        bootstrap = summary["validation_vacancy_label_cluster_bootstrap"]
        comparison_rows.append(
            {
                "scenario": summary["scenario"],
                "fixed_epochs": summary["fixed_epochs"],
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
            "target_validation_usage": "final generalization evaluation only",
            "scenarios": summaries,
        },
    )
    table_rows = "\n".join(
        "| {scenario} | {epochs} | {n:,} | {groups:,} | {mae:.6f} [{mae_low:.6f}, {mae_high:.6f}] | {r2:.6f} [{r2_low:.6f}, {r2_high:.6f}] |".format(
            scenario=row["scenario"], epochs=int(row["fixed_epochs"]), n=int(row["n"]),
            groups=int(row["crystal_group_count"]), mae=float(row["mae_eV"]),
            mae_low=float(row["mae_ci95_low_eV"]), mae_high=float(row["mae_ci95_high_eV"]),
            r2=float(row["r2"]), r2_low=float(row["r2_ci95_low"]),
            r2_high=float(row["r2_ci95_high"]),
        )
        for row in comparison_rows
    )
    readme = f"""# VCGNN cation-complexity generalization validation

Every source-cation sample is used for parameter fitting. The target-cation
validation set is evaluated only after the preselected fixed number of epochs.

| Scenario | Fixed epochs | Validation labels | Crystal groups | MAE (eV), 95% cluster-bootstrap CI | R², 95% cluster-bootstrap CI |
|---|---:|---:|---:|---:|---:|
{table_rows}

Confidence intervals use {args.bootstrap_resamples:,} percentile bootstrap
resamples of independent validation crystal groups. The four-cation validation
set contains only 27 labels from 11 crystal groups and requires caution.
"""
    (result_root / "README.md").write_text(readme, encoding="utf-8")
    write_json(
        result_root / "experiment_status.json",
        {"completed_scenarios": list(SCENARIOS), "complete": True},
    )
    print("\nCation-complexity generalization experiment complete", flush=True)
    print(comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
