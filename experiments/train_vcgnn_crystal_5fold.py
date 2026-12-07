#!/usr/bin/env python3
"""Train VCGNN with nested crystal-isolated five-fold cross-validation."""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch_geometric
from scipy.stats import t as student_t
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT_ROOT / "model"
import sys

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
    PROJECT_ROOT / "data" / "splits" / "CRYSTAL_ISOLATED_DATA123_5FOLD_SEED42"
)
DEFAULT_RESULT_ROOT = (
    PROJECT_ROOT / "results" / "CRYSTAL_ISOLATED_DATA123__VCGNN__5FOLD_SEED42"
)
MODEL_NAME = "VCGNN"
ARCHITECTURE = "RBF32-3xResidualEdge64-target_global"
N_FOLDS = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-root", type=Path, default=DEFAULT_SPLIT_ROOT)
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse folds whose complete outputs already exist.",
    )
    return parser.parse_args()


def role_subset(
    graphs: list[Data],
    metadata: pd.DataFrame,
    group_ids: set[str],
    role: str,
) -> tuple[list[Data], pd.DataFrame]:
    mask = metadata["crystal_group_id"].astype(str).isin(group_ids).to_numpy()
    indices = np.flatnonzero(mask)
    subset_graphs = [graphs[int(index)] for index in indices]
    subset_metadata = metadata.iloc[indices].copy().reset_index(drop=True)
    subset_metadata["split"] = role
    if not subset_graphs:
        raise ValueError(f"Empty {role} graph subset")
    return subset_graphs, subset_metadata


def expected_fold_files(fold_dir: Path) -> tuple[Path, ...]:
    return (
        fold_dir / "best_model_state.pth",
        fold_dir / "training_history.csv",
        fold_dir / "predictions_validation_graph_level.csv",
        fold_dir / "predictions_validation_vacancy_label_level.csv",
        fold_dir / "predictions_test_graph_level.csv",
        fold_dir / "predictions_test_vacancy_label_level.csv",
        fold_dir / "metrics_grouped.csv",
        fold_dir / "absolute_error_quantiles.csv",
        fold_dir / "summary.json",
    )


def load_completed_fold(
    fold_number: int, fold_dir: Path, epochs: int
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    if not all(path.is_file() and path.stat().st_size > 0 for path in expected_fold_files(fold_dir)):
        return None
    history = pd.read_csv(fold_dir / "training_history.csv")
    if history["epoch"].tolist() != list(range(1, epochs + 1)):
        return None
    with (fold_dir / "summary.json").open(encoding="utf-8") as handle:
        summary = json.load(handle)
    if int(summary.get("fold", -1)) != fold_number:
        return None
    test_graph = pd.read_csv(fold_dir / "predictions_test_graph_level.csv")
    test_label = pd.read_csv(fold_dir / "predictions_test_vacancy_label_level.csv")
    return summary, history, test_graph, test_label


def train_fold(
    fold_number: int,
    role_data: dict[str, tuple[list[Data], pd.DataFrame]],
    result_dir: Path,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    set_seed(seed)
    model = VCGNN().to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    train_graphs, train_metadata = role_data["train"]
    validation_graphs, validation_metadata = role_data["validation"]
    test_graphs, test_metadata = role_data["test"]
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_graphs,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_graphs, batch_size=batch_size, shuffle=False
    )
    test_loader = DataLoader(test_graphs, batch_size=batch_size, shuffle=False)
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
                "fold": fold_number,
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
                f"[fold {fold_number}] epoch {epoch:03d}/{epochs}: "
                f"train={train_mae:.4f}, inner-val={validation_mae:.4f}, "
                f"best={best_mae:.4f}@{best_epoch}, lr={current_lr:g}, "
                f"time={epoch_seconds:.1f}s",
                flush=True,
            )

    history_frame = pd.DataFrame(history)
    history_frame.to_csv(result_dir / "training_history.csv", index=False)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    validation_graph_predictions = add_prediction_columns(
        validation_metadata, predict(model, validation_loader, device)
    )
    test_graph_predictions = add_prediction_columns(
        test_metadata, predict(model, test_loader, device)
    )
    all_graph_predictions = pd.concat(
        [validation_graph_predictions, test_graph_predictions], ignore_index=True
    )
    all_label_predictions = aggregate_by_vacancy_label(all_graph_predictions)
    validation_label_predictions = all_label_predictions[
        all_label_predictions["split"] == "validation"
    ].copy()
    test_label_predictions = all_label_predictions[
        all_label_predictions["split"] == "test"
    ].copy()

    validation_graph_predictions.to_csv(
        result_dir / "predictions_validation_graph_level.csv", index=False
    )
    validation_label_predictions.to_csv(
        result_dir / "predictions_validation_vacancy_label_level.csv", index=False
    )
    test_graph_predictions.to_csv(
        result_dir / "predictions_test_graph_level.csv", index=False
    )
    test_label_predictions.to_csv(
        result_dir / "predictions_test_vacancy_label_level.csv", index=False
    )

    metric_rows = grouped_metric_rows(all_graph_predictions, MODEL_NAME, "expanded_graph")
    metric_rows.extend(
        grouped_metric_rows(all_label_predictions, MODEL_NAME, "vacancy_label")
    )
    pd.DataFrame(metric_rows).to_csv(result_dir / "metrics_grouped.csv", index=False)
    quantiles = pd.concat(
        [
            error_quantiles(all_graph_predictions, MODEL_NAME, "expanded_graph"),
            error_quantiles(all_label_predictions, MODEL_NAME, "vacancy_label"),
        ],
        ignore_index=True,
    )
    quantiles.to_csv(result_dir / "absolute_error_quantiles.csv", index=False)

    validation_graph_metrics = regression_metrics(
        validation_graph_predictions["y_true_eV"],
        validation_graph_predictions["y_pred_eV"],
    )
    validation_label_metrics = regression_metrics(
        validation_label_predictions["y_true_eV"],
        validation_label_predictions["y_pred_eV"],
    )
    test_graph_metrics = regression_metrics(
        test_graph_predictions["y_true_eV"], test_graph_predictions["y_pred_eV"]
    )
    test_label_metrics = regression_metrics(
        test_label_predictions["y_true_eV"], test_label_predictions["y_pred_eV"]
    )
    summary: dict[str, object] = {
        "fold": fold_number,
        "model": MODEL_NAME,
        "architecture": ARCHITECTURE,
        "parameters": parameter_count,
        "seed": seed,
        "epochs_requested": epochs,
        "best_epoch": best_epoch,
        "training_seconds": time.perf_counter() - training_start,
        "batch_size": batch_size,
        "selection_set": "inner_validation",
        "final_evaluation_set": "outer_test",
        "validation_graph_level": finite_json_metrics(validation_graph_metrics),
        "validation_vacancy_label_level": finite_json_metrics(validation_label_metrics),
        "test_graph_level": finite_json_metrics(test_graph_metrics),
        "test_vacancy_label_level": finite_json_metrics(test_label_metrics),
    }
    write_json(result_dir / "summary.json", summary)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary, history_frame, test_graph_predictions, test_label_predictions


def metric_statistics(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    mean = float(array.mean())
    standard_deviation = float(array.std(ddof=1))
    critical = float(student_t.ppf(0.975, df=len(array) - 1))
    half_width = critical * standard_deviation / math.sqrt(len(array))
    return {
        "mean": mean,
        "standard_deviation": standard_deviation,
        "minimum": float(array.min()),
        "maximum": float(array.max()),
        "confidence_interval_95_low": mean - half_width,
        "confidence_interval_95_high": mean + half_width,
    }


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("--epochs and --batch-size must be positive")
    split_root = args.split_root.expanduser().resolve()
    result_root = args.result_root.expanduser().resolve()
    result_root.mkdir(parents=True, exist_ok=True)
    split_summary = json.load((split_root / "summary.json").open(encoding="utf-8"))
    if int(split_summary["n_outer_folds"]) != N_FOLDS:
        raise ValueError("Expected a five-fold split")

    all_graphs, all_metadata = load_expanded_graphs(split_root / "all_labels.csv")
    if len(all_graphs) != int(split_summary["total"]["expanded_graphs"]):
        raise ValueError("Loaded graph count does not match split summary")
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
            "outer_folds": N_FOLDS,
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "split_root": str(split_root),
            "checkpoint_selection": "inner validation only",
            "environment": environment,
        },
    )

    summaries: list[dict[str, object]] = []
    histories: list[pd.DataFrame] = []
    test_graph_frames: list[pd.DataFrame] = []
    test_label_frames: list[pd.DataFrame] = []
    completed_folds: list[int] = []
    for fold_number in range(1, N_FOLDS + 1):
        fold_result_dir = result_root / f"fold_{fold_number:02d}"
        completed = (
            load_completed_fold(fold_number, fold_result_dir, args.epochs)
            if args.resume
            else None
        )
        if completed is not None:
            print(f"Reusing completed fold {fold_number}", flush=True)
            summary, history, test_graph, test_label = completed
        else:
            manifest_dir = split_root / f"fold_{fold_number:02d}"
            group_sets = {
                role: set(pd.read_csv(manifest_dir / f"{role}.csv")["crystal_group_id"])
                for role in ("train", "validation", "test")
            }
            if any(
                group_sets[left] & group_sets[right]
                for left, right in (
                    ("train", "validation"),
                    ("train", "test"),
                    ("validation", "test"),
                )
            ):
                raise ValueError(f"Crystal-group leakage found in fold {fold_number}")
            role_data = {
                role: role_subset(all_graphs, all_metadata, group_ids, role)
                for role, group_ids in group_sets.items()
            }
            print(
                f"\nStarting fold {fold_number}/{N_FOLDS}: "
                f"train={len(role_data['train'][0])}, "
                f"inner-val={len(role_data['validation'][0])}, "
                f"outer-test={len(role_data['test'][0])}",
                flush=True,
            )
            summary, history, test_graph, test_label = train_fold(
                fold_number=fold_number,
                role_data=role_data,
                result_dir=fold_result_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                seed=args.seed,
                device=device,
            )
        summary["fold"] = fold_number
        history["fold"] = fold_number
        test_graph["outer_fold"] = fold_number
        test_label["outer_fold"] = fold_number
        summaries.append(summary)
        histories.append(history)
        test_graph_frames.append(test_graph)
        test_label_frames.append(test_label)
        completed_folds.append(fold_number)
        write_json(
            result_root / "experiment_status.json",
            {"completed_folds": completed_folds, "complete": False},
        )

    oof_graph = pd.concat(test_graph_frames, ignore_index=True).sort_values("graph_uid")
    oof_label = pd.concat(test_label_frames, ignore_index=True).sort_values(
        "unified_label_index"
    )
    if oof_graph["graph_uid"].duplicated().any() or len(oof_graph) != len(all_graphs):
        raise ValueError("OOF graph predictions do not cover every graph exactly once")
    expected_label_count = int(split_summary["total"]["labels"])
    if (
        oof_label["unified_label_index"].duplicated().any()
        or len(oof_label) != expected_label_count
    ):
        raise ValueError("OOF label predictions do not cover every label exactly once")
    oof_graph.to_csv(result_root / "OOF_predictions_graph_level.csv", index=False)
    oof_label.to_csv(result_root / "OOF_predictions_vacancy_label_level.csv", index=False)
    pd.concat(histories, ignore_index=True).to_csv(
        result_root / "ALL_FOLDS_TRAINING_HISTORY.csv", index=False
    )

    fold_rows: list[dict[str, object]] = []
    for summary in summaries:
        for evaluation_unit, key in (
            ("expanded_graph", "test_graph_level"),
            ("vacancy_label", "test_vacancy_label_level"),
        ):
            fold_rows.append(
                {
                    "fold": summary["fold"],
                    "model": MODEL_NAME,
                    "evaluation_unit": evaluation_unit,
                    "best_epoch": summary["best_epoch"],
                    "training_seconds": summary["training_seconds"],
                    **summary[key],
                }
            )
    fold_metrics = pd.DataFrame(fold_rows)
    fold_metrics.to_csv(result_root / "FOLD_METRICS.csv", index=False)
    graph_rows = fold_metrics[fold_metrics["evaluation_unit"] == "expanded_graph"]
    label_rows = fold_metrics[fold_metrics["evaluation_unit"] == "vacancy_label"]
    aggregate_summary = {
        "experiment": result_root.name,
        "model": MODEL_NAME,
        "fold_count": N_FOLDS,
        "seed": args.seed,
        "checkpoint_selection": "nested inner validation",
        "outer_test_graph_level_oof": finite_json_metrics(
            regression_metrics(oof_graph["y_true_eV"], oof_graph["y_pred_eV"])
        ),
        "outer_test_vacancy_label_level_oof": finite_json_metrics(
            regression_metrics(oof_label["y_true_eV"], oof_label["y_pred_eV"])
        ),
        "fold_graph_mae_eV": metric_statistics(graph_rows["mae_eV"].tolist()),
        "fold_label_mae_eV": metric_statistics(label_rows["mae_eV"].tolist()),
        "fold_graph_r2": metric_statistics(graph_rows["r2"].tolist()),
        "fold_label_r2": metric_statistics(label_rows["r2"].tolist()),
    }
    write_json(result_root / "summary.json", aggregate_summary)
    label_table_rows = "\n".join(
        "| {fold} | {best_epoch} | {mae:.6f} | {rmse:.6f} | {r2:.6f} |".format(
            fold=int(row["fold"]),
            best_epoch=int(row["best_epoch"]),
            mae=float(row["mae_eV"]),
            rmse=float(row["rmse_eV"]),
            r2=float(row["r2"]),
        )
        for _, row in label_rows.sort_values("fold").iterrows()
    )
    label_mae_statistics = aggregate_summary["fold_label_mae_eV"]
    label_r2_statistics = aggregate_summary["fold_label_r2"]
    label_oof = aggregate_summary["outer_test_vacancy_label_level_oof"]
    readme = f"""# VCGNN crystal-isolated DATA123 five-fold experiment

- Outer folds: {N_FOLDS}, grouped by matched crystal identity
- Inner validation: 10% of each outer-training remainder
- Checkpoint selection: inner validation MAE only
- Outer test folds are never used for epoch selection
- Seed: {args.seed}; epochs: {args.epochs}; batch size: {args.batch_size}

## Outer-test vacancy-label metrics

| Fold | Best epoch | MAE (eV) | RMSE (eV) | R² |
|---|---:|---:|---:|---:|
{label_table_rows}

- Fold MAE: {label_mae_statistics['mean']:.6f} ± {label_mae_statistics['standard_deviation']:.6f} eV (mean ± sample SD)
- Fold R²: {label_r2_statistics['mean']:.6f} ± {label_r2_statistics['standard_deviation']:.6f}
- OOF: N = {label_oof['n']:,}, MAE = {label_oof['mae_eV']:.6f} eV, RMSE = {label_oof['rmse_eV']:.6f} eV, R² = {label_oof['r2']:.6f}

`FOLD_METRICS.csv` contains per-fold test metrics. The two `OOF_predictions_*`
tables contain exactly one out-of-fold prediction for every DATA123 graph or
vacancy label. `summary.json` reports OOF metrics and fold mean, standard
deviation, range and t-based 95% confidence interval.
"""
    (result_root / "README.md").write_text(readme, encoding="utf-8")
    write_json(
        result_root / "experiment_status.json",
        {"completed_folds": list(range(1, N_FOLDS + 1)), "complete": True},
    )
    print("\nFive-fold experiment complete", flush=True)
    print(fold_metrics.to_string(index=False), flush=True)
    print(json.dumps(aggregate_summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
