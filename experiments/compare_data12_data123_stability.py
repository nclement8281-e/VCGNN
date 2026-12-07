#!/usr/bin/env python3
"""Compare DATA12- and DATA123-trained models on native and common validation sets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOTS = {
    "DATA12": (
        PROJECT_ROOT
        / "results"
        / "CRYSTAL_ISOLATED_DATA12__CGCNN_CAGNN_VCGNN__SEED42"
    ),
    "DATA123": (
        PROJECT_ROOT
        / "results"
        / "CRYSTAL_ISOLATED_DATA123__CGCNN_CAGNN_VCGNN__SEED42"
    ),
}
OUTPUT_ROOT = RESULT_ROOTS["DATA12"]
MODELS = ("CGCNN", "CAGNN", "VCGNN")
EVALUATION_UNITS = {
    "expanded_graph": ("graph", "graph_uid"),
    "vacancy_label": ("vacancy_label", "unified_label_index"),
}


def metrics(frame: pd.DataFrame) -> dict[str, float | int]:
    target = frame["y_true_eV"].to_numpy(dtype=float)
    prediction = frame["y_pred_eV"].to_numpy(dtype=float)
    residual = prediction - target
    denominator = np.sum((target - target.mean()) ** 2)
    return {
        "n": int(len(frame)),
        "mae_eV": float(np.mean(np.abs(residual))),
        "rmse_eV": float(np.sqrt(np.mean(residual**2))),
        "r2": float(1.0 - np.sum(residual**2) / denominator),
        "bias_eV": float(np.mean(residual)),
    }


def load(model: str, root_name: str, suffix: str) -> pd.DataFrame:
    path = (
        RESULT_ROOTS[root_name]
        / model
        / f"predictions_validation_{suffix}_level.csv"
    )
    frame = pd.read_csv(path)
    required = {"dataset_id", "y_true_eV", "y_pred_eV"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return frame


def main() -> None:
    metric_rows: list[dict[str, object]] = []
    delta_rows: list[dict[str, object]] = []
    for evaluation_unit, (suffix, key) in EVALUATION_UNITS.items():
        for model in MODELS:
            data12 = load(model, "DATA12", suffix).sort_values(key).reset_index(drop=True)
            data123 = load(model, "DATA123", suffix)
            data123_common = (
                data123[data123["dataset_id"].isin(["dataset1", "dataset2"])]
                .sort_values(key)
                .reset_index(drop=True)
            )
            if not data12[key].equals(data123_common[key]):
                raise ValueError(
                    f"Common validation sample identities do not align for {model}/{evaluation_unit}"
                )
            if not np.allclose(
                data12["y_true_eV"], data123_common["y_true_eV"], rtol=0.0, atol=1e-10
            ):
                raise ValueError(
                    f"Common validation targets do not align for {model}/{evaluation_unit}"
                )

            selections = (
                ("DATA12", "native_DATA12_validation", data12),
                ("DATA123", "common_DATA12_validation", data123_common),
                ("DATA123", "native_DATA123_validation", data123),
            )
            for training_data, scope, frame in selections:
                metric_rows.append(
                    {
                        "model": model,
                        "training_data": training_data,
                        "evaluation_unit": evaluation_unit,
                        "evaluation_scope": scope,
                        **metrics(frame),
                    }
                )

            before = metrics(data12)
            after = metrics(data123_common)
            delta_rows.append(
                {
                    "model": model,
                    "evaluation_unit": evaluation_unit,
                    "n_common": before["n"],
                    "data12_mae_eV": before["mae_eV"],
                    "data123_mae_eV_on_common_DATA12": after["mae_eV"],
                    "mae_change_eV": after["mae_eV"] - before["mae_eV"],
                    "mae_change_percent": 100.0
                    * (after["mae_eV"] - before["mae_eV"])
                    / before["mae_eV"],
                    "data12_r2": before["r2"],
                    "data123_r2_on_common_DATA12": after["r2"],
                    "r2_change": after["r2"] - before["r2"],
                }
            )

    metrics_frame = pd.DataFrame(metric_rows)
    deltas_frame = pd.DataFrame(delta_rows)
    metrics_frame.to_csv(OUTPUT_ROOT / "DATASET_SCALE_VALIDATION_METRICS.csv", index=False)
    deltas_frame.to_csv(
        OUTPUT_ROOT / "DATASET_SCALE_COMMON_VALIDATION_DELTAS.csv", index=False
    )
    print(deltas_frame.to_string(index=False))


if __name__ == "__main__":
    main()
