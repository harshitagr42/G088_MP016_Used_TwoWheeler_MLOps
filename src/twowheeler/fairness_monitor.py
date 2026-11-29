"""Segment-wise model performance monitoring for MP016."""

import json
from pathlib import Path

import pandas as pd

from .predict import load_model, predict_df


def calculate_group_mae(actual, predicted):
    """Calculate mean absolute error for a group."""
    return float((pd.Series(actual).reset_index(drop=True) -
                 pd.Series(predicted).reset_index(drop=True)).abs().mean())


def run_fairness_monitor(
    data_path="data/raw/later.csv",
    model_path="models/model.joblib",
    group_column="city_zone",
    target="resale_thousand_rs",
    output_path="reports/fairness_report.json",
):
    """Evaluate prediction errors across groups without retraining."""
    df = pd.read_csv(data_path)

    if target not in df.columns:
        raise ValueError(f"Target column missing: {target}")

    if group_column not in df.columns:
        raise ValueError(f"Group column missing: {group_column}")

    model = load_model(model_path)
    predictions = predict_df(model, df)

    df = df.copy()
    df["prediction"] = predictions
    df["absolute_error"] = (df[target] - df["prediction"]).abs()

    overall_mae = float(df["absolute_error"].mean())

    group_results = {}
    for group, subset in df.groupby(group_column):
        group_results[str(group)] = {
            "rows": int(len(subset)),
            "mae": float(subset["absolute_error"].mean()),
            "mean_actual": float(subset[target].mean()),
            "mean_prediction": float(subset["prediction"].mean()),
        }

    valid_groups = {
        group: values["mae"]
        for group, values in group_results.items()
        if values["rows"] > 0
    }

    worst_group = max(valid_groups, key=valid_groups.get) if valid_groups else None

    report = {
        "dataset": str(data_path),
        "model": str(model_path),
        "group_column": group_column,
        "overall_mae": overall_mae,
        "group_metrics": group_results,
        "worst_performing_group": worst_group,
        "mae_gap_between_groups": (
            float(max(valid_groups.values()) - min(valid_groups.values()))
            if len(valid_groups) >= 2 else None
        ),
        "interpretation": (
            "This report compares prediction errors across groups. "
            "It is a segment-level performance analysis and does not "
            "by itself establish that the model is unbiased or fair."
        ),
    }

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main():
    report = run_fairness_monitor()
    print(json.dumps(report, indent=2))
    print("\nFairness/performance report saved to reports/fairness_report.json")


if __name__ == "__main__":
    main()
