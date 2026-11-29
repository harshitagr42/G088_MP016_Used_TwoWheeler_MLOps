"""Feature drift monitoring using PSI for numeric and categorical features."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


EPSILON = 1e-6


def calculate_psi(reference, current, bins=10):
    """Calculate Population Stability Index using reference quantile bins."""
    ref = pd.Series(reference).dropna().astype(float)
    cur = pd.Series(current).dropna().astype(float)

    if ref.empty or cur.empty:
        return None

    # Quantile-based bins derived only from the reference distribution.
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))

    # A constant reference feature cannot be quantile-binned meaningfully.
    if len(edges) < 2:
        ref_pct = np.array([1.0])
        cur_pct = np.array([(cur == ref.iloc[0]).mean()])
        cur_pct = np.array([max(cur_pct[0], EPSILON)])
        ref_pct = np.array([1.0])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        ref_counts = np.histogram(ref, bins=edges)[0]
        cur_counts = np.histogram(cur, bins=edges)[0]

        ref_pct = ref_counts / max(ref_counts.sum(), 1)
        cur_pct = cur_counts / max(cur_counts.sum(), 1)

    ref_pct = np.clip(ref_pct, EPSILON, None)
    cur_pct = np.clip(cur_pct, EPSILON, None)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def calculate_categorical_psi(reference, current):
    """Calculate PSI across the union of categories."""
    ref = pd.Series(reference).dropna().astype(str)
    cur = pd.Series(current).dropna().astype(str)

    if ref.empty or cur.empty:
        return None

    categories = sorted(set(ref.unique()) | set(cur.unique()))

    ref_pct = ref.value_counts(normalize=True).reindex(categories, fill_value=0)
    cur_pct = cur.value_counts(normalize=True).reindex(categories, fill_value=0)

    ref_pct = np.clip(ref_pct.to_numpy(), EPSILON, None)
    cur_pct = np.clip(cur_pct.to_numpy(), EPSILON, None)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def drift_level(psi):
    if psi is None:
        return "unavailable"
    if psi < 0.10:
        return "low"
    if psi < 0.20:
        return "moderate"
    return "high"


def run_drift_monitor(reference_path, current_path, params_path="params.yaml",
                     output_path="reports/drift_report.json"):
    """Compare reference and current feature distributions and save a report."""
    with open(params_path, encoding="utf-8") as f:
        params = yaml.safe_load(f)

    reference = pd.read_csv(reference_path)
    current = pd.read_csv(current_path)

    numeric_features = params["numeric_features"]
    categorical_features = params["categorical_features"]

    results = {}

    for feature in numeric_features:
        if feature not in reference or feature not in current:
            results[feature] = {"psi": None, "level": "unavailable"}
            continue

        psi = calculate_psi(reference[feature], current[feature])
        results[feature] = {"psi": psi, "level": drift_level(psi)}

    for feature in categorical_features:
        if feature not in reference or feature not in current:
            results[feature] = {"psi": None, "level": "unavailable"}
            continue

        psi = calculate_categorical_psi(reference[feature], current[feature])
        results[feature] = {"psi": psi, "level": drift_level(psi)}

    valid_results = {
        feature: result["psi"]
        for feature, result in results.items()
        if result["psi"] is not None
    }

    most_drifted = max(valid_results, key=valid_results.get) if valid_results else None
    max_psi = valid_results.get(most_drifted) if most_drifted else None

    report = {
        "reference_dataset": str(reference_path),
        "current_dataset": str(current_path),
        "reference_rows": len(reference),
        "current_rows": len(current),
        "features": results,
        "most_drifted_feature": most_drifted,
        "maximum_psi": max_psi,
        "overall_status": drift_level(max_psi),
        "thresholds": {
            "low": "< 0.10",
            "moderate": "0.10 to < 0.20",
            "high": ">= 0.20",
        },
    }

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main():
    parser = argparse.ArgumentParser(description="Monitor feature drift using PSI.")
    parser.add_argument("--reference", default="data/processed/train_clean.csv")
    parser.add_argument("--current", default="data/raw/later.csv")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--output", default="reports/drift_report.json")
    args = parser.parse_args()

    report = run_drift_monitor(
        reference_path=args.reference,
        current_path=args.current,
        params_path=args.params,
        output_path=args.output,
    )

    print(json.dumps(report, indent=2))
    print(f"\nDrift report saved to: {args.output}")


if __name__ == "__main__":
    main()
