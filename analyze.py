"""Run a compact exploratory analysis of the diabetes dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes


def analyze(output_dir: Path) -> None:
    dataset = load_diabetes(as_frame=True)
    frame = dataset.frame

    print("Shape:", frame.shape)
    print("Missing values:", int(frame.isna().sum().sum()))
    print("\nSummary:\n", frame.describe().round(3))

    correlations = (
        frame.corr(numeric_only=True)["target"]
        .drop("target")
        .sort_values(key=abs, ascending=True)
    )
    print("\nCorrelations with target:\n", correlations.round(3))

    output_dir.mkdir(parents=True, exist_ok=True)
    axis = correlations.plot.barh(color="#4C78A8", figsize=(8, 5))
    axis.set_title("Feature correlation with target")
    axis.set_xlabel("Pearson correlation")
    axis.figure.tight_layout()
    axis.figure.savefig(output_dir / "feature_correlations.png", dpi=160)
    plt.close(axis.figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    analyze(args.output_dir)

