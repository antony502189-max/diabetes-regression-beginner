"""Predict diabetes progression with the trained model."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=Path("artifacts/diabetes_model.joblib")
    )
    parser.add_argument("--features", type=float, nargs=10, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model = joblib.load(args.model)
    prediction = float(model.predict([args.features])[0])
    print(f"Predicted progression value: {prediction:.2f}")

