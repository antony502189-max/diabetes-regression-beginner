"""Train and evaluate a beginner-friendly diabetes regression model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


def load_data():
    dataset = load_diabetes()
    return train_test_split(
        dataset.data,
        dataset.target,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )


def build_model() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=10.0)),
        ]
    )


def train_and_evaluate(output_dir: Path) -> dict[str, float]:
    x_train, x_test, y_train, y_test = load_data()

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(x_train, y_train)
    baseline_predictions = baseline.predict(x_test)

    model = build_model()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    metrics = {
        "mae": round(float(mean_absolute_error(y_test, predictions)), 3),
        "rmse": round(float(mean_squared_error(y_test, predictions) ** 0.5), 3),
        "r2": round(float(r2_score(y_test, predictions)), 3),
        "baseline_mae": round(
            float(mean_absolute_error(y_test, baseline_predictions)), 3
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "diabetes_model.joblib")
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    figure, axis = plt.subplots(figsize=(6, 6))
    axis.scatter(y_test, predictions, alpha=0.7, color="#4C78A8")
    limits = [min(y_test.min(), predictions.min()), max(y_test.max(), predictions.max())]
    axis.plot(limits, limits, "--", color="#E45756", label="Ideal prediction")
    axis.set_xlabel("Actual value")
    axis.set_ylabel("Predicted value")
    axis.set_title("Actual vs predicted values")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "predictions.png", dpi=160)
    plt.close(figure)

    print(json.dumps(metrics, indent=2))
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_evaluate(args.output_dir)

