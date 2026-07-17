from train import train_and_evaluate


def test_model_beats_baseline(tmp_path):
    metrics = train_and_evaluate(tmp_path)

    assert metrics["mae"] < metrics["baseline_mae"]
    assert metrics["r2"] >= 0.3
    assert (tmp_path / "diabetes_model.joblib").exists()
    assert (tmp_path / "predictions.png").exists()

