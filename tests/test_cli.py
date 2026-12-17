from sleep_stage_classifier_lite.cli import main, run_pipeline


def test_pipeline_accuracy_on_synthetic_data():
    result = run_pipeline(epochs_per_stage=60, seed=42)
    assert result["accuracy"] > 0.85
    assert result["kappa"] > 0.8
    assert result["cm"].sum() == len(result["test_idx"])


def test_cli_hypnogram(capsys):
    assert main(["hypnogram", "--hours", "8"]) == 0
    out = capsys.readouterr().out
    assert "sleep efficiency" in out and "960 epochs" in out


def test_cli_train(capsys):
    assert main(["train", "--epochs-per-stage", "20"]) == 0
    assert "training loss" in capsys.readouterr().out
