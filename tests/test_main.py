import pytest

from src.main import main


def test_info_lists_models_and_open_parameters(capsys):
    assert main(["info"]) == 0
    output = capsys.readouterr().out
    assert "bspline_adaptive" in output
    assert "kalman.process_noise" in output


@pytest.mark.parametrize("command", ["evaluate", "realtime"])
def test_unfinished_commands_fail_clearly(command, caplog):
    assert main([command]) == 2
    assert "Not implemented yet" in caplog.text


def test_missing_config_fails_clearly(tmp_path, caplog):
    assert main(["--config", str(tmp_path / "none.yaml"), "info"]) == 1
    assert "not found" in caplog.text


def test_unknown_model_is_rejected():
    with pytest.raises(SystemExit):
        main(["evaluate", "--models", "lstm"])
