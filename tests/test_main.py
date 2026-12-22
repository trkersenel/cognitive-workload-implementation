import pytest
import yaml

from src.main import main


def test_info_lists_models_and_open_parameters(capsys):
    assert main(["info"]) == 0
    output = capsys.readouterr().out
    assert "bspline_adaptive" in output
    assert "Unresolved parameters (0)" in output


def test_realtime_needs_prepared_models_before_it_opens_anything(tmp_path, caplog, config):
    values = config.to_dict()
    values["realtime"]["live_models"] = str(tmp_path / "none")
    values["realtime"]["recordings"] = str(tmp_path / "recordings")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(values))
    assert main(["--config", str(path), "realtime"]) == 1
    assert "train-live" in caplog.text
    assert not (tmp_path / "recordings").exists()


@pytest.mark.parametrize("speed", ["quick", "0", "-5", "nan"])
def test_invalid_target_speed_is_rejected(speed):
    with pytest.raises(SystemExit):
        main(["realtime", "--speed", speed])


def test_replay_of_a_missing_session_fails_clearly(tmp_path, caplog):
    assert main(["replay", str(tmp_path)]) == 1
    assert "Incomplete session" in caplog.text


def test_missing_config_fails_clearly(tmp_path, caplog):
    assert main(["--config", str(tmp_path / "none.yaml"), "info"]) == 1
    assert "not found" in caplog.text


def test_unknown_model_is_rejected():
    with pytest.raises(SystemExit):
        main(["evaluate", "--models", "lstm"])
