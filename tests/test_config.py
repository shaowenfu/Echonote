import pytest

from echonote import config


def test_first_run_writes_valid_default_file(tmp_path):
    path = tmp_path / "EchoNote" / "config.toml"
    assert config.load(path) == config.Config()
    # The commented file written on first run parses back to the defaults.
    assert path.exists()
    assert config.load(path) == config.Config()


def test_overrides_and_unknown_keys(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        'model = "tiny"\nsilence_ms = 1200\nsave_audio = true\ninput_device = 2\nfuture = 1\n',
        encoding="utf-8",
    )
    cfg = config.load(path)
    assert (cfg.model, cfg.silence_ms, cfg.save_audio, cfg.input_device) == ("tiny", 1200, True, "2")
    assert cfg.language == "zh"


def test_wrong_type_is_reported(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('silence_ms = "long"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="silence_ms"):
        config.load(path)
