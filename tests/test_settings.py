def test_model_override_round_trips_privately_and_can_be_cleared(tmp_path, monkeypatch):
    from boswell_server import config, settings

    monkeypatch.setattr(config, "DATA", tmp_path)
    path = tmp_path / "webui-settings.json"

    assert settings.model_override() is None
    settings.save_model_override("example-model:latest")
    assert settings.model_override() == "example-model:latest"
    assert path.stat().st_mode & 0o077 == 0

    settings.clear_model_override()
    assert settings.model_override() is None
    assert not path.exists()


def test_provider_settings_round_trip_with_owner_only_storage(tmp_path, monkeypatch):
    from boswell_server import config, settings

    monkeypatch.setattr(config, "DATA", tmp_path)
    path = tmp_path / "webui-settings.json"
    value = {
        "provider": "openai-compatible",
        "base_url": "https://provider.example/v1",
        "model": "model-id",
        "api_key": "test-secret",
    }

    settings.save_llm_config(value)

    assert settings.llm_config() == value
    assert path.stat().st_mode & 0o077 == 0


def test_settings_temp_file_is_created_owner_only(tmp_path, monkeypatch):
    import os

    from boswell_server import config, settings

    monkeypatch.setattr(config, "DATA", tmp_path)
    real_open = os.open
    modes = []

    def checked_open(path, flags, mode=0o777):
        modes.append(mode)
        return real_open(path, flags, mode)

    monkeypatch.setattr(os, "open", checked_open)
    settings.save_llm_config({
        "provider": "openai-compatible",
        "base_url": "https://provider.example/v1",
        "model": "model-id",
        "api_key": "test-secret",
    })

    assert modes and modes[0] & 0o077 == 0


def test_provider_config_preserves_legacy_model_override(tmp_path, monkeypatch):
    import json

    from boswell_server import config, settings

    monkeypatch.setattr(config, "DATA", tmp_path)
    (tmp_path / "webui-settings.json").write_text(json.dumps({"llm_model": "legacy-model"}))

    assert settings.model_override() == "legacy-model"
    assert settings.llm_config() == {
        "provider": "ollama",
        "base_url": None,
        "model": "legacy-model",
        "api_key": None,
    }
