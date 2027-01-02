"""The Home AI configuration managed by the local web console."""
import json
import os
import threading

from . import config

_lock = threading.Lock()


def _path():
    return config.DATA / "webui-settings.json"


def _read() -> dict:
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def llm_config() -> dict | None:
    data = _read()
    provider = data.get("llm_provider")
    if provider in {"ollama", "openai-compatible"}:
        return {
            "provider": provider,
            "base_url": data.get("llm_base_url"),
            "model": data.get("llm_model"),
            "api_key": data.get("llm_api_key"),
        }
    model = data.get("llm_model")
    if isinstance(model, str) and model.strip():
        return {"provider": "ollama", "base_url": None, "model": model, "api_key": None}
    return None


def model_override() -> str | None:
    config = llm_config()
    return config["model"] if config and config["provider"] == "ollama" else None


def _write(data: dict) -> None:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.unlink(missing_ok=True)
    try:
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream)
        temp.replace(path)
    except Exception:
        temp.unlink(missing_ok=True)
        raise


def save_model_override(model: str) -> None:
    if not isinstance(model, str) or not model or model != model.strip():
        raise ValueError("model must be a non-empty exact model name")
    with _lock:
        _write({"llm_model": model})


def save_llm_config(value: dict) -> None:
    if (not isinstance(value, dict) or value.get("provider") not in {"ollama", "openai-compatible"}
            or not isinstance(value.get("model"), str) or not value["model"].strip()
            or value["model"] != value["model"].strip()):
        raise ValueError("provider and exact model name are required")
    if value.get("provider") == "openai-compatible" and not isinstance(value.get("base_url"), str):
        raise ValueError("base_url is required for an OpenAI-compatible provider")
    api_key = value.get("api_key")
    if api_key is not None and not isinstance(api_key, str):
        raise ValueError("api_key must be a string or null")
    data = {"llm_provider": value["provider"], "llm_model": value["model"]}
    if value.get("base_url"):
        data["llm_base_url"] = value["base_url"]
    if api_key:
        data["llm_api_key"] = api_key
    with _lock:
        _write(data)


def clear_model_override() -> None:
    with _lock:
        _path().unlink(missing_ok=True)


clear_llm_config = clear_model_override
