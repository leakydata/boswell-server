"""The local-AI proxy's parts that don't need Ollama: what it forwards, and who it refuses."""
import importlib

import pytest


@pytest.fixture
def llm(tmp_path, monkeypatch):
    monkeypatch.setenv("BOSWELL_SERVER_DATA", str(tmp_path))
    import boswell_server.config, boswell_server.auth, boswell_server.llm
    importlib.reload(boswell_server.config)
    importlib.reload(boswell_server.auth)
    return importlib.reload(boswell_server.llm)


def test_the_phones_request_is_made_ollamas(llm):
    phone = {"model": "home", "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function"}],
             "max_tokens": 400, "temperature": 0.2, "usage": {"include": True},
             "reasoning": {"effort": "low", "exclude": True}, "plugins": [{"id": "web"}]}
    out = llm.request_for_ollama(phone)
    assert out["model"] == llm.MODEL and out["stream"] is False
    assert out["reasoning_effort"] == llm.THINK
    assert out["tools"] == phone["tools"] and out["max_tokens"] == 400
    assert not {"usage", "reasoning", "plugins"} & set(out)


def test_only_paired_phones_may_ask(llm):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    app = FastAPI()
    app.include_router(llm.router)
    c = TestClient(app)
    body = {"messages": [{"role": "user", "content": "hi"}]}
    assert c.post("/v1/chat/completions", json=body).status_code == 401
    assert c.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer nope"}).status_code == 401
    token = llm.auth.pair(llm.auth.new_code(), "Pixel")
    assert c.post("/v1/chat/completions", content=b"nope", headers={"Authorization": f"Bearer {token}"}).status_code == 400


def test_dashboard_model_is_used_only_when_environment_does_not_override(llm, monkeypatch):
    from boswell_server import settings

    monkeypatch.delenv("BOSWELL_LLM_MODEL", raising=False)
    settings.save_model_override("dashboard-model:latest")
    reloaded = importlib.reload(llm)
    assert reloaded.MODEL == "dashboard-model:latest"
    assert reloaded.model_source() == "dashboard"

    monkeypatch.setenv("BOSWELL_LLM_MODEL", "environment-model:latest")
    reloaded = importlib.reload(reloaded)
    assert reloaded.MODEL == "environment-model:latest"
    assert reloaded.model_source() == "environment"


def test_request_for_ollama_uses_the_model_snapshot(llm):
    out = llm.request_for_ollama({"messages": []}, model="request-model:latest")
    assert out["model"] == "request-model:latest"


def test_installed_models_reads_ollama_names(llm, monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"models": [{"name": "model-b:latest"}, {"model": "model-a:latest"}]}

    monkeypatch.setattr(llm.httpx, "get", lambda *args, **kwargs: Response())
    assert llm.installed_models() == ["model-a:latest", "model-b:latest"]


def test_concurrent_model_updates_keep_runtime_and_persisted_setting_in_sync(llm, monkeypatch):
    from threading import Event, Thread

    from boswell_server import settings

    first_saved = Event()
    release_first = Event()
    second_started = Event()
    second_done = Event()
    save = settings.save_model_override

    def delayed_save(name):
        save(name)
        if name == "first-model":
            first_saved.set()
            assert release_first.wait(5)

    def update_second():
        second_started.set()
        llm.set_dashboard_model("second-model")
        second_done.set()

    monkeypatch.setattr(settings, "save_model_override", delayed_save)
    second = None
    first = Thread(target=llm.set_dashboard_model, args=("first-model",))
    first.start()
    try:
        assert first_saved.wait(5)
        second = Thread(target=update_second)
        second.start()
        assert second_started.wait(5)
        assert not second_done.wait(1), "second update interleaved with the first"
    finally:
        release_first.set()
        first.join(5)
        if second is not None:
            second.join(5)

    assert not first.is_alive()
    assert second is not None and not second.is_alive()
    assert settings.model_override() == llm.MODEL == "second-model"


def test_openai_compatible_models_are_fetched_with_optional_bearer_key(llm, monkeypatch):
    llm.set_dashboard_config({
        "provider": "openai-compatible",
        "base_url": "https://provider.example/v1",
        "model": "model-id",
        "api_key": "test-secret",
    })
    seen = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [{"id": "model-b"}, {"id": "model-a"}]}

    class Client:
        def __init__(self, **kwargs):
            seen["client_options"] = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, method, url, **kwargs):
            seen.update(method=method, url=url, **kwargs)
            return Response()

    def get(*args, **kwargs):
        raise AssertionError("provider discovery must use Client.request")

    monkeypatch.setattr(llm.socket, "getaddrinfo", lambda *args, **kwargs: [
        (llm.socket.AF_INET, llm.socket.SOCK_STREAM, 6, "", ("8.8.8.8", 443)),
    ])
    monkeypatch.setattr(llm.httpx, "get", get)
    monkeypatch.setattr(llm.httpx, "Client", Client)

    assert llm.available_models() == ["model-a", "model-b"]
    assert seen["method"] == "GET"
    assert seen["url"] == "https://8.8.8.8/v1/models"
    assert seen["headers"] == {"Host": "provider.example", "Authorization": "Bearer test-secret"}
    assert seen["client_options"]["follow_redirects"] is False
    assert seen["client_options"]["trust_env"] is False
    assert seen["extensions"] == {"sni_hostname": "provider.example"}


def test_openai_compatible_models_can_be_fetched_before_a_model_is_saved(llm, monkeypatch):
    seen = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [{"id": "model-b"}, {"id": "model-a"}]}

    class Client:
        def __init__(self, **kwargs):
            seen["client_options"] = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, method, url, **kwargs):
            seen.update(method=method, url=url, **kwargs)
            return Response()

    def get(*args, **kwargs):
        raise AssertionError("provider discovery must use Client.request")

    monkeypatch.setattr(llm.socket, "getaddrinfo", lambda *args, **kwargs: [
        (llm.socket.AF_INET, llm.socket.SOCK_STREAM, 6, "", ("8.8.8.8", 443)),
    ])
    monkeypatch.setattr(llm.httpx, "get", get)
    monkeypatch.setattr(llm.httpx, "Client", Client)

    assert llm.available_models({
        "provider": "openai-compatible",
        "base_url": "https://provider.example/v1",
        "api_key": "test-secret",
    }) == ["model-a", "model-b"]
    assert seen["method"] == "GET"
    assert seen["url"] == "https://8.8.8.8/v1/models"
    assert seen["headers"] == {"Host": "provider.example", "Authorization": "Bearer test-secret"}
    assert seen["client_options"]["follow_redirects"] is False
    assert seen["client_options"]["trust_env"] is False
    assert seen["extensions"] == {"sni_hostname": "provider.example"}


def test_provider_requests_reject_private_dns_and_pin_allowlisted_private_hosts(llm, monkeypatch):
    monkeypatch.setattr(llm.socket, "getaddrinfo", lambda *args, **kwargs: [
        (llm.socket.AF_INET, llm.socket.SOCK_STREAM, 6, "", ("192.168.1.25", 443)),
    ])

    with pytest.raises(ValueError, match="private or reserved"):
        llm._provider_request_target("https://provider.example/v1")

    monkeypatch.setenv("BOSWELL_LLM_ALLOWED_PRIVATE_HOSTS", "provider.example")
    target, headers, extensions = llm._provider_request_target("https://provider.example/v1")

    assert target == "https://192.168.1.25/v1"
    assert headers == {"Host": "provider.example"}
    assert extensions == {"sni_hostname": "provider.example"}


def test_provider_validation_rejects_non_string_provider_values(llm):
    with pytest.raises(ValueError, match="provider must be"):
        llm._validated_provider_config({"provider": [], "model": "model-id"})


def test_openai_compatible_chat_uses_saved_provider_model_and_key(llm, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    llm.set_dashboard_config({
        "provider": "openai-compatible",
        "base_url": "https://provider.example/v1",
        "model": "model-id",
        "api_key": "test-secret",
    })
    seen = {}

    class Response:
        status_code = 200
        text = ""

        def json(self):
            return {"model": "model-id", "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 2, "cost": 0.25}}

    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, *, json, headers=None, extensions=None):
            seen.update(url=url, body=json, headers=headers, extensions=extensions)
            return Response()

    def resolve_off_loop(*args, **kwargs):
        import asyncio
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise AssertionError("provider DNS resolution must not block the async event loop")
        return [(llm.socket.AF_INET, llm.socket.SOCK_STREAM, 6, "", ("8.8.8.8", 443))]

    monkeypatch.setattr(llm.socket, "getaddrinfo", resolve_off_loop)
    monkeypatch.setattr(llm.httpx, "AsyncClient", Client)
    app = FastAPI()
    app.include_router(llm.router)
    token = llm.auth.pair(llm.auth.new_code(), "phone")
    response = TestClient(app).post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {token}"},
        json={"model": "client-model", "messages": [{"role": "user", "content": "hi"}],
              "reasoning": {"effort": "low"}, "tools": [{"type": "function"}]},
    )

    assert response.status_code == 200, response.text
    assert seen["url"] == "https://8.8.8.8/v1/chat/completions"
    assert seen["headers"] == {"Host": "provider.example", "Authorization": "Bearer test-secret"}
    assert seen["extensions"] == {"sni_hostname": "provider.example"}
    assert seen["body"]["model"] == "model-id"
    assert seen["body"]["tools"] == [{"type": "function"}]
    assert "reasoning" not in seen["body"]
    assert response.json()["usage"]["cost"] == 0.25
