"""Home AI proxy for the phone's assistant.

The phone sends OpenAI-style chat-completions requests here. By default, this
server forwards them to local Ollama. The private web console can instead use
an OpenAI-compatible provider with an optional API key stored owner-only.

  BOSWELL_LLM_MODEL       fixed local Ollama model (default gemma4:e4b)
  BOSWELL_LLM_THINK       Ollama thinking level (default none)
  BOSWELL_LLM_KEEP_ALIVE  Ollama model retention after a request (default 10m)
  BOSWELL_OLLAMA          Ollama URL (default http://127.0.0.1:11434)

Remote provider configuration is managed by the web console. It must support
/v1/chat/completions; /v1/models is optional because model IDs can be entered
manually. Remote requests include the phone's prompt, conversation context,
and tool definitions.
"""
import asyncio
import ipaddress
import os
import socket
import threading
import time
from urllib.parse import urlsplit, urlunsplit

import httpx
from fastapi import APIRouter, Header, HTTPException, Request

from . import auth, settings

OLLAMA = os.environ.get("BOSWELL_OLLAMA", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_MODEL = "gemma4:e4b"
_model_lock = threading.Lock()


def _configured_config() -> dict:
    model = os.environ.get("BOSWELL_LLM_MODEL")
    if model:
        return {"provider": "ollama", "base_url": OLLAMA + "/v1", "model": model,
                "api_key": None, "source": "environment"}
    saved = settings.llm_config()
    if saved:
        return {**saved, "base_url": saved.get("base_url") or OLLAMA + "/v1", "source": "dashboard"}
    return {"provider": "ollama", "base_url": OLLAMA + "/v1", "model": DEFAULT_MODEL,
            "api_key": None, "source": "default"}


MODEL = _configured_config()["model"]
THINK = os.environ.get("BOSWELL_LLM_THINK", "none")
KEEP_ALIVE = os.environ.get("BOSWELL_LLM_KEEP_ALIVE", "10m")


def provider_selection() -> dict:
    with _model_lock:
        return dict(_configured_config())


def model_selection() -> tuple[str, str]:
    selected = provider_selection()
    return selected["model"], selected["source"]


def model_source() -> str:
    return model_selection()[1]


def _provider_url(value: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip() or len(value) > 2048:
        raise ValueError("provider URL must be an exact URL")
    try:
        parsed = urlsplit(value)
        host = parsed.hostname or ""
        port = parsed.port
    except ValueError:
        raise ValueError("provider URL is invalid")
    loopback = host.lower() == "localhost"
    if host:
        try:
            loopback = loopback or ipaddress.ip_address(host).is_loopback
        except ValueError:
            pass
    if (parsed.scheme not in {"http", "https"} or not host or parsed.username or parsed.password
            or parsed.query or parsed.fragment or (parsed.scheme != "https" and not loopback)):
        raise ValueError("provider URL must use HTTPS (HTTP is allowed only for loopback)")
    return value.rstrip("/")


def _provider_request_target(value: str) -> tuple[str, dict[str, str], dict[str, str]]:
    parsed = urlsplit(_provider_url(value))
    host = parsed.hostname or ""
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        addresses = {
            ipaddress.ip_address(record[4][0].split("%", 1)[0])
            for record in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        }
        hostname = True
    else:
        addresses = {literal}
        hostname = False
    if not addresses:
        raise OSError("provider hostname did not resolve")
    allowed_private = {
        entry.strip().lower() for entry in os.environ.get("BOSWELL_LLM_ALLOWED_PRIVATE_HOSTS", "").split(",")
        if entry.strip()
    }
    if any(not address.is_global for address in addresses) and host.lower() not in allowed_private:
        raise ValueError("provider resolves to a private or reserved address")
    address = next(iter(addresses))
    authority = f"[{address}]" if address.version == 6 else str(address)
    if parsed.port is not None:
        authority += f":{parsed.port}"
    target = urlunsplit((parsed.scheme, authority, parsed.path, "", ""))
    headers = {"Host": parsed.netloc}
    extensions = {"sni_hostname": host} if hostname and parsed.scheme == "https" else {}
    return target, headers, extensions


def _validated_provider_config(value: dict, *, require_model: bool = True) -> dict:
    provider = value.get("provider") if isinstance(value, dict) else None
    if not isinstance(provider, str) or provider not in {"ollama", "openai-compatible"}:
        raise ValueError("provider must be ollama or openai-compatible")
    model = value.get("model")
    if model is not None and (not isinstance(model, str) or not model or model != model.strip() or len(model) > 256):
        raise ValueError("model must be a non-empty exact model ID")
    if require_model and model is None:
        raise ValueError("model must be a non-empty exact model ID")
    base_url = _provider_url(value.get("base_url")) if provider == "openai-compatible" else OLLAMA + "/v1"
    api_key = value.get("api_key")
    if api_key is not None and (not isinstance(api_key, str) or api_key != api_key.strip() or len(api_key) > 4096):
        raise ValueError("API key must be an exact string no longer than 4096 characters")
    return {"provider": provider, "base_url": base_url, "model": model, "api_key": api_key or None}


# Loading a model takes seconds and a long answer with tools can take a minute;
# not being able to connect at all should fail at once, so the phone can fall back.
TIMEOUT = httpx.Timeout(300.0, connect=3.0)

# OpenRouter's own extensions; Ollama and generic OpenAI-compatible APIs don't know them.
OPENROUTER_ONLY = ("usage", "reasoning", "plugins", "provider", "transforms", "models", "route", "web_search_options")

router = APIRouter()


def _note(msg: str):
    """A line in the terminal screen's log, when there is one."""
    try:
        from .api import note
        note(msg)
    except Exception:
        pass


def _key(authorization: str | None) -> dict:
    token = authorization[7:] if authorization and authorization.startswith("Bearer ") else None
    phone = auth.check(token)
    if phone is None:
        raise HTTPException(401, "not paired")
    return phone


def _installed(name: str, tags: dict) -> bool:
    names = {m.get("name") for m in tags.get("models", [])} | {m.get("model") for m in tags.get("models", [])}
    return name in names or (":" not in name and f"{name}:latest" in names)


def installed_models() -> list[str]:
    response = httpx.get(f"{OLLAMA}/api/tags", timeout=5.0)
    response.raise_for_status()
    models = response.json().get("models", [])
    return sorted({name for item in models if isinstance(item, dict)
                   and isinstance(name := item.get("name") or item.get("model"), str) and name.strip()})


def available_models(config: dict | None = None) -> list[str]:
    selected = provider_selection() if config is None else _validated_provider_config(config, require_model=False)
    if selected["provider"] == "ollama":
        return installed_models()
    url, headers, extensions = _provider_request_target(f"{selected['base_url']}/models")
    headers.update(_provider_headers(selected))
    with httpx.Client(timeout=10.0, follow_redirects=False, trust_env=False) as client:
        response = client.request("GET", url, headers=headers, extensions=extensions)
    response.raise_for_status()
    data = response.json().get("data")
    if not isinstance(data, list):
        raise ValueError("provider did not return an OpenAI-compatible model list")
    return sorted({item["id"] for item in data if isinstance(item, dict)
                   and isinstance(item.get("id"), str) and item["id"].strip()})


def set_dashboard_model(name: str) -> None:
    global MODEL
    with _model_lock:
        if os.environ.get("BOSWELL_LLM_MODEL"):
            raise RuntimeError("BOSWELL_LLM_MODEL is set by the deployment environment")
        settings.save_model_override(name)
        MODEL = name


def set_dashboard_config(value: dict) -> None:
    global MODEL
    selected = _validated_provider_config(value)
    with _model_lock:
        if os.environ.get("BOSWELL_LLM_MODEL"):
            raise RuntimeError("BOSWELL_LLM_MODEL is set by the deployment environment")
        settings.save_llm_config(selected)
        MODEL = selected["model"]


def clear_dashboard_model() -> None:
    global MODEL
    with _model_lock:
        settings.clear_llm_config()
        MODEL = os.environ.get("BOSWELL_LLM_MODEL") or DEFAULT_MODEL


def request_for_ollama(body: dict, model: str | None = None) -> dict:
    """The phone's request as Ollama wants it: our model, no streaming, nothing OpenRouter-only."""
    out = {k: v for k, v in body.items() if k not in OPENROUTER_ONLY}
    out["model"] = model or MODEL
    out["stream"] = False
    out["reasoning_effort"] = THINK
    return out


def request_for_openai_compatible(body: dict, model: str) -> dict:
    out = {k: v for k, v in body.items() if k not in OPENROUTER_ONLY}
    out["model"] = model
    out["stream"] = False
    return out


def _provider_headers(selected: dict) -> dict[str, str]:
    return {"Authorization": f"Bearer {selected['api_key']}"} if selected.get("api_key") else {}


def _provider_chat_url(selected: dict) -> str:
    return f"{selected['base_url']}/chat/completions"


async def _keep_for(client: httpx.AsyncClient, model: str):
    """Ollama's OpenAI API ignores keep_alive, so set it with an empty native request (loads nothing new)."""
    try:
        await client.post(f"{OLLAMA}/api/generate", json={"model": model, "keep_alive": KEEP_ALIVE}, timeout=10.0)
    except Exception:
        pass


@router.get("/v1/llm")
async def llm_status():
    """Whether the Home AI is configured, with an Ollama load check when applicable."""
    selected = provider_selection()
    model = selected["model"]
    if selected["provider"] == "openai-compatible":
        return {"available": True, "provider": "openai-compatible", "model": model,
                "loaded": None, "reason": "provider configured; connection is checked when answering"}
    try:
        async with httpx.AsyncClient(timeout=5.0) as c:
            tags = (await c.get(f"{OLLAMA}/api/tags")).json()
            ps = (await c.get(f"{OLLAMA}/api/ps")).json()
    except Exception:
        return {"available": False, "provider": "ollama", "model": model, "reason": "Ollama isn't running on this computer"}
    if not _installed(model, tags):
        return {"available": False, "provider": "ollama", "model": model,
                "reason": f"{model} isn't installed: run  ollama pull {model}"}
    loaded = next((m for m in ps.get("models", []) if m.get("name") == model or m.get("model") == model), None)
    return {"available": True, "provider": "ollama", "model": model, "loaded": loaded is not None,
            "vram_gb": round(loaded.get("size_vram", 0) / 1e9, 1) if loaded else None,
            "think": THINK, "keep_alive": KEEP_ALIVE}


@router.post("/v1/chat/completions")
async def chat(request: Request, authorization: str | None = Header(None)):
    phone = _key(authorization)
    selected = provider_selection()
    model = selected["model"]
    provider = selected["provider"]
    try:
        body = await request.json()
        assert isinstance(body, dict) and isinstance(body.get("messages"), list)
    except Exception:
        raise HTTPException(400, "expected an OpenAI-style chat request with messages")
    if body.get("stream"):
        raise HTTPException(400, "streaming isn't supported here")
    t0 = time.time()
    try:
        outgoing = request_for_ollama(body, model) if provider == "ollama" else request_for_openai_compatible(body, model)
        headers = None
        extensions = None
        target = _provider_chat_url(selected)
        if provider == "openai-compatible":
            target, headers, extensions = await asyncio.to_thread(_provider_request_target, target)
            headers.update(_provider_headers(selected))
        async with httpx.AsyncClient(timeout=TIMEOUT, follow_redirects=False, trust_env=False) as c:
            r = await c.post(target, json=outgoing, headers=headers, extensions=extensions)
            if provider == "ollama" and r.status_code < 400:
                await _keep_for(c, model)
    except (httpx.ConnectError, OSError):
        _note(f"AI: {provider} provider isn't reachable")
        raise HTTPException(503, "the configured AI provider isn't reachable")
    except ValueError:
        _note(f"AI: {provider} provider destination isn't allowed")
        raise HTTPException(503, "the configured AI provider destination isn't allowed")
    except httpx.TimeoutException:
        _note(f"AI: {provider} provider took too long")
        raise HTTPException(504, "the configured AI provider took too long to answer")
    if provider == "ollama":
        if r.status_code == 404 or (r.status_code >= 400 and "not found" in r.text and "model" in r.text):
            _note(f"AI: {model} isn't installed")
            raise HTTPException(503, f"{model} isn't installed on this computer: run  ollama pull {model}")
        if r.status_code >= 500:
            _note(f"AI: Ollama failed ({r.status_code})")
            raise HTTPException(503, f"the AI on this computer failed: {r.text[:300]}")
        if r.status_code >= 400:
            raise HTTPException(r.status_code, f"Ollama refused the request: {r.text[:300]}")
    elif r.status_code >= 400:
        _note(f"AI: OpenAI-compatible provider failed (HTTP {r.status_code})")
        raise HTTPException(502, f"the configured AI provider refused the request (HTTP {r.status_code})")
    try:
        out = r.json()
        if not isinstance(out, dict):
            raise ValueError("expected a JSON object")
    except Exception:
        raise HTTPException(502, "AI provider sent something that isn't JSON")
    usage = out.get("usage") if isinstance(out.get("usage"), dict) else {}
    if provider == "ollama":
        usage["cost"] = 0.0
    out["usage"] = usage
    out["model"] = out.get("model") or model
    calls = len(((out.get("choices") or [{}])[0].get("message") or {}).get("tool_calls") or [])
    _note(f"AI: {phone.get('device', 'phone')} · {provider} · {model} · {usage.get('prompt_tokens', 0)}+{usage.get('completion_tokens', 0)} tokens"
          f"{f' · {calls} tool call' + ('s' if calls != 1 else '') if calls else ''} · {time.time() - t0:.1f} s")
    return out
