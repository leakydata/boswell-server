"""The HTTP API the phone talks to.

  GET  /v1/health                  no key: is it up, what can it do
  POST /v1/pair    {code, device}  a pairing code -> this phone's key
  POST /v1/analyze ?voice_model=…  (key) one recording's audio -> its ingredients
  POST /v1/backup                  (key) a whole backup zip from the phone, streamed to disk (older phones)
  POST /v1/backup/start {files}    (key) an incremental backup: the phone's file list -> the hashes missing here
  POST /v1/backup/blobs            (key) those files, streamed (see backups.BlobReader)
  POST /v1/backup/finish {session} (key) the backup's manifest, written once every file is here
  GET  /v1/backups                 (key) this phone's backups: name, bytes, created; the newest 7 kept
  GET  /v1/backups/{name}          (key) one of them as a backup zip, to restore from
  GET  /v1/local/status            this computer only: what the terminal screen shows
"""
import collections
import os
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Body, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse

from . import admin_access, __version__, auth, backups as store, config, llm
from .audio import decode
from .config import VOICE_MODELS
from .pipeline import Engine

engine = Engine()
# What the terminal screen shows: the latest jobs, and anything worth a line in its log.
recent: collections.deque = collections.deque(maxlen=200)
log: collections.deque = collections.deque(maxlen=500)
state = {"ready": "loading models…"}
echo = False   # headless (`serve`): log lines go to stdout too, so the journal has them


def note(msg: str):
    log.append((time.time(), msg))
    if echo:
        print(msg, flush=True)


def warm():
    """Load every model, and say how it went."""
    t = time.time()
    try:
        engine.warm(("wespeaker-resnet34-lm", "redimnet2-b6-vb2vox2-lm"))
        state["ready"] = f"ready (models loaded in {time.time() - t:.0f} s)"
    except Exception as e:
        state["ready"] = f"[red]models failed: {e}[/red]"
    note(state["ready"])


def gpu() -> str:
    """The biggest NVIDIA GPU: name, how busy, memory used."""
    try:
        import pynvml
        pynvml.nvmlInit()
        best = None
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            if best is None or mem.total > best[1].total:
                best = (h, mem)
        h, mem = best
        util = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
        name = pynvml.nvmlDeviceGetName(h)
        return f"{name} · {util}% busy · {mem.used / 2**30:.1f} of {mem.total / 2**30:.0f} GB"
    except Exception:
        return "no NVIDIA GPU found"


app = FastAPI(title="Boswell Server", version=__version__)
from .llm import router as llm_router  # noqa: E402  (local or OpenAI-compatible Home AI proxy)
app.include_router(llm_router)
from .media import router as media_router, key as media_key  # noqa: E402  (is a voice a TV? TypeSafe's Jev)
app.include_router(media_router)


def uvicorn_config(application, *, host: str, port: int, log_level: str):
    """Keep Uvicorn from rewriting the socket peer before our proxy-aware checks run."""
    import uvicorn

    return uvicorn.Config(application, host=host, port=port, log_level=log_level, proxy_headers=False)


def _key(authorization: str | None) -> dict:
    token = authorization[7:] if authorization and authorization.startswith("Bearer ") else None
    phone = auth.check(token)
    if phone is None:
        raise HTTPException(401, "not paired")
    return phone


@app.get("/v1/health")
def health():
    import torch
    return {"name": "Boswell Server", "version": __version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "voice_models": list(VOICE_MODELS),
            "asr": f"{engine.remote_stt_model} (remote)" if engine.remote_stt_url else "parakeet-tdt-0.6b-v3",
            "diarization": "pyannote-community-1",
            "backup": 2,   # 2: incremental backups (POST /v1/backup/start)
            "media": 1 if media_key() else 0}   # 1: POST /v1/media/judge answers (a TypeSafe key is set)


LOOPBACK = ("127.0.0.1", "::1", "::ffff:127.0.0.1")
PROXY_HEADERS = ("forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "x-real-ip", "via")


def from_this_computer(request: Request) -> bool:
    """Asked directly on this computer: a loopback client, addressed to localhost, and not through a
    proxy. A proxy here (`tailscale serve`) connects from 127.0.0.1 too, but adds forwarding headers
    (and Tailscale-User-*) and keeps the outside Host."""
    if request.client is None or request.client.host not in LOOPBACK:
        return False
    host = request.headers.get("host", "").rsplit(":", 1)[0].strip("[]").lower()
    if host not in ("127.0.0.1", "localhost", "::1"):
        return False
    return not any(k.lower() in PROXY_HEADERS or k.lower().startswith("tailscale-") for k in request.headers.keys())


@app.get("/v1/local/status")
def local_status(request: Request):
    """For a terminal screen on this computer showing a server already running (the service).
    Recordings' names and phones' names are private, so nothing proxied or remote gets them."""
    if not from_this_computer(request):
        raise HTTPException(403, "only from this computer")
    return _local_status_payload()


def _local_status_payload() -> dict:
    return {"name": "Boswell Server", "version": __version__, "ready": state["ready"], "gpu": gpu(),
            "recent": list(recent), "log": list(log)}


def _require_admin(request: Request) -> None:
    if from_this_computer(request) or admin_access.remote_request_allowed(request):
        return
    raise HTTPException(403, "admin access is not allowed from this client")


@app.middleware("http")
async def admin_no_store(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/admin" or request.url.path.startswith("/admin/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def _check_admin_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if not origin:
        if from_this_computer(request):
            return
        raise HTTPException(403, "Origin header required for remote admin changes")
    hosts = request.headers.getlist("host")
    if len(hosts) != 1:
        raise HTTPException(403, "same-origin request required")
    try:
        parsed = urlsplit(origin)
    except ValueError:
        raise HTTPException(403, "same-origin request required")
    if (parsed.netloc != hosts[0] or parsed.path or parsed.query or parsed.fragment
            or parsed.scheme not in {"http", "https"}):
        raise HTTPException(403, "same-origin request required")
    if not from_this_computer(request) and parsed.scheme != "https":
        raise HTTPException(403, "same-origin request required")


@app.get("/admin/api/status")
async def admin_status(request: Request):
    _require_admin(request)
    response = _local_status_payload()
    response["llm"] = await llm.llm_status()
    return response


def _admin_settings_payload() -> dict:
    selected = llm.provider_selection()
    return {
        "provider": selected["provider"],
        "base_url": selected["base_url"] if selected["provider"] == "openai-compatible" else "",
        "model": selected["model"],
        "source": selected["source"],
        "editable": not bool(os.environ.get("BOSWELL_LLM_MODEL")),
        "api_key_configured": bool(selected.get("api_key")),
    }


@app.get("/admin/api/settings")
def admin_settings(request: Request):
    _require_admin(request)
    return _admin_settings_payload()


@app.get("/admin/api/models")
def admin_models(request: Request):
    _require_admin(request)
    try:
        return {"models": llm.available_models()}
    except Exception:
        raise HTTPException(502, "model list unavailable; enter the provider's model ID manually")


@app.post("/admin/api/models")
def admin_models_for_provider(request: Request, body: dict = Body(...)):
    _require_admin(request)
    _check_admin_origin(request)
    allowed = {"provider", "base_url", "api_key"}
    if "provider" not in body or set(body) - allowed:
        raise HTTPException(400, "expected provider, optional base URL and API key")
    base_url = body.get("base_url", "")
    api_key = body.get("api_key")
    if not isinstance(base_url, str) or (api_key is not None and not isinstance(api_key, str)):
        raise HTTPException(400, "invalid provider URL or API key")
    try:
        selected = llm._validated_provider_config({
            "provider": body["provider"], "base_url": base_url, "api_key": api_key,
        }, require_model=False)
    except ValueError as error:
        raise HTTPException(400, str(error))
    current = llm.provider_selection()
    if not selected["api_key"] and current["provider"] == selected["provider"] and current["base_url"] == selected["base_url"]:
        selected["api_key"] = current.get("api_key")
    try:
        return {"models": llm.available_models(selected)}
    except ValueError as error:
        raise HTTPException(400, str(error))
    except Exception:
        raise HTTPException(502, "model list unavailable; enter the provider's model ID manually")


@app.put("/admin/api/settings")
def update_admin_settings(request: Request, body: dict = Body(...)):
    _require_admin(request)
    _check_admin_origin(request)
    if set(body) == {"llm_model"}:
        if os.environ.get("BOSWELL_LLM_MODEL"):
            raise HTTPException(409, "the model is set by the deployment environment")
        name = body["llm_model"]
        if name is None:
            llm.clear_dashboard_model()
            model, source = llm.model_selection()
            return {"llm_model": model, "source": source}
        if not isinstance(name, str) or not name:
            raise HTTPException(400, "llm_model must be an installed model name or null")
        try:
            installed = llm.installed_models()
        except Exception:
            raise HTTPException(503, "Ollama is unavailable; no setting was changed")
        if name not in installed:
            raise HTTPException(400, "choose a model already installed in Ollama")
        llm.set_dashboard_model(name)
        model, source = llm.model_selection()
        return {"llm_model": model, "source": source}

    allowed = {"provider", "base_url", "model", "api_key", "clear_api_key"}
    if not {"provider", "model"} <= set(body) or set(body) - allowed:
        raise HTTPException(400, "expected provider, model, optional base_url and API key controls")
    if os.environ.get("BOSWELL_LLM_MODEL"):
        raise HTTPException(409, "the model is set by the deployment environment")
    provider = body["provider"]
    base_url = body.get("base_url") or ""
    api_key = body.get("api_key")
    clear_key = body.get("clear_api_key", False)
    if not isinstance(clear_key, bool) or (api_key is not None and not isinstance(api_key, str)):
        raise HTTPException(400, "invalid API key setting")
    if clear_key and api_key:
        raise HTTPException(400, "provide a new API key or clear the saved key, not both")
    try:
        selected = llm._validated_provider_config({
            "provider": provider, "base_url": base_url, "model": body["model"], "api_key": api_key,
        })
    except ValueError as error:
        raise HTTPException(400, str(error))
    provider = selected["provider"]
    base_url = selected["base_url"]
    current = llm.provider_selection()
    if selected["api_key"]:
        selected_key = api_key
    elif clear_key:
        selected_key = None
    elif current["provider"] == provider and current["base_url"] == base_url:
        selected_key = current.get("api_key")
    else:
        selected_key = None
    try:
        llm.set_dashboard_config({
            "provider": provider,
            "base_url": base_url,
            "model": body["model"],
            "api_key": selected_key,
        })
    except RuntimeError as error:
        raise HTTPException(409, str(error))
    except ValueError as error:
        raise HTTPException(400, str(error))
    return _admin_settings_payload()


@app.get("/admin", include_in_schema=False)
def admin_page(request: Request):
    _require_admin(request)
    page = Path(__file__).with_name("static") / "admin.html"
    return FileResponse(page, media_type="text/html", headers={"Cache-Control": "no-store"})


@app.post("/v1/pair")
def pair(body: dict = Body(...)):
    token = auth.pair(str(body.get("code", "")), str(body.get("device", "phone")))
    if token is None:
        note("pairing refused: wrong or expired code")
        raise HTTPException(403, "wrong or expired code")
    note(f"paired {body.get('device', 'a phone')}")
    return {"token": token, "server": "Boswell Server", "version": __version__}


@app.post("/v1/analyze")
async def analyze(request: Request, voice_model: str = "wespeaker-resnet34-lm", clip: str = "",
                  authorization: str | None = Header(None), x_boswell_hotwords: str | None = Header(None)):
    phone = _key(authorization)
    if voice_model not in VOICE_MODELS:
        raise HTTPException(400, f"unknown voice model {voice_model}")
    data = await request.body()
    if not data:
        raise HTTPException(400, "no audio")
    t0 = time.time()
    try:
        audio = await run_in_threadpool(decode, data)
    except Exception as e:
        raise HTTPException(400, f"couldn't read the audio: {e}")
    # The phone's "words Boswell should know" (names, its owner's terms), boosted while decoding.
    try:
        import json
        hotwords = tuple(str(w) for w in json.loads(x_boswell_hotwords)) if x_boswell_hotwords else ()
    except Exception:
        hotwords = ()
    result = await run_in_threadpool(engine.analyze, audio, voice_model, hotwords)
    secs = len(audio) / 16_000
    recent.append({"at": time.time(), "phone": phone["device"], "clip": clip, "seconds": round(secs, 1),
                   "ms": int((time.time() - t0) * 1000), "words": len(result["words"]), "speakers": len(result["speakers"])})
    return result


KEEP_BACKUPS = store.KEEP
BACKUP_NAME = store.ZIP_NAME


def backups_dir(phone: dict):
    """This phone's backup folder, named after it. Pairing again from the same phone keeps its
    name (and gives it a new key), so its name is what stays the same."""
    safe = re.sub(r"[^A-Za-z0-9_-]+", "-", phone["device"]).strip("-")[:80] or "phone"
    return config.DATA / "backups" / safe


@app.post("/v1/backup")
async def backup(request: Request, authorization: str | None = Header(None)):
    """The phone's whole backup (hundreds of MB), written to disk as it arrives: never all in memory."""
    phone = _key(authorization)
    d = backups_dir(phone)
    d.mkdir(parents=True, exist_ok=True)
    name = time.strftime("boswell-backup-%Y-%m-%d-%H%M%S.zip")
    part = d / (name + ".part")
    size = 0
    try:
        with open(part, "wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
                size += len(chunk)
        if size == 0:
            raise HTTPException(400, "no backup")
        with open(part, "rb") as f:
            if f.read(4) != b"PK\x03\x04":
                raise HTTPException(400, "not a zip")
        part.replace(d / name)
    except BaseException as e:
        part.unlink(missing_ok=True)
        if not isinstance(e, HTTPException):
            note(f"backup from {phone['device']} failed: {e}")
        raise
    store.keep(d, KEEP_BACKUPS)
    note(f"backup from {phone['device']}: {size / 2**20:.0f} MB")
    return {"name": name, "bytes": size}


def _refused(e: store.Refused):
    return HTTPException(e.status, str(e))


@app.post("/v1/backup/start")
def backup_start(body: dict = Body(...), authorization: str | None = Header(None)):
    """An incremental backup begins: every file the phone would put in its zip, in that order
    (path, size, sha256). The answer is a session and the sha256s this server doesn't have."""
    phone = _key(authorization)
    d = backups_dir(phone)
    d.mkdir(parents=True, exist_ok=True)
    try:
        r = store.start(d, body.get("files"))
    except store.Refused as e:
        raise _refused(e)
    note(f"backup from {phone['device']}: {r['files']} files, {len(r['missing'])} new ({r['missing_bytes'] / 2**20:.0f} MB to send)")
    return r


@app.post("/v1/backup/blobs")
async def backup_blobs(request: Request, authorization: str | None = Header(None)):
    """Files for a backup, one after another (length, bytes, sha256), each checked and stored as it ends."""
    phone = _key(authorization)
    d = backups_dir(phone)
    reader = store.BlobReader(store.blobs_dir(d))
    store.blobs_dir(d).mkdir(parents=True, exist_ok=True)
    try:
        async for chunk in request.stream():
            reader.feed(chunk)
        reader.close()
    except store.Refused as e:
        reader.close_quietly()
        note(f"backup from {phone['device']}: {e}")
        raise _refused(e)
    except BaseException:
        reader.close_quietly()
        raise
    return {"stored": reader.stored, "received": reader.received, "bytes": reader.bytes}


@app.post("/v1/backup/finish")
def backup_finish(body: dict = Body(...), authorization: str | None = Header(None)):
    """The backup is all here: write its manifest, keep the newest 7, and let go of files none lists."""
    phone = _key(authorization)
    d = backups_dir(phone)
    try:
        r = store.finish(d, body.get("session"), body.get("changed"), body.get("drop"),
                         name=time.strftime("boswell-backup-%Y-%m-%d-%H%M%S.zip").removesuffix(".zip") + ".json")
    except store.Refused as e:
        note(f"backup from {phone['device']} refused: {e}")
        raise _refused(e)
    note(f"backup from {phone['device']}: {r['bytes'] / 2**20:.0f} MB, {r['files']} files")
    return r


@app.get("/v1/backups")
def backups(authorization: str | None = Header(None)):
    phone = _key(authorization)
    found = [{"name": n, "bytes": size, "created": created} for n, _, created, size in store.listing(backups_dir(phone))]
    note(f"{phone['device']} listed its backups ({len(found)})")
    return {"backups": found}


@app.get("/v1/backups/{name}")
def backup_file(name: str, authorization: str | None = Header(None)):
    phone = _key(authorization)
    # Only a name this server gave out, in this phone's own folder: nothing else can be reached.
    d = backups_dir(phone)
    found = {n: f for n, f, _, _ in store.listing(d)} if BACKUP_NAME.fullmatch(name) else {}
    f = found.get(name)
    if f is None:
        raise HTTPException(404, "no such backup")
    note(f"{phone['device']} downloaded {name}")
    if f.suffix == ".zip":
        return FileResponse(f, media_type="application/zip", filename=name)
    # Incremental: the zip is put together from its files as it's sent.
    m = store.manifest(f)
    return StreamingResponse(store.zip_stream(d, m), media_type="application/zip",
                             headers={"Content-Length": str(m["bytes"]),
                                      "Content-Disposition": f'attachment; filename="{name}"'})
