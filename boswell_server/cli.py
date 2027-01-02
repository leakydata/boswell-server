"""boswell-server [screen | serve | pair | install-service | uninstall-service | fetch-models | doctor | connector …]"""
import argparse
import json
import os
import sys
import tarfile
import time
import urllib.request

from . import __version__
from .config import ARCHIVES, FILES, MODELS, PORT, base_url, tailscale_name


def _download(url: str, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  {url.rsplit('/', 1)[-1]} …", flush=True)
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def fetch_models(skip_asr: bool = False):
    """Download models needed by this server; skip the local ASR model when remote STT is configured."""
    for name, url in FILES.items():
        if not (MODELS / name).exists():
            _download(url, MODELS / name)
    for folder, url in ARCHIVES.items():
        if (MODELS / folder).exists():
            continue
        arc = MODELS / url.rsplit("/", 1)[-1]
        _download(url, arc)
        with tarfile.open(arc) as t:
            top = t.getnames()[0].split("/")[0]
            t.extractall(MODELS, filter="data")
        (MODELS / top).rename(MODELS / folder)
        arc.unlink()
    if skip_asr:
        print("skipping nvidia/parakeet-tdt-0.6b-v3 (remote speech recognition is configured)")
    else:
        from huggingface_hub import snapshot_download
        print("  nvidia/parakeet-tdt-0.6b-v3 (NeMo) …", flush=True)
        snapshot_download("nvidia/parakeet-tdt-0.6b-v3")
    print("pyannote/speaker-diarization-community-1 comes from Hugging Face's cache; if it isn't there, accept its terms on "
          "huggingface.co and run `huggingface-cli login` once.")
    print("done")


def doctor():
    """What's in place, what isn't."""
    import torch
    print(f"Boswell Server {__version__}")
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (everything will run on the CPU)")
    print("Tailscale:", tailscale_name() or "off -- the phone can only reach this computer on the same network")
    print("Address:", base_url())
    from huggingface_hub import try_to_load_from_cache
    nemo = try_to_load_from_cache("nvidia/parakeet-tdt-0.6b-v3", "parakeet-tdt-0.6b-v3.nemo")
    print(f"  {'ok     ' if isinstance(nemo, str) else 'MISSING'} nvidia/parakeet-tdt-0.6b-v3 (Hugging Face cache)")
    for p in ["voiceprint.onnx", "speaker-id-redimnet2-b6.onnx", "ced-mini/model.onnx"]:
        print(f"  {'ok     ' if (MODELS / p).exists() else 'MISSING'} {p}")
    from . import service
    from .local import running
    print(f"Service: {service.state()}")
    print(f"Port {PORT}:", {"boswell": "Boswell Server is running", "other": "in use by another program",
                            None: "free (no server running)"}[running()])


def pair():
    """Without the screen: print a code and its QR code here."""
    from . import auth
    from .tui import qr_text
    code = auth.new_code()
    print(qr_text(json.dumps({"boswell": 1, "server": base_url(), "code": code})))
    print(f"\n{base_url()}   code {code}   (once, for 10 minutes; the server must be running)")


def typesafe_key(action: str | None):
    """Save the TypeSafe key for the TV check (media.py): typed in (not shown), or `from-env` (TYPESAFE_API_KEY)."""
    import getpass
    from . import media
    if action == "from-env":
        value = os.environ.get("TYPESAFE_API_KEY", "")
    elif action:
        sys.exit("usage: boswell-server typesafe-key [from-env]")
    else:
        value = getpass.getpass("TypeSafe API key (not shown): ") if sys.stdin.isatty() else sys.stdin.readline()
    if not value.strip():
        sys.exit("No key given; nothing saved.")
    media.save_key(value)
    print(f"Saved to {media.KEY_FILE} (only you can read it). Restart the server to use it: "
          "systemctl --user restart boswell-server")


def _app_with_client_allowlist(app, value: str, trusted_proxy_value: str = "127.0.0.1,::1"):
    if not value.strip():
        return app
    import ipaddress
    from starlette.responses import Response

    allowed = {ipaddress.ip_address(item.strip()) for item in value.split(",") if item.strip()}
    trusted_proxies = {ipaddress.ip_address(item.strip()) for item in trusted_proxy_value.split(",") if item.strip()}

    class AllowedForwardedClient:
        def __init__(self, inner):
            self.inner = inner

        async def __call__(self, scope, receive, send):
            if scope["type"] == "http":
                try:
                    peer = ipaddress.ip_address(scope["client"][0])
                except (KeyError, TypeError, ValueError):
                    peer = None
                forwarded = [value.decode("ascii", "ignore") for key, value in scope["headers"]
                             if key.lower() == b"x-forwarded-for"]
                # Direct local callers (terminal status screen, curl) have no forwarded header.
                permitted = peer is not None and peer.is_loopback and not forwarded
                if not permitted:
                    try:
                        permitted = peer in trusted_proxies and len(forwarded) == 1 and ipaddress.ip_address(forwarded[0].strip()) in allowed
                    except (AttributeError, ValueError):
                        permitted = False
                if not permitted:
                    return await Response(status_code=403)(scope, receive, send)
            await self.inner(scope, receive, send)

    return AllowedForwardedClient(app)


def main():
    ap = argparse.ArgumentParser(prog="boswell-server", description="Home processing server for Boswell Phone")
    ap.add_argument("command", nargs="?", default="screen",
                    choices=["screen", "serve", "pair", "install-service", "uninstall-service", "fetch-models", "doctor", "connector",
                             "typesafe-key"])
    ap.add_argument("action", nargs="?", help="connector: serve, status, passphrase, rotate-passphrase, token, revoke, audit, "
                                                "reindex, install-service, uninstall-service")
    ap.add_argument("-n", type=int, default=40, help="connector audit: how many lines")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--unit", default="boswell-server", help=argparse.SUPPRESS)   # another unit name, for testing
    ap.add_argument("--skip-asr", action="store_true", help="fetch-models: skip the local ASR model when remote STT is configured")
    a = ap.parse_args()
    if a.command == "connector":
        # Its own process, apart from the phone's server: loads no models.
        from .connector.cli import run
        return run(a.action, a.n)
    if a.command in ("serve", "screen"):
        from .local import running
        busy = running()
        if busy == "other":
            sys.exit(f"Port {PORT} is in use by another program; set BOSWELL_PORT to use a different one.")
        if busy == "boswell" and a.command == "serve":
            sys.exit(f"Boswell Server is already running on port {PORT}. `boswell-server` shows it.")
    if a.command == "install-service":
        from . import service
        service.install(a.host, a.unit)
    elif a.command == "uninstall-service":
        from . import service
        service.uninstall(a.unit)
    elif a.command == "fetch-models":
        fetch_models(skip_asr=a.skip_asr)
    elif a.command == "doctor":
        doctor()
    elif a.command == "pair":
        pair()
    elif a.command == "typesafe-key":
        typesafe_key(a.action)
    elif a.command == "serve":
        import logging
        import threading
        import uvicorn
        from . import api
        api.echo = True
        threading.Thread(target=api.warm, daemon=True).start()
        print(f"Boswell Server on {base_url()}", flush=True)
        app = _app_with_client_allowlist(
            api.app,
            os.getenv("BOSWELL_ALLOWED_CLIENT_IPS", ""),
            os.getenv("BOSWELL_TRUSTED_PROXY_IPS", "127.0.0.1,::1"),
        )
        config = api.uvicorn_config(app, host=a.host, port=PORT, log_level="info")
        # An open screen asks for the status every two seconds; that's not news for the log.
        logging.getLogger("uvicorn.access").addFilter(lambda r: "/v1/local/status" not in r.getMessage())
        uvicorn.Server(config).run()
    elif busy == "boswell":
        # The service (or another terminal) is serving: show it, don't load a second copy of everything.
        from .tui import ServerApp
        ServerApp(a.host, attach=True).run()
        print(f"Boswell Server is still running on port {PORT} (systemctl --user status boswell-server, if it's the service).")
    else:
        from . import api
        from .tui import ServerApp
        # The tagging helper is a separate process; start it before the screen takes over
        # this terminal's file descriptors (spawning afterwards fails: "bad value(s) in fds_to_keep").
        print("starting…", flush=True)
        api.engine.speech()
        ServerApp(a.host).run()


if __name__ == "__main__":
    sys.exit(main())
