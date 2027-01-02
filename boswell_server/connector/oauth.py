"""Who may read through the connector: OAuth 2.1 (the MCP authorization spec), for one person.

An assistant (Meta's Muse) finds this server's metadata, registers or uses a known client id,
and sends its user to /authorize with PKCE. The owner then types the approval passphrase on
this server's own page (/approve); only then does a code go back to the assistant, which trades
it for an access token (an hour) and a refresh token (30 days, replaced each time it's used).

  - Clients: "muse", known in advance (Muse asks for a client id in its connector form);
    any client that registers itself (RFC 7591); and a client id that is a URL of Meta's,
    read from that URL (a client id metadata document). Each may only send the owner back to
    Meta's callbacks or to this computer (loopback, for testing).
  - Tokens and codes are stored only as SHA-256 hashes. The passphrase and the static bearer
    token (for a client that can only send a fixed header) are in secrets.json, mode 600, so
    `boswell-server connector passphrase` / `token` can show them. Neither is ever logged.
  - Wrong passphrases are counted: five from one address in 15 minutes locks that address out
    for 15 minutes; ten from anywhere in an hour locks approving for everyone until the hour
    is up (or `connector rotate-passphrase`).
"""
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from urllib.parse import urlparse

from pydantic import AnyUrl

from mcp.server.auth.provider import (AccessToken, AuthorizationCode, AuthorizationParams, AuthorizeError, RefreshToken,
                                      RegistrationError, TokenError, construct_redirect_uri)
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

from . import MCP_PATH, PUBLIC_URL, home

SCOPE = "boswell.read"
ACCESS_SECONDS = 3600
REFRESH_SECONDS = 30 * 86400
CODE_SECONDS = 300
PENDING_SECONDS = 600
MAX_CLIENTS = 100
STATIC_CLIENT = "static-bearer"

# Muse's OAuth callback (seen in its requests), and the muse.ai one some connectors list as well.
MUSE_REDIRECTS = ("https://agent.meta.ai/api/hatch/oauth/callback", "https://muse.ai/connect/oauth-callback")
REDIRECT_HOSTS = {"agent.meta.ai", "muse.ai"} | {h.strip().lower() for h in os.environ.get("BOSWELL_CONNECTOR_REDIRECT_HOSTS", "").split(",") if h.strip()}
LOOPBACK = {"127.0.0.1", "localhost", "::1", "[::1]"}
# Client id metadata documents are read only from these hosts (nothing else is ever fetched).
CIMD_HOSTS = {"agent.meta.ai", "hermesagent.com", "muse.ai", "www.meta.ai", "meta.ai"}
PASS_FAILS_PER_IP, PASS_WINDOW_IP = 5, 900
PASS_FAILS_ALL, PASS_WINDOW_ALL = 10, 3600
SCOPE_TOKEN = re.compile(r"[\x21\x23-\x5B\x5D-\x7E]{1,64}")

_lock = threading.RLock()


def _hash(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def resource_url() -> str:
    return PUBLIC_URL + MCP_PATH


# --- the secrets --------------------------------------------------------------------------------

def _secrets_path():
    return home() / "secrets.json"


def _new_passphrase() -> str:
    alphabet = "abcdefghjkmnpqrstuvwxyz23456789"   # nothing that reads as something else (l/1, o/0)
    return "-".join("".join(secrets.choice(alphabet) for _ in range(5)) for _ in range(4))


def _write_secrets(s: dict):
    p = _secrets_path()
    tmp = p.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(s, f)
    os.chmod(tmp, 0o600)
    tmp.replace(p)


def load_secrets() -> dict:
    """The passphrase and the static token, made the first time they're needed."""
    with _lock:
        p = _secrets_path()
        try:
            s = json.loads(p.read_text())
            if s.get("passphrase") and s.get("bearer"):
                if p.stat().st_mode & 0o077:
                    os.chmod(p, 0o600)
                return s
        except FileNotFoundError:
            pass
        except Exception:
            pass
        s = {"passphrase": _new_passphrase(), "bearer": "bsw_" + secrets.token_urlsafe(32), "created": time.time()}
        _write_secrets(s)
        return s


def rotate_passphrase() -> str:
    with _lock:
        s = load_secrets()
        s["passphrase"] = _new_passphrase()
        _write_secrets(s)
    clear_failures()
    db = _db()
    try:
        db.execute("DELETE FROM pending")      # approvals asked for under the old one
    finally:
        db.close()
    return s["passphrase"]


def rotate_bearer() -> str:
    with _lock:
        s = load_secrets()
        s["bearer"] = "bsw_" + secrets.token_urlsafe(32)
        _write_secrets(s)
        return s["bearer"]


def check_passphrase(given: str) -> bool:
    want = load_secrets()["passphrase"]
    # Spaces and case don't matter: it may be typed on a phone.
    norm = lambda x: re.sub(r"[\s]+", "", x or "").lower()
    return hmac.compare_digest(_hash(norm(given)), _hash(norm(want)))


def check_bearer(token: str) -> bool:
    return hmac.compare_digest(_hash(token), _hash(load_secrets()["bearer"]))


# --- the store ----------------------------------------------------------------------------------

def _db() -> sqlite3.Connection:
    path = home() / "auth.db"
    new = not path.exists()
    db = sqlite3.connect(path, timeout=10, isolation_level=None)
    if new:
        os.chmod(path, 0o600)
    db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS clients (client_id TEXT PRIMARY KEY, info TEXT NOT NULL, created REAL, last_used REAL);
        CREATE TABLE IF NOT EXISTS pending (id TEXT PRIMARY KEY, client_id TEXT, params TEXT, expires REAL);
        CREATE TABLE IF NOT EXISTS codes (hash TEXT PRIMARY KEY, client_id TEXT, info TEXT, expires REAL);
        CREATE TABLE IF NOT EXISTS tokens (hash TEXT PRIMARY KEY, kind TEXT, client_id TEXT, scopes TEXT, expires REAL,
            family TEXT, created REAL, last_used REAL);
        CREATE TABLE IF NOT EXISTS failures (at REAL, ip TEXT);
    """)
    return db


def revoke_all() -> int:
    """Every access and refresh token, code and waiting approval: gone. Returns how many tokens."""
    with _lock:
        db = _db()
        try:
            n = db.execute("SELECT COUNT(*) FROM tokens").fetchone()[0]
            db.execute("DELETE FROM tokens")
            db.execute("DELETE FROM codes")
            db.execute("DELETE FROM pending")
            return n
        finally:
            db.close()


def clear_failures():
    db = _db()
    try:
        db.execute("DELETE FROM failures")
    finally:
        db.close()


def status() -> dict:
    db = _db()
    try:
        now = time.time()
        return {"clients": db.execute("SELECT COUNT(*) FROM clients").fetchone()[0],
                "access_tokens": db.execute("SELECT COUNT(*) FROM tokens WHERE kind = 'access' AND expires > ?", (now,)).fetchone()[0],
                "refresh_tokens": db.execute("SELECT COUNT(*) FROM tokens WHERE kind = 'refresh' AND expires > ?", (now,)).fetchone()[0],
                "wrong_passphrases_last_hour": db.execute("SELECT COUNT(*) FROM failures WHERE at > ?", (now - 3600,)).fetchone()[0],
                "last_used": db.execute("SELECT MAX(last_used) FROM tokens").fetchone()[0]}
    finally:
        db.close()


# --- passphrase lockout -------------------------------------------------------------------------

def locked(ip: str) -> float:
    """Seconds until [ip] may try a passphrase again; 0 if it may now."""
    now = time.time()
    db = _db()
    try:
        db.execute("DELETE FROM failures WHERE at < ?", (now - max(PASS_WINDOW_ALL, PASS_WINDOW_IP),))
        mine = [r[0] for r in db.execute("SELECT at FROM failures WHERE ip = ? AND at > ? ORDER BY at DESC", (ip, now - PASS_WINDOW_IP))]
        every = [r[0] for r in db.execute("SELECT at FROM failures WHERE at > ? ORDER BY at DESC", (now - PASS_WINDOW_ALL,))]
    finally:
        db.close()
    wait = 0.0
    if len(mine) >= PASS_FAILS_PER_IP:
        wait = max(wait, mine[PASS_FAILS_PER_IP - 1] + PASS_WINDOW_IP - now)
    if len(every) >= PASS_FAILS_ALL:
        wait = max(wait, every[PASS_FAILS_ALL - 1] + PASS_WINDOW_ALL - now)
    return max(0.0, wait)


def failed(ip: str):
    db = _db()
    try:
        db.execute("INSERT INTO failures VALUES (?, ?)", (time.time(), ip))
    finally:
        db.close()


def tries_left(ip: str) -> int:
    now = time.time()
    db = _db()
    try:
        mine = db.execute("SELECT COUNT(*) FROM failures WHERE ip = ? AND at > ?", (ip, now - PASS_WINDOW_IP)).fetchone()[0]
        every = db.execute("SELECT COUNT(*) FROM failures WHERE at > ?", (now - PASS_WINDOW_ALL,)).fetchone()[0]
    finally:
        db.close()
    return max(0, min(PASS_FAILS_PER_IP - mine, PASS_FAILS_ALL - every))


# --- clients ------------------------------------------------------------------------------------

def redirect_allowed(uri: str) -> bool:
    """Meta's callbacks, a host named in BOSWELL_CONNECTOR_REDIRECT_HOSTS (https), or this computer."""
    try:
        u = urlparse(str(uri))
    except Exception:
        return False
    if u.fragment or not u.hostname:
        return False
    if str(uri) in MUSE_REDIRECTS:
        return True
    host = u.hostname.lower()
    if u.scheme == "https" and host in REDIRECT_HOSTS:
        return True
    return u.scheme in ("http", "https") and host in LOOPBACK


class Client(OAuthClientInformationFull):
    """A client whose requested scopes don't matter: every token reads, and nothing writes."""

    def validate_scope(self, requested_scope: str | None) -> list[str] | None:
        asked = [s for s in (requested_scope or "").split() if SCOPE_TOKEN.fullmatch(s)][:10]
        return sorted(set(asked) | {SCOPE})


MUSE = Client(client_id="muse", client_name="Meta Muse", redirect_uris=[AnyUrl(u) for u in MUSE_REDIRECTS],
              token_endpoint_auth_method="none", grant_types=["authorization_code", "refresh_token"],
              response_types=["code"], scope=SCOPE)


class Provider:
    """The SDK's OAuthAuthorizationServerProvider, for one owner."""

    def __init__(self, audit=None):
        self.audit = audit or (lambda **kw: None)
        self._cimd: dict[str, tuple[float, Client]] = {}

    # clients
    async def get_client(self, client_id: str) -> Client | None:
        if client_id == MUSE.client_id:
            return MUSE
        if client_id.startswith("https://"):
            return await self._metadata_document(client_id)
        db = _db()
        try:
            row = db.execute("SELECT info FROM clients WHERE client_id = ?", (client_id,)).fetchone()
        finally:
            db.close()
        return Client.model_validate_json(row[0]) if row else None

    async def _metadata_document(self, url: str) -> Client | None:
        """A client id that is a URL: the client's metadata, read from it (only from Meta's hosts)."""
        u = urlparse(url)
        if u.scheme != "https" or (u.hostname or "").lower() not in CIMD_HOSTS or u.port not in (None, 443):
            return None
        hit = self._cimd.get(url)
        if hit and hit[0] > time.time():
            return hit[1]
        import httpx
        try:
            async with httpx.AsyncClient(timeout=5, follow_redirects=False) as http:
                r = await http.get(url, headers={"Accept": "application/json"})
            if r.status_code != 200 or len(r.content) > 64_000:
                return None
            doc = r.json()
            if doc.get("client_id") != url:
                return None
            doc["token_endpoint_auth_method"] = "none"
            c = Client.model_validate(doc)
            if not c.redirect_uris or not all(redirect_allowed(str(x)) for x in c.redirect_uris):
                return None
        except Exception:
            return None
        self._cimd[url] = (time.time() + 3600, c)
        return c

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        bad = [str(u) for u in client_info.redirect_uris or [] if not redirect_allowed(str(u))]
        if bad or not client_info.redirect_uris:
            raise RegistrationError("invalid_redirect_uri", f"this server only sends people back to Meta's callbacks or this computer, not {bad[:1]}")
        info = client_info.model_copy(update={"scope": SCOPE, "client_name": (client_info.client_name or "")[:80] or None})
        with _lock:
            db = _db()
            try:
                db.execute("INSERT INTO clients VALUES (?, ?, ?, NULL)", (info.client_id, info.model_dump_json(), time.time()))
                # A cap, so nobody can fill the disk with registrations: the oldest unused go first.
                db.execute("""DELETE FROM clients WHERE client_id IN (SELECT client_id FROM clients
                    ORDER BY last_used IS NOT NULL, COALESCE(last_used, created) DESC LIMIT -1 OFFSET ?)""", (MAX_CLIENTS,))
            finally:
                db.close()
        self.audit(event="client_registered", client=info.client_id, name=info.client_name,
                   redirects=[str(u) for u in info.redirect_uris])

    # authorization: the owner approves on /approve
    async def authorize(self, client: Client, params: AuthorizationParams) -> str:
        if not redirect_allowed(str(params.redirect_uri)):
            raise AuthorizeError("invalid_request", "redirect_uri not allowed")
        if params.resource and params.resource.rstrip("/") not in (resource_url(), PUBLIC_URL):
            raise AuthorizeError("invalid_target", "this server is " + resource_url())
        rid = secrets.token_urlsafe(24)
        db = _db()
        try:
            db.execute("DELETE FROM pending WHERE expires < ?", (time.time(),))
            if db.execute("SELECT COUNT(*) FROM pending").fetchone()[0] > 200:
                raise AuthorizeError("temporarily_unavailable", "too many approvals waiting")
            db.execute("INSERT INTO pending VALUES (?, ?, ?, ?)",
                       (rid, client.client_id, params.model_dump_json(), time.time() + PENDING_SECONDS))
        finally:
            db.close()
        return f"{PUBLIC_URL}/approve?request={rid}"

    def pending(self, rid: str) -> tuple[str, AuthorizationParams] | None:
        if not isinstance(rid, str) or not re.fullmatch(r"[A-Za-z0-9_-]{20,64}", rid):
            return None
        db = _db()
        try:
            row = db.execute("SELECT client_id, params FROM pending WHERE id = ? AND expires > ?", (rid, time.time())).fetchone()
        finally:
            db.close()
        return (row[0], AuthorizationParams.model_validate_json(row[1])) if row else None

    def finish(self, rid: str, approved: bool) -> str | None:
        """The approval page's answer: the URL to send the owner back to (with a code, or with
        access_denied), once; None if the request is gone."""
        db = _db()
        try:
            row = db.execute("DELETE FROM pending WHERE id = ? AND expires > ? RETURNING client_id, params", (rid, time.time())).fetchone()
            if not row:
                return None
            client_id, params = row[0], AuthorizationParams.model_validate_json(row[1])
            if not approved:
                return construct_redirect_uri(str(params.redirect_uri), error="access_denied", state=params.state)
            code = secrets.token_urlsafe(32)
            ac = AuthorizationCode(code="", scopes=params.scopes or [SCOPE], expires_at=time.time() + CODE_SECONDS,
                                   client_id=client_id, code_challenge=params.code_challenge, redirect_uri=params.redirect_uri,
                                   redirect_uri_provided_explicitly=params.redirect_uri_provided_explicitly,
                                   resource=params.resource, subject="owner")
            db.execute("DELETE FROM codes WHERE expires < ?", (time.time(),))
            db.execute("INSERT INTO codes VALUES (?, ?, ?, ?)", (_hash(code), client_id, ac.model_dump_json(), ac.expires_at))
        finally:
            db.close()
        return construct_redirect_uri(str(params.redirect_uri), code=code, state=params.state)

    async def load_authorization_code(self, client: Client, authorization_code: str) -> AuthorizationCode | None:
        db = _db()
        try:
            row = db.execute("SELECT info FROM codes WHERE hash = ? AND client_id = ? AND expires > ?",
                             (_hash(authorization_code), client.client_id, time.time())).fetchone()
        finally:
            db.close()
        return AuthorizationCode.model_validate_json(row[0]).model_copy(update={"code": authorization_code}) if row else None

    async def exchange_authorization_code(self, client: Client, authorization_code: AuthorizationCode) -> OAuthToken:
        db = _db()
        try:
            gone = db.execute("DELETE FROM codes WHERE hash = ? RETURNING hash", (_hash(authorization_code.code),)).fetchone()
        finally:
            db.close()
        if not gone:        # used already (two exchanges at once): only one gets tokens
            raise TokenError("invalid_grant", "authorization code already used")
        self.audit(event="tokens_issued", client=client.client_id, grant="authorization_code")
        return self._issue(client.client_id, authorization_code.scopes, secrets.token_hex(8))

    def _issue(self, client_id: str, scopes: list[str], family: str) -> OAuthToken:
        access, refresh = "bsa_" + secrets.token_urlsafe(32), "bsr_" + secrets.token_urlsafe(40)
        now = time.time()
        db = _db()
        try:
            db.execute("DELETE FROM tokens WHERE expires < ?", (now,))
            db.execute("INSERT INTO tokens VALUES (?, 'access', ?, ?, ?, ?, ?, NULL)", (_hash(access), client_id, " ".join(scopes), now + ACCESS_SECONDS, family, now))
            db.execute("INSERT INTO tokens VALUES (?, 'refresh', ?, ?, ?, ?, ?, NULL)", (_hash(refresh), client_id, " ".join(scopes), now + REFRESH_SECONDS, family, now))
            db.execute("UPDATE clients SET last_used = ? WHERE client_id = ?", (now, client_id))
        finally:
            db.close()
        return OAuthToken(access_token=access, expires_in=ACCESS_SECONDS, scope=" ".join(scopes), refresh_token=refresh)

    async def load_refresh_token(self, client: Client, refresh_token: str) -> RefreshToken | None:
        db = _db()
        try:
            row = db.execute("SELECT scopes, expires FROM tokens WHERE hash = ? AND kind = 'refresh' AND client_id = ? AND expires > ?",
                             (_hash(refresh_token), client.client_id, time.time())).fetchone()
        finally:
            db.close()
        return RefreshToken(token=refresh_token, client_id=client.client_id, scopes=row[0].split(), expires_at=int(row[1]),
                            subject="owner") if row else None

    async def exchange_refresh_token(self, client: Client, refresh_token: RefreshToken, scopes: list[str]) -> OAuthToken:
        db = _db()
        try:
            row = db.execute("DELETE FROM tokens WHERE hash = ? AND kind = 'refresh' RETURNING family", (_hash(refresh_token.token),)).fetchone()
        finally:
            db.close()
        if not row:
            raise TokenError("invalid_grant", "refresh token already used")
        keep = [s for s in (scopes or refresh_token.scopes) if s in refresh_token.scopes] or refresh_token.scopes
        if SCOPE not in keep:
            keep.append(SCOPE)
        self.audit(event="tokens_issued", client=client.client_id, grant="refresh_token")
        return self._issue(client.client_id, keep, row[0])

    async def load_access_token(self, token: str) -> AccessToken | None:
        if not token or len(token) > 200:
            return None
        if token.startswith("bsw_") and check_bearer(token):
            return AccessToken(token=token, client_id=STATIC_CLIENT, scopes=[SCOPE], subject="owner")
        now = time.time()
        db = _db()
        try:
            row = db.execute("SELECT client_id, scopes, expires, last_used FROM tokens WHERE hash = ? AND kind = 'access' AND expires > ?",
                             (_hash(token), now)).fetchone()
            if row and (row[3] or 0) < now - 60:
                db.execute("UPDATE tokens SET last_used = ? WHERE hash = ?", (now, _hash(token)))
        finally:
            db.close()
        if not row:
            return None
        return AccessToken(token=token, client_id=row[0], scopes=row[1].split(), expires_at=int(row[2]), subject="owner",
                           resource=resource_url())

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        db = _db()
        try:
            row = db.execute("SELECT family FROM tokens WHERE hash = ?", (_hash(token.token),)).fetchone()
            if row:
                db.execute("DELETE FROM tokens WHERE family = ?", (row[0],))
        finally:
            db.close()

    async def exchange_identity_assertion(self, client, params) -> OAuthToken:
        raise TokenError("unsupported_grant_type", "not supported")
