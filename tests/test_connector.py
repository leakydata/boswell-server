"""The connector: its index (grouping and naming as the phone does), its tools, OAuth from end to end,
and the gate (lockout, rate limits, nothing else served). All on a synthetic backup in a temporary DATA."""
import base64
import hashlib
import json
import os
import sqlite3
import time
import zipfile
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

import numpy as np
import pytest

NY = ZoneInfo("America/New_York")
T = datetime(2026, 10, 7, 12, 0, tzinfo=NY).timestamp()    # noon on the day of the first two conversations
PUBLIC = "https://home.example-tailnet.ts.net:8443"
os.environ["BOSWELL_CONNECTOR_URL"] = PUBLIC   # before the connector is imported: it reads it once
DIM = 192


def vec(seed: int) -> list[float]:
    return np.random.default_rng(seed).standard_normal(DIM).astype(np.float32).tolist()


def near(v: list[float], seed: int) -> list[float]:
    """A voiceprint very like [v] (the same voice in the next clip)."""
    return (np.asarray(v) + 0.05 * np.random.default_rng(seed).standard_normal(DIM)).astype(np.float32).tolist()


def sidecar(start: float, seconds: float = 10.0) -> dict:
    return {"started": start, "ended": start + seconds, "seconds": seconds, "source": "omi", "first_ms": None, "last_ms": None,
            "boot_id": 1, "device_id": "x", "time_known": True, "sample_rate": 16000, "frames": 500}


def spk(person_id=None, decision="none", seconds=4.0, name=None):
    return {"name": name, "score": 0.5, "decision": decision, "margin": None, "candidates": [], "person_id": person_id, "seconds": seconds}


def transcript(clip: str, segments: list, speakers: dict, embeddings: dict) -> dict:
    return {"clip": clip, "created": T, "segments": [{"start": a, "end": b, "speaker": s, "text": t} for a, b, s, t in segments],
            "speakers": speakers, "embeddings": embeddings, "engine": "parakeet (home)", "process_ms": 1, "sounds": [], "verdict": "keep"}


ALICE = vec(1)


def files(edit: str | None = None) -> dict[str, bytes]:
    """A phone's backup, as path -> bytes.

    Conversation 1 (T): clips a and b, 30 s apart. In a, the owner (person 1) and a voice recorded as
    person 3, since merged into Alice (2). In b, a voice nobody filed that sounds like a's Alice (so it's
    Alice too), a stranger (Unknown voice 1), and Boswell answering.
    Then a clip without speech 30 s after b (it doesn't join anything), and a clip without a transcript.
    Conversation 2 (b's end + 61 s): a voice filed as unnamed person 4, and a TV (person 5).
    Conversation 3 (the next day): the owner alone."""
    a, b = T, T + 40
    c = b + 10 + 61
    clips = {
        "omi_a": (sidecar(a), transcript("omi_a.wav", [(0, 3, "SPEAKER_00", "Are we still on for lunch with Ava"),
                                                        (3.5, 6, "SPEAKER_01", "Yes the tacos place at noon")],
                                         {"SPEAKER_00": spk(1, "matched", name="Sam Rivera"), "SPEAKER_01": spk(3, "matched")},
                                         {"SPEAKER_00": vec(9), "SPEAKER_01": ALICE})),
        "omi_b": (sidecar(b), transcript("omi_b.wav", [(0, 2, "SPEAKER_00", "I will bring the running shoes"),
                                                        (2.5, 4, "SPEAKER_01", "Who is that"),
                                                        (5, 7, "BOSWELL", "Lunch is at noon tomorrow")],
                                         {"SPEAKER_00": spk(), "SPEAKER_01": spk(), "BOSWELL": spk(decision="boswell", name="Boswell")},
                                         {"SPEAKER_00": near(ALICE, 2), "SPEAKER_01": vec(7)})),
        "omi_quiet": (sidecar(b + 40), transcript("omi_quiet.wav", [], {}, {})),
        "omi_untranscribed": (sidecar(b + 45), None),
        "omi_c": (sidecar(c), transcript("omi_c.wav", [(0, 3, "SPEAKER_00", "The weather is nice"), (4, 6, "SPEAKER_01", "Breaking news tonight")],
                                         {"SPEAKER_00": spk(None), "SPEAKER_01": spk(5, "matched")},
                                         {"SPEAKER_00": vec(4), "SPEAKER_01": vec(5)})),
        "omi_d": (sidecar(T + 86400), transcript("omi_d.wav", [(0, 2, "SPEAKER_00", "Note to self call the dentist")],
                                                 {"SPEAKER_00": spk(1, "matched")}, {"SPEAKER_00": vec(9)})),
    }
    if edit:
        side, t = clips[edit]
        t["segments"][0]["text"] = "Edited words about pancakes"
    out = {"boswell-backup.json": json.dumps({"format": 1, "app": "test"}).encode(),
           "settings.json": json.dumps({"owner_person": {"t": "l", "v": 1}, "voice_model": {"t": "s", "v": "redimnet2-b6-vb2vox2-lm"}}).encode()}
    for stem, (side, t) in clips.items():
        out[f"files/clips/{stem}.json"] = json.dumps(side).encode()
        if t is not None:
            out[f"files/transcripts/{stem}.json"] = json.dumps(t).encode()
    out |= databases(c)
    return out


def _db_bytes(tmp: Path, script: str, rows: list[tuple[str, list]]) -> bytes:
    if tmp.exists():
        tmp.unlink()
    db = sqlite3.connect(tmp)
    db.executescript(script)
    for sql, values in rows:
        db.executemany(sql, values)
    db.commit()
    db.close()
    return tmp.read_bytes()


def databases(c: float) -> dict[str, bytes]:
    import tempfile
    d = Path(tempfile.mkdtemp())
    speakers = _db_bytes(d / "s.db", """
        CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT UNIQUE, kind TEXT, created REAL, contact TEXT, may_text TEXT);
        CREATE TABLE voiceprints (id INTEGER PRIMARY KEY, person_id INTEGER, vec BLOB, dim INTEGER, seconds REAL, clip TEXT, speaker TEXT,
            origin TEXT, redundant INTEGER DEFAULT 0, impure INTEGER DEFAULT 0, created REAL, source_cluster INTEGER);
        CREATE TABLE merges (from_id INTEGER PRIMARY KEY, into_id INTEGER NOT NULL);
        CREATE TABLE assigned (clip TEXT, speaker TEXT, person_id INTEGER, PRIMARY KEY (clip, speaker));""",
        [("INSERT INTO people (id, name, kind) VALUES (?, ?, ?)", [(1, "Sam Rivera", None), (2, "Alice Park", None), (3, None, None),
                                                                     (4, None, None), (5, None, "media")]),
         ("INSERT INTO merges VALUES (?, ?)", [(3, 2)]),
         ("INSERT INTO voiceprints (person_id, vec, dim, clip, speaker, origin) VALUES (?, ?, ?, ?, ?, ?)",
          [(4, b"\0" * 4, 1, "omi_c.wav", "SPEAKER_00", "auto")])])
    assistant = _db_bytes(d / "a.db", """
        CREATE TABLE conv_notes (id INTEGER PRIMARY KEY, clips INTEGER, title TEXT, summary TEXT, made REAL);
        CREATE TABLE exchanges (id INTEGER PRIMARY KEY, at REAL, source TEXT, question TEXT, answer TEXT, cost REAL, error INTEGER,
            asked_from REAL, asked_to REAL);""",
        [("INSERT INTO conv_notes VALUES (?, ?, ?, ?, ?)", [(int(T * 1000), 2, "Lunch plans with Alice", "Tacos at noon; shoes.", T)]),
         ("INSERT INTO exchanges (at, source, question, answer, error) VALUES (?, ?, ?, ?, ?)",
          [(T + 50, "voice", "When is lunch", "Noon tomorrow", 0)])])
    life = _db_bytes(d / "l.db", """
        CREATE TABLE facts (id INTEGER PRIMARY KEY, person TEXT NOT NULL, fact TEXT NOT NULL, at REAL NOT NULL);
        CREATE TABLE logs (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, note TEXT, amount REAL, at REAL NOT NULL);""",
        [("INSERT INTO facts (person, fact, at) VALUES (?, ?, ?)", [("Alice", "Alice's daughter is Ava", T), ("Bob", "Bob likes chess", T)]),
         ("INSERT INTO logs (kind, note, amount, at) VALUES (?, ?, ?, ?)", [("gas", None, 42.0, T)])])
    todo = _db_bytes(d / "t.db", """CREATE TABLE todos (id INTEGER PRIMARY KEY, text TEXT NOT NULL, category TEXT NOT NULL DEFAULT 'Inbox',
            due REAL, done INTEGER NOT NULL DEFAULT 0, created REAL, done_at REAL, source TEXT);""",
        [("INSERT INTO todos (text, category, due, done, created, done_at, source) VALUES (?, ?, ?, ?, ?, ?, ?)",
          [("Call the dentist", "Health", T + 86400, 0, T, None, "voice"), ("Buy shoes", "Shopping", None, 1, T, T + 10, "typed")])])
    return {"databases/speakers.db": speakers, "databases/assistant.db": assistant, "databases/life.db": life, "databases/todo.db": todo}


def write_manifest(d: Path, content: dict[str, bytes], name: str, created: float):
    store = d / "files"
    store.mkdir(parents=True, exist_ok=True)
    entries = []
    for path, data in content.items():
        sha = hashlib.sha256(data).hexdigest()
        (store / sha).write_bytes(data)
        entries.append({"path": path, "sha256": sha, "size": len(data), "crc": 0})
    (d / name).write_text(json.dumps({"format": 1, "created": created, "bytes": 1, "entries": entries}))


def write_zip(path: Path, content: dict[str, bytes]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for p, data in content.items():
            z.writestr(p, data)


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("BOSWELL_SERVER_DATA", str(tmp_path))
    monkeypatch.setenv("BOSWELL_TZ", "America/New_York")
    d = tmp_path / "backups" / "Pixel"
    write_manifest(d, files(), "boswell-backup-2026-10-08-100000.json", T + 2 * 86400)
    return tmp_path


def built(data: Path):
    from boswell_server.connector import queries, source
    from boswell_server.connector.index import build
    f, created = source.newest(data / "backups")
    with source.Backup(f, created) as b:
        stats = build(b, data / "index.db", cache=data / "cache")
    return stats, queries.connect(data / "index.db")


# --- the index ----------------------------------------------------------------------------------

def test_conversations_are_grouped_as_the_phone_groups_them(data):
    stats, db = built(data)
    convs = db.execute("SELECT id, clips, day FROM conversations ORDER BY started").fetchall()
    assert [tuple(c) for c in convs] == [(int(T * 1000), 2, "2026-10-07"), (int((T + 111) * 1000), 1, "2026-10-07"),
                                         (int((T + 86400) * 1000), 1, "2026-10-08")]
    assert stats["clips"] == 6 and stats["conversations"] == 3 and stats["clips_read"] == 6
    # The quiet clip and the one without a transcript are in no conversation.
    assert db.execute("SELECT COUNT(*) FROM clips WHERE conversation IS NULL").fetchone()[0] == 2


def test_speakers_are_named_through_merges_voiceprints_and_voices(data):
    _, db = built(data)
    said = {r["text"]: r["speaker"] for r in db.execute("SELECT text, speaker FROM lines")}
    assert said["Are we still on for lunch with Ava"] == "Sam Rivera"
    assert said["Yes the tacos place at noon"] == "Alice Park"              # recorded as 3, merged into 2
    assert said["I will bring the running shoes"] == "Alice Park"          # nobody filed, but sounds like a's Alice
    assert said["Who is that"] == "Unknown voice 1"
    assert said["Lunch is at noon tomorrow"] == "Boswell"
    assert said["The weather is nice"] == "Unknown voice #4"               # filed under an unnamed person
    assert said["Breaking news tonight"] == "TV / media"
    first = db.execute("SELECT names, speakers, title FROM conversations ORDER BY started").fetchone()
    assert first["names"].split("|")[0] in ("Sam Rivera", "Alice Park") and "Boswell" not in first["names"]
    assert first["title"] == "Lunch plans with Alice"
    alice = db.execute("SELECT * FROM people WHERE id = 2").fetchone()
    assert alice["conversations"] == 1 and alice["seconds"] == 8.0
    assert db.execute("SELECT owner FROM people WHERE id = 1").fetchone()[0] == 1


def test_a_new_backup_reads_only_what_changed(data):
    from boswell_server.connector import source
    from boswell_server.connector.index import build
    built(data)
    d = data / "backups" / "Pixel"
    write_manifest(d, files(edit="omi_d"), "boswell-backup-2026-10-09-100000.json", T + 3 * 86400)
    f, created = source.newest(data / "backups")
    assert f.name == "boswell-backup-2026-10-09-100000.json"
    with source.Backup(f, created) as b:
        stats = build(b, data / "index.db", previous=data / "index.db", cache=data / "cache")
    assert stats["clips_read"] == 1 and stats["clips_carried"] == 5
    from boswell_server.connector import queries
    db = queries.connect(data / "index.db")
    assert queries.search_conversations(db, "pancakes")["matching_lines_total"] == 1
    assert queries.search_conversations(db, "dentist")["matching_lines_total"] == 0


def test_an_older_zip_backup_reads_the_same(data, tmp_path):
    from boswell_server.connector import source
    from boswell_server.connector.index import build
    z = tmp_path / "z" / "boswell-backup-2026-10-01-100000.zip"
    write_zip(z, files())
    with source.Backup(z, T) as b:
        stats = build(b, tmp_path / "zip-index.db", cache=tmp_path / "zc")
    assert (stats["conversations"], stats["lines"], stats["named_people"]) == (3, 8, 2)


def test_the_backup_is_never_changed(data):
    d = data / "backups" / "Pixel"
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in d.rglob("*") if p.is_file()}
    built(data)
    after = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in d.rglob("*") if p.is_file()}
    assert before == after


# --- the tools ----------------------------------------------------------------------------------

def test_each_tool_answers(data):
    from boswell_server.connector import queries as q
    _, db = built(data)
    day = q.get_day(db, "2026-10-07")
    assert day["conversations_total"] == 2 and day["conversations"][0]["start"] == "12:00"
    assert day["conversations"][0]["title"] == "Lunch plans with Alice" and day["timezone"] == "America/New_York"
    cid = day["conversations"][0]["conversation_id"]

    conv = q.get_conversation(db, cid)
    assert conv["total_lines"] == 5 and conv["transcript"][0] == "12:00:00 Sam Rivera: Are we still on for lunch with Ava"
    assert conv["transcript"][-1].endswith("Boswell: Lunch is at noon tomorrow") and "next_offset" not in conv
    page = q.get_conversation(db, cid, offset=1, limit=2)
    assert len(page["transcript"]) == 2 and page["next_offset"] == 3
    with pytest.raises(q.Refused):
        q.get_conversation(db, 123)

    hits = q.search_conversations(db, "tacos")
    assert hits["matching_lines_total"] == 1 and hits["lines"][0]["speaker"] == "Alice Park" and hits["lines"][0]["conversation_id"] == cid
    assert hits["lines"][0]["line_index"] == 1
    assert q.search_conversations(db, "run")["matching_lines_total"] == 1          # word beginnings ("running")
    assert q.search_conversations(db, '"tacos place"')["matching_lines_total"] == 1
    assert q.search_conversations(db, "lunch", person="Alice")["matching_lines_total"] == 2
    assert q.search_conversations(db, "lunch", start_date="2026-10-08")["matching_lines_total"] == 0
    assert q.search_conversations(db, "plans")["conversations_whose_title_or_summary_match"][0]["conversation_id"] == cid
    assert q.search_conversations(db, 'NEAR(") OR *')["matching_lines_total"] == 0   # nothing in a query is FTS syntax
    with pytest.raises(q.Refused):
        q.search_conversations(db, "  ")

    people = q.list_people(db)["people"]
    assert [p["name"] for p in people] == ["Sam Rivera", "Alice Park"] and people[0]["is_owner"]
    assert {v["name"] for v in q.list_people(db, include_unnamed=True)["unnamed_voices"]} == {"Unknown voice #4", "TV / media"}

    alice = q.get_person(db, "alice")
    assert alice["person"]["id"] == 2 and alice["life_facts"][0]["fact"] == "Alice's daughter is Ava"
    assert alice["recent_conversations"][0]["conversation_id"] == cid
    assert q.get_person(db, "3")["person"]["name"] == "Alice Park"                  # a merged id
    assert q.get_person(db, "me")["person"]["name"] == "Sam Rivera"
    with pytest.raises(q.Refused):
        q.get_person(db, "Zed")

    # The query caps its window at 31 days. Anchor it to the synthetic October backup.
    from unittest.mock import patch
    with patch.object(q.time, 'time', return_value=T + 2 * 86400):
        assert len(q.recent_conversations(db, days=31)["conversations"]) == 3
    todos = q.list_todos(db)["todos"]
    assert [t["text"] for t in todos] == ["Call the dentist"] and len(q.list_todos(db, True)["todos"]) == 2
    s = q.stats(db, "2026-10-07", "2026-10-08")
    assert s["conversations"] == 3 and {p["name"] for p in s["talk_time_by_person"]} == {"Sam Rivera", "Alice Park"}
    assert [d["date"] for d in s["by_day"]] == ["2026-10-07", "2026-10-08"]
    assert len(q.list_memories(db)["life_facts"]) == 2 and q.list_memories(db, person="Bob")["life_facts"][0]["fact"] == "Bob likes chess"
    assert q.assistant_history(db, "2026-10-01", "2026-10-09")["exchanges"][0]["answer"] == "Noon tomorrow"
    with pytest.raises(q.Refused):
        q.get_day(db, "last tuesday")


# --- OAuth, from end to end ----------------------------------------------------------------------

@pytest.fixture
def server(data):
    from fastapi.testclient import TestClient
    from boswell_server.connector import app
    gate = app.create_app()
    app.library.refresh(wait=True)
    with TestClient(gate, base_url=PUBLIC, follow_redirects=False) as c:
        yield c


def pkce():
    verifier = base64.urlsafe_b64encode(b"v" * 40).rstrip(b"=").decode()
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


def mcp_call(c, token, tool, args) -> tuple[int, dict | None]:
    h = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    r = c.post("/mcp", headers=h, json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                        "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}})
    if r.status_code != 200:
        return r.status_code, None
    h["Mcp-Session-Id"] = r.headers["mcp-session-id"]
    h["MCP-Protocol-Version"] = "2025-06-18"
    c.post("/mcp", headers=h, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    r = c.post("/mcp", headers=h, json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": tool, "arguments": args}})
    return r.status_code, r.json()


def approve(c, client_id: str, redirect: str, passphrase: str, ip_headers=None) -> str:
    verifier, challenge = pkce()
    r = c.get("/authorize", params={"response_type": "code", "client_id": client_id, "redirect_uri": redirect, "state": "st8",
                                    "code_challenge": challenge, "code_challenge_method": "S256", "scope": "openid offline_access"})
    assert r.status_code == 302, r.text
    loc = urlparse(r.headers["location"])
    assert f"{loc.scheme}://{loc.netloc}" == PUBLIC and loc.path == "/approve"
    rid = parse_qs(loc.query)["request"][0]
    page = c.get("/approve", params={"request": rid})
    assert page.status_code == 200 and "passphrase" in page.text and "Content-Security-Policy" in page.headers
    r = c.post("/approve", data={"request": rid, "passphrase": passphrase, "action": "approve"}, headers=ip_headers or {})
    return r, verifier


def test_oauth_from_metadata_to_a_tool_call(server):
    from boswell_server.connector import oauth
    c = server
    r = c.get("/mcp")
    assert r.status_code == 401 and "/.well-known/oauth-protected-resource/mcp" in r.headers["www-authenticate"]
    pr = c.get("/.well-known/oauth-protected-resource/mcp").json()
    assert pr["resource"] == PUBLIC + "/mcp" and pr["authorization_servers"] == [PUBLIC]
    assert c.get("/.well-known/oauth-protected-resource").json() == pr
    meta = c.get("/.well-known/oauth-authorization-server").json()
    assert meta["issuer"] == PUBLIC and meta["authorization_endpoint"] == PUBLIC + "/authorize"
    assert meta["registration_endpoint"] == PUBLIC + "/register" and meta["code_challenge_methods_supported"] == ["S256"]
    assert "none" in meta["token_endpoint_auth_methods_supported"]

    # Registration: only Meta's callbacks or this computer.
    bad = c.post("/register", json={"redirect_uris": ["https://evil.example/cb"], "token_endpoint_auth_method": "none"})
    assert bad.status_code == 400
    reg = c.post("/register", json={"redirect_uris": ["http://127.0.0.1:9999/cb"], "token_endpoint_auth_method": "none",
                                    "grant_types": ["authorization_code", "refresh_token"], "response_types": ["code"], "client_name": "Test"})
    assert reg.status_code == 201, reg.text
    cid = reg.json()["client_id"]

    passphrase = oauth.load_secrets()["passphrase"]
    wrong, _ = approve(c, cid, "http://127.0.0.1:9999/cb", "not-it")
    assert wrong.status_code == 403 and "4 tries left" in wrong.text
    r, verifier = approve(c, cid, "http://127.0.0.1:9999/cb", passphrase.upper())   # case doesn't matter
    assert r.status_code == 303
    back = urlparse(r.headers["location"])
    q = parse_qs(back.query)
    assert back.netloc == "127.0.0.1:9999" and q["state"] == ["st8"]
    form = {"grant_type": "authorization_code", "code": q["code"][0], "redirect_uri": "http://127.0.0.1:9999/cb",
            "client_id": cid, "code_verifier": verifier}
    tok = c.post("/token", data=form)
    assert tok.status_code == 200, tok.text
    t = tok.json()
    assert t["expires_in"] == 3600 and t["refresh_token"] and "boswell.read" in t["scope"]
    assert c.post("/token", data=form).status_code == 400                           # a code works once
    assert t["access_token"] not in (Path(oauth.home()) / "auth.db").read_bytes().decode("latin-1")

    status, out = mcp_call(c, t["access_token"], "get_day", {"date": "2026-10-07"})
    assert status == 200 and not out["result"].get("isError")
    day = out["result"]["structuredContent"]
    assert day["conversations_total"] == 2
    assert mcp_call(c, None, "get_day", {"date": "2026-10-07"})[0] == 401
    assert mcp_call(c, "bsa_wrong", "get_day", {"date": "2026-10-07"})[0] == 401

    # Every tool, through MCP.
    cid1 = day["conversations"][0]["conversation_id"]
    for tool, args in [("search_conversations", {"query": "tacos"}), ("get_conversation", {"conversation_id": cid1}),
                       ("list_people", {}), ("get_person", {"name_or_id": "Alice"}), ("recent_conversations", {"days": 31}),
                       ("list_todos", {}), ("stats", {}), ("list_memories", {}), ("assistant_history", {})]:
        status, out = mcp_call(c, t["access_token"], tool, args)
        assert status == 200 and not out["result"].get("isError"), (tool, out)
    status, out = mcp_call(c, t["access_token"], "get_person", {"name_or_id": "Zed"})
    assert out["result"]["isError"] and "nobody named" in out["result"]["content"][0]["text"]
    log = (Path(oauth.home()) / "audit.jsonl").read_text()
    assert '"tool": "search_conversations"' in log and passphrase not in log and t["access_token"] not in log

    # Refresh: a new pair, and the old refresh token is spent.
    ref = {"grant_type": "refresh_token", "refresh_token": t["refresh_token"], "client_id": cid}
    t2 = c.post("/token", data=ref)
    assert t2.status_code == 200 and t2.json()["access_token"] != t["access_token"]
    assert c.post("/token", data=ref).status_code == 400
    assert mcp_call(c, t2.json()["access_token"], "list_todos", {})[0] == 200

    # The static token, and revoking everything.
    static = oauth.load_secrets()["bearer"]
    assert mcp_call(c, static, "list_todos", {})[0] == 200
    oauth.revoke_all()
    oauth.rotate_bearer()
    assert mcp_call(c, t2.json()["access_token"], "list_todos", {})[0] == 401
    assert mcp_call(c, static, "list_todos", {})[0] == 401


def test_hermes_cimd_client_is_accepted(server, monkeypatch):
    import asyncio
    import httpx
    from boswell_server.connector import oauth

    url = "https://hermesagent.com/oauth/client-metadata.json"
    doc = {"client_id": url, "client_name": "Hermes Agent", "redirect_uris": ["http://127.0.0.1:27890/callback"],
           "grant_types": ["authorization_code", "refresh_token"], "response_types": ["code"],
           "token_endpoint_auth_method": "none"}

    class Response:
        status_code = 200
        content = json.dumps(doc).encode()
        def json(self):
            return doc

    class Client:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def get(self, requested_url, **kwargs):
            assert requested_url == url
            return Response()

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    client = asyncio.run(oauth.Provider()._metadata_document(url))
    assert client is not None and client.client_id == url
    response = server.get("/authorize", params={"response_type": "code", "client_id": url,
                                                "redirect_uri": "http://127.0.0.1:27890/callback", "state": "test-state",
                                                "code_challenge": "A" * 43, "code_challenge_method": "S256",
                                                "resource": PUBLIC + "/mcp"})
    assert response.status_code == 302 and "/approve?request=" in response.headers["location"]


def test_muse_is_known_and_goes_back_only_to_meta(server):
    from boswell_server.connector import oauth
    c = server
    r, verifier = approve(c, "muse", "https://agent.meta.ai/api/hatch/oauth/callback", oauth.load_secrets()["passphrase"])
    assert r.status_code == 303 and r.headers["location"].startswith("https://agent.meta.ai/api/hatch/oauth/callback?code=")
    _, challenge = pkce()
    evil = c.get("/authorize", params={"response_type": "code", "client_id": "muse", "redirect_uri": "https://evil.example/cb",
                                       "code_challenge": challenge, "code_challenge_method": "S256"})
    assert evil.status_code == 400 and "location" not in evil.headers
    deny_rid = urlparse(c.get("/authorize", params={"response_type": "code", "client_id": "muse", "code_challenge": challenge,
                                                    "code_challenge_method": "S256", "state": "s",
                                                    "redirect_uri": "https://agent.meta.ai/api/hatch/oauth/callback"}).headers["location"]).query
    r = c.post("/approve", data={"request": parse_qs(deny_rid)["request"][0], "action": "deny"})
    assert r.status_code == 303 and "error=access_denied" in r.headers["location"]


# --- the gate -----------------------------------------------------------------------------------

def test_wrong_passphrases_lock_out(server):
    from boswell_server.connector import oauth
    c = server
    good = oauth.load_secrets()["passphrase"]
    for i in range(5):
        r, _ = approve(c, "muse", "https://agent.meta.ai/api/hatch/oauth/callback", "wrong")
        assert r.status_code == 403
    r, _ = approve(c, "muse", "https://agent.meta.ai/api/hatch/oauth/callback", good)
    assert r.status_code == 429 and "Too many" in r.text
    # Ten from anywhere locks everyone out.
    for i in range(5):
        oauth.failed(f"203.0.113.{i}")
    assert oauth.locked("198.51.100.1") > 3000
    oauth.rotate_passphrase()
    assert oauth.locked("198.51.100.1") == 0


def test_the_real_address_comes_from_funnel(data):
    from boswell_server.connector.app import Gate
    scope = {"client": ("127.0.0.1", 1234), "headers": [(b"x-forwarded-for", b"6.6.6.6, 203.0.113.9")]}
    assert Gate.client_ip(scope) == "203.0.113.9"                 # what Funnel appended, not what the client claimed
    assert Gate.client_ip({"client": ("100.64.0.2", 1), "headers": [(b"x-forwarded-for", b"1.2.3.4")]}) == "100.64.0.2"


def test_rate_limits_and_nothing_else_is_served(server):
    c = server
    for path in ("/", "/files/clips/omi_a.ogg", "/index.db", "/v1/backups", "/.well-known/openid-configuration", "/approve/../index.db"):
        assert c.get(path).status_code == 404, path
    assert c.post("/register", content=b"x" * 300_000, headers={"Content-Type": "application/json"}).status_code == 413
    codes = [c.get("/.well-known/oauth-authorization-server").status_code for _ in range(65)]
    assert codes[:59].count(200) == 59 and codes[-1] == 429
    for _ in range(31):
        mcp_call(c, "bsa_guess", "list_todos", {})
    assert mcp_call(c, "bsa_guess", "list_todos", {})[0] == 429


def test_the_connector_service_runs_connector_serve(monkeypatch):
    from boswell_server import service
    monkeypatch.setenv("BOSWELL_CONNECTOR_URL", "https://example.ts.net:8443")
    unit = service.unit_text(name=service.CONNECTOR, connector=True)
    assert "/.venv/bin/boswell-server connector serve" in unit and '"BOSWELL_CONNECTOR_URL=https://example.ts.net:8443"' in unit
    assert "--host" not in unit and "Restart=on-failure" in unit
