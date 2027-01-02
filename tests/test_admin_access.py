from starlette.requests import Request

from boswell_server.admin_access import remote_request_allowed


def request_from(peer, headers):
    encoded = [(key.lower().encode(), value.encode()) for key, value in headers.items()]
    return Request({
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "GET", "scheme": "https", "path": "/admin/api/status",
        "raw_path": b"/admin/api/status", "query_string": b"", "headers": encoded,
        "client": (peer, 50000), "server": ("example.test", 443),
    })


def test_tailscale_requires_loopback_peer_and_exact_user(monkeypatch):
    monkeypatch.setenv("BOSWELL_ADMIN_TAILSCALE_USERS", "operator@example.test")
    allowed = {"Tailscale-User-Login": "operator@example.test"}
    denied = {"Tailscale-User-Login": "other@example.test"}
    assert remote_request_allowed(request_from("127.0.0.1", allowed))
    assert not remote_request_allowed(request_from("127.0.0.1", denied))
    assert not remote_request_allowed(request_from("198.51.100.20", allowed))


def test_lan_requires_trusted_https_proxy_and_allowed_single_client_ip(monkeypatch):
    monkeypatch.setenv("BOSWELL_TRUSTED_PROXY_IPS", "192.0.2.10")
    monkeypatch.setenv("BOSWELL_ADMIN_LAN_CIDRS", "198.51.100.17/32")
    good = {"X-Forwarded-For": "198.51.100.17", "X-Forwarded-Proto": "https"}
    assert remote_request_allowed(request_from("192.0.2.10", good))
    assert not remote_request_allowed(request_from("192.0.2.11", good))
    assert not remote_request_allowed(request_from("192.0.2.10", {**good, "X-Forwarded-Proto": "http"}))
    assert not remote_request_allowed(request_from("192.0.2.10", {**good, "X-Forwarded-For": "198.51.100.17, 198.51.100.18"}))
    assert not remote_request_allowed(request_from("192.0.2.10", {**good, "X-Forwarded-For": "198.51.100.18"}))


def test_empty_allowlists_and_invalid_cidrs_fail_closed(monkeypatch):
    monkeypatch.delenv("BOSWELL_ADMIN_TAILSCALE_USERS", raising=False)
    monkeypatch.delenv("BOSWELL_ADMIN_LAN_CIDRS", raising=False)
    monkeypatch.setenv("BOSWELL_TRUSTED_PROXY_IPS", "192.0.2.10")
    headers = {"X-Forwarded-For": "198.51.100.17", "X-Forwarded-Proto": "https"}
    assert not remote_request_allowed(request_from("127.0.0.1", {"Tailscale-User-Login": "operator@example.test"}))
    assert not remote_request_allowed(request_from("192.0.2.10", headers))
    monkeypatch.setenv("BOSWELL_ADMIN_LAN_CIDRS", "not-a-cidr")
    assert not remote_request_allowed(request_from("192.0.2.10", headers))


def test_lan_rejects_duplicate_forwarded_client_headers(monkeypatch):
    monkeypatch.setenv("BOSWELL_TRUSTED_PROXY_IPS", "192.0.2.10")
    monkeypatch.setenv("BOSWELL_ADMIN_LAN_CIDRS", "198.51.100.17/32")
    request = Request({
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "GET", "scheme": "https", "path": "/admin/api/status",
        "raw_path": b"/admin/api/status", "query_string": b"",
        "headers": [
            (b"x-forwarded-for", b"198.51.100.17"),
            (b"x-forwarded-for", b"198.51.100.18"),
            (b"x-forwarded-proto", b"https"),
        ],
        "client": ("192.0.2.10", 50000), "server": ("example.test", 443),
    })
    assert not remote_request_allowed(request)
