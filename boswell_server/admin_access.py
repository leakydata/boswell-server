"""Fail-closed access checks for the private operator console."""
import ipaddress
import os

from starlette.requests import Request


def _csv(name: str) -> list[str]:
    return [part.strip() for part in os.environ.get(name, "").split(",") if part.strip()]


def _ip(value: str | None):
    try:
        return ipaddress.ip_address(value or "")
    except ValueError:
        return None


def remote_request_allowed(request: Request) -> bool:
    peer = _ip(request.client.host if request.client else None)
    if peer is None:
        return False

    users = set(_csv("BOSWELL_ADMIN_TAILSCALE_USERS"))
    identity_present = any(name in request.headers for name in (
        "tailscale-user-login", "tailscale-user-name", "tailscale-user-profile-pic",
    ))
    if identity_present:
        logins = request.headers.getlist("tailscale-user-login")
        return peer.is_loopback and bool(users) and len(logins) == 1 and logins[0].strip() in users

    try:
        trusted_proxies = {_ip(value) for value in _csv("BOSWELL_TRUSTED_PROXY_IPS")}
        trusted_proxies.discard(None)
        if peer not in trusted_proxies:
            return False

        forwarded_values = request.headers.getlist("x-forwarded-for")
        protocol_values = request.headers.getlist("x-forwarded-proto")
        if len(forwarded_values) != 1 or len(protocol_values) != 1:
            return False
        if protocol_values[0].lower() != "https" or "," in forwarded_values[0]:
            return False
        client = _ip(forwarded_values[0].strip())
        if client is None:
            return False
        networks = [ipaddress.ip_network(value, strict=False) for value in _csv("BOSWELL_ADMIN_LAN_CIDRS")]
        return bool(networks) and any(client in network for network in networks)
    except ValueError:
        return False
