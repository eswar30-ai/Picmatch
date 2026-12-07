"""Signing in to the dashboard: one password, DASHBOARD_PASSWORD in .env.

A correct password gets a session cookie: its expiry time, signed with HMAC.
Nothing is stored per session; the signature is checked on each request. The
signing key comes from a random secret kept in var/ (made on first use) and
the password itself, so a restart keeps people signed in, and changing the
password signs everyone out.

The cookie is HttpOnly (the page's scripts cannot read it) and SameSite=Strict
(another site cannot send it); Secure when the dashboard is served over HTTPS.
Wrong passwords are limited per address (`attempts`). With no
DASHBOARD_PASSWORD set, nobody can sign in, and the dashboard's data is
reachable only with an API key, as before.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sys
import threading
import time

from fastapi import Request

from idf import access, settings

COOKIE = "idf_dashboard"
#: Failed sign-ins allowed per address per minute.
MAX_FAILURES = 5
attempts = access.Window(lambda: MAX_FAILURES, 60)
_secret_lock = threading.Lock()


def hours() -> int:
    return max(1, settings.number("DASHBOARD_SESSION_HOURS", 12))


def password() -> str:
    return settings.value("DASHBOARD_PASSWORD")


def configured() -> bool:
    return bool(password())


def _secret() -> bytes:
    """The random half of the signing key: var/dashboard_secret, made once."""
    path = settings.VAR / "dashboard_secret"
    with _secret_lock:
        try:
            value = path.read_bytes()
            if len(value) >= 32:
                return value
        except OSError:
            pass
        value = secrets.token_bytes(32)
        try:
            path.write_bytes(value)
        except OSError as exc:                   # still works, until the next restart
            print(f"dashboard: the session secret could not be saved ({exc}); sign-ins end at restart",
                  file=sys.stderr, flush=True)
        return value


def _signature(expires: int) -> str:
    key = hashlib.sha256(_secret() + b"\x00" + password().encode("utf-8")).digest()
    return hmac.new(key, f"idf-dashboard:{expires}".encode(), hashlib.sha256).hexdigest()


def check(supplied: str) -> bool:
    """Is this the dashboard password? Compared in constant time."""
    expected = password()
    return bool(expected) and hmac.compare_digest(str(supplied or "").encode("utf-8"), expected.encode("utf-8"))


def issue(now: float | None = None) -> str:
    """A session token valid for `hours()`: `<expiry>.<signature>`."""
    expires = int((now if now is not None else time.time()) + hours() * 3600)
    return f"{expires}.{_signature(expires)}"


def valid(token: str | None) -> bool:
    if not configured() or not token:
        return False
    expires, _, signature = token.partition(".")
    if not expires.isdigit() or not signature:
        return False
    return hmac.compare_digest(signature, _signature(int(expires))) and int(expires) > time.time()


def signed_in(request: Request) -> bool:
    return valid(request.cookies.get(COOKIE))
