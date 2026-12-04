"""Google Geocoding: where a pair of coordinates is (reverse geocoding), for
checking a GPS stamp against the address printed beside it.

GOOGLE_API_KEY must be a Google Cloud API key with the Geocoding API enabled.
Without one, or when Google refuses it, `reverse` answers None and the check
says it was not done - nothing else depends on it.

Every request is counted on the audit's Meter and in var/usage.jsonl. The first
10,000 a month are free; past them each is paid from the free-trial credit, and
requests stop before that reaches GOOGLE_CREDIT_BUDGET_INR (usage.google_allowed).
One answer per place is kept for the life of the process.
"""

from __future__ import annotations

import sys
import threading
from typing import Any

import requests

from idf import settings, usage

URL = "https://maps.googleapis.com/maps/api/geocode/json"
_cache: dict[tuple[float, float], dict[str, Any] | None] = {}
_lock = threading.Lock()
_refused: str | None = None             # why Google refused the key, once; not asked again until a restart
_LOCALITY_TYPES = {"locality", "sublocality", "sublocality_level_1", "sublocality_level_2", "neighborhood",
                   "administrative_area_level_2", "administrative_area_level_3"}


def reverse(lat: float, lon: float) -> dict[str, Any] | None:
    """`address`, `postal_code` and `localities` (names of the area, city and
    district) for these coordinates; None when Google could not be asked."""
    global _refused
    key = settings.value("GOOGLE_API_KEY").strip()
    if not key or _refused:
        return None
    spot = (round(lat, 5), round(lon, 5))
    with _lock:
        if spot in _cache:
            return _cache[spot]
    allowed, why = usage.google_allowed("geocoding")
    if not allowed:
        print(why, file=sys.stderr, flush=True)
        return None
    try:
        reply = requests.get(URL, params={"latlng": f"{spot[0]},{spot[1]}", "key": key}, timeout=15)
        data = reply.json()
    except (requests.RequestException, ValueError) as exc:
        print(f"geocoding failed: {type(exc).__name__}", file=sys.stderr, flush=True)
        return None
    usage.record_google("geocoding")
    status = data.get("status")
    if status in ("REQUEST_DENIED", "OVER_DAILY_LIMIT"):
        _refused = f"{status}: {data.get('error_message') or ''}".strip()
        print(f"geocoding refused by Google ({_refused}); check GOOGLE_API_KEY", file=sys.stderr, flush=True)
        return None
    place: dict[str, Any] | None = None
    if status == "OK" and data.get("results"):
        top = data["results"][0]
        components = [c for r in data["results"][:3] for c in r.get("address_components", [])]
        postal = next((c["long_name"] for c in components if "postal_code" in c.get("types", [])), None)
        names = []
        for c in components:
            if _LOCALITY_TYPES & set(c.get("types", [])) and c["long_name"] not in names:
                names.append(c["long_name"])
        place = {"address": top.get("formatted_address", ""), "postal_code": postal, "localities": names}
    with _lock:
        _cache[spot] = place
    return place


def refused() -> str | None:
    return _refused
