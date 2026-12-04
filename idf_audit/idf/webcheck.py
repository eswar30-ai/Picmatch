"""Is this photo already on the internet? Google Cloud Vision's Web Detection.

A photo taken for the application today is not online anywhere. One that is
was downloaded, or published before - not taken for this application.

Web Detection answers in kinds, and only two of them count:

    full matching images      the same picture, resized or recompressed      counts
    partial matching images   a crop or an edit of the same picture          counts, for review only:
                                                                             a shared logo or signboard
                                                                             can match by itself
    visually similar images   other photos that look alike                   never: a fresh photo of a
                                                                             well-known building has many
    web entities              what Google recognises ("Hetero", "office")    never: kept as information

A full match on the institution's own pages (its website, or its page on a
social site) is its own photo published before: sent for review, not
rejected. A full match anywhere else is a copied photo: rejected.

WEB_PHOTO_CHECK=true turns it on (off by default: it sends applicants' photos
to Google). GOOGLE_API_KEY must be a Google Cloud key with the Cloud Vision
API enabled. Each photo is one request, counted and priced in usage.py: the
month's free 1,000 first, then the trial credit, never past
GOOGLE_CREDIT_BUDGET_INR. When Google cannot be asked, the photo is "not
checked" and nothing else changes.
"""

from __future__ import annotations

import hashlib
import re
import sys
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests

from idf import settings, usage
from idf.helpers import _photo_for_model

URL = "https://vision.googleapis.com/v1/images:annotate"
#: Longest side sent: plenty for matching, and well under Vision's request size limit.
MAX_SIDE = 2048
MAX_RESULTS = 20
#: Words of a name that say nothing about whose page it is.
_GENERIC = {"the", "and", "limited", "ltd", "private", "pvt", "india", "indian", "company", "group", "hospital",
            "hospitals", "college", "school", "university", "institute", "institution", "centre", "center",
            "office", "offices", "corporate", "technologies", "technology", "services", "solutions", "industries",
            "foundation", "trust", "society", "association", "club", "fitness", "health", "campus", "park",
            "program", "programme", "drive", "camp", "week", "day", "run", "walk", "event", "public", "government"}
#: Sites where an organisation has its own page, named in the first part of the path.
_SOCIAL = ("facebook.com", "instagram.com", "linkedin.com", "twitter.com", "x.com", "youtube.com")

_cache: dict[str, dict[str, Any] | None] = {}
_lock = threading.Lock()
_refused: str | None = None


def enabled() -> bool:
    return settings.enabled("WEB_PHOTO_CHECK")


def name_words(*names: str) -> set[str]:
    """The distinctive words of the institution's (or organiser's) name: "Hetero Drugs Limited" -> hetero, drugs."""
    words: set[str] = set()
    for name in names:
        words |= {w for w in re.findall(r"[a-z0-9]{4,}", (name or "").lower()) if w not in _GENERIC}
    return words


def is_own(url: str, words: set[str]) -> bool:
    """Is this page (or image) the institution's own? Its name in the site's
    address, or the first part of the path on a social site."""
    if not words:
        return False
    parts = urlsplit(url if "://" in url else f"https://{url}")
    host = (parts.hostname or "").lower().removeprefix("www.").removeprefix("m.")
    if any(w in host for w in words):
        return True
    if any(host == s or host.endswith("." + s) for s in _SOCIAL):
        first = next((seg for seg in parts.path.lower().split("/") if seg and seg not in ("pages", "company", "in")), "")
        return any(w in first for w in words)
    return False


def ask(path: Path) -> dict[str, Any] | None:
    """Web Detection for one photo: what Google found, or None when it could
    not be asked (no key, refused, out of credit budget, not an image)."""
    global _refused
    key = settings.value("GOOGLE_API_KEY").strip()
    if not key or _refused:
        return None
    try:
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None
    with _lock:
        if digest in _cache:
            return _cache[digest]
    allowed, why = usage.google_allowed("vision")
    if not allowed:
        print(why, file=sys.stderr, flush=True)
        return None
    try:
        image = _photo_for_model(path, max_side=MAX_SIDE)
    except Exception:                                            # noqa: BLE001 - not an image: nothing to look up
        return None
    body = {"requests": [{"image": {"content": image},
                          "features": [{"type": "WEB_DETECTION", "maxResults": MAX_RESULTS}]}]}
    try:
        reply = requests.post(URL, params={"key": key}, json=body, timeout=30)
        data = reply.json()
    except (requests.RequestException, ValueError) as exc:
        print(f"web check failed: {type(exc).__name__}", file=sys.stderr, flush=True)
        return None
    error = data.get("error") or ((data.get("responses") or [{}])[0].get("error"))
    if reply.status_code in (401, 403) or (error and error.get("status") in ("PERMISSION_DENIED", "UNAUTHENTICATED")):
        _refused = f"{reply.status_code} {(error or {}).get('message', '')}".strip()
        print(f"web check refused by Google ({_refused}); check GOOGLE_API_KEY", file=sys.stderr, flush=True)
        return None
    if reply.status_code != 200 or error:
        print(f"web check: Google answered {reply.status_code} {(error or {}).get('message', '')}",
              file=sys.stderr, flush=True)
        return None
    usage.record_google("vision")
    web = (data.get("responses") or [{}])[0].get("webDetection") or {}
    found = {
        "full": [i["url"] for i in web.get("fullMatchingImages") or [] if i.get("url")],
        "partial": [i["url"] for i in web.get("partialMatchingImages") or [] if i.get("url")],
        "pages": [{"url": p.get("url", ""), "title": re.sub(r"<[^>]+>", "", p.get("pageTitle") or ""),
                   "full": bool(p.get("fullMatchingImages")), "partial": bool(p.get("partialMatchingImages"))}
                  for p in web.get("pagesWithMatchingImages") or [] if p.get("url")],
        "similar": len(web.get("visuallySimilarImages") or []),
        "entities": [e["description"] for e in web.get("webEntities") or [] if e.get("description")][:5],
        "best_guess": [b["label"] for b in web.get("bestGuessLabels") or [] if b.get("label")],
    }
    with _lock:
        _cache[digest] = found
    return found


def _where(urls: list[str], more: int) -> str:
    return urls[0] + (f" and {more} more" if more > 0 else "")


def judge(found: dict[str, Any] | None, words: set[str]) -> dict[str, Any]:
    """The photo's web finding: `status` (approved, changes_required,
    rejected, or `not_checked`), `score`, `details`, and what was found."""
    if found is None:
        return {"status": "not_checked", "score": None,
                "details": "not checked against the web (Google Cloud Vision unavailable)"}
    full_pages = [p["url"] for p in found["pages"] if p["full"]]
    full = full_pages or found["full"]
    elsewhere = [u for u in full if not is_own(u, words)]
    own = [u for u in full if is_own(u, words)]
    partial = [p["url"] for p in found["pages"] if p["partial"] and not p["full"]] or found["partial"]
    keep = {"full_matches": full[:5], "partial_matches": partial[:5], "visually_similar": found["similar"],
            "entities": found["entities"]}
    if elsewhere:
        return {**keep, "status": "rejected", "score": 10,
                "details": f"the same picture is already on the web at {_where(elsewhere, len(elsewhere) - 1)}: "
                           f"copied, not taken for this application"}
    if own:
        return {**keep, "status": "changes_required", "score": 50,
                "details": f"the same picture is already published on the institution's own page "
                           f"{_where(own, len(own) - 1)}: published before, not taken for this application"}
    if partial:
        return {**keep, "status": "changes_required", "score": 60,
                "details": f"part of this picture appears on the web at {_where(partial, len(partial) - 1)}: "
                           f"check whether it was taken for this application"}
    return {**keep, "status": "approved", "score": None,
            "details": "not found on the web" + (f" ({found['similar']} different photos look alike, "
                                                  f"which is expected)" if found["similar"] else "")}


def check_photos(package: Any, files: dict[int, Path]) -> dict[int, dict[str, Any]]:
    """Each photo's web finding, by evidence id; empty when WEB_PHOTO_CHECK is off."""
    if not enabled():
        return {}
    words = name_words(package.name, getattr(package, "organizer", ""))
    return {e.id: judge(ask(files[e.id]), words) for e in package.photos if e.id in files}
