"""A GPS camera stamp: the box of latitude, longitude, address and time that
apps such as "GPS Map Camera" print onto a photo.

It survives what the file's own GPS (EXIF) does not - WhatsApp, a screenshot,
recompression - because it is part of the picture. It is also only text drawn
on the picture, so it is trusted less than the file's GPS or the app's record,
and is used only when the file has no GPS of its own.

The model copies the stamp as printed (one more field of the photo call, no
extra call). Its coordinates are used only when the OCR text of the photo
carries the same digits - the rule the rest of this service keeps: no number
the model may have invented. Where OCR reads coordinates and the model saw no
stamp, OCR's are used.

`check_address` then asks Google (reverse geocoding) where the coordinates are
and compares that with the address printed beside them: a stamp edited, or
copied onto another photo, tends to disagree with itself there.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from idf.helpers import _digits

_DECIMAL = r"[-+]?\d{1,3}\.\d{3,}"
_LAT_WORD = r"(?:lat(?:itude)?)"
_LON_WORD = r"(?:lon(?:gitude)?|long|lng)"


def number(text: Any, axis: str) -> float | None:
    """One coordinate as printed - `17.448312`, `17.448312° N`, `-33.86`,
    `17°26'53.9"N` - in decimal degrees; None when it is not one.
    `axis` is "lat" or "lon", for the range and the hemisphere letters."""
    raw = str(text or "").strip().upper().replace(",", ".")
    if not raw:
        return None
    hemisphere = re.search(r"[NSEW]", raw)
    dms = re.match(r"^\s*(\d{1,3})\s*°\s*(\d{1,2})\s*['′]\s*(\d{1,2}(?:\.\d+)?)?", raw)
    if dms:
        value = float(dms.group(1)) + float(dms.group(2)) / 60 + float(dms.group(3) or 0) / 3600
    else:
        match = re.search(r"[-+]?\d{1,3}(?:\.\d+)?", raw)
        if not match:
            return None
        value = float(match.group(0))
    if hemisphere and hemisphere.group(0) in ("S", "W"):
        value = -abs(value)
    limit = 90 if axis == "lat" else 180
    return round(value, 6) if -limit <= value <= limit and value != 0 else None


def from_text(text: str) -> tuple[float, float] | None:
    """Coordinates in OCR text: `Lat 17.448312° Long 78.391543°`,
    `Latitude: 17.4483 Longitude: 78.3915`, or a pair `17.448312, 78.391543`."""
    flat = " ".join(text.split())
    lat = re.search(_LAT_WORD + r"\W{0,3}(" + _DECIMAL + r")\s*°?\s*([NS])?", flat, re.I)
    lon = re.search(_LON_WORD + r"\W{0,3}(" + _DECIMAL + r")\s*°?\s*([EW])?", flat, re.I)
    if lat and lon:
        la = number(lat.group(1) + (lat.group(2) or ""), "lat")
        lo = number(lon.group(1) + (lon.group(2) or ""), "lon")
        if la is not None and lo is not None:
            return la, lo
    pair = re.search(r"(" + _DECIMAL + r")\s*°?\s*([NS])?\s*[,/ ]\s*(" + _DECIMAL + r")\s*°?\s*([EW])?", flat, re.I)
    if pair:
        la = number(pair.group(1) + (pair.group(2) or ""), "lat")
        lo = number(pair.group(3) + (pair.group(4) or ""), "lon")
        if la is not None and lo is not None:
            return la, lo
    return None


def _on_ocr(printed: Any, ocr_digits: str) -> bool:
    """Do the digits of this printed coordinate - whole degrees and at least
    four decimals - appear in the OCR text?"""
    text = str(printed or "")
    match = re.search(r"(\d{1,3})[.,](\d{4,})", text)
    if not match:
        return False
    return (match.group(1) + match.group(2)[:4]) in ocr_digits


def parse_time(text: Any) -> datetime | None:
    """The time printed on a stamp: `04/12/2026 10:42 AM`, `2026-12-04 10:42`,
    `Thursday, 04-12-2026 10:42:33 GMT +05:30`. Day first, as Indian apps print
    it, unless the first number cannot be a day's month (`12/24/2026`)."""
    raw = str(text or "")
    iso = re.search(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", raw)
    dmy = re.search(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", raw)
    if iso:
        year, month, day = (int(g) for g in iso.groups())
    elif dmy:
        day, month, year = (int(g) for g in dmy.groups())
        if month > 12 >= day:
            day, month = month, day
    else:
        return None
    clock = re.search(r"(\d{1,2}):(\d{2})(?::(\d{2}))?\s*([AaPp][Mm])?", raw[(iso or dmy).end():])
    hour = minute = second = 0
    if clock:
        hour, minute, second = int(clock.group(1)), int(clock.group(2)), int(clock.group(3) or 0)
        half = (clock.group(4) or "").upper()
        if half == "PM" and hour < 12:
            hour += 12
        elif half == "AM" and hour == 12:
            hour = 0
    try:
        return datetime(year, month, day, hour, minute, second)
    except ValueError:
        return None


def read(seen: Any, ocr_lines: list[str]) -> dict[str, Any] | None:
    """The photo's stamp: what the model copied (`seen`, its `stamp` field) and
    what OCR read, combined. None when neither found coordinates.

    latitude, longitude   the position, used only when `confirmed`
    confirmed             the coordinates are in the OCR text, not only in the model's answer
    address, printed_time as printed; `taken_at` the time read from it ("YYYY-MM-DD HH:MM:SS")
    """
    ocr_text = "\n".join(ocr_lines)
    ocr_digits = _digits(ocr_text)
    by_ocr = from_text(ocr_text)
    seen = seen if isinstance(seen, dict) else {}
    lat, lon = number(seen.get("latitude"), "lat"), number(seen.get("longitude"), "lon")
    if lat is not None and lon is not None:
        confirmed = _on_ocr(seen.get("latitude"), ocr_digits) and _on_ocr(seen.get("longitude"), ocr_digits)
        if not confirmed and by_ocr:
            lat, lon, confirmed = by_ocr[0], by_ocr[1], True        # OCR's reading of the same stamp
    elif by_ocr:
        lat, lon, confirmed = by_ocr[0], by_ocr[1], True
    else:
        return None
    printed_time = str(seen.get("date_time") or "").strip()
    when = parse_time(printed_time) or parse_time(ocr_text)
    return {"latitude": lat, "longitude": lon, "confirmed": confirmed,
            "address": str(seen.get("address") or "").strip(), "printed_time": printed_time or None,
            "taken_at": when.strftime("%Y-%m-%d %H:%M:%S") if when else None}


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", text.lower())}


def check_address(found: dict[str, Any], place: dict[str, Any] | None) -> dict[str, Any]:
    """Does the printed address agree with where Google puts the coordinates?

    matches   True (the PIN code, or a locality name, is the same), False (they
              name different places), None (not checked: no Google answer, or
              no address printed)
    """
    printed = found.get("address") or ""
    if not printed:
        return {"matches": None, "details": "the stamp prints no address to compare"}
    if place is None:
        return {"matches": None, "details": "its printed address was not checked (Google Geocoding unavailable)"}
    google = place.get("address") or ""
    printed_pin = re.findall(r"(?<!\d)\d{6}(?!\d)", printed)
    if printed_pin and place.get("postal_code"):
        same = place["postal_code"] in printed_pin
        return {"matches": same, "google_address": google,
                "details": (f"its printed PIN code matches its coordinates ({place['postal_code']})" if same else
                            f"its printed PIN code {printed_pin[0]} is not where its coordinates are "
                            f"({place['postal_code']}, {google})")}
    names = {n.lower() for n in place.get("localities") or [] if n}
    shared = sorted(n for n in names if n in printed.lower()) or sorted(_words(" ".join(names)) & _words(printed))
    if shared:
        return {"matches": True, "google_address": google,
                "details": f"its printed address names the place its coordinates are ({', '.join(shared[:2])})"}
    return {"matches": False, "google_address": google,
            "details": f"its printed address does not match its coordinates, which Google places at {google}"}
