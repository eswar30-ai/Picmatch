"""GPS camera stamps: reading the printed coordinates, address and time, and
judging a photo's location by them when its file carries no GPS."""

import pytest

from idf import location, stamp
from idf.package import Evidence

OCR = ["Hyderabad, Telangana, India", "Plot 12, Madhapur, Hyderabad 500081",
       "Lat 17.448312° Long 78.391543°", "04/12/2026 10:42 AM GMT +05:30"]
SEEN = {"latitude": "17.448312°", "longitude": "78.391543°",
        "address": "Plot 12, Madhapur, Hyderabad 500081", "date_time": "04/12/2026 10:42 AM GMT +05:30"}


@pytest.mark.parametrize("printed,axis,expected", [
    ("17.448312", "lat", 17.448312), ("17.448312° N", "lat", 17.448312), ("33.8688 S", "lat", -33.8688),
    ("78,391543", "lon", 78.391543), ("17°26'53.9\"N", "lat", 17.448306), ("hello", "lat", None),
    ("95.1", "lat", None), ("0", "lon", None),
])
def test_a_printed_coordinate(printed, axis, expected):
    got = stamp.number(printed, axis)
    assert got == (pytest.approx(expected, abs=1e-5) if expected is not None else None)


@pytest.mark.parametrize("text", [
    "Lat 17.448312° Long 78.391543°", "Latitude: 17.448312 Longitude: 78.391543",
    "17.448312, 78.391543", "Lat: 17.448312N Lng: 78.391543E",
])
def test_coordinates_in_ocr_text(text):
    assert stamp.from_text(text) == (pytest.approx(17.448312), pytest.approx(78.391543))


@pytest.mark.parametrize("printed,expected", [
    ("04/12/2026 10:42 AM GMT +05:30", "2026-12-04 10:42:00"),
    ("Thursday, 04-12-2026 10:42:33 PM", "2026-12-04 22:42:33"),
    ("2026-12-04 10:42", "2026-12-04 10:42:00"), ("12/24/2026 09:00", "2026-12-24 09:00:00"),
    ("no date here", None),
])
def test_the_printed_time(printed, expected):
    got = stamp.parse_time(printed)
    assert (got.strftime("%Y-%m-%d %H:%M:%S") if got else None) == expected


def test_the_models_stamp_is_used_only_when_ocr_read_the_same_digits():
    found = stamp.read(SEEN, OCR)
    assert found["confirmed"] and (found["latitude"], found["longitude"]) == (17.448312, 78.391543)
    assert found["taken_at"] == "2026-12-04 10:42:00" and "500081" in found["address"]
    invented = stamp.read({**SEEN, "latitude": "12.971599", "longitude": "77.594566"}, OCR[:2])
    assert invented is not None and not invented["confirmed"]
    assert location.stamp_position(invented) is None              # never used for the location


def test_ocr_alone_finds_a_stamp_the_model_missed():
    found = stamp.read(None, OCR)
    assert found["confirmed"] and found["latitude"] == pytest.approx(17.448312)


def test_no_stamp():
    assert stamp.read(None, ["FITNESS CENTER"]) is None


PLACE = {"address": "Madhapur, Hyderabad, Telangana 500081, India", "postal_code": "500081",
         "localities": ["Madhapur", "Hyderabad"]}


def test_the_printed_address_against_googles():
    assert stamp.check_address(SEEN, PLACE)["matches"] is True
    elsewhere = {"address": "MG Road, Bengaluru, Karnataka 560001, India", "postal_code": "560001",
                 "localities": ["Bengaluru"]}
    assert stamp.check_address(SEEN, elsewhere)["matches"] is False
    assert stamp.check_address({**SEEN, "address": "Madhapur, Hyderabad"}, PLACE)["matches"] is True
    assert stamp.check_address(SEEN, None)["matches"] is None      # no Google answer: not checked


def _photo(**kw):
    base = dict(id=7, kind="photo", title="Exercise area", name="p.jpg", requires_gps=True, source="upload",
                latitude=17.4484, longitude=78.3916, captured_at="2026-12-05 09:00:00")
    return Evidence(**{**base, **kw})


NO_EXIF = {"latitude": None, "longitude": None, "taken_at": None}


def test_a_stamp_stands_in_for_missing_file_gps_at_a_lower_score():
    found = {**stamp.read(SEEN, OCR), "address_check": stamp.check_address(SEEN, PLACE)}
    finding = location.check(_photo(), NO_EXIF, stamp=found)
    assert finding["status"] == "approved" and finding["score"] == location.STAMP_SCORE
    assert "GPS stamp" in finding["details"] and "PIN code matches" in finding["details"]
    assert "(the GPS stamp)" in finding["details"]                  # its time, compared with submission


def test_a_stamp_far_from_the_declared_place_is_rejected():
    found = stamp.read(SEEN, OCR)
    assert location.check(_photo(latitude=12.9716, longitude=77.5946), NO_EXIF, stamp=found)["status"] == "rejected"


def test_a_stamp_whose_address_disagrees_is_not_approved():
    elsewhere = {"address": "Bengaluru 560001", "postal_code": "560001", "localities": ["Bengaluru"]}
    found = {**stamp.read(SEEN, OCR), "address_check": stamp.check_address(SEEN, elsewhere)}
    finding = location.check(_photo(), NO_EXIF, stamp=found)
    assert finding["status"] == "changes_required" and finding["score"] <= 40


def test_a_stamp_far_from_the_other_photos_is_not_approved():
    found = stamp.read(SEEN, OCR)
    finding = location.check(_photo(), NO_EXIF, stamp=found, positions={7: (17.448312, 78.391543),
                                                                         8: (17.50, 78.50)})
    assert finding["status"] == "changes_required" and "evidence 8" in finding["details"]


def test_the_files_own_gps_wins_over_a_stamp():
    exif = {"latitude": 17.4484, "longitude": 78.3916, "taken_at": "2026:12:04 10:42:00"}
    finding = location.check(_photo(), exif, stamp=stamp.read(SEEN, OCR))
    assert finding["status"] == "approved" and finding["score"] == 95


def test_a_stamp_is_not_judged_where_gps_is_not_required():
    assert location.check(_photo(requires_gps=False), NO_EXIF, stamp=stamp.read(SEEN, OCR)) is None


def test_an_audit_uses_a_stamp_and_checks_its_address_with_google_once(tmp_path, monkeypatch):
    from idf import audit, geocode, package, usage
    from test_idf_package import CERTIFICATION

    p = package.parse(CERTIFICATION)                        # evidence 39 requires GPS
    files = {e.id: tmp_path / f"{e.id}.{'pdf' if e.kind == 'document' else 'jpg'}" for e in p.evidence}
    for f in files.values():
        f.write_bytes(b"x")
    asked = []
    monkeypatch.setattr(geocode, "reverse", lambda lat, lon: asked.append((lat, lon)) or PLACE)
    def reader(path, claim):
        found = stamp.read(SEEN, OCR) if path.name == "39.jpg" else None
        return {"kind": "photo" if path.suffix == ".jpg" else "document", "shows": "yes", "confidence": 0.9,
                "reason": "r", "description": "d", "text": [], "parsed": True, "model_answer": "{}", "stamp": found}
    result = audit.run(p, files, read_photo=reader, read_document=reader)
    gym = next(e for e in result["evidence"] if e["id"] == 39)
    assert gym["stamp"]["confirmed"] and asked == [(17.448312, 78.391543)]
    assert "GPS stamp" in gym["location"]["details"] and gym["location"]["stamp"]["address_check"]["matches"]
