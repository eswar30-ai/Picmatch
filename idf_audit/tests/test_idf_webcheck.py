"""Is a photo already on the web (Cloud Vision Web Detection) - with Google's
answers faked: no test calls Google."""

import pytest

from idf import audit, checks, package, webcheck
from test_idf_checks import fake_reader, read
from test_idf_package import CERTIFICATION

WORDS = webcheck.name_words("Hetero Drugs Limited")


def found(full=(), partial=(), pages=(), similar=0):
    return {"full": list(full), "partial": list(partial), "similar": similar, "entities": ["Hetero"],
            "best_guess": [], "pages": [{"url": u, "title": "", "full": f, "partial": not f} for u, f in pages]}


def test_the_distinctive_words_of_a_name():
    assert WORDS == {"hetero", "drugs"}


@pytest.mark.parametrize("url,own", [
    ("https://www.heterodrugs.com/about/campus.jpg", True), ("https://m.facebook.com/HeteroGroup/photos/1", True),
    ("https://www.linkedin.com/company/hetero-drugs/", True), ("https://www.facebook.com/someoneelse/photos", False),
    ("https://news.example.com/business/hetero-drugs-expands", False), ("https://stock.example.com/office.jpg", False),
])
def test_whose_page_it_is(url, own):
    assert webcheck.is_own(url, WORDS) is own


def test_a_fresh_photo_of_a_famous_building_is_not_flagged():
    # Many look-alike photos and the place recognised, but no copy of this picture.
    finding = webcheck.judge(found(similar=20), WORDS)
    assert finding["status"] == "approved" and "look alike" in finding["details"]


def test_the_same_picture_on_someone_elses_page_is_rejected():
    finding = webcheck.judge(found(pages=[("https://stock.example.com/office", True)]), WORDS)
    assert finding["status"] == "rejected" and "stock.example.com" in finding["details"]


def test_the_institutions_own_published_photo_is_sent_for_review():
    finding = webcheck.judge(found(pages=[("https://www.heterodrugs.com/gallery", True)]), WORDS)
    assert finding["status"] == "changes_required" and "own page" in finding["details"]


def test_own_page_and_someone_elses_together_is_rejected():
    finding = webcheck.judge(found(pages=[("https://www.heterodrugs.com/gallery", True),
                                          ("https://stock.example.com/office", True)]), WORDS)
    assert finding["status"] == "rejected"


def test_a_partial_match_is_review_only():
    finding = webcheck.judge(found(pages=[("https://blog.example.com/post", False)]), WORDS)
    assert finding["status"] == "changes_required" and finding["score"] == 60


def test_google_unavailable_is_not_checked():
    assert webcheck.judge(None, WORDS)["status"] == "not_checked"


def _run(tmp_path, monkeypatch, answer):
    monkeypatch.setenv("WEB_PHOTO_CHECK", "true")
    monkeypatch.setattr(webcheck, "ask", lambda path: answer if path.name == "gym.jpg" else found())
    p = package.parse(CERTIFICATION)
    files = {39: tmp_path / "gym.jpg", 40: tmp_path / "posters.jpg", 42: tmp_path / "policy.pdf"}
    for f in files.values():
        f.write_bytes(b"x")
    answers = {"gym.jpg": read("yes", 0.95), "posters.jpg": read("yes", 0.95),
               "policy.pdf": {**read("yes", 0.9), "kind": "document"}}
    return audit.run(p, files, read_photo=fake_reader(answers), read_document=fake_reader(answers))


def test_a_copied_photo_rejects_the_file_and_its_check(tmp_path, monkeypatch):
    result = _run(tmp_path, monkeypatch, found(pages=[("https://stock.example.com/gym", True)]))
    gym = next(e for e in result["evidence"] if e["id"] == 39)
    assert gym["ai_status"] == "rejected" and gym["ai_note"].startswith("Found on the web")
    assert gym["online"]["full_matches"] == ["https://stock.example.com/gym"]
    review = result["checks"][0]
    assert review["status"] == "rejected" and "stock.example.com" in review["details"]


def test_with_the_check_off_google_is_never_asked(tmp_path, monkeypatch):
    monkeypatch.setenv("WEB_PHOTO_CHECK", "false")
    monkeypatch.setattr(webcheck, "ask", lambda path: pytest.fail("Google must not be asked"))
    p = package.parse(CERTIFICATION)
    assert webcheck.check_photos(p, {39: tmp_path / "x.jpg"}) == {}
