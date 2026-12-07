"""GET /dashboard and GET /api/dashboard: the page, and everything it shows,
read from the jobs, packages, verdicts and cost ledger the service keeps."""

import json
import time

import pytest

from test_idf_package import CERTIFICATION


@pytest.fixture
def client(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from idf import jobs, ocr, settings, usage
    from idf.app import app
    monkeypatch.setattr(jobs, "JOBS", {})         # not the jobs other tests queued
    for name in ("UPLOADS", "AUDITS", "JOBS"):
        monkeypatch.setattr(settings, name, tmp_path / name.lower())
        getattr(settings, name).mkdir()
    monkeypatch.setattr(usage, "LEDGER", tmp_path / "usage.jsonl")
    monkeypatch.setattr(ocr, "vlm_health", lambda: {"provider": "anthropic", "up": True, "model_present": True,
                                                    "model": "claude-haiku-5-5", "reason": None})
    return TestClient(app, headers={"X-API-Key": "test-key"})


def job(settings, job_id, state, **extra):
    # Each job arrives a minute after the one before, by its number: an
    # unambiguous order, whatever the clock's resolution.
    now = time.time() - 3600 + 60 * (int(job_id[:10]) % 1000)
    record = {"job_id": job_id, "state": state, "files": 2, "message": "m", "queued_at": now - 60,
              "started_at": now - 50, "finished_at": now - 20, **extra}
    (settings.JOBS / f"{job_id}.json").write_text(json.dumps(record), encoding="utf-8")


def package(settings, job_id, data):
    folder = settings.UPLOADS / job_id
    folder.mkdir()
    (folder / "package.json").write_text(json.dumps(data), encoding="utf-8")


def verdict(settings, job_id, status, score):
    body = {"status": status, "score": score, "comments": "c", "vlm": {"model": "claude-haiku-5-5"},
            "checks": [{"check_type": "evidence_review", "status": status, "score": score, "details": "d"},
                       {"check_type": "overall", "status": status, "score": score, "details": "d"}],
            "evidence": [{"id": 39, "title": "Gym", "kind": "photo", "status": status, "score": score,
                          "ai_note": "a gym"}]}
    (settings.AUDITS / f"{job_id}.json").write_text(json.dumps(body), encoding="utf-8")


def test_the_page_is_served_without_data_and_the_data_needs_the_key(client):
    page = client.get("/dashboard", headers={"X-API-Key": ""})
    assert page.status_code == 200 and "IDF Audit Dashboard" in page.text
    assert client.get("/api/dashboard", headers={"X-API-Key": "wrong"}).status_code == 401


def test_the_dashboard_lists_each_audit_with_its_outcome_and_cost(client):
    from idf import settings, usage
    job(settings, "1700000001_aaaaaaaa", "ACCEPTED")
    package(settings, "1700000001_aaaaaaaa", CERTIFICATION)
    verdict(settings, "1700000001_aaaaaaaa", "approved", 92)
    # Saved under the old state name: read from its verdict, as GET /api/audit does.
    job(settings, "1700000002_bbbbbbbb", "NEEDS_REVIEW")
    package(settings, "1700000002_bbbbbbbb", {"target_type": "program", "program_id": 7, "title": "Yoga Week",
                                              "evidence_files": [{"id": 1}]})
    verdict(settings, "1700000002_bbbbbbbb", "rejected", 30)
    job(settings, "1700000003_cccccccc", "FAILED", message="BudgetReached: limit")
    job(settings, "1700000004_dddddddd", "QUEUED", queue_position=1, started_at=None, finished_at=None)
    usage.LEDGER.write_text(json.dumps({"audit_id": "1700000001_aaaaaaaa", "day": time.strftime("%Y-%m-%d"),
                                        "month": time.strftime("%Y-%m"), "calls": 4, "cost_usd": 0.0012,
                                        "google_requests": {"geocoding": 1}}) + "\n", encoding="utf-8")

    body = client.get("/api/dashboard").json()

    assert body["totals"] == {"received": 4, "queued": 1, "processing": 0, "accepted": 1, "rejected": 1,
                              "failed": 1, "average_score": 61.0, "average_seconds": 30.0,
                              "average_cost_usd": 0.0012}
    by_id = {a["audit_id"]: a for a in body["audits"]}
    accepted = by_id["1700000001_aaaaaaaa"]
    assert accepted["state"] == "ACCEPTED" and accepted["type"] == "certification"
    assert accepted["name"] == CERTIFICATION["data"]["institution"]["name"]
    assert accepted["cost_usd"] == 0.0012 and accepted["google_requests"] == {"geocoding": 1}
    assert accepted["evidence"][0] == {"id": 39, "title": "Gym", "kind": "photo", "status": "approved",
                                       "score": 92, "note": "a gym"}
    assert by_id["1700000002_bbbbbbbb"]["state"] == "REJECTED" and by_id["1700000002_bbbbbbbb"]["name"] == "Yoga Week"
    assert by_id["1700000003_cccccccc"]["message"] == "BudgetReached: limit"
    assert by_id["1700000004_dddddddd"]["queue_position"] == 1
    assert [a["audit_id"] for a in body["audits"]][0] == "1700000004_dddddddd"     # newest first
    assert body["service"]["up"] is True and body["service"]["model"] == "claude-haiku-5-5"
    assert len(body["cost_by_day"]) == 30 and body["cost_by_day"][-1]["cost_usd"] == 0.0012
    assert body["usage"]["this_month"]["cost_usd"] == 0.0012


@pytest.fixture
def browser(client, monkeypatch):
    """The dashboard as a browser sees it: no API key, a fresh limit on wrong passwords."""
    from idf import access, login
    monkeypatch.setattr(login, "attempts", access.Window(lambda: login.MAX_FAILURES, 60))
    client.headers.pop("X-API-Key", None)
    return client


def test_signing_in_with_the_password_opens_the_dashboard_and_signing_out_closes_it(browser):
    assert browser.get("/api/dashboard").status_code == 401
    assert browser.post("/api/dashboard/login", json={"password": "wrong"}).status_code == 401
    assert browser.get("/api/dashboard").status_code == 401

    signed = browser.post("/api/dashboard/login", json={"password": "test-password"})
    assert signed.status_code == 200 and signed.json() == {"signed_in": True, "hours": 12}
    cookie = signed.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie and "max-age=43200" in cookie
    assert browser.get("/api/dashboard").status_code == 200

    assert browser.post("/api/dashboard/logout").status_code == 200
    assert browser.get("/api/dashboard").status_code == 401


def test_open_audit_api_does_not_open_the_dashboard(browser, monkeypatch):
    monkeypatch.setenv("OPEN_AUDIT_API", "true")
    assert browser.get("/api/dashboard").status_code == 401


def test_an_api_key_still_reads_the_dashboard_data(client):
    assert client.get("/api/dashboard").status_code == 200


def test_a_forged_or_expired_or_old_password_session_is_refused(monkeypatch):
    from idf import login
    token = login.issue()
    assert login.valid(token)
    expires, _, signature = token.partition(".")
    assert not login.valid(f"{int(expires) + 3600}.{signature}")          # expiry moved: signature no longer fits
    assert not login.valid(login.issue(now=time.time() - 13 * 3600))      # past its 12 hours
    assert not login.valid("garbage") and not login.valid("") and not login.valid(None)
    monkeypatch.setenv("DASHBOARD_PASSWORD", "a-new-password")
    assert not login.valid(token)                                         # a new password signs everyone out


def test_wrong_passwords_are_limited(browser):
    from idf import login
    for _ in range(login.MAX_FAILURES):
        assert browser.post("/api/dashboard/login", json={"password": "guess"}).status_code == 401
    blocked = browser.post("/api/dashboard/login", json={"password": "test-password"})
    assert blocked.status_code == 429 and "Retry-After" in blocked.headers


def test_without_a_password_set_nobody_can_sign_in(browser, monkeypatch):
    monkeypatch.setenv("DASHBOARD_PASSWORD", "")
    refused = browser.post("/api/dashboard/login", json={"password": ""})
    assert refused.status_code == 503 and "DASHBOARD_PASSWORD" in refused.json()["detail"]
    assert browser.post("/api/dashboard/login", content=b"not json").status_code == 503


def test_a_malformed_sign_in_is_a_wrong_password(browser):
    assert browser.post("/api/dashboard/login", content=b"not json",
                        headers={"Content-Type": "application/json"}).status_code == 401
    assert browser.post("/api/dashboard/login", json={"password": 12345}).status_code == 401


def test_the_dashboard_fonts_are_served_and_nothing_else_is(browser):
    font = browser.get("/dashboard/fonts/Manrope-latin.woff2")
    assert font.status_code == 200 and font.headers["content-type"] == "font/woff2" and font.content[:4] == b"wOF2"
    assert browser.get("/dashboard/fonts/LICENSE.md").status_code == 404
    assert browser.get("/dashboard/fonts/..%2Fapp.py").status_code == 404


def test_no_audits_is_an_empty_dashboard_not_an_error(client):
    body = client.get("/api/dashboard").json()
    assert body["totals"]["received"] == 0 and body["audits"] == [] and body["totals"]["average_score"] is None
