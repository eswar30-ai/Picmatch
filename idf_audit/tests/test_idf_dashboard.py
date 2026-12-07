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


def test_no_audits_is_an_empty_dashboard_not_an_error(client):
    body = client.get("/api/dashboard").json()
    assert body["totals"]["received"] == 0 and body["audits"] == [] and body["totals"]["average_score"] is None
