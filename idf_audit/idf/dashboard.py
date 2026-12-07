"""Everything the dashboard page shows, in one answer: the audits received,
where each one is, what it found and what it cost, the queue, the model, and
the Claude and Google spending against their budgets.

Read from what the service already keeps - var/jobs (each audit's state),
var/uploads/<id>/package.json (who it is for), var/audits (the verdict) and
var/usage.jsonl (the cost) - so it adds no state of its own. Nothing here
calls Claude or Google, apart from the model's health check, which is cached.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from idf import jobs, ocr, settings, usage

#: The most recent audits listed; older ones still count in the totals.
LIST_LIMIT = 500
#: Days in the cost-per-day series.
DAYS = 30


def _read(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _subject(job_id: str) -> dict[str, Any]:
    """Who the audit is for, from the package as received: its type, IDF's id
    and number for it, and the institution's name or the program's title."""
    raw = _read(settings.UPLOADS / job_id / "package.json") or {}
    data = raw["data"] if isinstance(raw.get("data"), dict) and "target_type" not in raw else raw
    kind = str(data.get("target_type") or "").lower()
    institution = data.get("institution") if isinstance(data.get("institution"), dict) else {}
    if kind == "certification":
        return {"type": kind, "target_id": data.get("application_id"),
                "number": data.get("application_no") or "", "name": institution.get("name") or "",
                "category": institution.get("category") or ""}
    return {"type": kind or None, "target_id": data.get("program_id"), "number": data.get("program_no") or "",
            "name": data.get("title") or data.get("program_name") or "",
            "category": data.get("program_type") or data.get("program_type_text") or ""}


def _jobs() -> list[dict[str, Any]]:
    """Every audit's state: the state files, with the running process's own
    (newer) copy where it has one."""
    found: dict[str, dict[str, Any]] = {}
    for path in settings.JOBS.glob("*.json"):
        job = _read(path)
        if job and job.get("job_id"):
            found[job["job_id"]] = job
    with jobs.JOBS_LOCK:
        for job_id, job in jobs.JOBS.items():
            found[job_id] = dict(job)
    # Newest first; the id (which starts with the second it arrived) breaks a tie.
    return sorted(found.values(), key=lambda j: (j.get("queued_at") or 0, j["job_id"]), reverse=True)


def _state(job: dict[str, Any], verdict: dict[str, Any] | None) -> str:
    """QUEUED, PROCESSING, ACCEPTED, REJECTED or FAILED: a finished audit's
    from its verdict, so one saved under an older state name reads the same."""
    state = job.get("state") or "QUEUED"
    if verdict and verdict.get("status") and state not in jobs.UNFINISHED and state != "FAILED":
        return jobs.finished_state(verdict["status"])
    return state


def audit_row(job: dict[str, Any], costs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    job_id = job["job_id"]
    verdict = _read(settings.AUDITS / f"{job_id}.json")
    state = _state(job, verdict)
    started, finished = job.get("started_at"), job.get("finished_at")
    cost = costs.get(job_id) or (verdict or {}).get("usage") or {}
    checks = [{"check_type": c.get("check_type"), "status": c.get("status"), "score": c.get("score"),
               "details": c.get("details"), "counted": c.get("counted", True)}
              for c in (verdict or {}).get("checks") or []]
    evidence = [{"id": e.get("id"), "title": e.get("title") or e.get("name") or f"file {e.get('id')}",
                 "kind": e.get("kind"), "status": e.get("status"), "score": e.get("score"),
                 "note": e.get("ai_note") or e.get("reason") or ""}
                for e in (verdict or {}).get("evidence") or []]
    return {
        "audit_id": job_id, **_subject(job_id), "state": state,
        "score": (verdict or {}).get("score"), "comments": (verdict or {}).get("comments") or "",
        "message": job.get("message") or "", "files": job.get("files"),
        "queued_at": job.get("queued_at"), "started_at": started, "finished_at": finished,
        "seconds": round(finished - started, 1) if started and finished else None,
        "queue_position": job.get("queue_position") if state == "QUEUED" else None,
        "cost_usd": cost.get("cost_usd"), "claude_calls": cost.get("calls"),
        "google_requests": cost.get("google_requests") or {},
        "model": ((verdict or {}).get("vlm") or {}).get("model"),
        "checks": checks, "evidence": evidence,
    }


def _cost_by_day(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    today = datetime.now().date()
    by_day: dict[str, dict[str, float]] = defaultdict(lambda: {"cost_usd": 0.0, "audits": 0, "google": 0})
    for line in lines:
        day = by_day[str(line.get("day") or "")]
        day["cost_usd"] += float(line.get("cost_usd") or 0)
        day["audits"] += 1
        day["google"] += sum(int(v or 0) for v in (line.get("google_requests") or {}).values())
    out = []
    for back in range(DAYS - 1, -1, -1):
        key = (today - timedelta(days=back)).isoformat()
        day = by_day.get(key, {"cost_usd": 0.0, "audits": 0, "google": 0})
        out.append({"day": key, "cost_usd": round(day["cost_usd"], 6), "audits": int(day["audits"]),
                    "google_requests": int(day["google"])})
    return out


def overview() -> dict[str, Any]:
    lines = usage.lines()
    costs = {str(l.get("audit_id")): l for l in lines}
    every = _jobs()
    rows = [audit_row(job, costs) for job in every[:LIST_LIMIT]]
    states = [_state(j, _read(settings.AUDITS / f"{j['job_id']}.json")) if i >= LIST_LIMIT else rows[i]["state"]
              for i, j in enumerate(every)]
    finished = [r for r in rows if r["state"] in ("ACCEPTED", "REJECTED")]
    timed = [r["seconds"] for r in finished if r["seconds"] is not None]
    scored = [r["score"] for r in finished if isinstance(r["score"], (int, float))]
    paid = [float(l.get("cost_usd") or 0) for l in lines if l.get("calls")]
    vlm = ocr.vlm_health()
    return {
        "generated_at": time.time(),
        "service": {"provider": vlm.get("provider", ocr.provider()), "model": vlm.get("model"),
                    "up": bool(vlm.get("up") and vlm.get("model_present")), "reason": vlm.get("reason"),
                    "web_photo_check": settings.enabled("WEB_PHOTO_CHECK"),
                    "approve_score": settings.number("APPROVE_SCORE", 80)},
        "totals": {"received": len(every), **{s.lower(): states.count(s) for s in
                                              ("QUEUED", "PROCESSING", "ACCEPTED", "REJECTED", "FAILED")},
                   "average_score": round(sum(scored) / len(scored), 1) if scored else None,
                   "average_seconds": round(sum(timed) / len(timed), 1) if timed else None,
                   "average_cost_usd": round(sum(paid) / len(paid), 6) if paid else None},
        "usage": usage.report(),
        "usd_to_inr": settings.decimal("USD_TO_INR", 96),
        "cost_by_day": _cost_by_day(lines),
        "audits": rows,
        "listed": len(rows),
    }
