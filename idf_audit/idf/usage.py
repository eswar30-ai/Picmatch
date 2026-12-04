"""What each audit cost: Claude's tokens, counted from every reply, priced and kept.

Every Claude reply says how many tokens it read and wrote (`usage`). The calls
of one audit are added up on a Meter (`metered()`, around the audit in
jobs.run_job), priced at the rates below, saved with the audit (`usage` in
var/audits/<id>.json - never sent to IDF) and appended to var/usage.jsonl, one
line per audit. A failed audit gets its line too: the calls it made are billed.

The month's total from that file is the safety stop: once it reaches
ANTHROPIC_MONTHLY_BUDGET_USD, no audit calls Claude again until the next month
(`check_budget`, before each audit). Claude's prepaid credit is the hard limit;
this stops us before it, and with a clear message.
"""

from __future__ import annotations

import contextvars
import json
import threading
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator

from idf import settings

LEDGER = settings.VAR / "usage.jsonl"
_ledger_lock = threading.Lock()

#: US dollars per million tokens (Anthropic's price list, 2026-11). Claude Haiku
#: 5.5 has two rate cards, chosen by the length of the prompt: up to 100,000
#: tokens, and longer. Our prompts are a few thousand tokens.
PRICES: dict[str, dict[str, float]] = {
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "long_input": 0.50, "long_output": 2.50},
}
LONG_PROMPT = 100_000
#: Prompt-cache reads and writes, as multiples of the input rate (5-minute cache).
CACHE_READ, CACHE_WRITE = 0.1, 1.25


def rates(model: str) -> dict[str, float]:
    """The model's rates; ANTHROPIC_PRICE_INPUT_PER_MTOK / ..._OUTPUT_PER_MTOK
    override them (for a new model, or a changed price list)."""
    known = PRICES.get(model, {"input": 0.0, "output": 0.0})
    base_in = settings.decimal("ANTHROPIC_PRICE_INPUT_PER_MTOK", known["input"])
    base_out = settings.decimal("ANTHROPIC_PRICE_OUTPUT_PER_MTOK", known["output"])
    return {"input": base_in, "output": base_out,
            "long_input": known.get("long_input", base_in), "long_output": known.get("long_output", base_out)}


def _tokens(usage: Any, name: str) -> int:
    value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
    return int(value or 0)


def cost_of(model: str, usage: Any) -> float:
    """US dollars for one reply, from its `usage`."""
    fresh, out = _tokens(usage, "input_tokens"), _tokens(usage, "output_tokens")
    read, write = _tokens(usage, "cache_read_input_tokens"), _tokens(usage, "cache_creation_input_tokens")
    r = rates(model)
    long = fresh + read + write > LONG_PROMPT
    rate_in, rate_out = (r["long_input"], r["long_output"]) if long else (r["input"], r["output"])
    return (fresh * rate_in + read * rate_in * CACHE_READ + write * rate_in * CACHE_WRITE + out * rate_out) / 1e6


class Meter:
    """The Claude calls of one audit, added up."""

    def __init__(self) -> None:
        self.model: str | None = None
        self.calls = self.input_tokens = self.output_tokens = 0
        self.cache_read_tokens = self.cache_write_tokens = 0
        self.cost_usd = 0.0
        self.google: dict[str, int] = {}             # Google requests by API: {"geocoding": 3}
        self.google_cost_inr = 0.0                   # of those, what went past the free allowance
        self._lock = threading.Lock()

    def add(self, model: str, usage: Any) -> float:
        cost = cost_of(model, usage)
        with self._lock:
            self.model = model
            self.calls += 1
            self.input_tokens += _tokens(usage, "input_tokens")
            self.output_tokens += _tokens(usage, "output_tokens")
            self.cache_read_tokens += _tokens(usage, "cache_read_input_tokens")
            self.cache_write_tokens += _tokens(usage, "cache_creation_input_tokens")
            self.cost_usd += cost
        return cost

    def add_google(self, api: str, cost_inr: float) -> None:
        with self._lock:
            self.google[api] = self.google.get(api, 0) + 1
            self.google_cost_inr += cost_inr

    @property
    def used(self) -> bool:
        return bool(self.calls or self.google)

    def summary(self) -> dict[str, Any]:
        return {"provider": "anthropic" if self.calls else None, "model": self.model, "calls": self.calls,
                "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "cache_read_tokens": self.cache_read_tokens, "cache_write_tokens": self.cache_write_tokens,
                "cost_usd": round(self.cost_usd, 6),
                "cost_inr": round(self.cost_usd * settings.decimal("USD_TO_INR", 96), 4),
                "google_requests": dict(self.google),
                # Requests past Google's free monthly allowance, paid from the trial credit.
                "google_cost_inr": round(self.google_cost_inr, 4)}


_current: contextvars.ContextVar[Meter | None] = contextvars.ContextVar("idf_usage_meter", default=None)


@contextmanager
def metered() -> Iterator[Meter]:
    """Count every Claude call made inside this block (in this thread) on one Meter."""
    meter = Meter()
    token = _current.set(meter)
    try:
        yield meter
    finally:
        _current.reset(token)


def record(model: str, usage: Any) -> float:
    """One Claude reply: onto the current audit's Meter, if there is one. Its cost."""
    meter = _current.get()
    return meter.add(model, usage) if meter is not None else cost_of(model, usage)


#: Google's price list (US dollars), the conservative global rates: each API is
#: free up to `free` requests a calendar month, then `usd_per_1000`. Paid
#: requests come out of the free-trial credit, never more than
#: GOOGLE_CREDIT_BUDGET_INR in all (see `google_allowed`).
GOOGLE_PRICES: dict[str, dict[str, float]] = {
    "geocoding": {"free": 10_000, "usd_per_1000": 5.00},
    "vision": {"free": 1_000, "usd_per_1000": 3.50},          # Web Detection
}
#: Requests stop at this share of the credit budget: room for our price list
#: and exchange rate being a little off from Google's bill.
GOOGLE_STOP_AT = 0.95
_google_lock = threading.Lock()


def google_budget_inr() -> float:
    return settings.decimal("GOOGLE_CREDIT_BUDGET_INR", 24000.0)


def google_spent_inr() -> float:
    """What our Google requests past the free allowance have cost, in all: the
    logged audits plus the running one."""
    meter = _current.get()
    return sum(float(l.get("google_cost_inr") or 0) for l in lines()) + (meter.google_cost_inr if meter else 0.0)


def google_next_cost_inr(api: str) -> float:
    """What one more request of this kind costs now: nothing inside this
    month's free allowance, its price past it."""
    price = GOOGLE_PRICES[api]
    if google_this_month(api) < price["free"]:
        return 0.0
    return price["usd_per_1000"] / 1000 * settings.decimal("USD_TO_INR", 96)


def google_allowed(api: str) -> tuple[bool, str]:
    """May one more request be made? Free ones always; paid ones while the
    credit spent stays under GOOGLE_STOP_AT of GOOGLE_CREDIT_BUDGET_INR."""
    cost = google_next_cost_inr(api)
    if cost == 0:
        return True, ""
    limit = google_budget_inr() * GOOGLE_STOP_AT
    spent = google_spent_inr()
    if spent + cost > limit:
        return False, (f"Google {api} stopped: this month's free {GOOGLE_PRICES[api]['free']:,} are used and the "
                       f"credit spent (₹{spent:,.0f}) has reached ₹{limit:,.0f}, "
                       f"{GOOGLE_STOP_AT:.0%} of GOOGLE_CREDIT_BUDGET_INR (₹{google_budget_inr():,.0f})")
    return True, ""


def record_google(api: str) -> float:
    """One Google request, onto the current audit's Meter, at what it cost (₹)."""
    with _google_lock:
        cost = google_next_cost_inr(api)
        meter = _current.get()
        if meter is not None:
            meter.add_google(api, cost)
    return cost


def google_this_month(api: str) -> int:
    """Google requests of this kind logged this month, plus the running audit's."""
    month = datetime.now().strftime("%Y-%m")
    logged = sum(int((l.get("google_requests") or {}).get(api, 0)) for l in lines() if l.get("month") == month)
    meter = _current.get()
    return logged + (meter.google.get(api, 0) if meter is not None else 0)


def log(audit_id: str, state: str, meter: Meter) -> None:
    """The audit's line in var/usage.jsonl."""
    now = datetime.now()
    line = {"audit_id": audit_id, "at": now.isoformat(timespec="seconds"), "month": now.strftime("%Y-%m"),
            "day": now.strftime("%Y-%m-%d"), "state": state, **meter.summary()}
    with _ledger_lock:
        with LEDGER.open("a", encoding="utf-8") as out:
            out.write(json.dumps(line) + "\n")


def lines() -> list[dict[str, Any]]:
    if not LEDGER.is_file():
        return []
    out = []
    for raw in LEDGER.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(raw))
        except ValueError:
            continue
    return out


def budget() -> float:
    return settings.decimal("ANTHROPIC_MONTHLY_BUDGET_USD", 10.0)


def spent(month: str | None = None) -> float:
    month = month or datetime.now().strftime("%Y-%m")
    return sum(float(l.get("cost_usd") or 0) for l in lines() if l.get("month") == month)


class BudgetReached(RuntimeError):
    """This month's tracked Claude spend has reached ANTHROPIC_MONTHLY_BUDGET_USD."""


def check_budget() -> None:
    limit, used = budget(), spent()
    if limit > 0 and used >= limit:
        raise BudgetReached(
            f"This month's Claude spend (${used:.2f}) has reached the limit of ${limit:.2f} "
            f"(ANTHROPIC_MONTHLY_BUDGET_USD), so this audit was not run. Raise the limit, or "
            f"submit it again next month.")


def report() -> dict[str, Any]:
    """This month and today, for GET /api/usage."""
    now = datetime.now()
    month, day = now.strftime("%Y-%m"), now.strftime("%Y-%m-%d")
    every = lines()

    def total(rows: list[dict[str, Any]]) -> dict[str, Any]:
        paid = [r for r in rows if r.get("calls")]
        cost = sum(float(r.get("cost_usd") or 0) for r in rows)
        return {"audits": len(rows), "claude_calls": sum(int(r.get("calls") or 0) for r in rows),
                "input_tokens": sum(int(r.get("input_tokens") or 0) for r in rows),
                "output_tokens": sum(int(r.get("output_tokens") or 0) for r in rows),
                "cost_usd": round(cost, 4),
                "average_per_audit_usd": round(cost / len(paid), 5) if paid else None}

    this_month = [r for r in every if r.get("month") == month]
    limit = budget()
    used = sum(float(r.get("cost_usd") or 0) for r in this_month)
    spent_google = sum(float(r.get("google_cost_inr") or 0) for r in every)
    google = {"credit_budget_inr": google_budget_inr(), "stops_at_inr": round(google_budget_inr() * GOOGLE_STOP_AT),
              "credit_spent_inr": round(spent_google, 2),
              "credit_left_inr": round(max(google_budget_inr() - spent_google, 0.0), 2),
              "this_month": {api: {"requests": sum(int((r.get("google_requests") or {}).get(api, 0))
                                                   for r in this_month),
                                   "free_allowance": int(price["free"])}
                             for api, price in GOOGLE_PRICES.items()}}
    return {"month": month, "this_month": total(this_month), "google": google,
            "today": total([r for r in every if r.get("day") == day]),
            "budget_usd": limit, "remaining_usd": round(max(limit - used, 0.0), 4),
            "last_audits": [{k: r.get(k) for k in ("audit_id", "at", "state", "calls", "input_tokens",
                                                     "output_tokens", "cost_usd")} for r in every[-10:]][::-1]}
