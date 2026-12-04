"""Claude as the model, and what each audit costs - with a fake Anthropic client:
no test calls the real API or spends money."""

import json
from types import SimpleNamespace

import pytest

from idf import claude, evidence, ocr, usage


def _usage(i, o, read=0, write=0):
    return SimpleNamespace(input_tokens=i, output_tokens=o, cache_read_input_tokens=read,
                           cache_creation_input_tokens=write)


def test_haiku_price_per_reply():
    # 12,000 in at $0.10/M + 2,000 out at $0.50/M = $0.0012 + $0.0010
    assert usage.cost_of("claude-haiku-5-5", _usage(12_000, 2_000)) == pytest.approx(0.0022)


def test_a_prompt_over_100k_tokens_is_priced_at_the_long_rate():
    assert usage.cost_of("claude-haiku-5-5", _usage(200_000, 1_000)) == pytest.approx(0.1 + 0.0025)


def test_cache_reads_and_writes_are_priced_from_the_input_rate():
    assert usage.cost_of("claude-haiku-5-5", _usage(0, 0, read=50_000)) == pytest.approx(0.0005)
    assert usage.cost_of("claude-haiku-5-5", _usage(0, 0, write=50_000)) == pytest.approx(0.00625)


def test_the_meter_adds_up_one_audits_calls_and_only_inside_its_block():
    usage.record("claude-haiku-5-5", _usage(5, 5))                  # no audit running: not counted
    with usage.metered() as meter:
        usage.record("claude-haiku-5-5", _usage(1_000, 100))
        usage.record("claude-haiku-5-5", _usage(3_000, 300))
    s = meter.summary()
    assert (s["calls"], s["input_tokens"], s["output_tokens"]) == (2, 4_000, 400)
    assert s["cost_usd"] == pytest.approx(0.0006)


def test_the_ledger_totals_the_month_and_the_budget_stops_claude(monkeypatch, tmp_path):
    monkeypatch.setattr(usage, "LEDGER", tmp_path / "usage.jsonl")
    monkeypatch.setenv("ANTHROPIC_MONTHLY_BUDGET_USD", "0.003")
    with usage.metered() as meter:
        usage.record("claude-haiku-5-5", _usage(12_000, 2_000))
    usage.log("1_aaaaaaaa", "ACCEPTED", meter)
    usage.check_budget()                                            # $0.0022 of $0.003: runs
    report = usage.report()
    assert report["this_month"]["audits"] == 1 and report["remaining_usd"] == pytest.approx(0.0008)
    assert report["last_audits"][0]["audit_id"] == "1_aaaaaaaa"
    usage.log("2_bbbbbbbb", "REJECTED", meter)
    with pytest.raises(usage.BudgetReached, match="reached the limit"):
        usage.check_budget()


class _FakeMessages:
    def __init__(self, reply):
        self.reply, self.sent = reply, []

    def create(self, **kwargs):
        self.sent.append(kwargs)
        return self.reply


def _fake_client(monkeypatch, text='{"shows": "yes"}', stop="end_turn"):
    reply = SimpleNamespace(stop_reason=stop, usage=_usage(2_000, 150),
                            content=[SimpleNamespace(type="thinking", thinking=""),
                                     SimpleNamespace(type="text", text=text)])
    messages = _FakeMessages(reply)
    monkeypatch.setattr(claude, "client", lambda: SimpleNamespace(messages=messages))
    return messages


def test_claude_is_asked_when_the_provider_is_anthropic(monkeypatch, tmp_path):
    from PIL import Image

    photo = tmp_path / "p.jpg"
    Image.new("RGB", (4000, 3000), "white").save(photo)
    monkeypatch.setenv("AI_PROVIDER", "anthropic")
    sent = _fake_client(monkeypatch)
    with usage.metered() as meter:
        answer = evidence.ask("Does it show a gym?", image=photo)
    assert answer == '{"shows": "yes"}'                             # the text block, not the thinking one
    request = sent.sent[0]
    assert request["model"] == "claude-haiku-5-5" and request["output_config"] == {"effort": "low"}
    image, text = request["messages"][0]["content"]
    assert image["type"] == "image" and text["text"] == "Does it show a gym?"
    import base64, io
    with Image.open(io.BytesIO(base64.b64decode(image["source"]["data"]))) as sent_photo:
        assert max(sent_photo.size) == claude.CLAUDE_MAX_SIDE      # scaled down: Claude would anyway
    assert meter.calls == 1 and meter.cost_usd == pytest.approx(0.000275)


def test_a_refusal_is_an_empty_answer_judged_unsure(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "anthropic")
    _fake_client(monkeypatch, text="", stop="refusal")
    assert evidence.ask("Is this a policy?") == ""
    assert evidence.parse("")["shows"] == "unsure"


def test_an_api_error_fails_the_audit(monkeypatch):
    import anthropic

    class Down:
        def create(self, **_):
            raise anthropic.APIConnectionError(request=None)

    monkeypatch.setenv("AI_PROVIDER", "anthropic")
    monkeypatch.setattr(claude, "client", lambda: SimpleNamespace(messages=Down()))
    with pytest.raises(ocr.ModelDidNotAnswer, match="did not answer"):
        evidence.ask("Is this a policy?")


def test_health_without_a_key_says_so(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setattr(claude, "_health", {})
    health = ocr.vlm_health()
    assert health["provider"] == "anthropic" and not health["up"] and "ANTHROPIC_API_KEY" in health["reason"]


def test_the_cost_is_never_in_the_answer_to_idf():
    from idf.audit import answer_body

    result = {"status": "approved", "score": 90, "comments": "", "checks": [], "model_answers": {},
              "usage": {"cost_usd": 0.002}}
    assert "usage" not in answer_body(result) and "usage" not in json.dumps(answer_body(result))


def test_google_is_free_first_then_paid_from_the_credit_until_the_budget(monkeypatch, tmp_path):
    monkeypatch.setattr(usage, "LEDGER", tmp_path / "usage.jsonl")
    monkeypatch.setenv("USD_TO_INR", "100")
    monkeypatch.setenv("GOOGLE_CREDIT_BUDGET_INR", "10")              # stops at ₹9.50
    monkeypatch.setitem(usage.GOOGLE_PRICES, "geocoding", {"free": 2, "usd_per_1000": 5.00})   # ₹0.50 each past 2
    with usage.metered() as meter:
        costs = []
        while usage.google_allowed("geocoding")[0]:
            costs.append(usage.record_google("geocoding"))
        allowed, why = usage.google_allowed("geocoding")
    assert costs[:2] == [0.0, 0.0] and costs[2] == pytest.approx(0.5)
    assert meter.google["geocoding"] == 2 + 19 and meter.google_cost_inr == pytest.approx(9.5)
    assert not allowed and "GOOGLE_CREDIT_BUDGET_INR" in why
    usage.log("1_aaaaaaaa", "ACCEPTED", meter)
    report = usage.report()["google"]
    assert report["credit_spent_inr"] == pytest.approx(9.5) and report["credit_left_inr"] == pytest.approx(0.5)
    assert report["this_month"]["geocoding"] == {"requests": 21, "free_allowance": 2}
    assert not usage.google_allowed("geocoding")[0]                    # still stopped once logged


def test_geocoding_is_not_asked_once_the_credit_budget_is_reached(monkeypatch):
    from idf import geocode

    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-test")
    monkeypatch.setattr(usage, "google_allowed", lambda api: (False, "stopped"))
    monkeypatch.setattr(geocode, "_cache", {})
    monkeypatch.setattr(geocode.requests, "get", lambda *a, **k: pytest.fail("Google must not be asked"))
    assert geocode.reverse(17.4, 78.3) is None
