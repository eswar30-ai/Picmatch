"""Claude (the Anthropic API) as the vision model: the same prompts as Ollama,
the same JSON answer, one call per evidence file.

AI_PROVIDER=anthropic selects it; ANTHROPIC_API_KEY and ANTHROPIC_MODEL
(claude-haiku-5-5) say which account and model. Every reply's token count goes
to `usage`, which prices it and keeps the audit's total.

Haiku 5.5 thinks before answering unless told not to; thinking is billed as
output. ANTHROPIC_EFFORT (low by default) keeps it short: these are yes / no /
unsure judgements with one sentence of reason, not hard problems.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from idf import settings, usage
from idf.helpers import _photo_for_model
from idf.ocr import ModelDidNotAnswer

#: Longest side of a photo sent to Claude. Claude scales anything larger down
#: to about this itself, so sending more only costs upload time.
CLAUDE_MAX_SIDE = 1568
#: Room for thinking and the JSON answer (a few hundred tokens).
MAX_TOKENS = 4096

_client = None
_client_lock = threading.Lock()
_health: dict[str, Any] = {}
_health_at = 0.0
HEALTH_SECONDS = 60


def model() -> str:
    return settings.value("ANTHROPIC_MODEL", "claude-haiku-5-5").strip() or "claude-haiku-5-5"


def client():
    global _client
    with _client_lock:
        if _client is None:
            import anthropic

            _client = anthropic.Anthropic(api_key=settings.value("ANTHROPIC_API_KEY").strip(),
                                          timeout=float(settings.number("ANTHROPIC_TIMEOUT", 120)),
                                          max_retries=2)
        return _client


def health() -> dict[str, Any]:
    """Is the key there and accepted, and is the model available? Asked before
    each audit; the answer is kept for a minute (the models list is free, but
    an uptime check every few seconds need not ask it every time)."""
    global _health, _health_at
    if _health and time.time() - _health_at < HEALTH_SECONDS:
        return dict(_health)
    name = model()
    base = {"provider": "anthropic", "model": name, "base": "api.anthropic.com"}
    if not settings.value("ANTHROPIC_API_KEY").strip():
        return {**base, "up": False, "model_present": False, "reason": "ANTHROPIC_API_KEY is not set in .env"}
    import anthropic

    try:
        client().models.retrieve(name)
        answer = {**base, "up": True, "model_present": True, "reason": None}
    except anthropic.AuthenticationError:
        answer = {**base, "up": False, "model_present": False,
                  "reason": "Anthropic refused ANTHROPIC_API_KEY (check the key in .env)"}
    except anthropic.NotFoundError:
        answer = {**base, "up": True, "model_present": False,
                  "reason": f"{name} is not available to this Anthropic account"}
    except anthropic.APIError as exc:
        return {**base, "up": False, "model_present": False,
                "reason": f"The Anthropic API is not reachable ({type(exc).__name__})"}
    _health, _health_at = answer, time.time()
    return dict(answer)


def ask(prompt: str, image: Path | None = None) -> str:
    """One Claude call; its text, or `ModelDidNotAnswer`. A refusal is an empty
    answer, which the caller reads as `unsure` (not judged)."""
    import anthropic

    name = model()
    content: list[dict[str, Any]] = []
    if image is not None:
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": _photo_for_model(image, max_side=CLAUDE_MAX_SIDE)}})
    content.append({"type": "text", "text": prompt})
    what = "this photo" if image is not None else "this document"
    try:
        response = client().messages.create(
            model=name, max_tokens=MAX_TOKENS,
            thinking={"type": "adaptive"},
            output_config={"effort": settings.value("ANTHROPIC_EFFORT", "low").strip() or "low"},
            messages=[{"role": "user", "content": content}])
    except anthropic.AuthenticationError as exc:
        raise ModelDidNotAnswer("Anthropic refused ANTHROPIC_API_KEY, so the audit was not run. "
                                "Check the key in .env, then submit it again.") from exc
    except anthropic.RateLimitError as exc:
        raise ModelDidNotAnswer(f"Anthropic's rate limit was reached, so {what} was not judged. "
                                "Submit the audit again in a minute.") from exc
    except anthropic.APIStatusError as exc:
        raise ModelDidNotAnswer(f"Anthropic answered {exc.status_code} for {what}, so it was not judged "
                                f"({exc.message}). Submit the audit again.") from exc
    except anthropic.APIError as exc:
        raise ModelDidNotAnswer(f"The Anthropic API did not answer ({type(exc).__name__}), so {what} was "
                                "not judged. Check the internet connection, then submit the audit again.") from exc
    usage.record(name, response.usage)
    if response.stop_reason == "refusal":
        return ""
    return "".join(block.text for block in response.content if block.type == "text")
