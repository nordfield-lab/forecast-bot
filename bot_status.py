"""
One machine-readable status line per bot run:

    BOT_STATUS {"mode": "tournament", "seen": 4, "forecast": 3, "failed": 1, ...}

Monitoring reads it from the GitHub Actions log
(`gh run view <id> --log | grep BOT_STATUS`), so it must always be printed,
also when the run fails early. It never contains keys or tokens: only counts,
question URLs of failures, model names and the remaining OpenRouter credit.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Sequence

OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"
MAX_ERRORS_LISTED = 5
MAX_ERROR_CHARS = 200


def _model_config(llms: dict[str, Any] | None) -> dict[str, str | None]:
    """Model name per purpose. Drops every other field (keys, base URLs...)."""
    config: dict[str, str | None] = {}
    for purpose, value in (llms or {}).items():
        if isinstance(value, dict):
            config[purpose] = str(value.get("model")) if value.get("model") else None
        elif value is None:
            config[purpose] = None
        else:
            config[purpose] = str(value)
    return config


def _openrouter_credit(timeout: float = 10.0) -> dict[str, Any] | None:
    """Remaining credit of the OpenRouter key, or None if no key / not reachable."""
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key or key == "REPLACE_ME":
        return None
    try:
        import requests

        resp = requests.get(
            OPENROUTER_KEY_URL,
            headers={"Authorization": f"Bearer {key}"},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return {"error": f"HTTP {resp.status_code}"}
        data = resp.json().get("data", {})
        return {
            "limit": data.get("limit"),
            "limit_remaining": data.get("limit_remaining"),
            "usage": data.get("usage"),
            "is_free_tier": data.get("is_free_tier"),
        }
    except Exception as e:  # monitoring must never break the run
        return {"error": type(e).__name__}


def _short(text: str) -> str:
    text = " ".join(str(text).split())
    return text[:MAX_ERROR_CHARS]


def build_bot_status(
    run_mode: str,
    reports: Sequence[Any],
    llms: dict[str, Any] | None = None,
    error: str | None = None,
    published: bool | None = None,
    check_credit: bool = True,
) -> dict[str, Any]:
    from forecasting_tools import ForecastReport

    valid = [r for r in reports if isinstance(r, ForecastReport)]
    failed = [r for r in reports if isinstance(r, BaseException)]
    types = Counter(type(r.question).__name__ for r in valid)
    cost = sum((r.price_estimate or 0) for r in valid)
    minor_errors = sum(len(r.errors or []) for r in valid)

    status: dict[str, Any] = {
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": run_mode,
        "published": published,
        "seen": len(reports),
        "forecast": len(valid),
        "failed": len(failed),
        "minor_errors": minor_errors,
        "types": dict(types),
        "cost_usd": round(cost, 4),
        "cost_per_question_usd": round(cost / len(valid), 4) if valid else None,
        "minutes": round(sum((r.minutes_taken or 0) for r in valid), 2),
        "failures": [
            f"{type(e).__name__}: {_short(e)}" for e in failed[:MAX_ERRORS_LISTED]
        ],
        "models": _model_config(llms),
        "openrouter": _openrouter_credit() if check_credit else None,
        "run": os.getenv("GITHUB_RUN_ID"),
        "error": _short(error) if error else None,
    }
    return status


def emit_bot_status(*args: Any, **kwargs: Any) -> None:
    """Print the BOT_STATUS line. Never raises."""
    try:
        status = build_bot_status(*args, **kwargs)
    except Exception as e:
        status = {"error": f"bot_status failed: {type(e).__name__}"}
    print("BOT_STATUS " + json.dumps(status, sort_keys=True, default=str), flush=True)
