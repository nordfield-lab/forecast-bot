"""Offline tests for the BOT_STATUS line (no network, no keys)."""
import json
from types import SimpleNamespace

import bot_helpers as bh


def test_status_counts_costs_and_errors(capsys, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    reports = [SimpleNamespace(price_estimate=0.1), SimpleNamespace(price_estimate=0.3),
               SimpleNamespace(price_estimate=None), ValueError("x"), ValueError("y"), TimeoutError()]
    llms = {"default": SimpleNamespace(model="openrouter/x/y"), "researcher": "asknews/news-summaries", "none": None}
    status = bh.build_bot_status("tournament", reports, llms, bh.openrouter_key_status(),
                                 {"usage": 2.5, "limit": 5.0, "limit_remaining": 2.5})
    assert status["questions_attempted"] == 6 and status["forecast_ok"] == 3 and status["errors"] == 3
    assert status["error_types"] == {"ValueError": 2, "TimeoutError": 1}
    assert status["cost_usd_total"] == 0.4 and status["cost_usd_per_question"] == 0.2
    assert status["models"] == {"default": "openrouter/x/y", "researcher": "asknews/news-summaries", "none": None}
    assert status["openrouter_limit_remaining"] == 2.5 and status["openrouter_usage_usd_this_run"] is None
    bh.print_bot_status(status)
    line = capsys.readouterr().out.strip()
    assert line.startswith("BOT_STATUS ") and json.loads(line.removeprefix("BOT_STATUS "))["errors"] == 3


def test_empty_run():
    status = bh.build_bot_status("test_questions", [])
    assert status["questions_attempted"] == 0 and status["cost_usd_total"] is None


def test_usage_delta():
    status = bh.build_bot_status("x", [], None, {"usage": 1.0}, {"usage": 1.25, "limit_remaining": 3.75})
    assert status["openrouter_usage_usd_this_run"] == 0.25


def test_configured_llms(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert bh.configured_llms() is None
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("BOT_MODEL_RESEARCHER", "asknews/news-summaries")
    llms = bh.configured_llms()
    assert llms["default"].model == bh.DEFAULT_OPENROUTER_MODELS["default"]
    assert llms["researcher"] == "asknews/news-summaries"
    assert llms["parser"].model == bh.DEFAULT_OPENROUTER_MODELS["parser"]
