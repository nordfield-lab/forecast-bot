"""Offline tests for the BOT_STATUS line (no network, no keys)."""
import json
from types import SimpleNamespace

import bot_helpers as bh


def test_status_counts_costs_and_errors(capsys, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    reports = [SimpleNamespace(price_estimate=0.1), SimpleNamespace(price_estimate=0.3),
               SimpleNamespace(price_estimate=None), ValueError("x"), ValueError("y"), TimeoutError()]
    llms = {"default": SimpleNamespace(model="openrouter/x/y"), "researcher": "asknews/news-summaries", "none": None}
    status = bh.build_bot_status("tournament", reports, llms, bh.openrouter_limit_remaining())
    assert status["questions_attempted"] == 6 and status["forecast_ok"] == 3 and status["errors"] == 3
    assert status["error_types"] == {"ValueError": 2, "TimeoutError": 1}
    assert status["cost_usd_total"] == 0.4 and status["cost_usd_per_question"] == 0.2
    assert status["models"] == {"default": "openrouter/x/y", "researcher": "asknews/news-summaries", "none": None}
    assert status["openrouter_limit_remaining"] is None
    bh.print_bot_status(status)
    line = capsys.readouterr().out.strip()
    assert line.startswith("BOT_STATUS ") and json.loads(line.removeprefix("BOT_STATUS "))["errors"] == 3


def test_empty_run():
    status = bh.build_bot_status("test_questions", [])
    assert status["questions_attempted"] == 0 and status["cost_usd_total"] is None
