"""Offline tests for the optional multi-model forecaster ensemble (no network, no keys)."""
import asyncio
from types import SimpleNamespace

import pytest

import bot_helpers as bh


def test_no_ensemble_by_default(monkeypatch):
    monkeypatch.delenv("BOT_MODEL_FORECASTERS", raising=False)
    assert bh.forecaster_models() == []
    assert bh.forecaster_purposes({"default": 1, "parser": 2}) == ["default"]
    assert bh.forecaster_purposes(None) == ["default"]


def test_models_parsed_and_capped(monkeypatch):
    monkeypatch.setenv("BOT_MODEL_FORECASTERS", " a/x , b/y,,c/z ")
    assert bh.forecaster_models() == ["a/x", "b/y", "c/z"]
    monkeypatch.setenv("BOT_MODEL_FORECASTERS", ",".join(f"m{i}" for i in range(6)))
    with pytest.raises(ValueError):
        bh.forecaster_models()


def test_configured_llms_adds_forecasters(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("BOT_MODEL_FORECASTERS", "openrouter/a/x,openrouter/b/y")
    llms = bh.configured_llms()
    assert llms["forecaster_1"].model == "openrouter/a/x"
    assert llms["forecaster_2"].model == "openrouter/b/y"
    assert "default" in llms and "parser" in llms
    assert bh.forecaster_purposes(llms) == ["forecaster_1", "forecaster_2"]


def test_purposes_sorted_numerically():
    llms = {f"forecaster_{i}": i for i in (10, 2, 1)}
    assert bh.forecaster_purposes(llms) == ["forecaster_1", "forecaster_2", "forecaster_10"]


def test_rotation_round_robin():
    r = bh.ForecasterRotation(["f1", "f2", "f3"])
    assert [r.next_purpose() for _ in range(5)] == ["f1", "f2", "f3", "f1", "f2"]
    assert r.is_ensemble
    single = bh.ForecasterRotation(["default"])
    assert not single.is_ensemble and single.next_purpose() == "default"
    with pytest.raises(ValueError):
        bh.ForecasterRotation([])


class _FakeLlm:
    def __init__(self, model):
        self.model = model

    async def invoke(self, prompt):
        return f"answer from {self.model}"


def _bot_with(llms):
    from main import FallTemplateBot2026

    bot = FallTemplateBot2026.__new__(FallTemplateBot2026)  # no network / no init side effects
    bot._llms = llms
    bot.get_llm = lambda purpose, kind=None: llms[purpose]
    return bot


def test_invoke_forecaster_single_model_unchanged():
    bot = _bot_with({"default": _FakeLlm("d")})
    out = asyncio.run(bot._invoke_forecaster("p"))
    assert out == "answer from d"


def test_invoke_forecaster_ensemble_labels_model():
    bot = _bot_with({"default": _FakeLlm("d"), "forecaster_1": _FakeLlm("a"), "forecaster_2": _FakeLlm("b")})

    async def five():
        return await asyncio.gather(*(bot._invoke_forecaster("p") for _ in range(5)))

    outs = asyncio.run(five())
    models = [o.splitlines()[0] for o in outs]
    assert models == ["[Ensemble member: a]", "[Ensemble member: b]"] * 2 + ["[Ensemble member: a]"]
    assert all("answer from" in o for o in outs)
