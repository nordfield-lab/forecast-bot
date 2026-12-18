"""Offline tests for the BOT_TOURNAMENT_IDS override."""
import bot_helpers as bh

DEFAULTS = [33121, "minibench"]


def test_defaults_without_env(monkeypatch):
    monkeypatch.delenv("BOT_TOURNAMENT_IDS", raising=False)
    assert bh.tournament_targets(DEFAULTS) == [33121, "minibench"]


def test_env_override_ids_and_slugs(monkeypatch):
    monkeypatch.setenv("BOT_TOURNAMENT_IDS", " spring-futureeval-2027 , 33300,,minibench ")
    assert bh.tournament_targets(DEFAULTS) == ["spring-futureeval-2027", 33300, "minibench"]


def test_duplicates_dropped(monkeypatch):
    monkeypatch.setenv("BOT_TOURNAMENT_IDS", "minibench,MiniBench,33300,33300")
    assert bh.tournament_targets(DEFAULTS) == ["minibench", 33300]


def test_blank_env_uses_defaults(monkeypatch):
    monkeypatch.setenv("BOT_TOURNAMENT_IDS", " , ,")
    assert bh.tournament_targets(DEFAULTS) == DEFAULTS


def test_url():
    assert bh.tournament_url("minibench") == "https://www.metaculus.com/tournament/minibench/"
