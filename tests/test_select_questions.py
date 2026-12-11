"""Offline tests for the test-mode question cap."""
import bot_helpers as bh


class Binary:  # stand-ins for forecasting_tools question classes
    pass


class Numeric:
    pass


class MultipleChoice:
    pass


def test_round_robin_covers_all_types():
    qs = [Binary() for _ in range(10)] + [Numeric() for _ in range(3)] + [MultipleChoice()]
    picked = bh.select_test_questions(qs, 4)
    assert len(picked) == 4
    assert {type(q).__name__ for q in picked} == {"Binary", "Numeric", "MultipleChoice"}


def test_no_cap_or_small_list_returns_all():
    qs = [Binary(), Numeric()]
    assert bh.select_test_questions(qs, None) == qs
    assert bh.select_test_questions(qs, 5) == qs


def test_env_cap(monkeypatch):
    monkeypatch.delenv("BOT_TEST_MAX_QUESTIONS", raising=False)
    assert bh.max_test_questions() == bh.DEFAULT_TEST_MAX_QUESTIONS
    monkeypatch.setenv("BOT_TEST_MAX_QUESTIONS", "0")
    assert bh.max_test_questions() is None
    monkeypatch.setenv("BOT_TEST_MAX_QUESTIONS", "3")
    assert bh.max_test_questions() == 3
    monkeypatch.setenv("BOT_TEST_MAX_QUESTIONS", "abc")
    assert bh.max_test_questions() == bh.DEFAULT_TEST_MAX_QUESTIONS
