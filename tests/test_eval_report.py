"""Offline tests for eval_report.py (no network)."""
import math

import eval_report as er


def _post(qjson, pid=1):
    return {"id": pid, "title": "t", "question": qjson}


def test_binary_record_scores():
    q = {"id": 10, "type": "binary", "resolution": "yes", "status": "resolved",
         "my_forecasts": {"history": [{"forecast_values": [0.3, 0.7]}], "latest": {"forecast_values": [0.3, 0.7]},
                          "score_data": {"peer_score": 5.0, "note": "x"}}}
    rec = er.record_for(_post(q), q)
    assert rec["p_yes"] == 0.7
    assert math.isclose(rec["brier"], 0.09)
    assert math.isclose(rec["log_score"], math.log(0.7))
    assert rec["metaculus_peer_score"] == 5.0 and "metaculus_note" not in rec


def test_annulled_not_scored():
    q = {"id": 11, "type": "binary", "resolution": "annulled", "my_forecasts": {"latest": {"forecast_values": [0.5, 0.5]}}}
    rec = er.record_for(_post(q), q)
    assert rec["scored"] is False and rec["brier"] is None


def test_multiple_choice_probability():
    q = {"id": 12, "type": "multiple_choice", "resolution": "B", "options": ["A", "B", "C"],
         "my_forecasts": {"latest": {"forecast_values": [0.2, 0.5, 0.3]}}}
    rec = er.record_for(_post(q), q)
    assert rec["p_outcome"] == 0.5


def test_group_posts_unpacked_and_summary():
    post = {"id": 2, "group_of_questions": {"questions": [{"id": 1}, {"id": 2}]}}
    assert len(er.questions_in_post(post)) == 2
    assert "No resolved questions" in er.summarize([], "bot", None)
    q = {"id": 13, "type": "binary", "resolution": "no", "my_forecasts": {"latest": {"forecast_values": [0.9, 0.1]}}}
    text = er.summarize([er.record_for(_post(q), q)], "bot", "x")
    assert "mean Brier = 0.0100" in text
