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


def _hidden(qid, qtype, scores):
    # Shape the API returns today: resolution withheld, score_data present.
    return {"id": qid, "type": qtype, "title": f"q{qid}", "status": "resolved",
            "my_forecasts": {"latest": {"forecast_values": [0.4, 0.6]}, "score_data": scores}}


def test_hidden_resolution_is_not_counted_as_annulled():
    q = _hidden(20, "binary", {"peer_score": -3.0})
    rec = er.record_for(_post(q), q)
    assert rec["resolution_status"] == "hidden" and rec["brier"] is None
    assert er.rank_score(rec) == ("peer_score", -3.0)
    a = {"id": 21, "type": "binary", "resolution": "ambiguous", "my_forecasts": {"latest": {"forecast_values": [0.5, 0.5]}}}
    assert er.record_for(_post(a), a)["resolution_status"] == "annulled"


def test_rank_prefers_spot_peer_score():
    q = _hidden(22, "numeric", {"baseline_score": 10.0, "spot_peer_score": 2.0})
    assert er.rank_score(er.record_for(_post(q), q)) == ("spot_peer_score", 2.0)


def test_summary_scores_from_metaculus_when_resolutions_hidden():
    qs = [_hidden(30, "binary", {"peer_score": 4.0}), _hidden(31, "binary", {"peer_score": -8.0}),
          _hidden(32, "numeric", {"peer_score": 1.0}), _hidden(33, "multiple_choice", {})]
    recs = [er.record_for(_post(q, pid=q["id"]), q) for q in qs]
    text = er.summarize(recs, "bot", None)
    assert "resolution hidden by the API: 4" in text and "annulled/ambiguous: 0" in text
    assert "With Metaculus score data: 3" in text
    assert "| peer_score | -1.00 (3) |" in text  # all-types mean, then per type
    assert "-2.00 (2)" in text and "1.00 (1)" in text
    assert "Sum of peer_score (tournament ranking is a sum): -3.0 over 3 questions" in text
    worst = text.split("## Worst questions by Metaculus score")[1]
    assert worst.index("q31") < worst.index("q30")  # most negative first
