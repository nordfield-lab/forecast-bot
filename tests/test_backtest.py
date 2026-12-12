"""Offline tests for backtest.py (no network, no LLM)."""
from datetime import datetime, timezone

import backtest as bt
from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion
from forecasting_tools.data_models.multiple_choice_report import PredictedOption, PredictedOptionList

AFTER = datetime(2026, 9, 1, tzinfo=timezone.utc)


def binary(qid, res="yes", close=datetime(2026, 10, 1, tzinfo=timezone.utc), cp=0.7):
    return BinaryQuestion(question_text=f"Q{qid}?", id_of_question=qid, id_of_post=qid,
                          page_url=f"https://www.metaculus.com/questions/{qid}/",
                          resolution_string=res, close_time=close,
                          community_prediction_at_access_time=cp)


def mc(qid, res="B"):
    return MultipleChoiceQuestion(question_text=f"M{qid}?", id_of_question=qid, id_of_post=qid,
                                  options=["A", "B", "C"], resolution_string=res,
                                  close_time=datetime(2026, 10, 1, tzinfo=timezone.utc))


def test_selection_filters_and_mixes_types():
    qs = [binary(i) for i in range(1, 11)] + [mc(100), mc(101)]
    qs += [binary(50, res="annulled"), binary(51, close=datetime(2026, 8, 1, tzinfo=timezone.utc)), mc(102, res="Z")]
    picked = bt.select_backtest_questions(qs, 4, seed=1, resolved_after=AFTER)
    ids = {q.id_of_question for q in picked}
    assert len(picked) == 4
    assert {bt.question_kind(q) for q in picked} == {"binary", "multiple_choice"}
    assert not ids & {50, 51, 102}


def test_selection_is_deterministic_and_order_independent():
    qs = [binary(i) for i in range(1, 30)]
    a = bt.select_backtest_questions(qs, 5, seed=7, resolved_after=AFTER)
    b = bt.select_backtest_questions(list(reversed(qs)), 5, seed=7, resolved_after=AFTER)
    assert [q.id_of_question for q in a] == [q.id_of_question for q in b]


def test_binary_record_and_cp_baseline():
    rec = bt.record_for(binary(1, res="no", cp=0.2), 0.1)
    assert abs(rec["brier"] - 0.01) < 1e-9
    assert abs(rec["cp_brier"] - 0.04) < 1e-9
    assert abs(rec["p_outcome"] - 0.9) < 1e-9


def test_mc_record_and_errors():
    pred = PredictedOptionList(predicted_options=[PredictedOption(option_name="A", probability=0.2),
                                                  PredictedOption(option_name="B", probability=0.5),
                                                  PredictedOption(option_name="C", probability=0.3)])
    rec = bt.record_for(mc(5), pred)
    assert abs(rec["p_outcome"] - 0.5) < 1e-9 and rec["n_options"] == 3
    err = bt.record_for(mc(6), None, error="Boom")
    assert err["log_score"] is None and err["error"] == "Boom"


def test_summary_tables(tmp_path):
    recs = [bt.record_for(binary(1, "yes"), 0.8), bt.record_for(binary(2, "no"), 0.3), bt.record_for(mc(3), None, error="x")]
    md = bt.summarize(recs, {"seed": 1})
    assert "| bot | 2 |" in md and "always 50%" in md and "community prediction" in md and "ERR" in md
    bt.write_outputs(str(tmp_path / "r"), recs, {"seed": 1})
    assert (tmp_path / "r.csv").read_text().startswith("question_id")


def test_bot_prompt_date_override():
    from main import FallTemplateBot2026

    bot = FallTemplateBot2026(llms={"researcher": "no_research"}, publish_reports_to_metaculus=False)
    assert bot._today_str() == datetime.now().strftime("%Y-%m-%d")
    bot.as_of_date = datetime(2026, 10, 1)
    assert bot._today_str() == "2026-10-01"


def test_pool_diagnostics():
    qs = [binary(1), binary(2, res="annulled"), binary(3, close=datetime(2026, 8, 1, tzinfo=timezone.utc))]
    d = bt.pool_diagnostics(qs, AFTER)
    assert d["reasons"] == {"kept": 1, "not_scorable": 1, "closed_before_cutoff": 1}
    assert d["unscorable_resolutions"] == {"annulled": 1}


def test_summary_explains_hidden_resolutions():
    meta = {"pool_diagnostics": bt.pool_diagnostics([binary(1, res=None)], AFTER)}
    assert "benchmarking data tier" in bt.summarize([], meta)
