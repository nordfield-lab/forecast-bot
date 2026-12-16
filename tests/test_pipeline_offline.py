"""Offline end-to-end test of the forecasting pipeline (no network, no keys, no publishing).

The real `FallTemplateBot2026` runs `forecast_questions` on synthetic questions of every type
(binary, multiple choice, continuous numeric, discrete numeric, date). Research, the forecaster
LLM and the structured-output parser are replaced by deterministic fakes, so this exercises our
prompts, parsing glue, library aggregation (median over 5 predictions), CDF construction and the
report explanation -- the parts that must work the first time a real key is available.
"""
import asyncio
from datetime import datetime, timedelta, timezone

import pytest

import main
from forecasting_tools import (
    BinaryPrediction,
    BinaryQuestion,
    DatePercentile,
    DateQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
)

PCTS = [0.1, 0.2, 0.4, 0.6, 0.8, 0.9]
NOW = datetime(2026, 12, 16, tzinfo=timezone.utc)


def _common(i, **kw):
    return dict(
        question_text=f"Synthetic question {i}?",
        id_of_post=900000 + i,
        id_of_question=900000 + i,
        page_url=f"https://example.invalid/q/{i}",
        resolution_criteria="Resolves per the synthetic criteria.",
        fine_print="",
        background_info="Offline test question.",
        **kw,
    )


def _questions():
    return [
        BinaryQuestion(**_common(1)),
        MultipleChoiceQuestion(**_common(2), options=["Red", "Green", "Blue"]),
        NumericQuestion(**_common(3), lower_bound=0.0, upper_bound=100.0,
                        open_lower_bound=False, open_upper_bound=True, unit_of_measure="units"),
        NumericQuestion(**_common(4), lower_bound=-0.5, upper_bound=10.5,
                        open_lower_bound=False, open_upper_bound=False, cdf_size=12,
                        unit_of_measure="goals"),
        DateQuestion(**_common(5), lower_bound=NOW, upper_bound=NOW + timedelta(days=365),
                     open_lower_bound=False, open_upper_bound=True),
    ]


class _Fakes:
    """Deterministic forecaster + parser. Each forecaster call is numbered; the parser maps
    the number in the reasoning to a slightly different prediction so aggregation is exercised."""

    def __init__(self, fail_type=None):
        self.calls = 0
        self.prompts = []
        self.fail_type = fail_type

    async def invoke(self, prompt):
        self.calls += 1
        self.prompts.append(prompt)
        return f"call={self.calls}\nSynthetic rationale.\nFinal answer below."

    async def structure_output(self, text=None, output_type=None, *args, text_to_structure=None, **kwargs):
        text = text if text is not None else text_to_structure
        n = int(text.split("call=")[1].split()[0])
        if self.fail_type is not None and output_type == self.fail_type:
            raise ValueError("parser could not find an explicit answer")
        if output_type == BinaryPrediction:
            return BinaryPrediction(prediction_in_decimal=[0.995, 0.3, 0.4, 0.5, 0.6][(n - 1) % 5])
        if output_type == PredictedOptionList:
            return PredictedOptionList(predicted_options=[
                PredictedOption(option_name="Red", probability=0.5),
                PredictedOption(option_name="Green", probability=0.3),
                PredictedOption(option_name="Blue", probability=0.2),
            ])
        if output_type == list[Percentile]:
            question = kwargs.get("additional_instructions", "")
            base = 2.0 if "goals" in question else 20.0
            step = 1.0 if "goals" in question else 10.0
            return [Percentile(percentile=p, value=base + step * i + 0.1 * n) for i, p in enumerate(PCTS)]
        if output_type == list[DatePercentile]:
            return [DatePercentile(percentile=p, value=NOW + timedelta(days=30 * (i + 1) + n))
                    for i, p in enumerate(PCTS)]
        raise AssertionError(f"unexpected output type {output_type}")


def _run(monkeypatch, questions, fakes):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-offline-test")
    monkeypatch.delenv("BOT_MODEL_FORECASTERS", raising=False)
    monkeypatch.setattr(main, "structure_output", fakes.structure_output)

    bot = main.FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=5,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=False,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=False,
        extra_metadata_in_explanation=True,
        llms=main.configured_llms(),
    )

    async def fake_research(question):
        return "Synthetic research summary."

    async def fake_invoke(prompt):
        return await fakes.invoke(prompt)

    async def fake_summary(question, research):
        return "Synthetic summary."

    monkeypatch.setattr(bot, "run_research", fake_research)
    monkeypatch.setattr(bot, "summarize_research", fake_summary)
    monkeypatch.setattr(bot, "_invoke_forecaster", fake_invoke)
    return asyncio.run(bot.forecast_questions(questions, return_exceptions=True))


def test_every_question_type_produces_a_valid_forecast(monkeypatch):
    fakes = _Fakes()
    questions = _questions()
    reports = _run(monkeypatch, questions, fakes)

    errors = [r for r in reports if isinstance(r, BaseException)]
    assert not errors, errors
    assert len(reports) == len(questions)
    assert fakes.calls == 5 * len(questions)  # 5 predictions per question, none skipped

    binary, mc, numeric, discrete, date = reports
    # Binary: clamped to [0.01, 0.99] per prediction, then median aggregated.
    assert 0.01 <= binary.prediction <= 0.99
    assert binary.prediction == pytest.approx(0.5)
    # Multiple choice: every option present, probabilities sum to 1.
    probs = {o.option_name: o.probability for o in mc.prediction.predicted_options}
    assert set(probs) == {"Red", "Green", "Blue"}
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-6)
    # Numeric / discrete / date: a valid, strictly increasing CDF of the size the API expects.
    for report, size in ((numeric, 201), (discrete, 12), (date, 201)):
        assert isinstance(report.prediction, NumericDistribution)
        cdf = [p.percentile for p in report.prediction.get_cdf()]
        assert len(cdf) == size
        assert all(b > a for a, b in zip(cdf, cdf[1:]))
        assert 0.0 <= cdf[0] and cdf[-1] <= 1.0


def test_prompts_contain_question_context_and_today(monkeypatch):
    fakes = _Fakes()
    _run(monkeypatch, _questions(), fakes)
    for prompt in fakes.prompts:
        assert "Resolves per the synthetic criteria." in prompt
        assert "Synthetic research summary." in prompt
        assert "Today is " in prompt
    numeric_prompts = [p for p in fakes.prompts if "Units for answer: units" in p]
    assert numeric_prompts and "can not be lower than 0.0" in numeric_prompts[0]
    assert "likely not higher than 100.0" in numeric_prompts[0]


def test_explanation_carries_real_reasoning(monkeypatch):
    reports = _run(monkeypatch, _questions()[:1], _Fakes())
    assert "Synthetic rationale." in reports[0].explanation


def test_parser_failure_is_returned_not_raised(monkeypatch):
    # A question whose every prediction fails to parse must come back as an exception
    # (counted by BOT_STATUS), while the other questions still get forecasts.
    reports = _run(monkeypatch, _questions()[:2], _Fakes(fail_type=BinaryPrediction))
    assert isinstance(reports[0], BaseException)
    assert not isinstance(reports[1], BaseException)
