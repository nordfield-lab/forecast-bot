"""
Runtime helpers for the template bot: environment validation, startup/result
banners, and suppression of noisy upstream warnings.

Kept separate from main.py so that file can focus on the bot's forecasting
logic. main_with_no_framework.py keeps its own inline copies on purpose --
it's meant to be a single-file reference implementation.
"""
from __future__ import annotations

import logging
import os
import sys
import warnings
from typing import Any, Sequence


# Placeholder values shipped in .env.template. If a real env var still equals
# one of these the user forgot to replace it; we'd rather fail loudly here than
# inside the SDK three layers down.
_PLACEHOLDER_ENV_VALUES = {
    "1234567890",
    "REPLACE_ME",
    "your-token-here",
    "your-api-key-here",
}


def _is_real_env(name: str) -> bool:
    val = os.getenv(name)
    return bool(val and val.strip() and val.strip() not in _PLACEHOLDER_ENV_VALUES)


def silence_noisy_dependencies() -> None:
    """
    Quiet warnings from transitive deps that fire on import and confuse new
    users. Must be called *before* importing forecasting_tools.
    """
    warnings.filterwarnings(
        "ignore", message=r".*does not support cost tracking.*"
    )
    logging.getLogger("forecasting_tools.ai_models.model_tracker").setLevel(
        logging.ERROR
    )
    # Streamlit installs its own logger hierarchy; suppress via its own API.
    try:
        from streamlit.logger import set_log_level

        set_log_level("error")
    except ImportError:
        pass
    # LiteLLM is verbose at INFO; its WARNING level is enough for us.
    litellm_logger = logging.getLogger("LiteLLM")
    litellm_logger.setLevel(logging.WARNING)
    litellm_logger.propagate = False


def check_environment(strict: bool = True) -> None:
    """
    Verify METACULUS_TOKEN and at least one LLM key are set. On failure with
    strict=True, exits the process with a non-zero status.
    """
    problems: list[str] = []

    if not _is_real_env("METACULUS_TOKEN"):
        problems.append(
            "METACULUS_TOKEN is missing or still a placeholder. "
            "Get one at https://www.metaculus.com/futureeval/participate/"
        )

    has_llm_key = any(
        _is_real_env(k)
        for k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")
    )
    if not has_llm_key:
        problems.append(
            "No LLM key set. Set OPENROUTER_API_KEY, OPENAI_API_KEY or "
            "ANTHROPIC_API_KEY (free OpenRouter credits: "
            "https://forms.gle/aQdYMq9Pisrf1v7d8). The Metaculus LLM proxy that "
            "the bot used to fall back to is no longer available."
        )

    if problems:
        print("❌  Setup problems:")
        for p in problems:
            print(f"    • {p}")
        if strict:
            sys.exit(1)


def print_startup_banner(run_mode: str, will_publish: bool) -> None:
    publish = "publish=yes" if will_publish else "publish=no (dry run)"
    print(f"🤖  Running mode={run_mode}, {publish}\n")


def print_run_summary_banner(
    forecast_reports: Sequence[Any],
    will_publish: bool,
    tournament_url: str | None = None,
) -> None:
    """
    End-of-run summary printed via print() (not logger) so it survives log
    filtering. Shows count, per-question URLs, and any failure tracebacks.
    If tournament_url is given, it's included as a footer link.
    """
    # Lazy import so this module is usable in contexts where forecasting_tools
    # isn't installed (e.g. unit tests of the banner format).
    from forecasting_tools import ForecastReport

    valid = [r for r in forecast_reports if isinstance(r, ForecastReport)]
    exceptions = [r for r in forecast_reports if isinstance(r, BaseException)]
    banner = "=" * 80

    print()
    print(banner)

    if not forecast_reports:
        print("ℹ️   No new questions to forecast on this run.")
        print(banner)
        print()
        return

    if valid and not exceptions:
        verb = "submitted" if will_publish else "produced (dry run)"
        print(f"🎉  Bot {verb} {len(valid)} forecast(s).")
    elif valid and exceptions:
        print(
            f"⚠️   Partial — {len(valid)} succeeded, {len(exceptions)} failed."
        )
    else:
        print(f"❌  All {len(exceptions)} attempt(s) failed.")

    if valid:
        print()
        for r in valid:
            note = f"  (with {len(r.errors)} minor error(s))" if r.errors else ""
            print(f"  ✅ {r.question.page_url}{note}")
        if will_publish and tournament_url:
            print(f"\n  Tournament: {tournament_url}")

    if exceptions:
        print()
        for exc in exceptions:
            msg = str(exc)
            if len(msg) > 200:
                msg = msg[:200] + "..."
            print(f"  ❌ {type(exc).__name__}: {msg}")

    print(banner)
    print()


def openrouter_key_status() -> dict[str, float | None] | None:
    """
    Usage and remaining credit of the OpenRouter key (GET /api/v1/key), or None when
    there is no key or the call fails. Never logs the key itself.
    """
    if not _is_real_env("OPENROUTER_API_KEY"):
        return None
    try:
        import requests

        response = requests.get(
            "https://openrouter.ai/api/v1/key",
            headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY'].strip()}"},
            timeout=20,
        )
        response.raise_for_status()
        data = response.json().get("data") or {}
        return {k: (float(data[k]) if data.get(k) is not None else None) for k in ("usage", "limit", "limit_remaining")}
    except Exception:  # noqa: BLE001 - status reporting must never break a run
        return None


# Models used when an OpenRouter key is present. Override any of them without a code
# change through repository variables (env): BOT_MODEL_DEFAULT, BOT_MODEL_RESEARCHER,
# BOT_MODEL_SUMMARIZER, BOT_MODEL_PARSER. "researcher" may also be a non-LLM researcher
# name understood by main.py (e.g. "asknews/news-summaries", "no_research").
DEFAULT_OPENROUTER_MODELS = {
    "default": "openrouter/openai/gpt-6.2-sol",
    "researcher": "openrouter/openai/gpt-6.1-terra:online",
    "summarizer": "openrouter/openai/gpt-6-luna",
    "parser": "openrouter/openai/gpt-6-luna",
}
_NON_LLM_RESEARCHERS = ("asknews/", "smart-searcher/", "keenable", "no_research", "None")


def configured_llms() -> dict[str, Any] | None:
    """
    The bot's llms= mapping, or None to keep the library defaults (no OpenRouter key).
    """
    if not _is_real_env("OPENROUTER_API_KEY"):
        return None
    from forecasting_tools import GeneralLlm

    llms: dict[str, Any] = {}
    for purpose, default_model in DEFAULT_OPENROUTER_MODELS.items():
        model = (os.getenv(f"BOT_MODEL_{purpose.upper()}") or default_model).strip()
        if purpose == "researcher" and model.startswith(_NON_LLM_RESEARCHERS):
            llms[purpose] = model
        else:
            llms[purpose] = GeneralLlm(model=model, temperature=0.3, timeout=180, allowed_tries=3)
    for i, model in enumerate(forecaster_models(), start=1):
        llms[f"{FORECASTER_PREFIX}{i}"] = GeneralLlm(
            model=model, temperature=0.3, timeout=180, allowed_tries=3
        )
    return llms


# Optional multi-model ensemble. BOT_MODEL_FORECASTERS="model_a,model_b,model_c" adds the
# llm purposes forecaster_1..N and the bot rotates through them, one model per prediction
# (with predictions_per_research_report=5 and 3 models: a,b,c,a,b). The library then
# aggregates all predictions as usual (median / median CDF). Empty or unset = only the
# "default" model is used (the behaviour before this option existed).
FORECASTER_PREFIX = "forecaster_"
MAX_FORECASTERS = 5


def forecaster_models() -> list[str]:
    raw = os.getenv("BOT_MODEL_FORECASTERS") or ""
    models = [m.strip() for m in raw.split(",") if m.strip()]
    if len(models) > MAX_FORECASTERS:
        raise ValueError(
            f"BOT_MODEL_FORECASTERS lists {len(models)} models; the maximum is {MAX_FORECASTERS}"
        )
    return models


def forecaster_purposes(llms: dict[str, Any] | None) -> list[str]:
    """The ensemble's llm purposes in order, or ["default"] when no ensemble is configured."""
    names = sorted(
        (k for k in (llms or {}) if k.startswith(FORECASTER_PREFIX)),
        key=lambda k: int(k.removeprefix(FORECASTER_PREFIX)),
    )
    return names or ["default"]


class ForecasterRotation:
    """Round-robin over the ensemble's purposes. Synchronous, so it is safe under asyncio."""

    def __init__(self, purposes: Sequence[str]):
        if not purposes:
            raise ValueError("ForecasterRotation needs at least one purpose")
        self._purposes = list(purposes)
        self._next = 0

    @property
    def is_ensemble(self) -> bool:
        return len(self._purposes) > 1

    def next_purpose(self) -> str:
        purpose = self._purposes[self._next % len(self._purposes)]
        self._next += 1
        return purpose


def build_bot_status(
    run_mode: str,
    reports: Sequence[Any],
    llm_config: dict[str, Any] | None = None,
    key_before: dict[str, float | None] | None = None,
    key_after: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    """
    One JSON-serialisable status record per run. Counts successes and errors,
    sums the library's per-question cost estimates and lists error types. Model
    names only -- no keys, no question content.
    """
    errors = [r for r in reports if isinstance(r, BaseException)]
    ok = [r for r in reports if not isinstance(r, BaseException)]
    costs = [getattr(r, "price_estimate", None) for r in ok]
    known_costs = [c for c in costs if isinstance(c, (int, float))]
    error_types: dict[str, int] = {}
    for e in errors:
        error_types[type(e).__name__] = error_types.get(type(e).__name__, 0) + 1
    return {
        "mode": run_mode,
        "questions_attempted": len(reports),
        "forecast_ok": len(ok),
        "errors": len(errors),
        "error_types": error_types,
        "cost_usd_total": round(sum(known_costs), 4) if known_costs else None,
        "cost_usd_per_question": round(sum(known_costs) / len(known_costs), 4) if known_costs else None,
        "models": {k: _model_name(v) for k, v in (llm_config or {}).items()},
        "openrouter_usage_usd_this_run": _usage_delta(key_before, key_after),
        "openrouter_limit_remaining": (key_after or {}).get("limit_remaining"),
    }


def _usage_delta(before: dict | None, after: dict | None) -> float | None:
    if not before or not after or before.get("usage") is None or after.get("usage") is None:
        return None
    return round(after["usage"] - before["usage"], 4)


def _model_name(llm: Any) -> str | None:
    if llm is None:
        return None
    return str(getattr(llm, "model", llm))


def print_bot_status(status: dict[str, Any]) -> None:
    import json

    print("BOT_STATUS " + json.dumps(status, sort_keys=True), flush=True)


# Default cap on how many bot-testing-area questions one test run forecasts.
# The testing area can hold dozens of questions and test mode re-forecasts all of
# them every run; with a small test key (or the season's credits) that is waste.
DEFAULT_TEST_MAX_QUESTIONS = 6


def max_test_questions() -> int | None:
    """Cap from env BOT_TEST_MAX_QUESTIONS (0 or negative = no cap); default 6."""
    raw = os.getenv("BOT_TEST_MAX_QUESTIONS", "").strip()
    if not raw:
        return DEFAULT_TEST_MAX_QUESTIONS
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_TEST_MAX_QUESTIONS
    return value if value > 0 else None


def select_test_questions(questions: Sequence[Any], max_questions: int | None) -> list[Any]:
    """
    Pick at most `max_questions` questions, round-robin across question types
    (binary, numeric, discrete, multiple choice, ...) so a small test run still
    exercises every type. Order inside a type is preserved; deterministic.
    """
    questions = list(questions)
    if max_questions is None or len(questions) <= max_questions:
        return questions
    by_type: dict[str, list[Any]] = {}
    for question in questions:
        by_type.setdefault(type(question).__name__, []).append(question)
    selected: list[Any] = []
    while len(selected) < max_questions:
        for bucket in by_type.values():
            if bucket and len(selected) < max_questions:
                selected.append(bucket.pop(0))
    return selected


# Tournament targets for `--mode tournament`. By default they come from the
# forecasting-tools constants (seasonal FutureEval + MiniBench). Those constants
# only rotate with a library release, so a new season can open before the
# release ships. BOT_TOURNAMENT_IDS (repo variable) overrides them without a
# code change, e.g. "spring-futureeval-2027,minibench" or "33300,minibench".
def tournament_targets(defaults: Sequence[int | str]) -> list[int | str]:
    """Targets from env BOT_TOURNAMENT_IDS (comma-separated ids or slugs), else defaults.

    Numeric entries become ints (the API accepts both); duplicates and blanks are
    dropped, order is kept.
    """
    raw = os.getenv("BOT_TOURNAMENT_IDS", "").strip()
    items: list[int | str] = list(defaults)
    if raw:
        items = []
        for part in raw.split(","):
            part = part.strip()
            if part:
                items.append(int(part) if part.isdigit() else part)
        if not items:  # e.g. ",," -> fall back instead of forecasting nothing
            items = list(defaults)
    seen: set[str] = set()
    targets: list[int | str] = []
    for item in items:
        key = str(item).lower()
        if key not in seen:
            seen.add(key)
            targets.append(item)
    return targets


def tournament_url(target: int | str) -> str:
    """Public URL of a tournament id/slug (ids also resolve on metaculus.com)."""
    return f"https://www.metaculus.com/tournament/{target}/"
