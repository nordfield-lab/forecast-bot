#!/usr/bin/env python3
"""Backtest the bot on RESOLVED Metaculus questions (never open ones, never posts anything).

Run by .github/workflows/eval_report.yaml with script=backtest.py (artifact "eval-report").

What it does
  1. Picks a deterministic, type-diverse sample of resolved binary / multiple-choice questions
     that closed after --resolved-after (choose a date after the forecasting model's training
     cutoff, otherwise the model may simply remember the outcome).
  2. Runs the bot's own forecasting code on each one with research DISABLED ("no_research":
     a web search would find the answer) and with the prompt's "today" set to the question's
     close date. publish_reports_to_metaculus is always False.
  3. Scores against the real resolution and against baselines: always-50%, the sample's
     base rate (binary), and the final community prediction (binary; note the CP saw
     all news up to close, the bot saw none, so it is a ceiling, not a fair rival).

What it is for: comparing bot VERSIONS (prompts, models, aggregation) on the same sample
(same --seed). It does not measure research quality.

Cost guard: --max questions (default 8) x predictions_per_research_report LLM calls each.
--dry-run lists the sample and an estimate without any LLM call (needs only METACULUS_TOKEN).

Usage:
  python backtest.py --out eval-report --dry-run
  python backtest.py --out eval-report --max 8 --resolved-after 2026-09-01 --seed 1
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import random
import sys
from datetime import datetime, timezone
from statistics import mean
from typing import Any, Sequence

DEFAULT_RESOLVED_AFTER = "2026-09-01"
DEFAULT_MAX = 8
DEFAULT_PREDICTIONS = 3
SUPPORTED_TYPES = ("binary", "multiple_choice")
UNSCORED = {"annulled", "ambiguous"}
EPS = 1e-6


# ---------------------------------------------------------------- pure helpers (tested offline)

def parse_date(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def question_kind(question: Any) -> str:
    """'binary' / 'multiple_choice' / other, from a forecasting_tools question or a stand-in."""
    name = type(question).__name__.lower()
    if "binary" in name:
        return "binary"
    if "multiplechoice" in name or "multiple_choice" in name:
        return "multiple_choice"
    return name


def is_scorable(question: Any) -> bool:
    res = getattr(question, "resolution_string", None)
    if res is None or str(res).lower() in UNSCORED:
        return False
    kind = question_kind(question)
    if kind == "binary":
        return str(res).lower() in ("yes", "no")
    if kind == "multiple_choice":
        return str(res) in (getattr(question, "options", None) or [])
    return False


def select_backtest_questions(
    questions: Sequence[Any], max_questions: int, seed: int, resolved_after: datetime
) -> list[Any]:
    """
    Deterministic sample: keep scorable questions of supported types that closed after
    `resolved_after`, sort by id (API order is not stable), shuffle with `seed`, then
    round-robin across types so both binary and multiple choice are represented.
    """
    pool = []
    for q in questions:
        close = getattr(q, "close_time", None)
        if question_kind(q) not in SUPPORTED_TYPES or not is_scorable(q):
            continue
        if close is None or (close if close.tzinfo else close.replace(tzinfo=timezone.utc)) <= resolved_after:
            continue
        pool.append(q)
    pool.sort(key=lambda q: getattr(q, "id_of_question", 0) or 0)
    random.Random(seed).shuffle(pool)
    by_kind: dict[str, list[Any]] = {}
    for q in pool:
        by_kind.setdefault(question_kind(q), []).append(q)
    picked: list[Any] = []
    while len(picked) < max_questions and any(by_kind.values()):
        for kind in SUPPORTED_TYPES:
            bucket = by_kind.get(kind) or []
            if bucket and len(picked) < max_questions:
                picked.append(bucket.pop(0))
    return picked


def pool_diagnostics(questions: Sequence[Any], resolved_after: datetime) -> dict[str, Any]:
    """Why questions were kept or dropped (printed in the report; no question content)."""
    from collections import Counter  # noqa: PLC0415

    kinds, reasons, resolutions = Counter(), Counter(), Counter()
    for q in questions:
        kind = question_kind(q)
        kinds[kind] += 1
        close = getattr(q, "close_time", None)
        if kind not in SUPPORTED_TYPES:
            reasons["unsupported_type"] += 1
        elif not is_scorable(q):
            reasons["not_scorable"] += 1
            resolutions[str(getattr(q, "resolution_string", None))[:20]] += 1
        elif close is None:
            reasons["no_close_time"] += 1
        elif (close if close.tzinfo else close.replace(tzinfo=timezone.utc)) <= resolved_after:
            reasons["closed_before_cutoff"] += 1
        else:
            reasons["kept"] += 1
    return {"kinds": dict(kinds), "reasons": dict(reasons), "unscorable_resolutions": dict(resolutions.most_common(8))}


def log_score(p_outcome: float) -> float:
    return math.log(min(max(p_outcome, EPS), 1 - EPS))


def score_binary(p_yes: float, outcome_yes: bool) -> dict[str, float]:
    p = min(max(p_yes, EPS), 1 - EPS)
    o = 1.0 if outcome_yes else 0.0
    return {"brier": (p - o) ** 2, "log_score": log_score(p if outcome_yes else 1 - p)}


def mc_probability(prediction: Any, outcome: str) -> float | None:
    """P(outcome) from a PredictedOptionList-like object, a dict or a list of (option, p)."""
    if prediction is None:
        return None
    options = getattr(prediction, "predicted_options", None)
    if options is not None:
        for o in options:
            if getattr(o, "option_name", None) == outcome:
                return float(o.probability)
        return None
    if isinstance(prediction, dict):
        value = prediction.get(outcome)
        return float(value) if value is not None else None
    return None


def record_for(question: Any, prediction: Any, error: str | None = None) -> dict[str, Any]:
    kind = question_kind(question)
    res = str(question.resolution_string)
    rec: dict[str, Any] = {
        "question_id": getattr(question, "id_of_question", None),
        "post_id": getattr(question, "id_of_post", None),
        "url": getattr(question, "page_url", None),
        "title": (getattr(question, "question_text", "") or "")[:120],
        "type": kind,
        "close_time": str(getattr(question, "close_time", "")),
        "resolution": res,
        "error": error,
        "p_yes": None,
        "p_outcome": None,
        "brier": None,
        "log_score": None,
        "cp_p_yes": None,
        "cp_brier": None,
        "n_options": None,
    }
    if kind == "binary":
        outcome_yes = res.lower() == "yes"
        cp = getattr(question, "community_prediction_at_access_time", None)
        if cp is not None:
            rec["cp_p_yes"] = float(cp)
            rec["cp_brier"] = score_binary(float(cp), outcome_yes)["brier"]
        if isinstance(prediction, (int, float)):
            rec["p_yes"] = float(prediction)
            rec["p_outcome"] = float(prediction) if outcome_yes else 1 - float(prediction)
            rec.update(score_binary(float(prediction), outcome_yes))
    elif kind == "multiple_choice":
        rec["n_options"] = len(getattr(question, "options", None) or [])
        p = mc_probability(prediction, res)
        if p is not None:
            rec["p_outcome"] = p
            rec["log_score"] = log_score(p)
    return rec


def summarize(records: list[dict], meta: dict[str, Any]) -> str:
    lines = [
        "# Backtest on resolved questions (research disabled)",
        "",
        f"- Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        *[f"- {k}: {v}" for k, v in meta.items()],
        f"- Questions: {len(records)} (errors: {sum(1 for r in records if r['error'])})",
        "",
    ]
    binary = [r for r in records if r["brier"] is not None]
    if binary:
        base_rate = mean(1.0 if r["resolution"].lower() == "yes" else 0.0 for r in binary)
        base_brier = mean((base_rate - (1.0 if r["resolution"].lower() == "yes" else 0.0)) ** 2 for r in binary)
        with_cp = [r for r in binary if r["cp_brier"] is not None]
        lines += [
            "## Binary (Brier: lower is better)",
            "",
            "| forecaster | n | mean Brier | mean log score (ln) |",
            "|---|---|---|---|",
            f"| bot | {len(binary)} | {mean(r['brier'] for r in binary):.4f} | {mean(r['log_score'] for r in binary):.4f} |",
            f"| always 50% | {len(binary)} | 0.2500 | {math.log(0.5):.4f} |",
            f"| sample base rate ({base_rate:.2f}, hindsight) | {len(binary)} | {base_brier:.4f} | - |",
        ]
        if with_cp:
            lines.append(
                f"| final community prediction (ceiling) | {len(with_cp)} | {mean(r['cp_brier'] for r in with_cp):.4f} | - |"
            )
        lines.append("")
    mc = [r for r in records if r["type"] == "multiple_choice" and r["log_score"] is not None]
    if mc:
        uniform = mean(math.log(1 / r["n_options"]) for r in mc if r["n_options"])
        lines += [
            "## Multiple choice (log score of the true option, ln: higher is better)",
            "",
            f"- bot: {mean(r['log_score'] for r in mc):.4f} (n={len(mc)})",
            f"- uniform over options: {uniform:.4f}",
            "",
        ]
    if records:
        lines += ["## Per question", "", "| type | p(outcome) | CP p(yes) | resolution | question |", "|---|---|---|---|---|"]
        for r in records:
            p = "ERR" if r["error"] else (f"{r['p_outcome']:.2f}" if r["p_outcome"] is not None else "-")
            cp = f"{r['cp_p_yes']:.2f}" if r["cp_p_yes"] is not None else "-"
            lines.append(f"| {r['type']} | {p} | {cp} | {r['resolution']} | [{r['title'][:70]}]({r['url']}) |")
    else:
        lines.append("No questions matched the filter.")
        diag = meta.get("pool_diagnostics") or {}
        if diag.get("reasons", {}).get("not_scorable") and "None" in diag.get("unscorable_resolutions", {}):
            lines += [
                "",
                "The Metaculus API returned no resolution (and no resolution criteria) for these resolved",
                "questions, for this token too (see api_probe). Do not try to work around it: request the",
                "official benchmarking data tier (Metaculus Data Needs form) and point --tournament at it.",
            ]
    return "\n".join(lines) + "\n"


def write_outputs(out: str, records: list[dict], meta: dict[str, Any]) -> None:
    with open(f"{out}.md", "w") as f:
        f.write(summarize(records, meta))
    with open(f"{out}.json", "w") as f:
        json.dump({"meta": meta, "records": records}, f, indent=1, default=str)
    keys: list[str] = []
    for r in records:
        keys += [k for k in r if k not in keys]
    with open(f"{out}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys or ["question_id"])
        writer.writeheader()
        writer.writerows(records)


# ---------------------------------------------------------------- API + LLM (CI only)

async def fetch_pool(resolved_after: datetime, tournament: str | None, pool_size: int, min_forecasters: int) -> list[Any]:
    from forecasting_tools import ApiFilter, MetaculusApi  # noqa: PLC0415

    api_filter = ApiFilter(
        allowed_statuses=["resolved"],
        allowed_types=list(SUPPORTED_TYPES),
        close_time_gt=resolved_after,
        num_forecasters_gte=min_forecasters if not tournament else None,
        allowed_tournaments=[tournament] if tournament else None,
        group_question_mode="exclude",
    )
    return await MetaculusApi.get_questions_matching_filter(
        api_filter, num_questions=pool_size, randomly_sample=False, error_if_question_target_missed=False
    )


def api_probe(post_id: int | None) -> dict[str, Any]:
    """Which fields the API returns to this token for one resolved post (booleans only)."""
    if not post_id:
        return {}
    import requests  # noqa: PLC0415

    resp = requests.get(
        f"https://www.metaculus.com/api/posts/{post_id}/",
        headers={"Authorization": f"Token {os.environ['METACULUS_TOKEN']}"},
        timeout=60,
    )
    q = (resp.json() or {}).get("question") or {} if resp.ok else {}
    aggs = q.get("aggregations") or {}
    return {
        "http": resp.status_code,
        "post_id": post_id,
        "status": q.get("status"),
        "resolution_present": q.get("resolution") is not None,
        "resolution_criteria_present": bool(q.get("resolution_criteria")),
        "aggregations_with_latest": sorted(k for k, v in aggs.items() if isinstance(v, dict) and v.get("latest")),
    }


async def forecast_all(questions: list[Any], predictions: int) -> list[dict[str, Any]]:
    from bot_helpers import configured_llms  # noqa: PLC0415
    from main import FallTemplateBot2026  # noqa: PLC0415

    llms = dict(configured_llms() or {})
    llms["researcher"] = "no_research"  # web search would leak the known outcome
    bot = FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=predictions,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=False,  # never publish from a backtest
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=False,
        llms=llms,
    )
    assert bot.publish_reports_to_metaculus is False
    records = []
    for q in questions:  # sequential: as_of_date is per question
        bot.as_of_date = q.close_time
        try:
            report = await bot.forecast_question(q)
            records.append(record_for(q, report.prediction))
        except Exception as e:  # keep going; the error is reported per question
            records.append(record_for(q, None, error=f"{type(e).__name__}: {str(e)[:200]}"))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="eval-report")
    parser.add_argument("--max", type=int, default=DEFAULT_MAX, help="questions to forecast (cost guard)")
    parser.add_argument("--seed", type=int, default=1, help="same seed = same sample (compare versions)")
    parser.add_argument("--resolved-after", default=DEFAULT_RESOLVED_AFTER, help="closed after this date (after model cutoff)")
    parser.add_argument("--tournament", default=None, help="restrict to a tournament slug/id (resolved questions only)")
    parser.add_argument("--min-forecasters", type=int, default=20)
    parser.add_argument("--predictions", type=int, default=DEFAULT_PREDICTIONS, help="LLM predictions per question")
    parser.add_argument("--dry-run", action="store_true", help="list the sample, no LLM calls")
    args = parser.parse_args()

    if not os.environ.get("METACULUS_TOKEN"):
        sys.exit("METACULUS_TOKEN is not set")
    resolved_after = parse_date(args.resolved_after)
    pool = asyncio.run(fetch_pool(resolved_after, args.tournament, max(args.max * 10, 50), args.min_forecasters))
    sample = select_backtest_questions(pool, args.max, args.seed, resolved_after)
    meta: dict[str, Any] = {
        "mode": "dry-run (no LLM calls)" if args.dry_run else "forecast",
        "resolved_after": args.resolved_after,
        "seed": args.seed,
        "tournament": args.tournament or "any",
        "pool_fetched": len(pool),
        "predictions_per_question": args.predictions,
        "estimated_llm_calls": len(sample) * args.predictions,
        "pool_diagnostics": pool_diagnostics(pool, resolved_after),
    }
    if pool and not sample:
        meta["api_probe"] = api_probe(getattr(pool[0], "id_of_post", None))
    if args.dry_run:
        records = [record_for(q, None) for q in sample]
    else:
        from bot_helpers import openrouter_key_status  # noqa: PLC0415

        before = openrouter_key_status()
        records = asyncio.run(forecast_all(sample, args.predictions))
        after = openrouter_key_status()
        if before and after and before.get("usage") is not None and after.get("usage") is not None:
            meta["openrouter_usage_delta_usd"] = round(after["usage"] - before["usage"], 4)
    write_outputs(args.out, records, meta)
    print(f"BACKTEST {json.dumps({**meta, 'questions': len(records), 'errors': sum(1 for r in records if r['error'])}, default=str)}")
    print(open(f"{args.out}.md").read())


if __name__ == "__main__":
    main()
