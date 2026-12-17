#!/usr/bin/env python3
"""Evaluation report for this bot on RESOLVED Metaculus questions only.

Run by .github/workflows/eval_report.yaml (artifact "eval-report"). It never posts
anything and never reads open questions: the API filter asks only for resolved
questions this bot account has forecast on.

Output (prefix given by --out, default "eval-report"):
  <out>.md    human summary (account, counts by type, binary Brier/log scores, Metaculus score data)
  <out>.json  one record per question
  <out>.csv   same records, flat

Usage: python eval_report.py [--out eval-report] [--tournament fall-futureeval-2026] [--max 500]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from statistics import mean
from typing import Any

UNSCORED = {"annulled", "ambiguous"}
# Metaculus score_data keys, best first, used to rank questions when the API hides resolutions.
RANK_KEYS = ("spot_peer_score", "peer_score", "spot_baseline_score", "baseline_score")


# ---------------------------------------------------------------- pure helpers (tested offline)

def latest_forecast(question_json: dict) -> dict | None:
    my = question_json.get("my_forecasts") or {}
    latest = my.get("latest")
    if latest:
        return latest
    history = my.get("history") or []
    return history[-1] if history else None


def binary_probability(forecast: dict | None) -> float | None:
    """P(yes) from a binary forecast record, whatever shape the API used."""
    if not forecast:
        return None
    values = forecast.get("forecast_values")
    if isinstance(values, list) and len(values) == 2 and values[1] is not None:
        return float(values[1])
    for key in ("probability_yes", "centers"):
        value = forecast.get(key)
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, list) and value and isinstance(value[0], (int, float)):
            return float(value[0])
    return None


def binary_scores(p_yes: float, outcome_yes: bool) -> dict[str, float]:
    p = min(max(p_yes, 1e-6), 1 - 1e-6)
    o = 1.0 if outcome_yes else 0.0
    return {
        "brier": (p - o) ** 2,
        "log_score": math.log(p if outcome_yes else 1 - p),  # natural log, higher is better
    }


def mc_probability_of_outcome(question_json: dict, forecast: dict | None, resolution: str) -> float | None:
    if not forecast:
        return None
    options = question_json.get("options") or []
    values = forecast.get("forecast_values") or forecast.get("probability_yes_per_category")
    if isinstance(values, dict):
        value = values.get(resolution)
        return float(value) if value is not None else None
    if isinstance(values, list) and resolution in options and len(values) == len(options):
        return float(values[options.index(resolution)])
    return None


def score_data(question_json: dict) -> dict[str, float]:
    data = (question_json.get("my_forecasts") or {}).get("score_data") or {}
    return {k: float(v) for k, v in data.items() if isinstance(v, (int, float))}


def resolution_status(question_json: dict) -> str:
    """'resolved', 'annulled' (annulled/ambiguous) or 'hidden' (API withheld the resolution)."""
    resolution = question_json.get("resolution")
    if resolution is None:
        return "hidden"
    return "annulled" if str(resolution).lower() in UNSCORED else "resolved"


def rank_score(rec: dict) -> tuple[str, float] | None:
    """(key, value) of the best available Metaculus score for ranking misses; higher is better."""
    for key in RANK_KEYS:
        value = rec.get(f"metaculus_{key}")
        if value is not None:
            return key, value
    return None


def record_for(post_json: dict, question_json: dict) -> dict[str, Any]:
    qtype = question_json.get("type", "unknown")
    resolution = question_json.get("resolution")
    resolution_str = str(resolution).lower() if resolution is not None else None
    forecast = latest_forecast(question_json)
    rec: dict[str, Any] = {
        "post_id": post_json.get("id"),
        "question_id": question_json.get("id"),
        "title": question_json.get("title") or post_json.get("title"),
        "url": f"https://www.metaculus.com/questions/{post_json.get('id')}/",
        "type": qtype,
        "resolution": resolution,
        "resolution_status": resolution_status(question_json),
        "scored": resolution_str not in UNSCORED and resolution is not None,
        "forecasts_made": len((question_json.get("my_forecasts") or {}).get("history") or []),
        "p_yes": None,
        "p_outcome": None,
        "brier": None,
        "log_score": None,
    }
    if qtype == "binary" and rec["scored"] and resolution_str in ("yes", "no"):
        p = binary_probability(forecast)
        if p is not None:
            rec["p_yes"] = p
            rec.update(binary_scores(p, resolution_str == "yes"))
    elif qtype == "multiple_choice" and rec["scored"]:
        p = mc_probability_of_outcome(question_json, forecast, str(resolution))
        if p is not None:
            rec["p_outcome"] = p
            rec["log_score"] = math.log(max(p, 1e-6))
    for key, value in score_data(question_json).items():
        rec[f"metaculus_{key}"] = value
    return rec


def questions_in_post(post_json: dict) -> list[dict]:
    if post_json.get("group_of_questions"):
        return list(post_json["group_of_questions"].get("questions") or [])
    if post_json.get("conditional"):
        c = post_json["conditional"]
        return [c[k] for k in ("question_yes", "question_no") if c.get(k)]
    if post_json.get("question"):
        return [post_json["question"]]
    return []


def _count(records: list[dict], status: str) -> int:
    return sum(1 for r in records if r.get("resolution_status") == status)


def summarize(records: list[dict], username: str | None, tournament: str | None) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Bot eval report (resolved questions only)",
        "",
        f"- Generated: {now}",
        f"- Bot account: {username or 'unknown'}",
        f"- Tournament filter: {tournament or 'none (all resolved questions forecast by this account)'}",
        f"- Resolved questions with a bot forecast: {len(records)}"
        f" (resolution visible: {_count(records, 'resolved')}, annulled/ambiguous: {_count(records, 'annulled')},"
        f" resolution hidden by the API: {_count(records, 'hidden')})",
        f"- With Metaculus score data: {sum(1 for r in records if rank_score(r))}",
        "",
    ]
    if not records:
        lines.append("No resolved questions with a forecast from this account yet.")
        return "\n".join(lines) + "\n"
    by_type = Counter(r["type"] for r in records)
    lines += ["## Counts by type", "", "| type | n |", "|---|---|"]
    lines += [f"| {t} | {n} |" for t, n in sorted(by_type.items())]
    binary = [r for r in records if r["brier"] is not None]
    if binary:
        lines += [
            "",
            "## Binary",
            "",
            f"- n = {len(binary)}",
            f"- mean Brier = {mean(r['brier'] for r in binary):.4f} (0.25 = always 50%)",
            f"- mean log score (ln) = {mean(r['log_score'] for r in binary):.4f} (ln 0.5 = -0.6931)",
        ]
    metaculus_keys = sorted({k for r in records for k in r if k.startswith("metaculus_")})
    if metaculus_keys:
        types = sorted(by_type)
        lines += ["", "## Metaculus score data (mean, n) by type", "",
                  "| score | all | " + " | ".join(types) + " |", "|---" * (len(types) + 2) + "|"]
        for key in metaculus_keys:
            cells = [_mean_cell([r[key] for r in records if r.get(key) is not None])]
            cells += [_mean_cell([r[key] for r in records if r["type"] == t and r.get(key) is not None])
                      for t in types]
            lines.append(f"| {key.removeprefix('metaculus_')} | " + " | ".join(cells) + " |")
        for key in RANK_KEYS:
            vals = [r[f"metaculus_{key}"] for r in records if r.get(f"metaculus_{key}") is not None]
            if vals:
                lines.append(f"\n- Sum of {key} (tournament ranking is a sum): {sum(vals):.1f} over {len(vals)} questions")
                break
    ranked = [(rank_score(r), r) for r in records if rank_score(r)]
    if ranked:
        ranked.sort(key=lambda kr: kr[0][1])
        lines += ["", "## Worst questions by Metaculus score", "", "| score | value | type | question |", "|---|---|---|---|"]
        lines += [
            f"| {k} | {v:.2f} | {r['type']} | [{(r['title'] or '')[:70]}]({r['url']}) |"
            for (k, v), r in ranked[:10]
        ]
    worst = sorted(binary, key=lambda r: r["brier"], reverse=True)[:10]
    if worst:
        lines += ["", "## Worst binary misses", "", "| Brier | p(yes) | resolution | question |", "|---|---|---|---|"]
        lines += [
            f"| {r['brier']:.3f} | {r['p_yes']:.2f} | {r['resolution']} | [{(r['title'] or '')[:70]}]({r['url']}) |"
            for r in worst
        ]
    return "\n".join(lines) + "\n"


def _mean_cell(vals: list[float]) -> str:
    return f"{mean(vals):.2f} ({len(vals)})" if vals else "-"


# ---------------------------------------------------------------- API access (needs METACULUS_TOKEN)

def fetch(tournament: str | None, max_posts: int) -> tuple[str | None, list[dict]]:
    import requests  # noqa: PLC0415

    token = os.environ.get("METACULUS_TOKEN")
    if not token:
        sys.exit("METACULUS_TOKEN is not set")
    base = "https://www.metaculus.com/api"
    headers = {"Authorization": f"Token {token}"}
    me = requests.get(f"{base}/users/me", headers=headers, timeout=60)
    me.raise_for_status()
    me_json = me.json()
    username, user_id = me_json.get("username"), me_json.get("id")

    records: list[dict] = []
    offset, page = 0, 100
    while offset < max_posts:
        params: dict[str, Any] = {
            "statuses": "resolved",
            "forecaster_id": user_id,
            "limit": page,
            "offset": offset,
            "order_by": "-scheduled_resolve_time",
        }
        if tournament:
            params["tournaments"] = tournament
        resp = requests.get(f"{base}/posts/", headers=headers, params=params, timeout=120)
        resp.raise_for_status()
        results = resp.json().get("results") or []
        for post in results:
            for q in questions_in_post(post):
                if q.get("status") not in (None, "resolved"):
                    continue
                if not latest_forecast(q):
                    continue
                records.append(record_for(post, q))
        if len(results) < page:
            break
        offset += page
    return username, records


def write_outputs(out: str, username: str | None, tournament: str | None, records: list[dict]) -> None:
    with open(f"{out}.md", "w") as f:
        f.write(summarize(records, username, tournament))
    with open(f"{out}.json", "w") as f:
        json.dump({"bot_account": username, "tournament": tournament, "records": records}, f, indent=1)
    keys: list[str] = []
    for r in records:
        keys += [k for k in r if k not in keys]
    with open(f"{out}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys or ["post_id"])
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="eval-report")
    parser.add_argument("--tournament", default=None, help="tournament slug or id (optional)")
    parser.add_argument("--max", type=int, default=1000, help="max posts to scan")
    args = parser.parse_args()
    username, records = fetch(args.tournament, args.max)
    write_outputs(args.out, username, args.tournament, records)
    print(f"EVAL_REPORT {json.dumps({'bot_account': username, 'resolved_with_forecast': len(records)})}")
    print(open(f"{args.out}.md").read())


if __name__ == "__main__":
    main()
