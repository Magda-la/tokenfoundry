"""Shortlist approved read tools locally. Never bind or execute them."""

import argparse
import json
import re

from .__main__ import listing


def words(text):
    return set(re.findall("[a-z0-9]+", text.casefold()))


def suggest(question, enabled):
    if (
        not isinstance(question, str)
        or not 0 < len(question.strip()) <= 1024
        or len(question) > 1024
    ):
        raise ValueError("expected a short question")
    rows = listing("")
    if not isinstance(enabled, (set, list, tuple, frozenset)) or not set(enabled) <= {
        r["id"] for r in rows
    }:
        raise ValueError("expected known operation IDs")
    query = words(question)
    if query & {
        "delete",
        "remove",
        "create",
        "update",
        "write",
        "pay",
        "cancel",
        "post",
        "send",
        "edit",
        "publish",
        "archive",
        "close",
        "approve",
        "transfer",
    }:
        return {"status": "unsupported", "candidates": []}
    query |= {w[:-1] for w in query if w.endswith("s") and len(w) > 4}
    for a, b in [
        ("ticket", "issue"),
        ("created", "creation"),
        ("email", "message"),
        ("repository", "repo"),
        ("meeting", "event"),
        ("spreadsheet", "workbook"),
        ("presentation", "deck"),
    ]:
        if {a, b} & query:
            query.update((a, b))
    providers = {r["app"]: words(r["app"]) - {"online", "cloud", "io"} for r in rows}
    apps = {app for app, terms in providers.items() if terms <= query}
    for app, terms in providers.items():
        if terms & query - {
            "google",
            "microsoft",
            "to",
            "do",
            "calendar",
            "drive",
            "tasks",
            "docs",
            "sheets",
            "slides",
            "planner",
        }:
            apps.add(app)
    hits = []
    for r in rows:
        if r["id"] not in enabled or (apps and r["app"] not in apps):
            continue
        terms = words(r["title"]) | words(r["id"].split("_", 1)[-1])
        overlap = (terms & query) - {
            "a",
            "and",
            "of",
            "or",
            "by",
            "in",
            "the",
            "is",
            "on",
            "status",
            "name",
            "id",
            "how",
            "what",
            "my",
            "show",
            "me",
            "for",
            "to",
            "do",
            "state",
            "amount",
            "date",
            "time",
            "type",
        }
        if overlap:
            score = 2 * len(overlap) + bool(overlap & words(r["id"].split("_", 1)[-1]))
            hits.append((score, {k: r[k] for k in ("id", "app", "title")}))
    hits.sort(key=lambda item: (-item[0], item[1]["id"]))
    status = "no_match" if not hits else "clarify" if len(hits) > 1 else "candidate"
    return {"status": status, "candidates": [r for _, r in hits[:3]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--allow", required=True, nargs="+", metavar="TOOL_ID")
    args = parser.parse_args()
    try:
        print(json.dumps(suggest(args.question, args.allow), ensure_ascii=False))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
