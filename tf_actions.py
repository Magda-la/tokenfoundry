"""Host-only sandbox primitives. Never expose callbacks to the planner."""

import math


def decide(options, scorer=None):
    choices = tuple(options)
    if (
        not choices
        or len(choices) > 32
        or any(type(k) is not str or not k for k in choices)
        or len(set(choices)) != len(choices)
    ):
        return None
    if len(choices) == 1:
        return choices[0]
    try:
        scores = scorer(choices)
        if type(scores) is not dict or set(scores) != set(choices):
            return None
        if any(
            type(v) not in (int, float) or not 0 <= v <= 1 for v in scores.values()
        ) or not math.isclose(sum(scores.values()), 1):
            return None
        best = max(scores, key=scores.get)
        return best if scores[best] >= 0.8 else None
    except Exception:  # noqa: BLE001 - untrusted callback failure must abstain
        return None


def run(path, key, payload, approval, enabled, submit, observe, *, clock=None):
    """One stable host key per intent. Persist reservation before any dispatch."""
    import sqlite3
    import time
    from contextlib import closing

    if (
        not path
        or str(path) == ":memory:"
        or any(type(v) is not str or not v.strip() for v in (key, payload))
    ):
        return "denied"

    def allowed():
        try:
            exact, expiry = approval(key)
            return (
                type(exact) is str
                and exact == payload
                and type(expiry) is int
                and expiry > (clock or time.time)()
                and enabled() is True
            )
        except Exception:  # noqa: BLE001 - untrusted callback failure must abstain
            return False

    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS actions(id TEXT PRIMARY KEY, payload TEXT NOT NULL, state TEXT NOT NULL)"
        )
        with db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT payload FROM actions WHERE id=?", (key,)
            ).fetchone()
            if row and row[0] != payload:
                return "denied"
            if not row:
                if not allowed():
                    return "denied"
                db.execute("INSERT INTO actions VALUES(?,?,'reserved')", (key, payload))
        if not row and allowed():
            try:
                submit(key, payload)
            except Exception:  # noqa: BLE001 - never retry an unknown effect
                state = "uncertain"
        state = "uncertain"
        try:
            actual = observe(key)
            if type(actual) is str and actual == payload:
                state = "verified"
        except Exception:  # noqa: BLE001 - never retry an unknown effect
            state = "uncertain"
        with db:
            db.execute("UPDATE actions SET state=? WHERE id=?", (state, key))
        return state
