"""Bind a relationship to a trusted, authenticated EspoCRM GET transport."""

import re

VERSION = "1.0.0"


def bind(fetch, entity, relation, fields, allowed):
    if isinstance(allowed, str) or isinstance(fields, str):
        raise TypeError("explicit scope required")
    scope = frozenset(allowed)
    columns = ("id", *fields)
    if (
        not scope
        or not callable(fetch)
        or len(set(columns)) != len(columns)
        or not all(
            isinstance(x, str) and re.fullmatch("[a-zA-Z0-9_]{1,100}", x)
            for x in (entity, relation, *columns, *scope)
        )
    ):
        raise ValueError("invalid binding")

    def read(record):
        if record not in scope:
            raise PermissionError("outside scope")
        path = f"{entity}/{record}/{relation}"
        rows = []
        total = None
        seen = set()
        for _ in range(10):
            data = fetch(
                path,
                params={
                    "select": ",".join(columns),
                    "orderBy": "id",
                    "order": "asc",
                    "offset": len(rows),
                    "maxSize": 25,
                },
            )
            if total is None:
                total = data["total"]
            page = data["list"]
            if (
                type(data["total"]) is not int
                or data["total"] != total
                or not 0 <= total <= 250
                or type(page) is not list
                or len(page) > 25
                or len(rows) + len(page) > total
            ):
                raise ValueError("invalid page")
            for row in page:
                key = row["id"]
                if (
                    not isinstance(key, str)
                    or not re.fullmatch("[a-zA-Z0-9_]{1,100}", key)
                    or key in seen
                ):
                    raise ValueError("invalid record")
                seen.add(key)
                rows.append({key: row[key] for key in columns})
            if len(rows) == total:
                return rows
            if not page:
                break
        raise ValueError("incomplete result")

    return read