"""Local read capabilities. Only the host can bind resource IDs and credentials."""

import json
import re
from dataclasses import asdict
from decimal import Decimal
from http.client import HTTPSConnection
from urllib.parse import quote, urlencode

from tf_registry import index

from .catalog import TOOLS


def inputs(tool):
    return sorted(
        set(re.findall(r"\{(\w+)\}", tool.path + "".join(v for _, v in tool.query)))
    )


def search(term=""):
    return [
        dict(
            asdict(t),
            inputs=inputs(t),
            method="GET",
            route="/v1/" + t.id.replace("_", "-"),
        )
        for t in TOOLS.values()
        if all(
            word
            in f"{t.id} {t.title} {t.app} {t.category} {' '.join(t.fields)}".casefold()
            for word in term.casefold().split()
        )
    ]


def directory(enabled):
    if isinstance(enabled, str):
        raise TypeError("explicit operation list required")
    ops = []
    for key in enabled:
        tool = TOOLS[key]
        ops.append(
            {
                "id": key,
                "path": "/v1/" + key.replace("_", "-"),
                "description": tool.app + ": " + tool.title,
                "inputs": ["alias"],
            }
        )
    index(ops)
    return ops


def _value(doc, key):
    for part in key.split("."):
        if type(doc) is not dict or part not in doc:
            raise ValueError("missing field")
        doc = doc[part]
    if isinstance(doc, Decimal) and doc.is_finite() and len(str(doc)) <= 64:
        return str(doc)
    if type(doc) not in (str, int, bool, type(None)) or len(str(doc)) > 4096:
        raise ValueError("invalid field")
    return doc


def bind(key, fetch, resources):
    tool = TOOLS[key]
    if (
        not callable(fetch)
        or type(resources) is not dict
        or not 1 <= len(resources) <= 250
    ):
        raise ValueError("invalid binding")
    scope = {}
    for alias, values in resources.items():
        if (
            not isinstance(alias, str)
            or not re.fullmatch("[a-z0-9_-]{1,64}", alias)
            or type(values) is not dict
            or set(values) != set(inputs(tool))
        ):
            raise ValueError("invalid scope")
        if any(
            not isinstance(v, str)
            or not re.fullmatch("[A-Za-z0-9_.@!,:=~-]{1,256}", v)
            or v in (".", "..")
            for v in values.values()
        ):
            raise ValueError("unsafe segment")
        path = tool.path.format_map({k: quote(v, safe="") for k, v in values.items()})
        params = {k: v.format_map(values) for k, v in tool.query}
        scope[alias] = (path, params, tool.match.format_map(values))

    def read(alias):
        if not isinstance(alias, str) or alias not in scope:
            raise PermissionError("outside scope")
        path, params, expected = scope[alias]
        try:
            doc = fetch(path, params=params.copy())
        except Exception:  # noqa: BLE001 - do not expose upstream secrets
            raise RuntimeError("upstream read failed") from None
        if (
            not isinstance(doc, dict)
            or "error" in doc
            or "errors" in doc
            or (key == "slack_channel" and doc.get("ok") is not True)
        ):
            raise ValueError("invalid response")
        row = {field: _value(doc, field) for field in tool.fields}
        actual = row[tool.identity]
        if type(actual) not in (int, str) or str(actual) != expected:
            raise ValueError("identity mismatch")
        return row

    return read


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate JSON key")
    return dict(pairs)


def connect(key, resources, *, tenant=None, headers=None):
    """Bind fixed HTTPS origin and host credentials together. No redirect handling."""
    origin = TOOLS[key].origin
    if "{tenant}" in origin:
        if not isinstance(tenant, str) or not re.fullmatch(
            "[a-z0-9][a-z0-9-]{0,61}[a-z0-9]|[a-z0-9]", tenant
        ):
            raise ValueError("invalid tenant")
        origin = origin.format(tenant=tenant)
    elif tenant is not None:
        raise ValueError("unexpected tenant")
    fixed = {"Accept": "application/json", "User-Agent": "TokenFoundry-Core/1.0"}
    for k, v in (headers or {}).items():
        if (
            k
            not in (
                "Authorization",
                "Notion-Version",
                "Square-Version",
                "User-Agent",
                "X-GitHub-Api-Version",
                "PRIVATE-TOKEN",
            )
            or not isinstance(v, str)
            or not re.fullmatch("[ -~]{1,8192}", v)
        ):
            raise ValueError("unsupported header")
        fixed[k] = v

    def get(path, *, params):
        conn = HTTPSConnection(origin, timeout=10)
        try:
            conn.request(
                "GET", path + ("?" + urlencode(params) if params else ""), headers=fixed
            )
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError("unexpected status")
            raw = response.read(1048577)
            if len(raw) > 1048576:
                raise ValueError("response too large")
            return json.loads(raw, object_pairs_hook=_unique, parse_float=Decimal)
        finally:
            conn.close()

    return bind(key, get, resources)


def mount(bindings):
    """One host-approved operation per runner; approval checks aliases, not intent."""
    if len(bindings) != 1:
        raise ValueError("select one authorised operation")
    routes = index(directory(bindings))
    key, read = next(iter(bindings.items()))
    path = routes[key]
    if not callable(read):
        raise TypeError("reader required")

    def http(route, body):
        if route == "/" and body is None:
            return 200, {"operations": directory([key])}
        if (
            route != path
            or type(body) is not dict
            or set(body) != {"alias"}
            or not isinstance(body["alias"], str)
        ):
            raise PermissionError("outside scope")
        return 200, read(body["alias"])

    return routes, http
