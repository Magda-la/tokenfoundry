"""Validate discovery against host-owned bindings, never as authority."""

import re


def index(operations):
    routes = {}
    for op in operations:
        name, path = op.get("id"), op.get("path")
        if not (
            isinstance(name, str)
            and re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,63}", name)
            and isinstance(path, str)
            and re.fullmatch("/v[1-9][0-9]*/[a-z][a-z0-9-]{0,63}", path)
            and name not in routes
            and path not in routes.values()
            and len(routes) < 64
        ):
            raise ValueError("invalid capability")
        routes[name] = path
    return routes
