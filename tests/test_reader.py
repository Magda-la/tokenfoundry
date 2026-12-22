import unittest

from connectors.espocrm import bind


class Reader(unittest.TestCase):
    def test_projection(self):
        calls = []

        def fetch(path, params):
            calls.append((path, params["offset"]))
            return {
                "total": 2,
                "list": [{"id": str(len(calls)), "label": "ok", "private": "omit"}],
            }

        read = bind(fetch, "Group", "members", ["label"], ["abc"])
        self.assertEqual(
            read("abc"), [{"id": "1", "label": "ok"}, {"id": "2", "label": "ok"}]
        )
        self.assertEqual(calls, [("Group/abc/members", 0), ("Group/abc/members", 1)])

    def test_duplicate(self):
        read = bind(
            lambda *a, **kw: {"total": 2, "list": [{"id": "x"}]},
            "Item",
            "links",
            [],
            ["abc"],
        )
        with self.assertRaises(ValueError):
            read("abc")

    def test_scope(self):
        read = bind(self.fail, "Group", "links", [], ["abc"])
        with self.assertRaises(PermissionError):
            read("other")
        with self.assertRaises(ValueError):
            bind(self.fail, "../", "links", [], ["abc"])

    def test_partial(self):
        for total in (-1, 1, 251):
            with self.assertRaises(ValueError):
                bind(
                    lambda *a, n=total, **kw: {"total": n, "list": []},
                    "Group",
                    "links",
                    [],
                    ["abc"],
                )("abc")
