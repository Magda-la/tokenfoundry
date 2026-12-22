import unittest

from tf_actions import decide


class Actions(unittest.TestCase):
    def test_decision(self):
        self.assertEqual(decide(["prepare"]), "prepare")
        for scores in [
            {},
            {"a": 0.5, "b": 0.5},
            {"a": 0.6, "b": 0.4},
            {"a": True, "b": False},
            {"x": 1},
            {"a": float("nan"), "b": 0},
        ]:
            self.assertIsNone(decide(["a", "b"], lambda _, scores=scores: scores))
        self.assertIsNone(decide(["a", "b"], lambda _: 1 / 0))
        self.assertEqual(decide(["a", "b"], lambda _: {"a": 0.9, "b": 0.1}), "a")

    def test_journal(self):
        from tempfile import TemporaryDirectory

        from tf_actions import run

        with TemporaryDirectory() as d:
            calls = []

            def submit(key, payload):
                calls.append(key)
                raise TimeoutError

            def attempt(payload="basket", expiry=100, enabled=True, observed=None):
                return run(
                    d + "/db",
                    "one",
                    payload,
                    lambda key: ("basket", expiry),
                    lambda: enabled,
                    submit,
                    lambda key: observed,
                    clock=lambda: 50,
                )

            self.assertEqual(attempt(expiry=50), "denied")
            self.assertEqual(attempt(enabled=False), "denied")
            self.assertEqual(attempt("changed"), "denied")
            self.assertFalse(calls)
            self.assertEqual(attempt(), "uncertain")
            self.assertEqual(attempt(observed="other"), "uncertain")
            self.assertEqual(attempt(observed="basket"), "verified")
            self.assertEqual(attempt(observed="basket"), "verified")
            self.assertEqual(calls, ["one"])

    def test_browser(self):
        import importlib.util

        from tf_browser import prepare

        if not importlib.util.find_spec("playwright"):
            self.skipTest("optional browser")
        self.assertEqual(prepare(["other", "<unsafe>"], "<unsafe>"), "<unsafe>")
        for items in [["x", "x"], ["y"]]:
            with self.assertRaises(ValueError):
                prepare(items, "x")
