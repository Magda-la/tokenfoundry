import unittest

from local_agent import execute


class Runner(unittest.TestCase):
    def test_run(self):
        calls = []

        def http(path, body):
            calls.append(path)
            if path == "/":
                return 200, {"operations": [{"id": "check", "path": "/check"}]}
            return 409, {"detail": "review_required", "retryable": False}

        def infer(prompt):
            return '{"operation":"check","requests":[{"ref":"a"}]}'

        result = execute(
            "check a",
            {"check": "/check"},
            infer,
            http,
            lambda requests: requests == [{"ref": "a"}],
            lambda body, status, data: data["detail"],
        )
        self.assertEqual(result, ["review_required"])
        self.assertEqual(calls, ["/", "/check"])

    def test_bad_plans(self):
        def http(path, body):
            self.assertEqual(path, "/")
            return 200, {"operations": [{"id": "check", "path": "/check"}]}

        for bad in [
            '{"operation":"check","requests":[{},{}]}',
            '{"operation":"wrong","requests":[{}]}',
            '{"operation":"check","requests":[],"requests":[{}]}',
        ]:
            with self.assertRaises(ValueError):
                execute(
                    "x",
                    {"check": "/check"},
                    lambda _, value=bad: value,
                    http,
                    lambda _: True,
                    self.fail,
                )
