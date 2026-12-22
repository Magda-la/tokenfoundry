import unittest

from tf_planner import AuditLog, answer_request


class FailureAudit(unittest.TestCase):
    def test_direct_failure_is_counted_without_exposing_inputs(self):
        def broken(_):
            raise TimeoutError("private backend detail")

        for call, attempts in [(None, 0), (broken, 1), (lambda _: "   ", 1)]:
            with self.subTest(attempts=attempts):
                audit = AuditLog()
                with self.assertRaisesRegex(
                    LookupError, "^Local inference unavailable$"
                ):
                    answer_request(
                        "Explain private concept", direct_infer=call, audit=audit
                    )
                (event,) = audit.entries()
                self.assertEqual(event.outcome, "unavailable")
                self.assertEqual(event.model_calls, attempts)
                self.assertNotIn("private", str(event.to_dict()))
