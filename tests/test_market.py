import unittest
from pathlib import Path
from unittest.mock import patch

from local_agent import execute
from marketplace import TOOLS, bind, connect, directory, inputs, mount, search
from marketplace.__main__ import browser, guide, listing
from tf_registry import index


class Market(unittest.TestCase):
    def test_read(self):
        calls = []

        def get(path, *, params):
            calls.append((path, params))
            return {
                "id": 8,
                "full_name": "acme/shop",
                "private": False,
                "stargazers_count": 42,
                "secret": "omit",
            }

        read = bind("github_repo", get, {"store": {"owner": "acme", "repo": "shop"}})
        with self.assertRaises(PermissionError):
            read("other")
        self.assertEqual(
            read("store"),
            {"full_name": "acme/shop", "private": False, "stargazers_count": 42},
        )
        self.assertEqual(calls, [("/repos/acme/shop", {})])

    def test_local_runner(self):
        read = bind(
            "stripe_invoice",
            lambda *a, **kw: {
                "id": "in_1",
                "amount_due": 701,
                "status": "open",
                "currency": "gbp",
            },
            {"current": {"id": "in_1"}},
        )
        routes, http = mount({"stripe_invoice": read})

        def infer(prompt):
            self.assertNotIn("in_1", prompt)
            return '{"operation":"stripe_invoice","requests":[{"alias":"current"}]}'

        result = execute(
            "current invoice",
            routes,
            infer,
            http,
            lambda batch: batch == [{"alias": "current"}],
            lambda body, status, row: row["amount_due"],
        )
        self.assertEqual(result, [701])
        with self.assertRaises(PermissionError):
            http("/v1/stripe-invoice", {"alias": "current", "url": "x"})
        with self.assertRaises(PermissionError):
            http("/v1/other", {})

    def test_catalogue_roundtrip(self):
        self.assertEqual(len(index(directory(TOOLS))), len(TOOLS))
        self.assertEqual(len(listing("")), len(TOOLS) + 1)
        self.assertEqual(search("outlook unread")[0]["id"], "outlook_folder")
        for key, tool in TOOLS.items():
            with self.subTest(operation=key):
                args = {k: "42" for k in inputs(tool)}
                doc = {"ok": True, "unrequested": "omit"}
                for field in tool.fields:
                    parts = field.split(".")
                    cursor = doc
                    for part in parts[:-1]:
                        cursor = cursor.setdefault(part, {})
                    cursor[parts[-1]] = (
                        tool.match.format_map(args)
                        if field == tool.identity
                        else "example"
                    )
                requests = []

                def get(path, *, params, requests=requests, doc=doc):
                    requests.append((path, params))
                    return doc

                read = bind(key, get, {"one": args})
                with self.assertRaises(PermissionError):
                    read("two")
                self.assertEqual(set(read("one")), set(tool.fields))
                self.assertEqual(len(requests), 1)
                self.assertNotIn("{", requests[0][0] + "".join(requests[0][1].values()))
                cur = doc
                for k in tool.identity.split(".")[:-1]:
                    cur = cur[k]
                cur[tool.identity.split(".")[-1]] = "not-this-one"
                with self.assertRaises(ValueError):
                    read("one")

    def test_confined(self):
        for value in ("..", "%2f", "a/b", "x?q", "xx#", "bad\nheader", ""):
            with self.assertRaises(ValueError):
                connect("gmail_message", {"x": {"id": value}})
        for tenant in (None, "x.example", "../x", "a:88"):
            with self.assertRaises(ValueError):
                connect("jira_issue", {"x": {"key": "A-1"}}, tenant=tenant)
        for headers in ({"Host": "another"}, {"Authorization": "x\ny"}):
            with self.assertRaises(ValueError):
                connect("stripe_invoice", {"x": {"id": "1"}}, headers=headers)

    @patch("marketplace.HTTPSConnection")
    def test_https(self, connection):
        conn = connection.return_value
        res = conn.getresponse.return_value
        args = {"x": {"id": "C1"}}
        read = connect("slack_channel", args)
        args["x"]["id"] = "C2"
        res.status = 200
        res.read.return_value = b'{"ok":true,"channel":{"id":"C1","name":"ops","is_archived":false,"secret":"hidden"}}'
        self.assertEqual(
            read("x"),
            {"channel.id": "C1", "channel.name": "ops", "channel.is_archived": False},
        )
        connection.assert_called_with("slack.com", timeout=10)
        self.assertEqual(
            conn.request.call_args.args, ("GET", "/api/conversations.info?channel=C1")
        )
        for status, raw in [
            (302, b""),
            (401, b""),
            (429, b""),
            (200, b'{"ok":false}'),
            (200, b"x" * 1048577),
            (200, b'{"ok":true,"ok":false}'),
            (200, b"not json"),
        ]:
            res.status = status
            res.read.return_value = raw
            with self.assertRaises((ValueError, RuntimeError)):
                read("x")
        self.assertEqual(conn.close.call_count, 8)

    @patch("marketplace.HTTPSConnection")
    def test_decimal(self, connection):
        res = connection.return_value.getresponse.return_value
        res.status = 200
        res.read.return_value = b'{"Invoice":{"Id":"12","TotalAmt":12.30,"Balance":0.01,"CurrencyRef":{"value":"GBP"}}}'
        row = connect("quickbooks_invoice", {"one": {"realm": "55", "id": "12"}})("one")
        self.assertEqual(row["Invoice.TotalAmt"], "12.30")
        self.assertEqual(row["Invoice.Balance"], "0.01")

    def test_guide(self):
        self.assertEqual(
            (
                Path(__file__).resolve().parents[1] / "marketplace/DIRECTORY.md"
            ).read_text(),
            guide(),
        )

    def test_browser(self):
        self.assertEqual(
            (
                Path(__file__).resolve().parents[1] / "marketplace/index.html"
            ).read_text(),
            browser(),
        )
        self.assertEqual(len(listing("espocrm.relationships")), 1)
        with self.assertRaises(ValueError):
            mount({"github_repo": str, "stripe_invoice": str})

    def test_independent_examples(self):
        cases = [
            (
                "outlook_message",
                {"id": "mail1"},
                "/v1.0/me/messages/mail1",
                {"$select": "id,subject,isRead,receivedDateTime"},
                {
                    "id": "mail1",
                    "subject": "Subject",
                    "isRead": False,
                    "receivedDateTime": "2026-02-01T12:00Z",
                    "body": "hidden",
                },
            ),
            (
                "sheets_book",
                {"id": "book1"},
                "/v4/spreadsheets/book1",
                {"fields": "spreadsheetId,properties(title,locale)"},
                {
                    "spreadsheetId": "book1",
                    "properties": {"title": "Plan", "locale": "en_GB"},
                },
            ),
            (
                "jira_issue",
                {"key": "TEST-7"},
                "/rest/api/3/issue/TEST-7",
                {"fields": "summary,status"},
                {
                    "key": "TEST-7",
                    "fields": {"summary": "Demo", "status": {"name": "Done"}},
                },
            ),
            (
                "zendesk_ticket",
                {"id": "8"},
                "/api/v2/tickets/8.json",
                {},
                {"ticket": {"id": 8, "priority": None, "status": "open"}},
            ),
        ]
        for key, args, path, query, doc in cases:
            calls = []

            def get(url, *, params, doc=doc, calls=calls):
                calls.append((url, params))
                return doc

            result = bind(key, get, {"x": args})("x")
            self.assertNotIn("body", result)
            self.assertEqual(calls, [(path, query)])

    def test_redaction(self):
        def broken(*args, **kwargs):
            raise OSError("private context")

        with self.assertRaisesRegex(RuntimeError, "^upstream read failed$"):
            bind("stripe_invoice", broken, {"test": {"id": "x"}})("test")
