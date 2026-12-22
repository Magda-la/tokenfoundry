import unittest

from marketplace.suggest import suggest


class Discovery(unittest.TestCase):
    def test_scoped(self):
        enabled = ["stripe_invoice", "quickbooks_invoice", "stripe_payment"]
        result = suggest("How much is due on the Stripe invoice?", enabled)
        self.assertEqual([r["id"] for r in result["candidates"]], ["stripe_invoice"])
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(
            suggest("Stripe invoice", ["quickbooks_invoice"])["status"], "no_match"
        )
        self.assertEqual(suggest("Which invoice?", enabled)["status"], "clarify")

    def test_catalogue(self):
        from marketplace.__main__ import listing

        ids = [r["id"] for r in listing("")]
        for question, key in [
            ("Stripe invoices", "stripe_invoice"),
            ("What is the status of the Jira ticket?", "jira_issue"),
            ("GitHub pull request merge status", "github_pull"),
            ("Where is my PayPal order?", "paypal_order"),
            ("EspoCRM related records", "espocrm.relationships"),
            ("How big is the file on OneDrive?", "onedrive_item"),
        ]:
            with self.subTest(question=question):
                self.assertEqual(suggest(question, ids)["candidates"][0]["id"], key)
        for q in [
            "Delete the Stripe invoice",
            "What is the weather?",
            "Send a Slack channel message",
            "What is the status?",
            "Stripe subscription",
        ]:
            self.assertEqual(
                suggest(q, ["stripe_invoice", "slack_channel"])["candidates"], [], q
            )
        self.assertEqual(suggest("ticket", ids)["status"], "clarify")
        self.assertLessEqual(len(suggest("task", ids)["candidates"]), 3)
        self.assertEqual(suggest("Stripe invoice", [])["candidates"], [])
        for scope in ["stripe_invoice", ["not_a_tool"], None]:
            with self.assertRaises(ValueError):
                suggest("invoice", scope)

    def test_task_ranking(self):
        from marketplace.__main__ import listing

        ids = [r["id"] for r in listing("")]
        cases = {
            "How many stars does this GitHub repo have?": "github_repo",
            "Has the GitLab pipeline passed?": "gitlab_pipeline",
            "What is the latest npm package release?": "npm_latest",
            "Show the Docker Hub tag status": "docker_tag",
            "What is the Outlook folder count?": "outlook_folder",
            "When was the SharePoint list created?": "sharepoint_list",
            "Microsoft Teams channel membership type?": "teams_channel",
            "Show the Google Drive file metadata": "drive_file",
            "What is the Gmail label name?": "gmail_label",
            "What is the Google Calendar event status?": "gcal_event",
            "Give me the Google Slides presentation title": "slides_deck",
            "Has the Asana task been completed?": "asana_task",
            "Is the Trello board closed?": "trello_board",
            "What version is the Confluence page?": "confluence_page",
            "Show the HubSpot deal properties": "hubspot_deal",
            "What priority is the Zendesk ticket?": "zendesk_ticket",
            "What is the Stripe refund amount?": "stripe_refund",
            "How much is outstanding on the QuickBooks supplier bill?": "quickbooks_bill",
            "What is the Square order total?": "square_order",
            "What is the PayPal capture status?": "paypal_capture",
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                options = suggest(question, ids)["candidates"]
                self.assertEqual([opt["id"] for opt in options][:1], [expected])
