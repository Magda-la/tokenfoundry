# Tool directory

65 tools · 36 applications · read only

[Setup and verification](README.md) · [Machine-readable search](#export)

## Customers and commerce

| Application and API docs | Operation | Use | Host parameters |
|---|---|---|---|
| [Airtable](https://airtable.com/developers/web/api/get-record) | `airtable_record` | Record identity and creation time | base, id, table |
| [EspoCRM](../connectors/espocrm.py) | `espocrm.relationships` | Read related records | See connectors.espocrm.bind |
| [Freshdesk](https://developers.freshdesk.com/api/) | `freshdesk_ticket` | Ticket status and priority codes | id |
| [HubSpot](https://developers.hubspot.com/docs/api-reference/crm-objects-v3/guide) | `hubspot_deal` | Deal properties | id |
| [HubSpot](https://developers.hubspot.com/docs/api-reference/crm-objects-v3/guide) | `hubspot_company` | Company properties | id |
| [HubSpot](https://developers.hubspot.com/docs/api-reference/crm-objects-v3/guide) | `hubspot_ticket` | Ticket properties | id |
| [Stripe](https://docs.stripe.com/api) | `stripe_invoice` | Invoice status and amount due | id |
| [Stripe](https://docs.stripe.com/api) | `stripe_payment` | Payment intent amount and status | id |
| [Stripe](https://docs.stripe.com/api) | `stripe_refund` | Refund status and amount | id |
| [Stripe](https://docs.stripe.com/api) | `stripe_subscription` | Subscription status | id |
| [Stripe](https://docs.stripe.com/api) | `stripe_product` | Product name and active flag | id |
| [Zendesk](https://developer.zendesk.com/api-reference/ticketing/) | `zendesk_ticket` | Ticket status and priority | id |
| [Zendesk](https://developer.zendesk.com/api-reference/ticketing/) | `zendesk_org` | Organisation name | id |

## Development

| Application and API docs | Operation | Use | Host parameters |
|---|---|---|---|
| [Docker Hub](https://docs.docker.com/reference/api/hub/latest/) | `docker_image` | Image repository statistics | name, namespace |
| [Docker Hub](https://docs.docker.com/reference/api/hub/latest/) | `docker_tag` | Image tag status | namespace, repo, tag |
| [GitHub](https://docs.github.com/en/rest) | `github_repo` | Repository visibility and stars | owner, repo |
| [GitHub](https://docs.github.com/en/rest) | `github_issue` | Issue or pull request status | number, owner, repo |
| [GitHub](https://docs.github.com/en/rest) | `github_pull` | Pull request merge status | number, owner, repo |
| [GitHub](https://docs.github.com/en/rest) | `github_run` | Actions workflow result | id, owner, repo |
| [GitHub](https://docs.github.com/en/rest) | `github_release` | Release by numeric ID | id, owner, repo |
| [GitLab](https://docs.gitlab.com/api/) | `gitlab_project` | Project and visibility | id |
| [GitLab](https://docs.gitlab.com/api/) | `gitlab_issue` | Project issue status | iid, project |
| [GitLab](https://docs.gitlab.com/api/) | `gitlab_merge` | Merge request status | iid, project |
| [GitLab](https://docs.gitlab.com/api/) | `gitlab_pipeline` | Pipeline status | id, project |
| [PyPI](https://docs.pypi.org/api/json/) | `pypi_package` | Python package and latest version | name |
| [crates.io](https://crates.io/data-access) | `crates_package` | Rust crate version and downloads | name |
| [npm](https://github.com/npm/registry/blob/main/docs/REGISTRY-API.md) | `npm_latest` | Latest package release | name |

## Finance and retail

| Application and API docs | Operation | Use | Host parameters |
|---|---|---|---|
| [PayPal](https://developer.paypal.com/docs/api/orders/v2/) | `paypal_order` | Checkout order state | id |
| [PayPal](https://developer.paypal.com/docs/api/orders/v2/) | `paypal_capture` | Captured payment status | id |
| [QuickBooks Online](https://developer.intuit.com/app/developer/qbo/docs/api/accounting/all-entities/invoice) | `quickbooks_invoice` | Invoice total and unpaid balance | id, realm |
| [QuickBooks Online](https://developer.intuit.com/app/developer/qbo/docs/api/accounting/all-entities/invoice) | `quickbooks_bill` | Supplier bill balance | id, realm |
| [Square](https://developer.squareup.com/reference/square) | `square_payment` | Payment status and amount | id |
| [Square](https://developer.squareup.com/reference/square) | `square_order` | Order state and total | id |

## Google Workspace

| Application and API docs | Operation | Use | Host parameters |
|---|---|---|---|
| [Gmail](https://developers.google.com/workspace/gmail/api/reference/rest/v1/users.messages/get) | `gmail_message` | Message and thread IDs | id |
| [Gmail](https://developers.google.com/workspace/gmail/api/reference/rest/v1/users.messages/get) | `gmail_label` | Label name and type | id |
| [Google Calendar](https://developers.google.com/workspace/calendar/api/v3/reference) | `gcal_event` | Calendar event status | calendar, id |
| [Google Docs](https://developers.google.com/workspace/docs/api/reference/rest/v1/documents/get) | `docs_document` | Document title | id |
| [Google Drive](https://developers.google.com/workspace/drive/api/reference/rest/v3/files/get) | `drive_file` | File metadata without contents | id |
| [Google Sheets](https://developers.google.com/workspace/sheets/api/reference/rest/v4/spreadsheets/get) | `sheets_book` | Workbook title and locale | id |
| [Google Slides](https://developers.google.com/workspace/slides/api/reference/rest/v1/presentations/get) | `slides_deck` | Presentation title | id |
| [Google Tasks](https://developers.google.com/workspace/tasks/reference/rest) | `gtasks_task` | Task title and status | id, list |

## Microsoft 365

| Application and API docs | Operation | Use | Host parameters |
|---|---|---|---|
| [Microsoft Planner](https://learn.microsoft.com/graph/api/overview) | `planner_task` | Task completion percentage | id |
| [Microsoft Planner](https://learn.microsoft.com/graph/api/overview) | `planner_plan` | Plan title | id |
| [Microsoft Teams](https://learn.microsoft.com/graph/api/overview) | `teams_channel` | Channel name and membership type | id, team |
| [Microsoft To Do](https://learn.microsoft.com/graph/api/overview) | `todo_list` | Task list name | id |
| [Microsoft To Do](https://learn.microsoft.com/graph/api/overview) | `todo_task` | Task priority and completion state | id, list |
| [OneDrive](https://learn.microsoft.com/graph/api/overview) | `onedrive_item` | File name, size and modification date | id |
| [Outlook](https://learn.microsoft.com/graph/api/overview) | `outlook_message` | Email subject and read state | id |
| [Outlook](https://learn.microsoft.com/graph/api/overview) | `outlook_folder` | Mail folder counts | id |
| [Outlook Calendar](https://learn.microsoft.com/graph/api/overview) | `calendar_event` | Event subject and start time | id |
| [SharePoint](https://learn.microsoft.com/graph/api/overview) | `sharepoint_list` | List name and creation date | id, site |
| [SharePoint](https://learn.microsoft.com/graph/api/overview) | `sharepoint_item` | List item timestamps | id, list, site |

## Projects and collaboration

| Application and API docs | Operation | Use | Host parameters |
|---|---|---|---|
| [Asana](https://developers.asana.com/reference) | `asana_task` | Task completion | id |
| [Asana](https://developers.asana.com/reference) | `asana_project` | Project archive state | id |
| [ClickUp](https://developer.clickup.com/reference) | `clickup_task` | Task name and status | id |
| [ClickUp](https://developer.clickup.com/reference) | `clickup_list` | List name | id |
| [Confluence Cloud](https://developer.atlassian.com/cloud/confluence/rest/v2/) | `confluence_page` | Page status and version | id |
| [Confluence Cloud](https://developer.atlassian.com/cloud/confluence/rest/v2/) | `confluence_space` | Space name and key | id |
| [Jira Cloud](https://developer.atlassian.com/cloud/jira/platform/rest/v3/) | `jira_issue` | Issue summary and workflow state | key |
| [Jira Cloud](https://developer.atlassian.com/cloud/jira/platform/rest/v3/) | `jira_project` | Project by key | key |
| [Notion](https://developers.notion.com/reference/retrieve-a-page) | `notion_page` | Page timestamps | id |
| [Slack](https://docs.slack.dev/reference/methods/conversations.info/) | `slack_channel` | Public channel status | id |
| [Trello](https://developer.atlassian.com/cloud/trello/rest/) | `trello_card` | Card name and closed status | id |
| [Trello](https://developer.atlassian.com/cloud/trello/rest/) | `trello_list` | List name and closed status | id |
| [Trello](https://developer.atlassian.com/cloud/trello/rest/) | `trello_board` | Board name and closed status | id |

## Export

Run `python3 -m marketplace --json` from the checkout. For one entry, run `python3 -m marketplace stripe_invoice --json`. The export includes origins, permissions, field paths and fixed query parameters. EspoCRM uses its own relationship manifest.
