"""Curated single-record GET contracts. Paths are relative to the named API origin."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Tool:
    id: str
    app: str
    category: str
    title: str
    origin: str
    access: str
    docs: str
    path: str
    identity: str
    match: str
    fields: tuple[str, ...]
    query: tuple[tuple[str, str], ...]


def _build():
    tools = {}

    def app(prefix, name, origin, access, docs):
        def add(key, title, path, identity="id", match="{id}", fields="", **params):
            ident = prefix + "_" + key
            if ident in tools:
                raise ValueError("duplicate operation")
            tools[ident] = Tool(
                ident,
                name,
                category,
                title,
                origin,
                access,
                "https://" + docs,
                path,
                identity,
                match,
                (identity, *fields.split()),
                tuple(
                    ("fields" if k == "fieldsMask" else k, v) for k, v in params.items()
                ),
            )

        return add

    category = "Development"
    add = app(
        "github",
        "GitHub",
        "api.github.com",
        "Public or fine-grained token with resource read access",
        "docs.github.com/en/rest",
    )
    add(
        "repo",
        "Repository visibility and stars",
        "/repos/{owner}/{repo}",
        "full_name",
        "{owner}/{repo}",
        "private stargazers_count",
    )
    add(
        "issue",
        "Issue or pull request status",
        "/repos/{owner}/{repo}/issues/{number}",
        "number",
        "{number}",
        "title state comments",
    )
    add(
        "pull",
        "Pull request merge status",
        "/repos/{owner}/{repo}/pulls/{number}",
        "number",
        "{number}",
        "title state merged draft",
    )
    add(
        "run",
        "Actions workflow result",
        "/repos/{owner}/{repo}/actions/runs/{id}",
        fields="status conclusion run_number",
    )
    add(
        "release",
        "Release by numeric ID",
        "/repos/{owner}/{repo}/releases/{id}",
        fields="tag_name draft prerelease",
    )
    add = app(
        "gitlab",
        "GitLab",
        "gitlab.com",
        "Public or read_api token",
        "docs.gitlab.com/api/",
    )
    add(
        "project",
        "Project and visibility",
        "/api/v4/projects/{id}",
        fields="path_with_namespace visibility star_count",
    )
    add(
        "issue",
        "Project issue status",
        "/api/v4/projects/{project}/issues/{iid}",
        "iid",
        "{iid}",
        "title state",
    )
    add(
        "merge",
        "Merge request status",
        "/api/v4/projects/{project}/merge_requests/{iid}",
        "iid",
        "{iid}",
        "title state draft",
    )
    add(
        "pipeline",
        "Pipeline status",
        "/api/v4/projects/{project}/pipelines/{id}",
        fields="status ref sha",
    )
    add = app("pypi", "PyPI", "pypi.org", "Public", "docs.pypi.org/api/json/")
    add(
        "package",
        "Python package and latest version",
        "/pypi/{name}/json",
        "info.name",
        "{name}",
        "info.version info.requires_python",
    )
    add = app(
        "npm",
        "npm",
        "registry.npmjs.org",
        "Public, unscoped packages",
        "github.com/npm/registry/blob/main/docs/REGISTRY-API.md",
    )
    add(
        "latest",
        "Latest package release",
        "/{name}/latest",
        "name",
        "{name}",
        "version license",
    )
    add = app(
        "crates",
        "crates.io",
        "crates.io",
        "Public; identify your client",
        "crates.io/data-access",
    )
    add(
        "package",
        "Rust crate version and downloads",
        "/api/v1/crates/{name}",
        "crate.id",
        "{name}",
        "crate.max_version crate.downloads",
    )
    add = app(
        "docker",
        "Docker Hub",
        "hub.docker.com",
        "Public or repository read token",
        "docs.docker.com/reference/api/hub/latest/",
    )
    add(
        "image",
        "Image repository statistics",
        "/v2/repositories/{namespace}/{name}/",
        "name",
        "{name}",
        "namespace pull_count star_count",
    )
    add(
        "tag",
        "Image tag status",
        "/v2/repositories/{namespace}/{repo}/tags/{tag}/",
        "name",
        "{tag}",
        "last_updated full_size",
    )
    category = "Microsoft 365"

    def graph(prefix, name, scope):
        return app(
            prefix,
            name,
            "graph.microsoft.com",
            "Delegated " + scope,
            "learn.microsoft.com/graph/api/overview",
        )

    add = graph("outlook", "Outlook", "Mail.ReadBasic")
    add(
        "message",
        "Email subject and read state",
        "/v1.0/me/messages/{id}",
        fields="subject isRead receivedDateTime",
        **{"$select": "id,subject,isRead,receivedDateTime"},
    )
    add(
        "folder",
        "Mail folder counts",
        "/v1.0/me/mailFolders/{id}",
        fields="displayName totalItemCount unreadItemCount",
    )
    add = graph("calendar", "Outlook Calendar", "Calendars.ReadBasic")
    add(
        "event",
        "Event subject and start time",
        "/v1.0/me/events/{id}",
        fields="subject start.dateTime start.timeZone isCancelled",
        **{"$select": "id,subject,start,isCancelled"},
    )
    add = graph("onedrive", "OneDrive", "Files.Read")
    add(
        "item",
        "File name, size and modification date",
        "/v1.0/me/drive/items/{id}",
        fields="name size lastModifiedDateTime",
        **{"$select": "id,name,size,lastModifiedDateTime"},
    )
    add = graph("sharepoint", "SharePoint", "Sites.Read.All")
    add(
        "list",
        "List name and creation date",
        "/v1.0/sites/{site}/lists/{id}",
        fields="displayName createdDateTime",
    )
    add(
        "item",
        "List item timestamps",
        "/v1.0/sites/{site}/lists/{list}/items/{id}",
        fields="createdDateTime lastModifiedDateTime",
    )
    add = graph("teams", "Microsoft Teams", "Channel.ReadBasic.All")
    add(
        "channel",
        "Channel name and membership type",
        "/v1.0/teams/{team}/channels/{id}",
        fields="displayName membershipType",
    )
    add = graph("todo", "Microsoft To Do", "Tasks.Read")
    add("list", "Task list name", "/v1.0/me/todo/lists/{id}", fields="displayName")
    add(
        "task",
        "Task priority and completion state",
        "/v1.0/me/todo/lists/{list}/tasks/{id}",
        fields="title importance status",
    )
    add = graph("planner", "Microsoft Planner", "Tasks.Read")
    add(
        "task",
        "Task completion percentage",
        "/v1.0/planner/tasks/{id}",
        fields="title percentComplete",
    )
    add("plan", "Plan title", "/v1.0/planner/plans/{id}", fields="title")
    category = "Google Workspace"
    add = app(
        "drive",
        "Google Drive",
        "www.googleapis.com",
        "OAuth drive.metadata.readonly",
        "developers.google.com/workspace/drive/api/reference/rest/v3/files/get",
    )
    add(
        "file",
        "File metadata without contents",
        "/drive/v3/files/{id}",
        fields="name mimeType modifiedTime",
        fieldsMask="id,name,mimeType,modifiedTime",
    )
    add = app(
        "gmail",
        "Gmail",
        "gmail.googleapis.com",
        "OAuth gmail.metadata",
        "developers.google.com/workspace/gmail/api/reference/rest/v1/users.messages/get",
    )
    add(
        "message",
        "Message and thread IDs",
        "/gmail/v1/users/me/messages/{id}",
        fields="threadId",
        format="minimal",
    )
    add(
        "label",
        "Label name and type",
        "/gmail/v1/users/me/labels/{id}",
        fields="name type",
    )
    add = app(
        "gcal",
        "Google Calendar",
        "www.googleapis.com",
        "OAuth calendar.readonly",
        "developers.google.com/workspace/calendar/api/v3/reference",
    )
    add(
        "event",
        "Calendar event status",
        "/calendar/v3/calendars/{calendar}/events/{id}",
        fields="status updated",
    )
    add = app(
        "sheets",
        "Google Sheets",
        "sheets.googleapis.com",
        "OAuth spreadsheets.readonly",
        "developers.google.com/workspace/sheets/api/reference/rest/v4/spreadsheets/get",
    )
    add(
        "book",
        "Workbook title and locale",
        "/v4/spreadsheets/{id}",
        "spreadsheetId",
        "{id}",
        "properties.title properties.locale",
        fieldsMask="spreadsheetId,properties(title,locale)",
    )
    add = app(
        "docs",
        "Google Docs",
        "docs.googleapis.com",
        "OAuth documents.readonly",
        "developers.google.com/workspace/docs/api/reference/rest/v1/documents/get",
    )
    add(
        "document",
        "Document title",
        "/v1/documents/{id}",
        "documentId",
        "{id}",
        "title",
        fieldsMask="documentId,title",
    )
    add = app(
        "slides",
        "Google Slides",
        "slides.googleapis.com",
        "OAuth presentations.readonly",
        "developers.google.com/workspace/slides/api/reference/rest/v1/presentations/get",
    )
    add(
        "deck",
        "Presentation title",
        "/v1/presentations/{id}",
        "presentationId",
        "{id}",
        "title",
        fieldsMask="presentationId,title",
    )
    add = app(
        "gtasks",
        "Google Tasks",
        "tasks.googleapis.com",
        "OAuth tasks.readonly",
        "developers.google.com/workspace/tasks/reference/rest",
    )
    add(
        "task",
        "Task title and status",
        "/tasks/v1/lists/{list}/tasks/{id}",
        fields="title status updated",
    )
    category = "Projects and collaboration"
    add = app(
        "jira",
        "Jira Cloud",
        "{tenant}.atlassian.net",
        "Site API token with browse access",
        "developer.atlassian.com/cloud/jira/platform/rest/v3/",
    )
    add(
        "issue",
        "Issue summary and workflow state",
        "/rest/api/3/issue/{key}",
        "key",
        "{key}",
        "fields.summary fields.status.name",
        fieldsMask="summary,status",
    )
    add(
        "project",
        "Project by key",
        "/rest/api/3/project/{key}",
        "key",
        "{key}",
        "name projectTypeKey",
    )
    add = app(
        "confluence",
        "Confluence Cloud",
        "{tenant}.atlassian.net",
        "Site API token with view access",
        "developer.atlassian.com/cloud/confluence/rest/v2/",
    )
    add(
        "page",
        "Page status and version",
        "/wiki/api/v2/pages/{id}",
        fields="title status version.number",
    )
    add("space", "Space name and key", "/wiki/api/v2/spaces/{id}", fields="name key")
    add = app(
        "asana",
        "Asana",
        "app.asana.com",
        "OAuth tasks:read or projects:read",
        "developers.asana.com/reference",
    )
    add(
        "task",
        "Task completion",
        "/api/1.0/tasks/{id}",
        "data.gid",
        "{id}",
        "data.name data.completed",
        opt_fields="name,completed",
    )
    add(
        "project",
        "Project archive state",
        "/api/1.0/projects/{id}",
        "data.gid",
        "{id}",
        "data.name data.archived",
        opt_fields="name,archived",
    )
    add = app(
        "trello",
        "Trello",
        "api.trello.com",
        "OAuth header with read scope",
        "developer.atlassian.com/cloud/trello/rest/",
    )
    for key in ("card", "list", "board"):
        add(
            key,
            key.title() + " name and closed status",
            "/1/" + key + "s/{id}",
            fields="name closed",
            fieldsMask="name,closed",
        )
    add = app(
        "clickup",
        "ClickUp",
        "api.clickup.com",
        "Authorised workspace token",
        "developer.clickup.com/reference",
    )
    add(
        "task", "Task name and status", "/api/v2/task/{id}", fields="name status.status"
    )
    add("list", "List name", "/api/v2/list/{id}", fields="name")
    add = app(
        "notion",
        "Notion",
        "api.notion.com",
        "Read content integration plus Notion-Version header",
        "developers.notion.com/reference/retrieve-a-page",
    )
    add(
        "page",
        "Page timestamps",
        "/v1/pages/{id}",
        fields="created_time last_edited_time",
    )
    add = app(
        "slack",
        "Slack",
        "slack.com",
        "OAuth channels:read for public channels",
        "docs.slack.dev/reference/methods/conversations.info/",
    )
    add(
        "channel",
        "Public channel status",
        "/api/conversations.info",
        "channel.id",
        "{id}",
        "channel.name channel.is_archived",
        channel="{id}",
    )
    category = "Customers and commerce"
    add = app(
        "hubspot",
        "HubSpot",
        "api.hubapi.com",
        "CRM object read scope for the selected type",
        "developers.hubspot.com/docs/api-reference/crm-objects-v3/guide",
    )
    for key, plural, props in [
        ("deal", "deals", "dealname dealstage"),
        ("company", "companies", "name domain"),
        ("ticket", "tickets", "subject hs_pipeline_stage"),
    ]:
        add(
            key,
            key.title() + " properties",
            "/crm/v3/objects/" + plural + "/{id}",
            fields=" ".join("properties." + x for x in props.split()),
            properties=props.replace(" ", ","),
        )
    add = app(
        "zendesk",
        "Zendesk",
        "{tenant}.zendesk.com",
        "OAuth read with ticket or organisation access",
        "developer.zendesk.com/api-reference/ticketing/",
    )
    add(
        "ticket",
        "Ticket status and priority",
        "/api/v2/tickets/{id}.json",
        "ticket.id",
        "{id}",
        "ticket.status ticket.priority",
    )
    add(
        "org",
        "Organisation name",
        "/api/v2/organizations/{id}.json",
        "organization.id",
        "{id}",
        "organization.name",
    )
    add = app(
        "freshdesk",
        "Freshdesk",
        "{tenant}.freshdesk.com",
        "Agent API key with read access",
        "developers.freshdesk.com/api/",
    )
    add(
        "ticket",
        "Ticket status and priority codes",
        "/api/v2/tickets/{id}",
        fields="status priority",
    )
    add = app(
        "stripe",
        "Stripe",
        "api.stripe.com",
        "Restricted key, read only for selected resource",
        "docs.stripe.com/api",
    )
    add(
        "invoice",
        "Invoice status and amount due",
        "/v1/invoices/{id}",
        fields="status amount_due currency",
    )
    add(
        "payment",
        "Payment intent amount and status",
        "/v1/payment_intents/{id}",
        fields="status amount currency",
    )
    add(
        "refund",
        "Refund status and amount",
        "/v1/refunds/{id}",
        fields="status amount currency",
    )
    add(
        "subscription",
        "Subscription status",
        "/v1/subscriptions/{id}",
        fields="status cancel_at_period_end",
    )
    add(
        "product",
        "Product name and active flag",
        "/v1/products/{id}",
        fields="name active",
    )
    add = app(
        "airtable",
        "Airtable",
        "api.airtable.com",
        "PAT data.records:read for selected base",
        "airtable.com/developers/web/api/get-record",
    )
    add(
        "record",
        "Record identity and creation time",
        "/v0/{base}/{table}/{id}",
        fields="createdTime",
    )
    category = "Finance and retail"
    add = app(
        "square",
        "Square",
        "connect.squareup.com",
        "OAuth PAYMENTS_READ or ORDERS_READ plus Square-Version",
        "developer.squareup.com/reference/square",
    )
    add(
        "payment",
        "Payment status and amount",
        "/v2/payments/{id}",
        "payment.id",
        "{id}",
        "payment.status payment.amount_money.amount payment.amount_money.currency",
    )
    add(
        "order",
        "Order state and total",
        "/v2/orders/{id}",
        "order.id",
        "{id}",
        "order.state order.total_money.amount order.total_money.currency",
    )
    add = app(
        "paypal",
        "PayPal",
        "api-m.paypal.com",
        "Merchant OAuth access to the order or capture",
        "developer.paypal.com/docs/api/orders/v2/",
    )
    add(
        "order",
        "Checkout order state",
        "/v2/checkout/orders/{id}",
        fields="status intent",
    )
    add(
        "capture",
        "Captured payment status",
        "/v2/payments/captures/{id}",
        fields="status amount.value amount.currency_code",
    )
    add = app(
        "quickbooks",
        "QuickBooks Online",
        "quickbooks.api.intuit.com",
        "OAuth com.intuit.quickbooks.accounting; use a read-restricted broker",
        "developer.intuit.com/app/developer/qbo/docs/api/accounting/all-entities/invoice",
    )
    add(
        "invoice",
        "Invoice total and unpaid balance",
        "/v3/company/{realm}/invoice/{id}",
        "Invoice.Id",
        "{id}",
        "Invoice.TotalAmt Invoice.Balance Invoice.CurrencyRef.value",
    )
    add(
        "bill",
        "Supplier bill balance",
        "/v3/company/{realm}/bill/{id}",
        "Bill.Id",
        "{id}",
        "Bill.TotalAmt Bill.Balance Bill.CurrencyRef.value",
    )
    return tools


TOOLS = _build()
