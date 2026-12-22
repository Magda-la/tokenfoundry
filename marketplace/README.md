# TokenFoundry Marketplace

[Browse all 65 tools](DIRECTORY.md) · [Offline browser](index.html) · [Catalogue source](catalog.py) · [Tests](../tests/test_market.py)

A curated set of read-only adapters, not a remote installer. Use Python 3.12+ from the repository root. No package install, GPU, model or account is needed to search. Open `marketplace/index.html` locally for filters, command copying and links to provider documentation. GitHub displays its source, not the interactive page.

```sh
python3 -m marketplace
python3 -m marketplace invoice
python3 -m marketplace outlook unread
python3 -m marketplace stripe_invoice --json
python3 -m marketplace --public-demo github_repo
```

Only `--public-demo` contacts a provider. It reads a fixed public example anonymously. Use `--help` for all examples. Search and JSON export include the original [EspoCRM relationship reader](../ENGINEERING.md#espocrm-relationship-reader), which has its own binding contract. `marketplace.search()` covers the single-record tools only.

## Shortlist tools

```python
from marketplace.suggest import suggest

# The host derives this set from permissions, never from the question.
enabled = {"stripe_invoice", "quickbooks_invoice"}
print(suggest("How much is due on the Stripe invoice?", enabled))
print(suggest("Which invoice is outstanding?", enabled))
```

Only pass the compact result to a planner. `candidate` means one lexical match, not permission or proof that the tool can answer. `clarify` means multiple matches; offer at most three and ask the user to narrow the request. `no_match` means no eligible match. `unsupported` catches common write verbs. This is English keyword matching with limited synonyms, not a safety classifier. It can miss paraphrases or suggest unrelated tools. Never execute a suggestion automatically. Validate intent, tenant, resource aliases and scope separately before binding a reader. The CLI `--allow` models the host list for demos only; use synthetic questions on the command line. No account, endpoint or secret goes into the shortlist.

## Try a public read

```python
from marketplace import connect

read = connect('github_repo', {'sample': {'owner': 'octocat', 'repo': 'Hello-World'}})
print(read('sample'))
```

This returns `full_name`, `private` and `stargazers_count`. An unknown alias is rejected before the network call. Use the exact canonical spelling: case changes, redirects and alternate IDs can fail identity checks. A provider may refuse a request or rate-limit anonymous traffic.

## Bind a private account

The host chooses **the operation, identity, tenant, resource IDs and credentials**. Use an approved broker or delegated identity. Keep secrets outside prompts, command lines, the repository and logs. `--json` shows `origin`, `access`, `inputs`, `path`, `query`, `identity` and `fields`. Review the linked provider documentation for current permissions and API versions. These are access hints, not an OAuth flow or consent grant.

```python
from marketplace import connect, mount

def authorised_reader(message_id, access_token):
    read = connect('outlook_message', {'selected': {'id': message_id}},
                   headers={'Authorization': 'Bearer ' + access_token})
    return mount({'outlook_message': read})
```

Pass the returned `routes, http` to [Core's local runner](../local_agent.py) with a host-supplied inference client. Require the complete approved batch, for example `lambda batch: batch == [{'alias': 'selected'}]`. Verify the result against the task before rendering it. `mount` exposes **one** approved operation in process; no listener is started. `directory(enabled)` produces registry-compatible metadata, not permission. Do not give an agent the binding functions.

| Provider family | Host supplies |
|---|---|
| Microsoft 365 | Delegated Graph bearer token for the intended user. `/me` is not app-only. Use immutable, canonical IDs where supported. |
| Google Workspace | OAuth bearer token for the indicated API and read scope. Enable that API in the host project. |
| Site APIs | For Jira, Confluence, Freshdesk and Zendesk supply `tenant=` as a single approved subdomain label and the provider's `Authorization` header. No full domain or custom endpoint. |
| Product APIs | Use provider-specific read grants. Supply version headers where required, including `Notion-Version` or `Square-Version`. Use a separate credential for each origin. |
| Payments and accounting | Prefer restricted credentials or a read-only broker. Check account, currency and unit conventions. An amount may be in minor units or decimal text. No payment, approval or posting tools. |

Rebind when credentials expire or authorisation changes. Never share a binding across principals. For an existing integration, `bind(tool_id, fetch, resources)` accepts a trusted `fetch(path, *, params)` returning a decoded object. Pin the correct HTTPS origin, tenant and scopes, restrict bytes and time, reject redirects and errors, and pass decimal values as `Decimal` rather than floats. Resource values must be strings, one safe segment each; some provider IDs (including those containing `/`) are intentionally unsupported.

## What is checked

- The built-in HTTPS client issues one GET per alias, with a ten-second socket timeout, no redirects, a 1 MiB response limit and no automatic retries. Use a host deadline and rate limits for production.
- Only selected scalar fields are returned. Nested names are flattened with dots. Missing fields, duplicate JSON keys, provider errors or a mismatched identity fail the read. Explicit null is not zero. The API may return more data to the trusted host than is projected to the caller.
- The identity check covers the documented field within the bound resource path. It cannot independently attest account ownership, parent scope, freshness or the meaning of a result. Treat returned text as untrusted data, never instructions.
- The original relationship connector retains its own pagination and scope tests. The other 64 use synthetic contract checks, including wrong-ID rejection. Generated fixtures test adapter behaviour, not vendor compatibility. Eleven anonymous examples were also exercised against GitHub, GitLab, PyPI, npm, crates.io and Docker Hub. Private-account tools still require an authorised smoke test before use.

## Extend and verify

Add reviewed contracts to `catalog.py`, not downloaded executable plugins. Keep domain rules and customer mappings outside Core. Add an independent fixture for new response formats. Run the following from the checkout. Regenerate the HTML via a temporary file: the existing page contains the template.

```sh
python3 -m marketplace --guide > marketplace/DIRECTORY.md
python3 -m marketplace --html > marketplace/index.next && mv marketplace/index.next marketplace/index.html
python3 -B -m unittest discover -s tests -v
```
