"""Browse locally; network calls are explicit public examples only."""

import argparse
import json
from pathlib import Path

from . import connect, search

PUBLIC = {
    "github_repo": {"owner": "octocat", "repo": "Hello-World"},
    "github_issue": {"owner": "octocat", "repo": "Hello-World", "number": "1"},
    "github_pull": {"owner": "python", "repo": "cpython", "number": "1"},
    "gitlab_issue": {"project": "278964", "iid": "1"},
    "gitlab_merge": {"project": "278964", "iid": "1"},
    "gitlab_project": {"id": "278964"},
    "pypi_package": {"name": "httpx"},
    "npm_latest": {"name": "react"},
    "crates_package": {"name": "serde"},
    "docker_image": {"namespace": "library", "name": "python"},
    "docker_tag": {"namespace": "library", "repo": "python", "tag": "3.12-slim"},
}


def listing(term):
    rows = search(term)
    if all(
        w in "espocrm.relationships crm read related records"
        for w in term.casefold().split()
    ):
        manifest = json.loads(Path(__file__).with_name("espocrm.json").read_text())
        rows.append(
            dict(
                manifest,
                app="EspoCRM",
                category="Customers and commerce",
                title="Read related records",
                inputs=["See connectors.espocrm.bind"],
            )
        )
    return rows


def guide():
    rows = listing("")
    lines = [
        "# Tool directory",
        "",
        f"{len(rows)} tools · {len({x['app'] for x in rows})} applications · read only",
        "",
        "[Setup and verification](README.md) · [Machine-readable search](#export)",
        "",
    ]
    for category in sorted({x["category"] for x in rows}):
        lines.extend(
            [
                "## " + category,
                "",
                "| Application and API docs | Operation | Use | Host parameters |",
                "|---|---|---|---|",
            ]
        )
        for row in sorted(
            (x for x in rows if x["category"] == category), key=lambda x: x["app"]
        ):
            url = row.get("docs", "../connectors/espocrm.py")
            lines.append(
                f"| [{row['app']}]({url}) | `{row['id']}` | {row['title']} | {', '.join(row['inputs'])} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Export",
            "",
            "Run `python3 -m marketplace --json` from the checkout. For one entry, run `python3 -m marketplace stripe_invoice --json`. The export includes origins, permissions, field paths and fixed query parameters. EspoCRM uses its own relationship manifest.",
            "",
        ]
    )
    return "\n".join(lines)


def browser():
    template = Path(__file__).with_name("index.html").read_text()
    before, section = template.split('id="catalogue">', 1)
    _, after = section.split("</script>", 1)
    data = json.dumps(
        [dict(row, demo=row["id"] in PUBLIC) for row in listing("")], indent=2
    ).replace("<", r"\u003c")
    return before + 'id="catalogue">' + data + "</script>" + after


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("search", nargs="*")
    p.add_argument("--json", action="store_true")
    p.add_argument("--guide", action="store_true")
    p.add_argument("--public-demo", choices=PUBLIC)
    p.add_argument("--html", action="store_true")
    args = p.parse_args()
    if args.public_demo:
        key = args.public_demo
        try:
            print(json.dumps(connect(key, {"demo": PUBLIC[key]})("demo"), indent=2))
        except (ValueError, RuntimeError):
            p.exit(
                1,
                "Read failed or identity not verified. Check service, access and limits.\n",
            )
    elif args.html:
        print(browser(), end="")
    elif args.guide:
        print(guide(), end="")
    else:
        rows = listing(" ".join(args.search))
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            for row in rows:
                print(f"{row['app']:22} {row['id']:25} {row['title']}")
            print(f"{len(rows)} tools · read only")


if __name__ == "__main__":
    main()
