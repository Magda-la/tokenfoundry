"""Offline semantic browser fixture. No URLs, profiles or site-supplied markup."""

from html import escape


def prepare(items, selected):
    from playwright.sync_api import sync_playwright

    items = tuple(items)
    if (
        not 1 <= len(items) <= 50
        or any(type(v) is not str or not v.strip() or len(v) > 4096 for v in items)
        or len(set(items)) != len(items)
        or selected not in items
    ):
        raise ValueError("ambiguous or missing choice")
    controls = "".join(
        f'<label><input type="radio" name="pick" value="{escape(v)}">{escape(v)}</label>'
        for v in items
    )
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True)
        try:
            context = browser.new_context(
                offline=True,
                service_workers="block",
                accept_downloads=False,
                java_script_enabled=False,
            )
            context.route("**/*", lambda route: route.abort())
            page = context.new_page()
            page.set_default_timeout(3000)
            page.set_content(
                "<fieldset><legend>Prepare</legend>" + controls + "</fieldset>"
            )
            option = page.get_by_role("radio", name=selected, exact=True)
            if option.count() != 1:
                raise ValueError("ambiguous control")
            option.check()
            value = page.locator("input:checked").input_value()
            if value != selected:
                raise ValueError("selection changed")
            return value
        finally:
            browser.close()
