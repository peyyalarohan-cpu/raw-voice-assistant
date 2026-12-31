"""
RAW Browser Tool — web navigation and page reading via Playwright.

One BaseTool, dispatching on an `action` string, matching the established
pattern of FilesystemTool/GitTool/WorkspaceTool. Operates against a shared,
isolated BrowserSession (see browser_session.py) — no persisted cookies or
profile, so the agent can research the open web but never touches the user's
real logins or sessions.

Risk model: navigate/search/read_page/extract are read-only (SAFE). click can
trigger anything a page's author wired to it — a form submit, a purchase, a
delete — so it is gated as SENSITIVE by default rather than assumed benign.
"""
from __future__ import annotations

from typing import Any
from urllib.parse import quote_plus

from raw.security.permissions.classifier import RiskLevel
from raw.tools.browser.browser_session import BrowserSession
from raw.tools.registry.base_tool import BaseTool, ToolResult

# Tool results are truncated before being handed back to the agent loop (which
# truncates again at a higher limit) — a defense-in-depth cap so one giant
# page can't be read in a single call.
_MAX_TEXT_CHARS = 8000

_ACTIONS = {"navigate", "search", "read_page", "click", "extract"}
_SAFE_ACTIONS = {"navigate", "search", "read_page", "extract"}


class BrowserTool(BaseTool):
    name = "browser"
    description = (
        "Browse the web: navigate to a URL, run a search, read page content, "
        "extract structured data (e.g. links), or click an element."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": sorted(_ACTIONS),
                "description": "Which browser operation to perform.",
            },
            "url": {"type": "string", "description": "URL to navigate to (action=navigate)."},
            "query": {"type": "string", "description": "Search query (action=search)."},
            "selector": {
                "type": "string",
                "description": (
                    "CSS selector (action=read_page/click/extract). "
                    "Defaults to 'body' for read_page."
                ),
            },
            "attribute": {
                "type": "string",
                "description": (
                    "HTML attribute to collect per match, e.g. 'href' "
                    "(action=extract; omit to collect visible text instead)."
                ),
            },
        },
        "required": ["action"],
    }

    def __init__(
        self,
        session: BrowserSession,
        search_url_template: str = "https://www.google.com/search?q={query}",
    ) -> None:
        self._session = session
        self._search_url_template = search_url_template

    async def validate(self, action: str, **kwargs: Any) -> tuple[bool, str]:
        if action not in _ACTIONS:
            return False, f"Unknown action '{action}'. Allowed: {', '.join(sorted(_ACTIONS))}"
        if action == "navigate" and not kwargs.get("url"):
            return False, "url is required for action=navigate"
        if action == "search" and not kwargs.get("query"):
            return False, "query is required for action=search"
        if action in {"click", "extract"} and not kwargs.get("selector"):
            return False, f"selector is required for action={action}"
        return True, ""

    def classify_risk(self, action: str = "", **_: Any) -> RiskLevel:
        if action in _SAFE_ACTIONS:
            return RiskLevel.SAFE
        return RiskLevel.SENSITIVE  # click, and anything unrecognized, gated by default

    async def execute(self, action: str, **kwargs: Any) -> ToolResult:
        valid, err = await self.validate(action=action, **kwargs)
        if not valid:
            return ToolResult(success=False, output=None, error=err)

        try:
            if action == "navigate":
                return await self._navigate(kwargs["url"])
            elif action == "search":
                return await self._search(kwargs["query"])
            elif action == "read_page":
                return await self._read_page(kwargs.get("selector", "body"))
            elif action == "click":
                return await self._click(kwargs["selector"])
            elif action == "extract":
                return await self._extract(kwargs["selector"], kwargs.get("attribute", ""))
        except Exception as e:
            return ToolResult(success=False, output=None, error=str(e))

        return ToolResult(success=False, output=None, error="Unknown action")

    async def _navigate(self, url: str) -> ToolResult:
        page = self._session.page
        await page.goto(url, wait_until="domcontentloaded")
        title = await page.title()
        return ToolResult(success=True, output=f"Navigated to {page.url} — {title}")

    async def _search(self, query: str) -> ToolResult:
        url = self._search_url_template.format(query=quote_plus(query))
        nav = await self._navigate(url)
        if not nav.success:
            return nav
        return await self._read_page("body")

    async def _read_page(self, selector: str) -> ToolResult:
        page = self._session.page
        text = await page.inner_text(selector)
        text = " ".join(text.split())  # collapse whitespace/newlines to single spaces
        return ToolResult(success=True, output=text[:_MAX_TEXT_CHARS])

    async def _click(self, selector: str) -> ToolResult:
        page = self._session.page
        await page.click(selector)
        return ToolResult(success=True, output=f"Clicked {selector}")

    async def _extract(self, selector: str, attribute: str) -> ToolResult:
        page = self._session.page
        locator = page.locator(selector)
        count = await locator.count()
        values: list[str] = []
        for i in range(count):
            element = locator.nth(i)
            if attribute:
                value = await element.get_attribute(attribute)
            else:
                value = await element.inner_text()
            if value:
                values.append(value.strip())
        return ToolResult(success=True, output=values)
