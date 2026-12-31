"""
Unit tests — Browser Tool (Playwright web-research plugin).

Runs against local HTML fixtures written to tmp_path and loaded via file://
URLs — no live network access, matching the isolated-session design.
"""
from __future__ import annotations

import pytest

from raw.security.permissions.classifier import RiskLevel
from raw.tools.browser.browser_session import BrowserSession
from raw.tools.browser.browser_tool import BrowserTool


@pytest.fixture
async def session():
    s = BrowserSession(headless=True, nav_timeout_seconds=3)
    await s.initialize()
    yield s
    await s.close()


@pytest.fixture
def tool(session) -> BrowserTool:
    return BrowserTool(session)


def _fixture_url(tmp_path, name: str, html: str) -> str:
    path = tmp_path / name
    path.write_text(html, encoding="utf-8")
    return f"file:///{path.as_posix()}"


class TestNavigate:
    async def test_navigate_loads_page_and_reports_title(self, tool, tmp_path):
        html = "<html><head><title>Japan Guide</title></head><body>hi</body></html>"
        url = _fixture_url(tmp_path, "page.html", html)
        result = await tool.execute(action="navigate", url=url)
        assert result.success
        assert "Japan Guide" in result.output

    async def test_navigate_to_nonexistent_file_fails(self, tool, tmp_path):
        bad_url = f"file:///{(tmp_path / 'missing.html').as_posix()}"
        result = await tool.execute(action="navigate", url=bad_url)
        assert not result.success

    async def test_navigate_without_url_fails_validation(self, tool):
        result = await tool.execute(action="navigate")
        assert not result.success
        assert "url" in result.error.lower()


class TestReadPage:
    async def test_read_page_extracts_body_text(self, tool, tmp_path):
        url = _fixture_url(
            tmp_path,
            "content.html",
            "<html><body><h1>Top 10 Places</h1><p>Tokyo is amazing.</p></body></html>",
        )
        await tool.execute(action="navigate", url=url)
        result = await tool.execute(action="read_page")
        assert result.success
        assert "Top 10 Places" in result.output
        assert "Tokyo is amazing." in result.output

    async def test_read_page_with_specific_selector(self, tool, tmp_path):
        url = _fixture_url(
            tmp_path,
            "content.html",
            '<html><body><div id="main">Main content</div>'
            '<div id="ads">Ignore this ad</div></body></html>',
        )
        await tool.execute(action="navigate", url=url)
        result = await tool.execute(action="read_page", selector="#main")
        assert result.success
        assert "Main content" in result.output
        assert "Ignore this ad" not in result.output

    async def test_read_page_collapses_whitespace(self, tool, tmp_path):
        html = "<html><body>\n\n   Line one   \n\n   Line two   \n\n</body></html>"
        url = _fixture_url(tmp_path, "content.html", html)
        await tool.execute(action="navigate", url=url)
        result = await tool.execute(action="read_page")
        assert result.success
        assert "  " not in result.output

    async def test_read_page_missing_selector_fails_fast(self, tool, tmp_path):
        url = _fixture_url(tmp_path, "content.html", "<html><body>hi</body></html>")
        await tool.execute(action="navigate", url=url)
        result = await tool.execute(action="read_page", selector="#does-not-exist")
        assert not result.success


class TestExtract:
    async def test_extract_attribute_values(self, tool, tmp_path):
        url = _fixture_url(
            tmp_path,
            "links.html",
            "<html><body>"
            '<a href="https://example.com/tokyo">Tokyo</a>'
            '<a href="https://example.com/kyoto">Kyoto</a>'
            "</body></html>",
        )
        await tool.execute(action="navigate", url=url)
        result = await tool.execute(action="extract", selector="a", attribute="href")
        assert result.success
        assert result.output == ["https://example.com/tokyo", "https://example.com/kyoto"]

    async def test_extract_text_when_no_attribute_given(self, tool, tmp_path):
        url = _fixture_url(
            tmp_path, "list.html", "<html><body><ul><li>Tokyo</li><li>Kyoto</li></ul></body></html>"
        )
        await tool.execute(action="navigate", url=url)
        result = await tool.execute(action="extract", selector="li")
        assert result.success
        assert result.output == ["Tokyo", "Kyoto"]

    async def test_extract_with_no_matches_returns_empty_list(self, tool, tmp_path):
        url = _fixture_url(tmp_path, "empty.html", "<html><body>nothing here</body></html>")
        await tool.execute(action="navigate", url=url)
        result = await tool.execute(action="extract", selector=".missing")
        assert result.success
        assert result.output == []

    async def test_extract_without_selector_fails_validation(self, tool):
        result = await tool.execute(action="extract")
        assert not result.success


class TestClick:
    async def test_click_updates_page_state(self, tool, tmp_path):
        url = _fixture_url(
            tmp_path,
            "button.html",
            "<html><body>"
            "<button id=\"go\" onclick=\"document.getElementById('out').innerText='Clicked!'\">"
            "Go</button>"
            '<div id="out">Not yet</div>'
            "</body></html>",
        )
        await tool.execute(action="navigate", url=url)
        result = await tool.execute(action="click", selector="#go")
        assert result.success

        after = await tool.execute(action="read_page", selector="#out")
        assert "Clicked!" in after.output

    async def test_click_missing_selector_fails(self, tool, tmp_path):
        url = _fixture_url(tmp_path, "empty.html", "<html><body>nothing</body></html>")
        await tool.execute(action="navigate", url=url)
        result = await tool.execute(action="click", selector="#does-not-exist")
        assert not result.success

    async def test_click_without_selector_fails_validation(self, tool):
        result = await tool.execute(action="click")
        assert not result.success


class TestSearch:
    async def test_search_navigates_to_query_url_and_reads_content(self, tmp_path):
        url = _fixture_url(
            tmp_path,
            "results.html",
            "<html><head><title>Results</title></head>"
            "<body>Mount Fuji is a top destination.</body></html>",
        )
        session = BrowserSession(headless=True, nav_timeout_seconds=3)
        await session.initialize()
        try:
            tool = BrowserTool(session, search_url_template=url + "?q={query}")
            result = await tool.execute(action="search", query="top 10 places in Japan")
            assert result.success
            assert "Mount Fuji is a top destination." in result.output
        finally:
            await session.close()

    async def test_search_without_query_fails_validation(self, tool):
        result = await tool.execute(action="search")
        assert not result.success


class TestRiskClassification:
    def test_navigate_search_read_extract_are_safe(self, tool):
        assert tool.classify_risk(action="navigate") == RiskLevel.SAFE
        assert tool.classify_risk(action="search") == RiskLevel.SAFE
        assert tool.classify_risk(action="read_page") == RiskLevel.SAFE
        assert tool.classify_risk(action="extract") == RiskLevel.SAFE

    def test_click_is_sensitive(self, tool):
        assert tool.classify_risk(action="click") == RiskLevel.SENSITIVE


class TestSchema:
    def test_input_schema_declares_action_enum(self, tool):
        schema = tool.input_schema
        assert schema["type"] == "object"
        assert set(schema["properties"]["action"]["enum"]) == {
            "navigate", "search", "read_page", "click", "extract",
        }
        assert "action" in schema["required"]

    def test_to_anthropic_spec_uses_tool_name(self, tool):
        spec = tool.to_anthropic_spec()
        assert spec["name"] == "browser"
        assert spec["input_schema"] == tool.input_schema
