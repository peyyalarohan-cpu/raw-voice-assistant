"""Unit tests — BrowserSession (Playwright lifecycle management)."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from playwright.async_api import async_playwright

import raw.tools.browser.browser_session as browser_session_module
from raw.tools.browser.browser_session import BrowserSession, _pick_free_port


class TestBrowserSessionLifecycle:
    async def test_page_raises_before_initialize(self) -> None:
        session = BrowserSession()
        with pytest.raises(RuntimeError, match="initialize"):
            _ = session.page

    async def test_initialize_provides_a_usable_page(self) -> None:
        session = BrowserSession(headless=True)
        await session.initialize()
        try:
            await session.page.set_content("<html><body>hello</body></html>")
            text = await session.page.inner_text("body")
            assert text == "hello"
        finally:
            await session.close()

    async def test_close_is_safe_to_call_without_initialize(self) -> None:
        session = BrowserSession()
        await session.close()  # must not raise

    async def test_each_session_is_isolated_no_shared_cookies(self) -> None:
        # Two independent sessions must not share any browser state — this is
        # the "isolated, no persisted profile" guarantee the design commits to.
        session_a = BrowserSession(headless=True)
        session_b = BrowserSession(headless=True)
        await session_a.initialize()
        await session_b.initialize()
        try:
            await session_a.page.context.add_cookies(
                [{"name": "session", "value": "a-only", "url": "https://example.com"}]
            )
            cookies_a = await session_a.page.context.cookies("https://example.com")
            cookies_b = await session_b.page.context.cookies("https://example.com")
            assert len(cookies_a) == 1
            assert cookies_b == []
        finally:
            await session_a.close()
            await session_b.close()


class TestLaunchAndAttachOrchestration:
    """launch_and_attach()'s sequencing (spawn -> poll -> attach) with the OS
    process and network layers mocked out — same rationale as
    test_system_tool.py's `_os_*` mocking: deterministic, no real browser
    dependency. The actual CDP attach mechanics are covered separately below
    against a real debug-mode browser."""

    async def test_spawns_polls_and_attaches_in_order(self, monkeypatch) -> None:
        session = BrowserSession()
        calls: list[tuple] = []
        fake_process = MagicMock()

        def fake_spawn(executable, port, profile_dir):
            calls.append(("spawn", executable, port))
            return fake_process

        async def fake_poll(cdp_url, timeout_seconds):
            calls.append(("poll", cdp_url))

        async def fake_attach(self_, cdp_url):
            calls.append(("attach", cdp_url))

        monkeypatch.setattr(browser_session_module, "_spawn_debug_process", fake_spawn)
        monkeypatch.setattr(browser_session_module, "_poll_cdp_ready", fake_poll)
        monkeypatch.setattr(BrowserSession, "_attach_over_cdp", fake_attach)

        await session.launch_and_attach("C:/chrome.exe")

        assert [c[0] for c in calls] == ["spawn", "poll", "attach"]
        assert calls[0][1] == "C:/chrome.exe"
        assert session._launched_process is fake_process
        await session._close_launched_process()

    async def test_terminates_process_and_cleans_up_on_poll_failure(self, monkeypatch) -> None:
        session = BrowserSession()
        fake_process = MagicMock()

        monkeypatch.setattr(
            browser_session_module, "_spawn_debug_process",
            lambda executable, port, profile_dir: fake_process,
        )

        async def failing_poll(cdp_url, timeout_seconds):
            raise RuntimeError("debug port never came up")

        monkeypatch.setattr(browser_session_module, "_poll_cdp_ready", failing_poll)

        with pytest.raises(RuntimeError, match="never came up"):
            await session.launch_and_attach("C:/chrome.exe")

        fake_process.terminate.assert_called_once()
        assert session._launched_process is None

    async def test_relaunching_cleans_up_the_previous_process(self, monkeypatch) -> None:
        session = BrowserSession()
        processes = [MagicMock(), MagicMock()]

        monkeypatch.setattr(
            browser_session_module, "_spawn_debug_process",
            lambda executable, port, profile_dir: processes.pop(0),
        )

        async def fake_poll(cdp_url, timeout_seconds):
            pass

        async def fake_attach(self_, cdp_url):
            pass

        monkeypatch.setattr(browser_session_module, "_poll_cdp_ready", fake_poll)
        monkeypatch.setattr(BrowserSession, "_attach_over_cdp", fake_attach)

        await session.launch_and_attach("C:/chrome.exe")
        first_process = session._launched_process
        await session.launch_and_attach("C:/chrome.exe")
        second_process = session._launched_process

        first_process.terminate.assert_called_once()
        assert second_process is not first_process
        assert session._launched_process is second_process
        await session._close_launched_process()


class TestAttachOverCdpAgainstARealDebugBrowser:
    """One genuine integration test: launches a real headless Chromium with
    its own remote-debugging port open (standing in for what SystemTool would
    have spawned), then verifies _attach_over_cdp actually connects to it and
    picks up its existing page rather than a fresh, unrelated one."""

    async def test_attach_picks_up_existing_page_and_is_usable(self) -> None:
        port = _pick_free_port()
        pw = await async_playwright().start()
        debug_browser = await pw.chromium.launch(
            headless=True, args=[f"--remote-debugging-port={port}"]
        )
        debug_context = await debug_browser.new_context()
        await debug_context.new_page()

        session = BrowserSession()
        try:
            await session._attach_over_cdp(f"http://127.0.0.1:{port}")
            await session.page.set_content("<html><body>hello cdp</body></html>")
            text = await session.page.inner_text("body")
            assert text == "hello cdp"
        finally:
            await session.close()  # disconnects only — does not kill debug_browser
            await debug_browser.close()
            await pw.stop()
