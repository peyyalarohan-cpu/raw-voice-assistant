"""
RAW Browser Session — Playwright lifecycle management.

One instance lives for the app's lifetime (registered as a LifecycleManager
startup/shutdown hook, like the voice engines), shared by BrowserTool for
every browser action. By default it launches its own isolated, headless
Chromium at startup (initialize()) — a fresh context with no persisted
profile/cookies, so the agent can research the open web but never touches
the user's real logins or sessions.

launch_and_attach() switches this session over to a REAL, visible browser
instead: SystemTool's launch_app("chrome") calls it after spawning Chrome
with a debug port, so subsequent BrowserTool actions (navigate/search/
read_page/...) drive that actual window rather than the invisible
automation browser — "open chrome and search for X" now visibly searches
in the Chrome the user just watched open.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path

import httpx
from playwright.async_api import Browser, BrowserContext, Page, Playwright, async_playwright

logger = logging.getLogger(__name__)


def _pick_free_port() -> int:
    """Ask the OS for an unused local TCP port (small bind-then-release race,
    same accepted tradeoff as every other "find a free port" helper)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _spawn_debug_process(
    executable: str, port: int, profile_dir: Path
) -> subprocess.Popen[bytes]:
    """Launch a Chromium-family executable with remote debugging enabled.

    A fresh --user-data-dir is required: if `executable` is already running
    against its default profile, Chrome just opens a new window in that
    existing process and silently ignores --remote-debugging-port entirely.
    """
    return subprocess.Popen(
        [
            executable,
            f"--remote-debugging-port={port}",
            f"--user-data-dir={profile_dir}",
            "--no-first-run",
        ],
        close_fds=True,
    )


async def _poll_cdp_ready(cdp_url: str, timeout_seconds: float) -> None:
    """Block until `cdp_url`'s CDP HTTP endpoint responds, or raise on timeout."""
    deadline = asyncio.get_event_loop().time() + timeout_seconds
    async with httpx.AsyncClient() as client:
        while True:
            try:
                resp = await client.get(f"{cdp_url}/json/version", timeout=1.0)
                if resp.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            if asyncio.get_event_loop().time() >= deadline:
                raise RuntimeError(
                    f"Timed out waiting for the browser's debug port ({cdp_url}) to come up"
                )
            await asyncio.sleep(0.25)


class BrowserSession:
    def __init__(self, headless: bool = True, nav_timeout_seconds: int = 30) -> None:
        self._headless = headless
        self._timeout_ms = nav_timeout_seconds * 1000
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        # Only set when we launched a real browser ourselves (launch_and_attach)
        # — a plain CDP-connect to something we don't own would never populate
        # these, and close() must not try to kill/clean up a process we don't
        # own.
        self._launched_process: subprocess.Popen[bytes] | None = None
        self._profile_dir: Path | None = None

    async def initialize(self) -> None:
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(headless=self._headless)
        # A fresh, isolated context — no persisted cookies/profile/logins.
        self._context = await self._browser.new_context()
        self._page = await self._context.new_page()
        self._page.set_default_navigation_timeout(self._timeout_ms)
        self._page.set_default_timeout(self._timeout_ms)

    async def launch_and_attach(self, executable: str, timeout_seconds: float = 15.0) -> None:
        """Launch `executable` (a Chromium-family browser) with a fresh debug
        port + throwaway profile, then point this session at it over CDP —
        replacing whatever browser/context/page it was previously using."""
        await self._close_launched_process()

        port = _pick_free_port()
        profile_dir = Path(tempfile.mkdtemp(prefix="raw-chrome-profile-"))
        cdp_url = f"http://127.0.0.1:{port}"
        process = _spawn_debug_process(executable, port, profile_dir)
        try:
            await _poll_cdp_ready(cdp_url, timeout_seconds)
            await self._attach_over_cdp(cdp_url)
        except Exception:
            process.terminate()
            shutil.rmtree(profile_dir, ignore_errors=True)
            raise
        self._launched_process = process
        self._profile_dir = profile_dir

    async def _attach_over_cdp(self, cdp_url: str) -> None:
        if self._playwright is None:
            self._playwright = await async_playwright().start()
        if self._browser is not None:
            await self._browser.close()

        self._browser = await self._playwright.chromium.connect_over_cdp(cdp_url)
        contexts = self._browser.contexts
        self._context = contexts[0] if contexts else await self._browser.new_context()
        pages = self._context.pages
        self._page = pages[0] if pages else await self._context.new_page()
        self._page.set_default_navigation_timeout(self._timeout_ms)
        self._page.set_default_timeout(self._timeout_ms)

    async def _close_launched_process(self) -> None:
        """Tear down a previously launch_and_attach()-ed browser, if any —
        called both by launch_and_attach() (before re-launching) and close()."""
        if self._launched_process is not None:
            self._launched_process.terminate()
            self._launched_process = None
        if self._profile_dir is not None:
            shutil.rmtree(self._profile_dir, ignore_errors=True)
            self._profile_dir = None

    async def close(self) -> None:
        if self._context is not None:
            with contextlib.suppress(Exception):  # a CDP-attached context may already be gone
                await self._context.close()
        if self._browser is not None:
            # Disconnects (CDP-attached) or shuts down (self-launched, plain
            # initialize()) — Playwright picks the right behavior for us.
            await self._browser.close()
        if self._playwright is not None:
            await self._playwright.stop()
        await self._close_launched_process()
        self._context = None
        self._browser = None
        self._playwright = None
        self._page = None

    @property
    def page(self) -> Page:
        if self._page is None:
            raise RuntimeError("BrowserSession.initialize() must be called before use")
        return self._page
