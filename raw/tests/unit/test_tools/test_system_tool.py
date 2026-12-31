"""
Unit tests — System Tool (OS-level actions plugin).

All real OS interaction (`_os_*` module-level functions) is monkeypatched so
tests are deterministic and don't actually launch processes, open a browser,
press media keys, or touch real windows.
"""
from __future__ import annotations

import pytest

from raw.security.permissions.classifier import RiskLevel
from raw.security.validation.os_guard import OSGuard
from raw.tools.system import system_tool as st
from raw.tools.system.system_tool import SystemTool


@pytest.fixture
def guard(tmp_path):
    allowed_dir = tmp_path / "Desktop"
    allowed_dir.mkdir()
    return OSGuard(
        allowed_apps={"chrome": "C:/apps/chrome.exe"},
        allowed_paths=[str(allowed_dir)],
    ), allowed_dir


@pytest.fixture
def tool(guard) -> SystemTool:
    return SystemTool(guard[0])


@pytest.fixture
def allowed_dir(guard):
    return guard[1]


@pytest.fixture(autouse=True)
def _stub_os_calls(monkeypatch):
    """Record calls instead of touching the real OS."""
    calls: dict[str, list] = {
        "launch": [], "open": [], "media_key": [], "show_window": [],
        "set_foreground": [], "close_window": [],
    }
    monkeypatch.setattr(st, "_os_launch", lambda cmd: calls["launch"].append(cmd))
    monkeypatch.setattr(st, "_os_open", lambda target: calls["open"].append(target))
    monkeypatch.setattr(st, "_os_press_media_key", lambda vk: calls["media_key"].append(vk))
    monkeypatch.setattr(
        st, "_os_list_windows", lambda: [(1, "Notepad - untitled"), (2, "Calculator")]
    )
    monkeypatch.setattr(st, "_os_foreground_window", lambda: 1)
    monkeypatch.setattr(
        st, "_os_show_window", lambda hwnd, cmd: calls["show_window"].append((hwnd, cmd))
    )
    monkeypatch.setattr(st, "_os_set_foreground", lambda hwnd: calls["set_foreground"].append(hwnd))
    monkeypatch.setattr(st, "_os_close_window", lambda hwnd: calls["close_window"].append(hwnd))
    return calls


class TestLaunchApp:
    async def test_launch_allowed_app_succeeds(self, tool, _stub_os_calls):
        result = await tool.execute(action="launch_app", app="chrome")
        assert result.success
        assert _stub_os_calls["launch"] == ["C:/apps/chrome.exe"]

    async def test_launch_unknown_app_fails(self, tool, _stub_os_calls):
        result = await tool.execute(action="launch_app", app="random_tool")
        assert not result.success
        assert _stub_os_calls["launch"] == []

    async def test_launch_without_app_fails_validation(self, tool):
        result = await tool.execute(action="launch_app")
        assert not result.success
        assert "app" in result.error.lower()


class _FakeBrowserSession:
    """Stands in for BrowserSession — records launch_and_attach() calls
    without touching Playwright/CDP/real processes."""

    def __init__(self, raises: Exception | None = None) -> None:
        self.raises = raises
        self.calls: list[str] = []

    async def launch_and_attach(self, executable: str) -> None:
        self.calls.append(executable)
        if self.raises:
            raise self.raises


class TestLaunchAppBrowserAttach:
    """launch_app for a configured browser app (system.browser_apps) attaches
    the browser tool's automation to it over CDP instead of a plain OS
    launch — see BrowserSession.launch_and_attach."""

    async def test_browser_app_attaches_instead_of_plain_launch(self, guard, _stub_os_calls):
        browser_session = _FakeBrowserSession()
        tool = SystemTool(guard[0], browser_session=browser_session, browser_apps={"chrome"})

        result = await tool.execute(action="launch_app", app="chrome")

        assert result.success
        assert browser_session.calls == ["C:/apps/chrome.exe"]
        assert _stub_os_calls["launch"] == []  # no plain subprocess launch happened too

    async def test_browser_app_name_match_is_case_insensitive(self, guard, _stub_os_calls):
        browser_session = _FakeBrowserSession()
        tool = SystemTool(guard[0], browser_session=browser_session, browser_apps={"Chrome"})

        result = await tool.execute(action="launch_app", app="chrome")

        assert result.success
        assert browser_session.calls == ["C:/apps/chrome.exe"]

    async def test_non_browser_app_still_uses_plain_launch(self, guard, _stub_os_calls):
        guard_obj, _ = guard
        guard_obj = OSGuard(
            allowed_apps={"chrome": "C:/apps/chrome.exe", "notepad": "notepad.exe"},
            allowed_paths=[],
        )
        browser_session = _FakeBrowserSession()
        tool = SystemTool(guard_obj, browser_session=browser_session, browser_apps={"chrome"})

        result = await tool.execute(action="launch_app", app="notepad")

        assert result.success
        assert browser_session.calls == []
        assert _stub_os_calls["launch"] == ["notepad.exe"]

    async def test_cdp_attach_failure_falls_back_to_plain_launch(self, guard, _stub_os_calls):
        browser_session = _FakeBrowserSession(raises=RuntimeError("debug port never came up"))
        tool = SystemTool(guard[0], browser_session=browser_session, browser_apps={"chrome"})

        result = await tool.execute(action="launch_app", app="chrome")

        assert result.success  # degrades gracefully rather than failing the whole action
        assert browser_session.calls == ["C:/apps/chrome.exe"]
        assert _stub_os_calls["launch"] == ["C:/apps/chrome.exe"]

    async def test_no_browser_session_configured_uses_plain_launch(self, guard, _stub_os_calls):
        # browser_apps set but no browser_session wired (e.g. read-only setup) —
        # must not raise, just falls back to a plain launch.
        tool = SystemTool(guard[0], browser_session=None, browser_apps={"chrome"})

        result = await tool.execute(action="launch_app", app="chrome")

        assert result.success
        assert _stub_os_calls["launch"] == ["C:/apps/chrome.exe"]


class TestOpenUrl:
    async def test_open_http_url_succeeds(self, tool, _stub_os_calls):
        result = await tool.execute(action="open_url", url="http://example.com")
        assert result.success
        assert _stub_os_calls["open"] == ["http://example.com"]

    async def test_open_file_scheme_fails(self, tool, _stub_os_calls):
        result = await tool.execute(action="open_url", url="file:///etc/passwd")
        assert not result.success
        assert _stub_os_calls["open"] == []

    async def test_open_without_url_fails_validation(self, tool):
        result = await tool.execute(action="open_url")
        assert not result.success


class TestOpenPath:
    async def test_open_allowed_path_succeeds(self, tool, allowed_dir, _stub_os_calls):
        target = allowed_dir / "notes.txt"
        result = await tool.execute(action="open_path", path=str(target))
        assert result.success
        assert _stub_os_calls["open"] == [str(target.resolve())]

    async def test_open_disallowed_path_fails(self, tool, tmp_path, _stub_os_calls):
        outside = tmp_path / "secret.txt"
        result = await tool.execute(action="open_path", path=str(outside))
        assert not result.success
        assert _stub_os_calls["open"] == []

    async def test_open_without_path_fails_validation(self, tool):
        result = await tool.execute(action="open_path")
        assert not result.success


class TestMediaControl:
    async def test_play_pause_sends_media_key(self, tool, _stub_os_calls):
        result = await tool.execute(action="media_control", command="play_pause")
        assert result.success
        assert _stub_os_calls["media_key"] == [0xB3]

    async def test_unknown_media_command_fails(self, tool):
        result = await tool.execute(action="media_control", command="rewind")
        assert not result.success

    async def test_media_control_disabled_fails(self, guard):
        tool = SystemTool(guard[0], media_control_enabled=False)
        result = await tool.execute(action="media_control", command="mute")
        assert not result.success


class TestWindowControl:
    async def test_list_returns_titles(self, tool):
        result = await tool.execute(action="window_control", command="list")
        assert result.success
        assert result.output == ["Notepad - untitled", "Calculator"]

    async def test_minimize_foreground_window_when_no_title(self, tool, _stub_os_calls):
        result = await tool.execute(action="window_control", command="minimize")
        assert result.success
        assert _stub_os_calls["show_window"] == [(1, st._SW_MINIMIZE)]

    async def test_maximize_matching_titled_window(self, tool, _stub_os_calls):
        result = await tool.execute(
            action="window_control", command="maximize", title="calculator"
        )
        assert result.success
        assert _stub_os_calls["show_window"] == [(2, st._SW_MAXIMIZE)]

    async def test_switch_to_requires_title(self, tool):
        result = await tool.execute(action="window_control", command="switch_to")
        assert not result.success
        assert "title" in result.error.lower()

    async def test_switch_to_matching_window(self, tool, _stub_os_calls):
        result = await tool.execute(
            action="window_control", command="switch_to", title="notepad"
        )
        assert result.success
        assert _stub_os_calls["set_foreground"] == [1]

    async def test_switch_to_unmatched_title_fails(self, tool):
        result = await tool.execute(
            action="window_control", command="switch_to", title="nonexistent"
        )
        assert not result.success

    async def test_close_window(self, tool, _stub_os_calls):
        result = await tool.execute(
            action="window_control", command="close", title="calculator"
        )
        assert result.success
        assert _stub_os_calls["close_window"] == [2]

    async def test_unknown_window_command_fails(self, tool):
        result = await tool.execute(action="window_control", command="shrink")
        assert not result.success

    async def test_window_control_disabled_fails(self, guard):
        tool = SystemTool(guard[0], window_control_enabled=False)
        result = await tool.execute(action="window_control", command="list")
        assert not result.success


class TestUnknownAction:
    async def test_unknown_action_fails_validation(self, tool):
        result = await tool.execute(action="delete_everything")
        assert not result.success


class TestRiskClassification:
    def test_launch_open_url_media_are_safe(self, tool):
        assert tool.classify_risk(action="launch_app") == RiskLevel.SAFE
        assert tool.classify_risk(action="open_url") == RiskLevel.SAFE
        assert tool.classify_risk(action="media_control") == RiskLevel.SAFE

    def test_window_control_safe_subcommands(self, tool):
        assert tool.classify_risk(action="window_control", command="list") == RiskLevel.SAFE
        assert tool.classify_risk(action="window_control", command="minimize") == RiskLevel.SAFE
        assert tool.classify_risk(action="window_control", command="maximize") == RiskLevel.SAFE
        assert tool.classify_risk(action="window_control", command="switch_to") == RiskLevel.SAFE

    def test_open_path_is_sensitive(self, tool):
        assert tool.classify_risk(action="open_path") == RiskLevel.SENSITIVE

    def test_window_close_is_sensitive(self, tool):
        assert tool.classify_risk(action="window_control", command="close") == RiskLevel.SENSITIVE

    def test_unrecognized_action_is_sensitive(self, tool):
        assert tool.classify_risk(action="delete_everything") == RiskLevel.SENSITIVE


class TestSchema:
    def test_input_schema_declares_action_enum(self, tool):
        schema = tool.input_schema
        assert schema["type"] == "object"
        assert set(schema["properties"]["action"]["enum"]) == {
            "launch_app", "open_url", "open_path", "media_control", "window_control",
        }
        assert "action" in schema["required"]

    def test_to_anthropic_spec_uses_tool_name(self, tool):
        spec = tool.to_anthropic_spec()
        assert spec["name"] == "system"
        assert spec["input_schema"] == tool.input_schema
