"""
RAW System Tool — OS-level actions: launch allowlisted apps, open URLs/paths,
control media playback, and manage windows.

One BaseTool, dispatching on an `action` string, matching the established
pattern of FilesystemTool/GitTool/WorkspaceTool/BrowserTool. All real OS
interaction goes through a small set of module-level `_os_*` functions so
tests can monkeypatch them instead of reaching into ctypes/subprocess
internals.

Risk model: launch_app/open_url/media_control/window_control(list, minimize,
maximize, switch_to) are bounded by an allowlist (apps) or a fixed command
enum (media/window) with no injection surface, so they're SAFE. open_path
reveals filesystem contents outside the coding workspace and window_control's
close can discard unsaved work in another app, so both are SENSITIVE — same
rationale as BrowserTool.click being gated even though other browser actions
are SAFE.

Windows-only for this pass (this deployment target): launch_app/open_url/
open_path use `subprocess`/`os.startfile`; media/window control use raw
`ctypes.windll.user32` calls rather than adding a pywin32 dependency.

launch_app for a configured browser app (system.browser_apps, e.g. "chrome")
also attaches BrowserTool's automation to the freshly-launched window over
CDP (see BrowserSession.launch_and_attach) — so "open chrome and search for
X" actually searches in that visible window instead of RAW's separate,
invisible automation browser.
"""
from __future__ import annotations

import ctypes
import logging
import os
import subprocess
from typing import Any

from raw.security.permissions.classifier import RiskLevel
from raw.security.validation.os_guard import OSGuard, OSViolationError
from raw.tools.browser.browser_session import BrowserSession
from raw.tools.registry.base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)

_ACTIONS = {"launch_app", "open_url", "open_path", "media_control", "window_control"}
_SAFE_WINDOW_COMMANDS = {"list", "minimize", "maximize", "switch_to"}
_WINDOW_COMMANDS = _SAFE_WINDOW_COMMANDS | {"close"}

# Virtual-key codes for media keys (winuser.h).
_VK_MEDIA = {
    "play_pause": 0xB3,
    "next": 0xB0,
    "previous": 0xB1,
    "volume_up": 0xAF,
    "volume_down": 0xAE,
    "mute": 0xAD,
}
_MEDIA_COMMANDS = set(_VK_MEDIA)

_KEYEVENTF_KEYUP = 0x0002
_SW_MINIMIZE = 6
_SW_MAXIMIZE = 3
_WM_CLOSE = 0x0010


# ── OS interaction shims — isolated here so tests can monkeypatch them ────────

def _os_launch(command: str) -> None:
    subprocess.Popen([command], close_fds=True)  # noqa: S603 — allowlisted command only


def _os_open(target: str) -> None:
    os.startfile(target)


def _os_press_media_key(vk_code: int) -> None:
    user32 = ctypes.windll.user32
    user32.keybd_event(vk_code, 0, 0, 0)
    user32.keybd_event(vk_code, 0, _KEYEVENTF_KEYUP, 0)


def _os_list_windows() -> list[tuple[int, str]]:
    user32 = ctypes.windll.user32
    windows: list[tuple[int, str]] = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)  # type: ignore[untyped-decorator]
    def _enum_proc(hwnd: int, _lparam: int) -> bool:
        if user32.IsWindowVisible(hwnd):
            length = user32.GetWindowTextLengthW(hwnd)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                if buf.value:
                    windows.append((hwnd, buf.value))
        return True

    user32.EnumWindows(_enum_proc, 0)
    return windows


def _os_foreground_window() -> int:
    return int(ctypes.windll.user32.GetForegroundWindow())


def _os_show_window(hwnd: int, cmd: int) -> None:
    ctypes.windll.user32.ShowWindow(hwnd, cmd)


def _os_set_foreground(hwnd: int) -> None:
    ctypes.windll.user32.SetForegroundWindow(hwnd)


def _os_close_window(hwnd: int) -> None:
    ctypes.windll.user32.PostMessageW(hwnd, _WM_CLOSE, 0, 0)


class SystemTool(BaseTool):
    name = "system"
    description = (
        "Perform OS-level actions: launch an allowlisted application, open a "
        "URL or an allowlisted path, control media playback, or manage windows."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": sorted(_ACTIONS),
                "description": "Which system operation to perform.",
            },
            "app": {"type": "string", "description": "Allowlisted app name (action=launch_app)."},
            "url": {"type": "string", "description": "http(s) URL to open (action=open_url)."},
            "path": {
                "type": "string",
                "description": "Allowlisted filesystem path to open (action=open_path).",
            },
            "command": {
                "type": "string",
                "description": (
                    "media_control: play_pause|next|previous|volume_up|volume_down|mute. "
                    "window_control: list|minimize|maximize|switch_to|close."
                ),
            },
            "title": {
                "type": "string",
                "description": (
                    "Window title (substring match) for window_control. Required for "
                    "switch_to; optional for minimize/maximize/close (defaults to the "
                    "foreground window)."
                ),
            },
        },
        "required": ["action"],
    }

    def __init__(
        self,
        os_guard: OSGuard,
        media_control_enabled: bool = True,
        window_control_enabled: bool = True,
        browser_session: BrowserSession | None = None,
        browser_apps: set[str] | None = None,
    ) -> None:
        self._guard = os_guard
        self._media_control_enabled = media_control_enabled
        self._window_control_enabled = window_control_enabled
        # Chromium-family app names (from config: system.browser_apps) that,
        # when launched, also get the browser tool's automation attached to
        # them over CDP — see _launch_app.
        self._browser_session = browser_session
        self._browser_apps = {a.strip().lower() for a in (browser_apps or set())}

    async def validate(self, action: str, **kwargs: Any) -> tuple[bool, str]:
        if action not in _ACTIONS:
            return False, f"Unknown action '{action}'. Allowed: {', '.join(sorted(_ACTIONS))}"

        if action == "launch_app":
            app = kwargs.get("app", "")
            if not app:
                return False, "app is required for action=launch_app"
            try:
                self._guard.resolve_app(app)
            except OSViolationError as e:
                return False, str(e)

        elif action == "open_url":
            url = kwargs.get("url", "")
            if not url:
                return False, "url is required for action=open_url"
            try:
                self._guard.validate_url(url)
            except OSViolationError as e:
                return False, str(e)

        elif action == "open_path":
            path = kwargs.get("path", "")
            if not path:
                return False, "path is required for action=open_path"
            try:
                self._guard.validate_path(path)
            except OSViolationError as e:
                return False, str(e)

        elif action == "media_control":
            if not self._media_control_enabled:
                return False, "Media control is disabled"
            command = kwargs.get("command", "")
            if command not in _MEDIA_COMMANDS:
                return False, (
                    f"Unknown media command '{command}'. "
                    f"Allowed: {', '.join(sorted(_MEDIA_COMMANDS))}"
                )

        elif action == "window_control":
            if not self._window_control_enabled:
                return False, "Window control is disabled"
            command = kwargs.get("command", "")
            if command not in _WINDOW_COMMANDS:
                return False, (
                    f"Unknown window command '{command}'. "
                    f"Allowed: {', '.join(sorted(_WINDOW_COMMANDS))}"
                )
            if command == "switch_to" and not kwargs.get("title"):
                return False, "title is required for window_control command=switch_to"

        return True, ""

    def classify_risk(self, action: str = "", command: str = "", **_: Any) -> RiskLevel:
        if action == "open_path":
            return RiskLevel.SENSITIVE
        if action == "window_control" and command == "close":
            return RiskLevel.SENSITIVE
        if action in {"launch_app", "open_url", "media_control", "window_control"}:
            return RiskLevel.SAFE
        return RiskLevel.SENSITIVE  # unrecognized, gated by default

    async def execute(self, action: str, **kwargs: Any) -> ToolResult:
        valid, err = await self.validate(action=action, **kwargs)
        if not valid:
            return ToolResult(success=False, output=None, error=err)

        try:
            if action == "launch_app":
                return await self._launch_app(kwargs["app"])
            elif action == "open_url":
                return self._open_url(kwargs["url"])
            elif action == "open_path":
                return self._open_path(kwargs["path"])
            elif action == "media_control":
                return self._media_control(kwargs["command"])
            elif action == "window_control":
                return self._window_control(kwargs["command"], kwargs.get("title", ""))
        except Exception as e:
            return ToolResult(success=False, output=None, error=str(e))

        return ToolResult(success=False, output=None, error="Unknown action")

    async def _launch_app(self, app: str) -> ToolResult:
        command = self._guard.resolve_app(app)

        if app.strip().lower() in self._browser_apps and self._browser_session is not None:
            try:
                await self._browser_session.launch_and_attach(command)
                return ToolResult(
                    success=True,
                    output=(
                        f"Launched {app} and connected browser actions (search/navigate/"
                        f"read) to it — they will now happen in this actual window."
                    ),
                )
            except Exception as e:
                logger.warning(
                    "CDP attach to '%s' failed, falling back to a plain launch: %s", app, e
                )

        _os_launch(command)
        return ToolResult(success=True, output=f"Launched {app}")

    def _open_url(self, url: str) -> ToolResult:
        self._guard.validate_url(url)
        _os_open(url)
        return ToolResult(success=True, output=f"Opened {url}")

    def _open_path(self, path: str) -> ToolResult:
        resolved = self._guard.validate_path(path)
        _os_open(str(resolved))
        return ToolResult(success=True, output=f"Opened {resolved}")

    def _media_control(self, command: str) -> ToolResult:
        _os_press_media_key(_VK_MEDIA[command])
        return ToolResult(success=True, output=f"Media: {command}")

    def _window_control(self, command: str, title: str) -> ToolResult:
        if command == "list":
            windows = _os_list_windows()
            return ToolResult(success=True, output=[w[1] for w in windows])

        hwnd = self._resolve_window(title)
        if hwnd is None:
            return ToolResult(
                success=False, output=None, error=f"No window found matching '{title}'"
            )

        if command == "minimize":
            _os_show_window(hwnd, _SW_MINIMIZE)
            return ToolResult(success=True, output="Window minimized")
        elif command == "maximize":
            _os_show_window(hwnd, _SW_MAXIMIZE)
            return ToolResult(success=True, output="Window maximized")
        elif command == "switch_to":
            _os_set_foreground(hwnd)
            return ToolResult(success=True, output=f"Switched to '{title}'")
        elif command == "close":
            _os_close_window(hwnd)
            return ToolResult(success=True, output="Window closed")

        return ToolResult(success=False, output=None, error="Unknown window command")

    @staticmethod
    def _resolve_window(title: str) -> int | None:
        if not title:
            return _os_foreground_window()
        needle = title.strip().lower()
        for hwnd, window_title in _os_list_windows():
            if needle in window_title.lower():
                return hwnd
        return None
