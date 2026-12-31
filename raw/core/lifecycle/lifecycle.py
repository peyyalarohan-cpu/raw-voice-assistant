"""
RAW Lifecycle Manager.
Coordinates startup and graceful shutdown of all engines.
"""
from __future__ import annotations

import asyncio
import logging
import signal
from typing import Callable, Coroutine, Any

logger = logging.getLogger(__name__)

StartupHook = Callable[[], Coroutine[Any, Any, None]]
ShutdownHook = Callable[[], Coroutine[Any, Any, None]]


class LifecycleManager:
    def __init__(self) -> None:
        self._startup_hooks: list[tuple[str, StartupHook]] = []
        self._shutdown_hooks: list[tuple[str, ShutdownHook]] = []
        self._running = False

    def on_startup(self, name: str, hook: StartupHook) -> None:
        self._startup_hooks.append((name, hook))

    def on_shutdown(self, name: str, hook: ShutdownHook) -> None:
        self._shutdown_hooks.append((name, hook))

    async def startup(self) -> None:
        logger.info("RAW Core starting up...")
        for name, hook in self._startup_hooks:
            logger.info("  Starting: %s", name)
            await hook()
        self._running = True
        logger.info("RAW Core ready.")

    async def shutdown(self) -> None:
        logger.info("RAW Core shutting down...")
        self._running = False
        # Shutdown in reverse order
        for name, hook in reversed(self._shutdown_hooks):
            logger.info("  Stopping: %s", name)
            try:
                await asyncio.wait_for(hook(), timeout=10.0)
            except asyncio.TimeoutError:
                logger.warning("Shutdown timeout for: %s", name)
            except Exception:
                logger.exception("Error during shutdown of: %s", name)
        logger.info("RAW Core stopped.")

    def register_signal_handlers(self) -> None:
        loop = asyncio.get_event_loop()

        def _handle_signal() -> None:
            logger.info("Received shutdown signal")
            asyncio.create_task(self.shutdown())

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, _handle_signal)
            except NotImplementedError:
                # Windows
                signal.signal(sig, lambda s, f: asyncio.create_task(self.shutdown()))

    @property
    def is_running(self) -> bool:
        return self._running
