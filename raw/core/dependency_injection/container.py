"""
RAW Dependency Injection Container.
Lightweight DI using a registry dict — no heavy framework needed.
"""
from __future__ import annotations

from typing import Any, Callable, TypeVar

T = TypeVar("T")


class Container:
    """Simple synchronous DI container with lazy singleton resolution."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[[], Any]] = {}
        self._singletons: dict[str, Any] = {}

    def register(self, name: str, factory: Callable[[], T], singleton: bool = True) -> None:
        """Register a factory under a name."""
        self._factories[name] = factory
        if not singleton and name in self._singletons:
            del self._singletons[name]

    def resolve(self, name: str) -> Any:
        """Resolve a registered dependency by name."""
        if name in self._singletons:
            return self._singletons[name]
        if name not in self._factories:
            raise KeyError(f"No dependency registered for '{name}'")
        instance = self._factories[name]()
        self._singletons[name] = instance
        return instance

    def override(self, name: str, instance: Any) -> None:
        """Directly set an instance (useful for testing)."""
        self._singletons[name] = instance

    def reset(self, name: str) -> None:
        """Clear a cached singleton so it will be re-created on next resolve."""
        self._singletons.pop(name, None)

    def reset_all(self) -> None:
        self._singletons.clear()


# Global container instance
_container = Container()


def get_container() -> Container:
    return _container
