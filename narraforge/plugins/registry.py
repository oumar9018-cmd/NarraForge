"""Extensible PluginRegistry for custom backends, effects, motions, and exporters."""

from __future__ import annotations

from typing import Callable, Dict, List, Type

from ..render.backend import RenderBackend


class PluginRegistry:
    """Central registry enabling every NARRAFORGE subsystem to be extended or replaced."""

    def __init__(self) -> None:
        self._backends: Dict[str, Type[RenderBackend]] = {}
        self._effects: Dict[str, Callable] = {}
        self._motions: Dict[str, Callable] = {}

    def register_backend(self, name: str, backend_cls: Type[RenderBackend]) -> None:
        self._backends[name] = backend_cls

    def get_backend(self, name: str) -> Type[RenderBackend]:
        if name not in self._backends:
            raise KeyError(f"Unknown render backend '{name}'. Registered: {list(self._backends)}")
        return self._backends[name]

    def list_backends(self) -> List[str]:
        return sorted(self._backends.keys())

    def register_effect(self, name: str, fn: Callable) -> None:
        self._effects[name] = fn

    def get_effect(self, name: str) -> Callable:
        if name not in self._effects:
            raise KeyError(f"Unknown effect plugin '{name}'. Registered: {list(self._effects)}")
        return self._effects[name]

    def register_motion(self, name: str, fn: Callable) -> None:
        self._motions[name] = fn

    def get_motion(self, name: str) -> Callable:
        if name not in self._motions:
            raise KeyError(f"Unknown motion plugin '{name}'. Registered: {list(self._motions)}")
        return self._motions[name]


GLOBAL_REGISTRY = PluginRegistry()
