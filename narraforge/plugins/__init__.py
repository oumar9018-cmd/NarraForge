"""Plugin architecture subpackage."""

from .registry import GLOBAL_REGISTRY, PluginRegistry
from ..render.cpu_backend import CPURenderBackend

GLOBAL_REGISTRY.register_backend("cpu_cairo_native", CPURenderBackend)

__all__ = ["GLOBAL_REGISTRY", "PluginRegistry"]
