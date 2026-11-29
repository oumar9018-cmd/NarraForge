"""Abstract RenderBackend interface and adaptive quality profiles."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict

import numpy as np

from ..scene.graph import FrameState, Scene


@dataclass(frozen=True)
class QualityProfile:
    name: str
    resolution_scale: float
    enable_post_fx: bool
    enable_shadows: bool
    antialias: bool


QUALITY_PROFILES: Dict[str, QualityProfile] = {
    "draft": QualityProfile("draft", 0.5, enable_post_fx=False, enable_shadows=False, antialias=False),
    "preview": QualityProfile("preview", 0.75, enable_post_fx=True, enable_shadows=True, antialias=True),
    "production": QualityProfile("production", 1.0, enable_post_fx=True, enable_shadows=True, antialias=True),
    "4k": QualityProfile("4k", 3.0, enable_post_fx=True, enable_shadows=True, antialias=True),
}


class RenderBackend(ABC):
    """Pluggable rendering backend contract (CPU Cairo/C++, ThorVG, Skia, or GPU)."""

    name: str = "abstract"

    @abstractmethod
    def render_frame(
        self,
        scene: Scene,
        state: FrameState,
        quality: QualityProfile,
    ) -> np.ndarray:
        """Render FrameState into a contiguous (H, W, 4) uint8 RGBA array."""
        raise NotImplementedError
