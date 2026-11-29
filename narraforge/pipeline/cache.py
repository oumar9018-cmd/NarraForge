"""Content-addressed LRU + optional disk FrameCache for low-hardware CPU rendering."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Optional

import numpy as np


class FrameCache:
    """Deterministic SHA-256 frame cache with bounded RAM footprint."""

    def __init__(self, max_memory_frames: int = 16, cache_dir: Optional[str | Path] = None) -> None:
        self.max_memory_frames = max(1, max_memory_frames)
        self._mem: OrderedDict[str, np.ndarray] = OrderedDict()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def get(self, content_hash: str) -> Optional[np.ndarray]:
        if content_hash in self._mem:
            self._mem.move_to_end(content_hash)
            self.hits += 1
            return self._mem[content_hash]
        if self.cache_dir:
            fp = self.cache_dir / f"{content_hash}.npy"
            if fp.exists():
                arr = np.load(fp)
                self._put_mem(content_hash, arr)
                self.hits += 1
                return arr
        self.misses += 1
        return None

    def put(self, content_hash: str, frame: np.ndarray) -> None:
        self._put_mem(content_hash, frame)
        if self.cache_dir:
            fp = self.cache_dir / f"{content_hash}.npy"
            if not fp.exists():
                np.save(fp, frame)

    def _put_mem(self, content_hash: str, frame: np.ndarray) -> None:
        self._mem[content_hash] = frame
        self._mem.move_to_end(content_hash)
        while len(self._mem) > self.max_memory_frames:
            self._mem.popitem(last=False)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0
