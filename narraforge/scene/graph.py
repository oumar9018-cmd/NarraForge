"""Deterministic time-evaluated Scene Graph and content-addressable FrameState."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..character.lipsync import LipSyncTimeline
from ..character.rig import CharacterAsset
from ..core.curves import Track
from ..core.physics import CameraShake


def eval_param(value: Any, t: float, default: float = 0.0) -> float:
    """Evaluate a static float or Track/keyframe-list at time t."""
    if value is None:
        return default
    if isinstance(value, Track):
        return value.evaluate(t)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, list):
        return Track.from_list(value).evaluate(t)
    if isinstance(value, dict) and "keyframes" in value:
        return Track.from_list(value["keyframes"]).evaluate(t)
    return float(value)


@dataclass
class Material:
    color: str = "#4E89AE"
    ambient: float = 0.18
    diffuse: float = 0.78
    specular: float = 0.35
    shininess: float = 24.0
    metallic: float = 0.15


@dataclass
class Light:
    name: str = "key_light"
    kind: str = "directional"  # directional | point | radial_glow
    position: Tuple[Any, Any, Any] = (2.5, 4.0, 3.5)
    color: str = "#FFF4E0"
    intensity: Any = 1.0
    radius: float = 380.0

    def evaluate(self, t: float) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "position": [eval_param(c, t) for c in self.position],
            "color": self.color,
            "intensity": eval_param(self.intensity, t, 1.0),
            "radius": self.radius,
        }


@dataclass
class Camera2D3D:
    x: Any = 0.0
    y: Any = 0.0
    zoom: Any = 1.0
    rotation: Any = 0.0
    eye_3d: Tuple[Any, Any, Any] = (0.0, 0.8, 5.5)
    target_3d: Tuple[Any, Any, Any] = (0.0, 0.0, 0.0)
    fov_deg: Any = 45.0
    shake_amplitude: float = 0.0
    shake_frequency: float = 1.6
    shake_seed: int = 7

    def evaluate(self, t: float) -> Dict[str, Any]:
        dx, dy = 0.0, 0.0
        if self.shake_amplitude > 0.0:
            offset = CameraShake(self.shake_amplitude, self.shake_frequency, self.shake_seed).evaluate(t)
            dx, dy = offset.x, offset.y
        return {
            "x": eval_param(self.x, t) + dx,
            "y": eval_param(self.y, t) + dy,
            "zoom": max(0.05, eval_param(self.zoom, t, 1.0)),
            "rotation": eval_param(self.rotation, t),
            "eye_3d": [eval_param(c, t) for c in self.eye_3d],
            "target_3d": [eval_param(c, t) for c in self.target_3d],
            "fov_deg": eval_param(self.fov_deg, t, 45.0),
        }


@dataclass
class LayerNode:
    """Universal scene graph node supporting 2D vector, 2.5D parallax, 3D mesh, cutouts, character, text, charts."""

    id: str
    kind: str
    z_index: int = 0
    parallax: float = 1.0
    blend_mode: str = "normal"
    opacity: Any = 1.0
    visible: bool = True
    params: Dict[str, Any] = field(default_factory=dict)

    def evaluate(self, t: float) -> Dict[str, Any]:
        evaluated_params: Dict[str, Any] = {}
        for k, v in self.params.items():
            if isinstance(v, Track):
                evaluated_params[k] = round(v.evaluate(t), 6)
            elif isinstance(v, dict) and "keyframes" in v:
                evaluated_params[k] = round(eval_param(v, t), 6)
            elif isinstance(v, list) and v and isinstance(v[0], dict) and "t" in v[0] and "v" in v[0]:
                evaluated_params[k] = round(eval_param(v, t), 6)
            else:
                evaluated_params[k] = v
        return {
            "id": self.id,
            "kind": self.kind,
            "z_index": self.z_index,
            "parallax": self.parallax,
            "blend_mode": self.blend_mode,
            "opacity": round(eval_param(self.opacity, t, 1.0), 6),
            "visible": self.visible,
            "params": evaluated_params,
        }


@dataclass
class FrameState:
    """Immutable, serializable, content-addressable snapshot of a scene at frame N."""

    frame_index: int
    time: float
    width: int
    height: int
    background_color: str
    camera: Dict[str, Any]
    lights: List[Dict[str, Any]]
    layers: List[Dict[str, Any]]
    post_effects: List[Dict[str, Any]]
    seed: int
    caption: str = ""

    def content_hash(self) -> str:
        """Deterministic SHA-256 hash of visual state."""
        payload = {
            "w": self.width,
            "h": self.height,
            "bg": self.background_color,
            "cam": self.camera,
            "lights": self.lights,
            "layers": self.layers,
            "fx": self.post_effects,
            "seed": self.seed,
            "t": round(self.time, 6),
            "cap": self.caption,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


@dataclass
class Scene:
    name: str = "Untitled NARRAFORGE Scene"
    width: int = 1280
    height: int = 720
    fps: int = 24
    duration: float = 4.0
    background_color: str = "#0B1020"
    seed: int = 42
    audio_path: Optional[str] = None
    audio_tracks: List[Any] = field(default_factory=list)
    base_dir: Optional[Path] = None
    caption: str = ""
    camera: Camera2D3D = field(default_factory=Camera2D3D)
    lights: List[Light] = field(default_factory=list)
    characters: Dict[str, CharacterAsset] = field(default_factory=dict)
    lipsync: Dict[str, LipSyncTimeline] = field(default_factory=dict)
    layers: List[LayerNode] = field(default_factory=list)
    post_effects: List[Dict[str, Any]] = field(default_factory=list)
    timeline_beats: List[Any] = field(default_factory=list)

    @property
    def total_frames(self) -> int:
        return max(1, int(round(self.duration * self.fps)))

    def evaluate_at_time(self, t: float, frame_index: int, scale: float = 1.0) -> FrameState:
        w = max(16, int(round(self.width * scale)) // 2 * 2)
        h = max(16, int(round(self.height * scale)) // 2 * 2)

        eval_layers = [
            layer.evaluate(t)
            for layer in sorted(self.layers, key=lambda l: l.z_index)
            if layer.visible
        ]
        for layer in eval_layers:
            if layer["kind"] == "character":
                cid = layer["params"].get("character_id", "")
                if cid in self.lipsync:
                    layer["params"]["viseme"] = self.lipsync[cid].viseme_at(t).value
                elif "viseme" not in layer["params"]:
                    layer["params"]["viseme"] = "X"

        eval_fx = []
        for fx in self.post_effects:
            fx_copy = dict(fx)
            for k, v in list(fx_copy.items()):
                if isinstance(v, list) and v and isinstance(v[0], dict) and "t" in v[0]:
                    fx_copy[k] = round(eval_param(v, t), 6)
            eval_fx.append(fx_copy)

        return FrameState(
            frame_index=frame_index,
            time=t,
            width=w,
            height=h,
            background_color=self.background_color,
            camera=self.camera.evaluate(t),
            lights=[l.evaluate(t) for l in self.lights],
            layers=eval_layers,
            post_effects=eval_fx,
            seed=self.seed,
            caption=self.caption,
        )

    def evaluate_frame(self, frame_index: int, scale: float = 1.0) -> FrameState:
        t = frame_index / max(self.fps, 1)
        return self.evaluate_at_time(t, frame_index, scale=scale)
