"""YAML / JSON scene & multi-beat timeline loader with strict schema validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from ..character.lipsync import LipSyncTimeline, analyze_wav_lipsync
from ..character.rig import CharacterAsset
from ..pipeline.audio import AudioTrack
from .graph import Camera2D3D, LayerNode, Light, Scene
from .timeline import BeatClip, TransitionSpec


VALID_LAYER_KINDS = {
    "background",
    "parallax",
    "vector",
    "shape",
    "image",
    "mesh3d",
    "character",
    "text",
    "counter",
    "speech_bubble",
    "chart",
    "particles",
}

VALID_TRANSITIONS = {
    "none",
    "crossfade",
    "whip_pan_left",
    "whip_pan_right",
    "slide_up",
    "zoom_cut",
}


def validate_scene_dict(data: Dict[str, Any]) -> List[str]:
    """Validate a raw scene or multi-beat timeline dictionary."""
    errors: List[str] = []
    if not isinstance(data, dict):
        return ["Scene root must be a YAML/JSON mapping."]
    w = data.get("width", 1280)
    h = data.get("height", 720)
    fps = data.get("fps", 24)
    if not isinstance(w, int) or w < 16 or w > 7680:
        errors.append(f"Invalid width: {w} (must be integer 16..7680)")
    if not isinstance(h, int) or h < 16 or h > 4320:
        errors.append(f"Invalid height: {h} (must be integer 16..4320)")
    if not isinstance(fps, (int, float)) or fps <= 0 or fps > 240:
        errors.append(f"Invalid fps: {fps}")

    if "timeline" in data:
        beats = data.get("timeline")
        if not isinstance(beats, list) or not beats:
            errors.append("'timeline' must be a non-empty list of beats.")
        else:
            for bidx, beat in enumerate(beats):
                if not isinstance(beat, dict):
                    errors.append(f"timeline[{bidx}] must be a mapping.")
                    continue
                bdur = beat.get("duration", 0)
                if not isinstance(bdur, (int, float)) or bdur <= 0:
                    errors.append(f"timeline[{bidx}] has invalid duration: {bdur}")
                tr = beat.get("transition", {})
                if isinstance(tr, dict):
                    tk = tr.get("kind", "none")
                    if tk not in VALID_TRANSITIONS:
                        errors.append(f"timeline[{bidx}] unknown transition '{tk}'. Allowed: {sorted(VALID_TRANSITIONS)}")
                for lidx, layer in enumerate(beat.get("layers", [])):
                    kind = layer.get("kind") if isinstance(layer, dict) else None
                    if kind not in VALID_LAYER_KINDS:
                        errors.append(f"timeline[{bidx}].layers[{lidx}] unknown kind '{kind}'.")
    else:
        duration = data.get("duration", 4.0)
        if not isinstance(duration, (int, float)) or duration <= 0:
            errors.append(f"Invalid duration: {duration}")
        layers = data.get("layers", [])
        if not isinstance(layers, list):
            errors.append("'layers' must be a list.")
        else:
            for idx, layer in enumerate(layers):
                if not isinstance(layer, dict):
                    errors.append(f"Layer[{idx}] must be a mapping.")
                    continue
                kind = layer.get("kind")
                if kind not in VALID_LAYER_KINDS:
                    errors.append(f"Layer[{idx}] has unknown kind '{kind}'. Allowed: {sorted(VALID_LAYER_KINDS)}")
    return errors


def _build_camera(cam_raw: Dict[str, Any]) -> Camera2D3D:
    return Camera2D3D(
        x=cam_raw.get("x", 0.0),
        y=cam_raw.get("y", 0.0),
        zoom=cam_raw.get("zoom", 1.0),
        rotation=cam_raw.get("rotation", 0.0),
        eye_3d=tuple(cam_raw.get("eye_3d", (0.0, 0.8, 5.5))),
        target_3d=tuple(cam_raw.get("target_3d", (0.0, 0.0, 0.0))),
        fov_deg=cam_raw.get("fov_deg", 45.0),
        shake_amplitude=float(cam_raw.get("shake_amplitude", 0.0)),
        shake_frequency=float(cam_raw.get("shake_frequency", 1.6)),
        shake_seed=int(cam_raw.get("shake_seed", 7)),
    )


def _build_lights(raw_lights: List[Dict[str, Any]]) -> List[Light]:
    return [
        Light(
            name=l.get("name", f"light_{i}"),
            kind=l.get("kind", "directional"),
            position=tuple(l.get("position", (2.5, 4.0, 3.5))),
            color=l.get("color", "#FFF4E0"),
            intensity=l.get("intensity", 1.0),
            radius=float(l.get("radius", 380.0)),
        )
        for i, l in enumerate(raw_lights)
    ]


def _build_layers(raw_layers: List[Dict[str, Any]]) -> List[LayerNode]:
    return [
        LayerNode(
            id=l.get("id", f"layer_{i}"),
            kind=l["kind"],
            z_index=int(l.get("z_index", i)),
            parallax=float(l.get("parallax", 1.0)),
            blend_mode=l.get("blend_mode", "normal"),
            opacity=l.get("opacity", 1.0),
            visible=bool(l.get("visible", True)),
            params=dict(l.get("params", {})),
        )
        for i, l in enumerate(raw_layers)
    ]


def _resolve_path(raw: Optional[str], base_dir: Path) -> Optional[str]:
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute():
        return str((base_dir / p).resolve())
    return str(p)


def load_scene(path: str | Path) -> Scene:
    """Load and validate a single Scene or multi-beat Timeline Scene from YAML/JSON."""
    p = Path(path).resolve()
    base_dir = p.parent
    text = p.read_text(encoding="utf-8")
    data = json.loads(text) if p.suffix.lower() == ".json" else yaml.safe_load(text)

    errors = validate_scene_dict(data)
    if errors:
        raise ValueError("Scene validation failed:\n- " + "\n- ".join(errors))

    width = int(data.get("width", 1280))
    height = int(data.get("height", 720))
    fps = int(data.get("fps", 24))
    seed = int(data.get("seed", 42))

    characters: Dict[str, CharacterAsset] = {}
    lipsync: Dict[str, LipSyncTimeline] = {}
    for cid, cdata in data.get("characters", {}).items():
        characters[cid] = CharacterAsset(
            character_id=cid,
            name=cdata.get("name", cid),
            skin_color=cdata.get("skin_color", "#E8B896"),
            hair_color=cdata.get("hair_color", "#1E222B"),
            outfit_primary=cdata.get("outfit_primary", "#2B59C3"),
            outfit_secondary=cdata.get("outfit_secondary", "#162033"),
            accent_color=cdata.get("accent_color", "#F5A623"),
            head_radius=float(cdata.get("head_radius", 34.0)),
            torso_length=float(cdata.get("torso_length", 82.0)),
            style=cdata.get("style", "stylized"),
        )
        if "dialogue_text" in cdata:
            lipsync[cid] = LipSyncTimeline.from_text_schedule(
                cdata["dialogue_text"],
                start=float(cdata.get("dialogue_start", 0.2)),
                duration=float(cdata.get("dialogue_duration", max(1.0, float(data.get("duration", 4.0)) - 0.4))),
            )
        elif "lipsync_wav" in cdata:
            wav_p = Path(_resolve_path(cdata["lipsync_wav"], base_dir) or "")
            if wav_p.exists():
                lipsync[cid] = analyze_wav_lipsync(wav_p, frame_rate=float(fps))

    audio_path = _resolve_path(data.get("audio_path"), base_dir)
    audio_tracks: List[AudioTrack] = []
    for tr in data.get("audio_tracks", []):
        resolved = _resolve_path(tr.get("path"), base_dir)
        if resolved:
            audio_tracks.append(
                AudioTrack(
                    path=resolved,
                    kind=str(tr.get("kind", "voiceover")),
                    start=float(tr.get("start", 0.0)),
                    volume=float(tr.get("volume", 1.0)),
                    loop=bool(tr.get("loop", False)),
                    fade_in=float(tr.get("fade_in", 0.0)),
                    fade_out=float(tr.get("fade_out", 0.0)),
                )
            )

    timeline_beats: List[BeatClip] = []
    if "timeline" in data:
        cursor = 0.0
        global_fx = list(data.get("post_effects", []))
        for bidx, bdata in enumerate(data["timeline"]):
            bdur = float(bdata["duration"])
            tr_raw = bdata.get("transition", {}) or {}
            tr_spec = TransitionSpec(
                kind=str(tr_raw.get("kind", "none")),
                duration=float(tr_raw.get("duration", 0.0)),
            )
            sub_scene = Scene(
                name=bdata.get("id", f"beat_{bidx}"),
                width=width,
                height=height,
                fps=fps,
                duration=bdur,
                background_color=bdata.get("background_color", data.get("background_color", "#0B1020")),
                seed=int(bdata.get("seed", seed + bidx)),
                base_dir=base_dir,
                caption=str(bdata.get("caption", "")),
                camera=_build_camera(bdata.get("camera", data.get("camera", {}))),
                lights=_build_lights(bdata.get("lights", data.get("lights", []))),
                characters=characters,
                lipsync=lipsync,
                layers=_build_layers(bdata.get("layers", [])),
                post_effects=list(bdata.get("post_effects", global_fx)),
            )
            timeline_beats.append(
                BeatClip(
                    id=bdata.get("id", f"beat_{bidx}"),
                    scene=sub_scene,
                    start_time=cursor,
                    duration=bdur,
                    caption=str(bdata.get("caption", "")),
                    transition=tr_spec,
                )
            )
            cursor += bdur
        total_duration = cursor
    else:
        total_duration = float(data.get("duration", 4.0))

    return Scene(
        name=data.get("name", p.stem),
        width=width,
        height=height,
        fps=fps,
        duration=total_duration,
        background_color=data.get("background_color", "#0B1020"),
        seed=seed,
        audio_path=audio_path,
        audio_tracks=audio_tracks,
        base_dir=base_dir,
        caption=str(data.get("caption", "")),
        camera=_build_camera(data.get("camera", {})),
        lights=_build_lights(data.get("lights", [])),
        characters=characters,
        lipsync=lipsync,
        layers=_build_layers(data.get("layers", [])),
        post_effects=list(data.get("post_effects", [])),
        timeline_beats=timeline_beats,
    )
