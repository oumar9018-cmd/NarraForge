"""Cinematic compositing, multi-pass additive bloom, surface texture shader, filmic grading & post-FX."""

from __future__ import annotations

import ctypes
from typing import Dict, List, Tuple

import cv2
import numpy as np

from ..core.math3d import Color, DeterministicRNG, clamp
from ..native.bridge import composite_rgba_native, get_native_lib

BLEND_MODE_IDS = {
    "normal": 0,
    "multiply": 1,
    "screen": 2,
    "overlay": 3,
    "add": 4,
}

# Cached procedural painterly canvas/paper surface texture keyed by (w, h, seed)
_SURFACE_TEX_CACHE: Dict[Tuple[int, int, int], np.ndarray] = {}


def composite_rgba(
    dst: np.ndarray,
    src: np.ndarray,
    opacity: float = 1.0,
    blend_mode: str = "normal",
    use_native: bool = True,
) -> np.ndarray:
    """Composite src (H,W,4) onto dst (H,W,4) in-place with blend modes."""
    if opacity <= 1e-5:
        return dst
    mode_id = BLEND_MODE_IDS.get(blend_mode.lower(), 0)
    if use_native and composite_rgba_native(dst, src, opacity, mode_id):
        return dst

    sa = (src[:, :, 3:4].astype(np.float32) / 255.0) * float(opacity)
    sr = src[:, :, :3].astype(np.float32) / 255.0
    dr = dst[:, :, :3].astype(np.float32) / 255.0

    if mode_id == 1:
        blended = dr * sr
    elif mode_id == 2:
        blended = 1.0 - (1.0 - dr) * (1.0 - sr)
    elif mode_id == 3:
        blended = np.where(dr < 0.5, 2.0 * dr * sr, 1.0 - 2.0 * (1.0 - dr) * (1.0 - sr))
    elif mode_id == 4:
        blended = np.clip(dr + sr, 0.0, 1.0)
    else:
        blended = sr

    out_rgb = blended * sa + dr * (1.0 - sa)
    dst[:, :, :3] = np.clip(out_rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    dst[:, :, 3] = 255
    return dst


def apply_bloom(
    frame: np.ndarray,
    threshold: float = 200.0,
    intensity: float = 0.55,
    radius: float = 18.0,
) -> np.ndarray:
    """True multi-pass additive lens bloom & halation wrapping bright highlights over edges."""
    if intensity <= 1e-4:
        return frame
    rgb = frame[:, :, :3].astype(np.float32)
    lum = np.max(rgb, axis=2)
    mask = np.clip((lum - threshold) / max(255.0 - threshold, 1.0), 0.0, 1.0)
    bright = rgb * mask[:, :, None]

    # Downsample 2x for fast wide atmospheric halation + tight core bloom
    h, w = rgb.shape[:2]
    small = cv2.resize(bright, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    sig_tight = max(0.8, radius * 0.18)
    sig_wide = max(1.6, radius * 0.58)
    b1 = cv2.GaussianBlur(small, (0, 0), sigmaX=sig_tight, sigmaY=sig_tight)
    b2 = cv2.GaussianBlur(small, (0, 0), sigmaX=sig_wide, sigmaY=sig_wide)
    glow_small = b1 * 0.55 + b2 * 0.65
    glow = cv2.resize(glow_small, (w, h), interpolation=cv2.INTER_LINEAR)

    # Screen-weighted additive blend prevents harsh white clipping
    base_norm = rgb / 255.0
    glow_norm = np.clip((glow / 255.0) * float(intensity), 0.0, 1.0)
    out = 1.0 - (1.0 - base_norm) * (1.0 - glow_norm)
    frame[:, :, :3] = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return frame


def apply_surface_texture(
    frame: np.ndarray,
    strength: float = 0.045,
    seed: int = 42,
) -> np.ndarray:
    """Apply a cached subtle painterly paper/canvas surface grain to eliminate flat plastic gradients."""
    if strength <= 1e-4:
        return frame
    h, w = frame.shape[:2]
    key = (w, h, seed)
    tex = _SURFACE_TEX_CACHE.get(key)
    if tex is None:
        rng = DeterministicRNG(seed).generator_for_frame(0, "surface_tex")
        fine = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
        coarse_small = rng.normal(0.0, 1.0, size=(max(1, h // 4), max(1, w // 4))).astype(np.float32)
        coarse = cv2.resize(coarse_small, (w, h), interpolation=cv2.INTER_LINEAR)
        tex = np.clip((fine * 0.45 + coarse * 0.55), -2.5, 2.5)[:, :, None]
        _SURFACE_TEX_CACHE[key] = tex

    rgb = frame[:, :, :3].astype(np.float32)
    rgb *= (1.0 + tex * float(strength))
    frame[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    return frame


def apply_filmic_grade(
    frame: np.ndarray,
    warmth: float = 0.06,
    contrast: float = 1.05,
    saturation: float = 1.04,
) -> np.ndarray:
    """Warm editorial/filmic color grading (gentle S-curve contrast + warm highlight lift)."""
    rgb = frame[:, :, :3].astype(np.float32) / 255.0
    # Contrast around 0.5 pivot
    rgb = np.clip((rgb - 0.5) * float(contrast) + 0.5, 0.0, 1.0)
    # Saturation adjustment
    if abs(saturation - 1.0) > 1e-3:
        luma = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2])[:, :, None]
        rgb = np.clip(luma + (rgb - luma) * float(saturation), 0.0, 1.0)
    # Warm editorial tint in midtones/highlights
    if abs(warmth) > 1e-3:
        rgb[:, :, 0] = np.clip(rgb[:, :, 0] * (1.0 + warmth * 0.65), 0.0, 1.0)
        rgb[:, :, 1] = np.clip(rgb[:, :, 1] * (1.0 + warmth * 0.18), 0.0, 1.0)
        rgb[:, :, 2] = np.clip(rgb[:, :, 2] * (1.0 - warmth * 0.45), 0.0, 1.0)
    frame[:, :, :3] = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return frame


def apply_radial_light_glow(
    frame: np.ndarray,
    cx_norm: float,
    cy_norm: float,
    radius_px: float,
    color_hex: str,
    intensity: float,
) -> np.ndarray:
    """Additive volumetric-style radial light glow."""
    h, w = frame.shape[:2]
    cx = cx_norm * w
    cy = cy_norm * h
    y, x = np.ogrid[:h, :w]
    dist2 = ((x - cx) ** 2 + (y - cy) ** 2) / max(radius_px * radius_px, 1.0)
    falloff = np.exp(-dist2 * 2.2) * float(intensity)
    col = Color.from_hex(color_hex)
    rgb = frame[:, :, :3].astype(np.float32)
    rgb[:, :, 0] += falloff * col.r * 255.0
    rgb[:, :, 1] += falloff * col.g * 255.0
    rgb[:, :, 2] += falloff * col.b * 255.0
    frame[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    return frame


def apply_chromatic_aberration(frame: np.ndarray, shift_px: int = 2) -> np.ndarray:
    if shift_px <= 0:
        return frame
    out = frame.copy()
    out[:, shift_px:, 0] = frame[:, :-shift_px, 0]
    out[:, :-shift_px, 2] = frame[:, shift_px:, 2]
    return out


def apply_fade(frame: np.ndarray, amount: float) -> np.ndarray:
    a = clamp(amount, 0.0, 1.0)
    if a <= 1e-5:
        return frame
    frame[:, :, :3] = (frame[:, :, :3].astype(np.float32) * (1.0 - a)).astype(np.uint8)
    return frame


def apply_post_effects(
    frame: np.ndarray,
    effects: List[Dict],
    frame_index: int,
    seed: int,
    use_native: bool = True,
) -> np.ndarray:
    """Run deterministic cinematic post-processing pipeline on an RGBA frame."""
    vig_strength = 0.0
    grain_strength = 0.0

    for fx in effects:
        kind = fx.get("kind", "")
        if kind == "vignette":
            vig_strength = max(vig_strength, float(fx.get("strength", 0.45)))
        elif kind == "film_grain":
            grain_strength = max(grain_strength, float(fx.get("strength", 0.03)))
        elif kind == "bloom":
            frame = apply_bloom(
                frame,
                threshold=float(fx.get("threshold", 200.0)),
                intensity=float(fx.get("intensity", 0.55)),
                radius=float(fx.get("radius", 18.0)),
            )
        elif kind == "surface_texture":
            frame = apply_surface_texture(
                frame,
                strength=float(fx.get("strength", 0.045)),
                seed=int(fx.get("seed", seed)),
            )
        elif kind == "filmic_grade":
            frame = apply_filmic_grade(
                frame,
                warmth=float(fx.get("warmth", 0.06)),
                contrast=float(fx.get("contrast", 1.05)),
                saturation=float(fx.get("saturation", 1.04)),
            )
        elif kind == "radial_glow":
            frame = apply_radial_light_glow(
                frame,
                float(fx.get("cx", 0.5)),
                float(fx.get("cy", 0.4)),
                float(fx.get("radius", frame.shape[1] * 0.35)),
                fx.get("color", "#FFB347"),
                float(fx.get("intensity", 0.25)),
            )
        elif kind == "chromatic_aberration":
            frame = apply_chromatic_aberration(frame, int(fx.get("shift_px", 2)))
        elif kind == "fade":
            frame = apply_fade(frame, float(fx.get("amount", 0.0)))

    if vig_strength > 0.0 or grain_strength > 0.0:
        lib = get_native_lib() if use_native else None
        h, w = frame.shape[:2]
        frame_seed = (int(seed) * 2654435761 + int(frame_index) * 40503) & 0xFFFFFFFFFFFFFFFF
        if lib is not None:
            buf = np.ascontiguousarray(frame, dtype=np.uint8)
            lib.nf_apply_vignette_grain(
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                w,
                h,
                ctypes.c_float(vig_strength),
                ctypes.c_float(grain_strength),
                ctypes.c_uint64(frame_seed),
            )
            frame = buf
        else:
            y = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
            x = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
            vig = np.clip(1.0 - vig_strength * (x * x + y * y) * 0.55, 0.15, 1.0)[:, :, None]
            rgb = frame[:, :, :3].astype(np.float32) * vig
            if grain_strength > 0.0:
                rng = DeterministicRNG(seed).generator_for_frame(frame_index, "grain")
                noise = rng.uniform(-1.0, 1.0, size=(h, w, 1)).astype(np.float32) * (grain_strength * 255.0)
                rgb += noise
            frame[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)

    return frame
