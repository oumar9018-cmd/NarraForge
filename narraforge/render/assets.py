"""Cached PNG/Image Cutout Asset Loader with Pivot Affine Transform, DoF Blur & Alpha-Edge Rim-Light."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from ..core.math3d import Color, clamp

# Bounded LRU cache for decoded RGBA source images so disk I/O happens only once per asset.
_ASSET_CACHE: OrderedDict[str, np.ndarray] = OrderedDict()
_MAX_CACHED_ASSETS = 32


def clear_asset_cache() -> None:
    _ASSET_CACHE.clear()


def load_rgba_asset(src_path: str | Path) -> np.ndarray:
    """Load an image file as contiguous (H, W, 4) uint8 RGBA with bounded LRU caching."""
    key = str(Path(src_path).resolve())
    if key in _ASSET_CACHE:
        _ASSET_CACHE.move_to_end(key)
        return _ASSET_CACHE[key]

    img = Image.open(key).convert("RGBA")
    arr = np.ascontiguousarray(np.array(img, dtype=np.uint8))
    _ASSET_CACHE[key] = arr
    _ASSET_CACHE.move_to_end(key)
    while len(_ASSET_CACHE) > _MAX_CACHED_ASSETS:
        _ASSET_CACHE.popitem(last=False)
    return arr


def _apply_alpha_rim_light(
    rgba: np.ndarray,
    color_hex: str,
    intensity: float,
    side: str = "right",
    width_px: int = 12,
) -> np.ndarray:
    """Add directional bounce rim-light strictly along the lit silhouette edge of an RGBA cutout."""
    if intensity <= 1e-4 or width_px <= 0:
        return rgba

    out = rgba.copy()
    alpha = out[:, :, 3].astype(np.float32) / 255.0
    h, w = alpha.shape
    shift = max(1, min(width_px, min(h, w) // 4))

    shifted = np.zeros_like(alpha)
    s = side.lower()
    if s == "right":
        shifted[:, :-shift] = alpha[:, shift:]
    elif s == "left":
        shifted[:, shift:] = alpha[:, :-shift]
    elif s == "top":
        shifted[shift:, :] = alpha[:-shift, :]
    else:  # bottom
        shifted[:-shift, :] = alpha[shift:, :]

    # Rim exists where pixel is opaque (alpha > 0) and neighbor in light direction is transparent
    edge = np.clip(alpha - shifted, 0.0, 1.0)
    k = max(3, (shift * 2) | 1)
    edge = cv2.GaussianBlur(edge, (k, k), sigmaX=shift * 0.65)
    edge *= alpha  # Keep light strictly inside the cutout silhouette

    col = Color.from_hex(color_hex)
    rgb = out[:, :, :3].astype(np.float32)
    add_scale = edge[:, :, None] * float(intensity) * 255.0
    rgb[:, :, 0] += add_scale[:, :, 0] * col.r
    rgb[:, :, 1] += add_scale[:, :, 0] * col.g
    rgb[:, :, 2] += add_scale[:, :, 0] * col.b
    out[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    return out


def render_image_cutout_layer(
    w: int,
    h: int,
    params: Dict,
    cam_x: float,
    cam_y: float,
    cam_zoom: float,
    parallax: float,
    base_dir: Optional[Path] = None,
) -> np.ndarray:
    """Render an imported PNG/JPEG cutout with pivot rotation, scale, DoF blur, and bounce rim-light."""
    src_raw = params.get("src", "")
    if not src_raw:
        return np.zeros((h, w, 4), dtype=np.uint8)

    src_p = Path(src_raw)
    if not src_p.is_absolute() and base_dir is not None:
        src_p = (base_dir / src_p).resolve()
    if not src_p.exists():
        raise FileNotFoundError(f"Asset image not found: {src_p}")

    src = load_rgba_asset(src_p)
    if params.get("flip_x", False):
        src = np.ascontiguousarray(src[:, ::-1, :])

    # Optional alpha-edge bounce rim-light before affine warp
    rim_color = params.get("rim_color")
    rim_intensity = float(params.get("rim_intensity", 0.0))
    if rim_color and rim_intensity > 0.0:
        src = _apply_alpha_rim_light(
            src,
            color_hex=str(rim_color),
            intensity=rim_intensity,
            side=str(params.get("rim_side", "right")),
            width_px=int(params.get("rim_width", 14)),
        )

    sh, sw = src.shape[:2]
    scale_y = h / 720.0
    norm = bool(params.get("normalized", True))
    tx = float(params.get("x", 0.5)) * w if norm else float(params.get("x", 0.0)) * scale_y
    ty = float(params.get("y", 0.5)) * h if norm else float(params.get("y", 0.0)) * scale_y

    # Apply camera parallax and zoom around canvas center
    if parallax > 0.0:
        tx = (tx - cam_x * parallax - w * 0.5) * cam_zoom + w * 0.5
        ty = (ty - cam_y * parallax - h * 0.5) * cam_zoom + h * 0.5

    # Compute uniform or fit-height scale
    if "fit_height" in params:
        base_scale = (float(params["fit_height"]) * h) / max(sh, 1)
    else:
        base_scale = float(params.get("scale", 1.0)) * scale_y
    total_scale = max(1e-4, base_scale * (cam_zoom if parallax > 0.0 else 1.0))

    rot_deg = float(params.get("rotation", 0.0))
    pivot_x = float(params.get("pivot_x", 0.5)) * sw
    pivot_y = float(params.get("pivot_y", 0.5)) * sh

    # Build 2x3 affine matrix mapping source pivot -> destination (tx, ty)
    m = cv2.getRotationMatrix2D((pivot_x, pivot_y), -rot_deg, total_scale)
    m[0, 2] += tx - pivot_x
    m[1, 2] += ty - pivot_y

    warped = cv2.warpAffine(
        src,
        m,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    dof_blur = float(params.get("dof_blur", 0.0)) * scale_y
    if dof_blur > 0.1:
        k = max(3, int(round(dof_blur * 4.0)) | 1)
        warped = cv2.GaussianBlur(warped, (k, k), sigmaX=dof_blur, sigmaY=dof_blur)

    return warped
