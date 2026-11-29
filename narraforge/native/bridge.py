"""Native C++17 accelerator bridge with automatic build and pure-NumPy fallback."""

from __future__ import annotations

import ctypes
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

_LIB: Optional[ctypes.CDLL] = None
_TRIED_LOAD = False


def _lib_filename() -> str:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return "nf_raster.dll"
    if sys_name == "darwin":
        return "libnf_raster.dylib"
    return "libnf_raster.so"


def build_native_kernel(force: bool = False) -> Optional[Path]:
    """Compile nf_raster.cpp into a shared library if g++/clang++ is available."""
    native_dir = Path(__file__).resolve().parent
    src = native_dir / "nf_raster.cpp"
    out = native_dir / _lib_filename()
    if out.exists() and not force:
        return out

    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler or not src.exists():
        return None

    cmd = [compiler, "-O3", "-std=c++17", "-shared", "-fPIC", str(src), "-o", str(out)]
    if platform.system().lower() == "windows":
        cmd = [compiler, "-O3", "-std=c++17", "-shared", str(src), "-o", str(out)]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        return out
    except Exception:
        return None


def get_native_lib(auto_build: bool = True) -> Optional[ctypes.CDLL]:
    """Load the compiled C++17 kernel, returning None if unavailable."""
    global _LIB, _TRIED_LOAD
    if _TRIED_LOAD:
        return _LIB
    _TRIED_LOAD = True

    native_dir = Path(__file__).resolve().parent
    lib_path = native_dir / _lib_filename()
    if not lib_path.exists() and auto_build:
        built = build_native_kernel()
        if built:
            lib_path = built

    if not lib_path.exists():
        return None

    try:
        lib = ctypes.CDLL(str(lib_path))
        lib.nf_rasterize_triangles.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
        ]
        lib.nf_composite_layer.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int,
        ]
        lib.nf_apply_vignette_grain.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_uint64,
        ]
        _LIB = lib
        return _LIB
    except Exception:
        _LIB = None
        return None


def native_available() -> bool:
    return get_native_lib(auto_build=True) is not None


def composite_rgba_native(
    dst: np.ndarray,
    src: np.ndarray,
    opacity: float,
    blend_mode_id: int,
) -> bool:
    """In-place RGBA compositing using C++17 kernel. Returns True if native path ran."""
    lib = get_native_lib()
    if lib is None:
        return False
    dst_c = np.ascontiguousarray(dst, dtype=np.uint8)
    src_c = np.ascontiguousarray(src, dtype=np.uint8)
    num_pixels = dst_c.shape[0] * dst_c.shape[1]
    lib.nf_composite_layer(
        dst_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        src_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        num_pixels,
        ctypes.c_float(opacity),
        ctypes.c_int(blend_mode_id),
    )
    if dst_c is not dst:
        dst[...] = dst_c
    return True
