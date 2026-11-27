from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

def read_rgb(path: Path, max_side: int, target_size: tuple[int, int] | None=None) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert('RGB')
        if target_size is not None:
            if image.size != target_size:
                image = image.resize(target_size, Image.Resampling.LANCZOS)
        elif max(image.size) > max_side:
            ratio = max_side / max(image.size)
            image = image.resize((max(1, round(image.width * ratio)), max(1, round(image.height * ratio))), Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.float64) / 255.0

def srgb_lab(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.ndim < 2 or rgb.shape[-1] != 3 or np.any(~np.isfinite(rgb)) or np.any((rgb < 0) | (rgb > 1)):
        raise ValueError('expected finite sRGB in [0,1] with last dimension 3')
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.072175], [0.0193339, 0.119192, 0.9503041]]).T
    xyz /= [0.95047, 1.0, 1.08883]
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack((116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])), axis=-1)

def delta_e00(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000, unit weights (kL=kC=kH=1); vectorized Sharma et al. formula."""
    a = np.asarray(lab1, dtype=np.float64)
    b = np.asarray(lab2, dtype=np.float64)
    if a.shape != b.shape or a.shape[-1] != 3:
        raise ValueError('Lab arrays must have matching shape (...,3)')
    L1, a1, b1 = np.moveaxis(a, -1, 0)
    L2, a2, b2 = np.moveaxis(b, -1, 0)
    C1, C2 = (np.hypot(a1, b1), np.hypot(a2, b2))
    cbar = (C1 + C2) / 2
    cbar7 = cbar ** 7
    G = 0.5 * (1 - np.sqrt(cbar7 / (cbar7 + 25 ** 7)))
    ap1, ap2 = ((1 + G) * a1, (1 + G) * a2)
    cp1, cp2 = (np.hypot(ap1, b1), np.hypot(ap2, b2))
    h1 = np.mod(np.arctan2(b1, ap1), 2 * np.pi)
    h2 = np.mod(np.arctan2(b2, ap2), 2 * np.pi)
    h1 = np.where(cp1 == 0, 0, h1)
    h2 = np.where(cp2 == 0, 0, h2)
    dL, dC = (L2 - L1, cp2 - cp1)
    dh = np.mod(h2 - h1 + np.pi, 2 * np.pi) - np.pi
    dh = np.where(cp1 * cp2 == 0, 0, dh)
    dH = 2 * np.sqrt(cp1 * cp2) * np.sin(dh / 2)
    Lbar, cpbar = ((L1 + L2) / 2, (cp1 + cp2) / 2)
    hbar = np.where(cp1 * cp2 == 0, h1 + h2, np.mod(h1 + dh / 2, 2 * np.pi))
    T = 1 - 0.17 * np.cos(hbar - np.pi / 6) + 0.24 * np.cos(2 * hbar) + 0.32 * np.cos(3 * hbar + np.pi / 30) - 0.2 * np.cos(4 * hbar - 63 * np.pi / 180)
    theta = 30 * np.pi / 180 * np.exp(-((hbar * 180 / np.pi - 275) / 25) ** 2)
    cbar7 = cpbar ** 7
    Rc = 2 * np.sqrt(cbar7 / (cbar7 + 25 ** 7))
    Sl = 1 + 0.015 * (Lbar - 50) ** 2 / np.sqrt(20 + (Lbar - 50) ** 2)
    Sc, Sh = (1 + 0.045 * cpbar, 1 + 0.015 * cpbar * T)
    Rt = -np.sin(2 * theta) * Rc
    l, c, h = (dL / Sl, dC / Sc, dH / Sh)
    return np.sqrt(np.maximum(0, l * l + c * c + h * h + Rt * c * h))
