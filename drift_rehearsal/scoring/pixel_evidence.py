from __future__ import annotations

from typing import Any
import cv2
import numpy as np
DIFF_THRESHOLDS = (8, 16, 32, 64)
PRIMARY_DIFF_THRESHOLD = 16
DINO_INPUT = 224
BBOX_MIN_AREA_FRAC = 0.0005

def _to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

def _diff_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Maximum channel difference after Gaussian smoothing."""
    a_b = cv2.GaussianBlur(a, (3, 3), 0)
    b_b = cv2.GaussianBlur(b, (3, 3), 0)
    d = np.abs(a_b.astype(np.int16) - b_b.astype(np.int16)).max(axis=2)
    return d.astype(np.uint8)

def _edit_bbox(diff: np.ndarray, thresh: int) -> tuple[list[int] | None, float]:
    """Return the bounding box and area fraction of changed regions."""
    h, w = diff.shape
    mask = (diff >= thresh).astype(np.uint8)
    if mask.sum() == 0:
        return (None, 0.0)
    k = max(3, min(h, w) // 128 | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(16.0, BBOX_MIN_AREA_FRAC * h * w)
    boxes = [stats[i] for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    if not boxes:
        return (None, 0.0)
    x0 = min((int(b[cv2.CC_STAT_LEFT]) for b in boxes))
    y0 = min((int(b[cv2.CC_STAT_TOP]) for b in boxes))
    x1 = max((int(b[cv2.CC_STAT_LEFT] + b[cv2.CC_STAT_WIDTH]) for b in boxes))
    y1 = max((int(b[cv2.CC_STAT_TOP] + b[cv2.CC_STAT_HEIGHT]) for b in boxes))
    area_ratio = (x1 - x0) * (y1 - y0) / float(h * w)
    return ([x0, y0, x1, y1], round(area_ratio, 4))

def _hist_shift(a: np.ndarray, b: np.ndarray, bins: int=64) -> float:
    """Mean normalized per-channel histogram distance."""
    total = 0.0
    for c in range(3):
        ha = cv2.calcHist([a], [c], None, [bins], [0, 256]).ravel()
        hb = cv2.calcHist([b], [c], None, [bins], [0, 256]).ravel()
        ha /= max(ha.sum(), 1e-06)
        hb /= max(hb.sum(), 1e-06)
        total += 0.5 * float(np.abs(ha - hb).sum())
    return round(total / 3.0, 4)

def _highfreq_energy(gray: np.ndarray) -> float:
    """Variance of the grayscale Laplacian."""
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())

def _blockiness(gray: np.ndarray, block: int=8) -> float:
    """Ratio of boundary to interior gradients on a block grid."""
    g = gray.astype(np.float32)
    dh = np.abs(np.diff(g, axis=1))
    dv = np.abs(np.diff(g, axis=0))
    ch = np.arange(1, g.shape[1])
    cv_ = np.arange(1, g.shape[0])
    bh, bv = (ch % block == 0, cv_ % block == 0)
    if bh.sum() == 0 or (~bh).sum() == 0 or bv.sum() == 0 or ((~bv).sum() == 0):
        return 1.0
    on = (dh[:, bh].mean() + dv[bv, :].mean()) / 2.0
    off = (dh[:, ~bh].mean() + dv[~bv, :].mean()) / 2.0
    return float(on / (off + 1e-06))

def _aniso(gray: np.ndarray) -> float:
    """Mean horizontal gradient magnitude divided by mean vertical gradient magnitude."""
    g = gray.astype(np.float32)
    gh = np.abs(np.diff(g, axis=1)).mean()
    gv = np.abs(np.diff(g, axis=0)).mean()
    return float(gh / (gv + 1e-06))

def compute_pixel_evidence(img_in: np.ndarray, img_out: np.ndarray, *, turn: int) -> dict[str, Any]:
    """Compute pixel measurements for two RGB uint8 images."""
    from skimage.metrics import structural_similarity
    h_in, w_in = img_in.shape[:2]
    h_out, w_out = img_out.shape[:2]
    canvas_changed = (h_in, w_in) != (h_out, w_out)
    ar_in, ar_out = (w_in / max(h_in, 1), w_out / max(h_out, 1))
    aspect_changed = abs(ar_in - ar_out) > 0.02 * max(ar_in, ar_out)
    cmp_in = img_in
    if canvas_changed:
        interp = cv2.INTER_AREA if w_in > w_out else cv2.INTER_LINEAR
        cmp_in = cv2.resize(img_in, (w_out, h_out), interpolation=interp)
    diff = _diff_map(cmp_in, img_out)
    npix = float(diff.size)
    ratios = {f'changed_ratio_t{t}': round(float((diff >= t).sum()) / npix, 5) for t in DIFF_THRESHOLDS}
    bbox, bbox_ratio = _edit_bbox(diff, PRIMARY_DIFF_THRESHOLD)
    g_in, g_out = (_to_gray(cmp_in), _to_gray(img_out))
    ssim = float(structural_similarity(g_in, g_out, data_range=255))
    hf_in, hf_out = (_highfreq_energy(g_in), _highfreq_energy(g_out))
    blk_in, blk_out = (_blockiness(g_in), _blockiness(g_out))
    an_in, an_out = (_aniso(g_in), _aniso(g_out))
    return {'changed_ratio': ratios[f'changed_ratio_t{PRIMARY_DIFF_THRESHOLD}'], **ratios, 'edit_bbox': bbox, 'edit_bbox_area_ratio': bbox_ratio, 'canvas_changed': bool(canvas_changed), 'canvas_change_expected': bool(turn == 1), 'aspect_changed': bool(aspect_changed), 'size_in': [int(w_in), int(h_in)], 'size_out': [int(w_out), int(h_out)], 'resized_for_diff': bool(canvas_changed), 'ssim_gray': round(ssim, 4), 'hist_shift': _hist_shift(cmp_in, img_out), 'highfreq_in': round(hf_in, 2), 'highfreq_out': round(hf_out, 2), 'highfreq_delta': round((hf_out - hf_in) / (hf_in + 1e-06), 4), 'blockiness_in': round(blk_in, 4), 'blockiness_out': round(blk_out, 4), 'blockiness_delta': round(blk_out - blk_in, 4), 'aniso_in': round(an_in, 4), 'aniso_out': round(an_out, 4), 'aniso_ratio': round(an_out / (an_in + 1e-06), 4), 'mean_shift': round(float(np.abs(img_out.reshape(-1, 3).mean(0) - cmp_in.reshape(-1, 3).mean(0)).mean()) / 255.0, 4)}

def _resize_for(img: np.ndarray, side: int) -> np.ndarray:
    return cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA)
