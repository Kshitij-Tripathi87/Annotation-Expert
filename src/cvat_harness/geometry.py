"""Deterministic geometry. Boxes come from masks, never from model box output."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .types import Candidate


def clean_mask(mask: np.ndarray, min_area: int = 1, keep_components: int = 1) -> np.ndarray:
    """Keep the largest connected component(s), fill holes, drop specks."""
    m = np.asarray(mask).astype(bool)
    if not m.any():
        return m
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
    order = np.argsort(sizes)[::-1][:keep_components]
    keep = np.zeros_like(m)
    for i in order:
        if sizes[i] >= min_area:
            keep |= lab == (i + 1)
    return ndi.binary_fill_holes(keep)


def box_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Tight box (x1, y1, x2, y2), x2 and y2 exclusive. Empty mask -> zeros."""
    ys, xs = np.where(mask)
    if xs.size == 0:
        return (0, 0, 0, 0)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def passes_priors(box, image_shape, spec) -> tuple[bool, str]:
    """Per-class size and aspect-ratio sanity checks."""
    h, w = image_shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    if bw <= 0 or bh <= 0:
        return False, "empty"
    area = bw * bh
    if area < spec.min_area:
        return False, "too_small"
    if area > spec.max_area_frac * h * w:
        return False, "too_large"
    ar = bw / bh
    if not (spec.aspect_range[0] <= ar <= spec.aspect_range[1]):
        return False, "bad_aspect"
    return True, ""


def mask_nms(cands: list[Candidate], iou_thr: float) -> list[Candidate]:
    """Keep the highest score among overlapping masks; remember which sources agreed."""
    ordered = sorted(cands, key=lambda c: c.score, reverse=True)
    kept: list[Candidate] = []
    for c in ordered:
        dup = next((k for k in kept if mask_iou(k.mask, c.mask) >= iou_thr), None)
        if dup is None:
            c.sources = {c.source}
            kept.append(c)
        else:
            dup.sources.add(c.source)
            if c.label != dup.label:
                dup.reasons.append(f"source_label_disagreement:{c.source}={c.label}")
    return kept


def crop_with_margin(image: np.ndarray, box, margin: float) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
    return image[max(0, y1 - my):min(h, y2 + my), max(0, x1 - mx):min(w, x2 + mx)]


def outline_mask(image: np.ndarray, mask: np.ndarray, color=(255, 255, 0)) -> np.ndarray:
    edge = mask & ~ndi.binary_erosion(mask, iterations=2)
    out = image.copy()
    out[edge] = color
    return out
