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



def encode_mask_points(mask: np.ndarray) -> list[int]:
    """Encode a full-frame boolean mask in the CVAT SDK LabeledShapeRequest mask format.

    The output is row-major alternating run lengths followed by the inclusive
    [left, top, right, bottom] extent. This matches cvat_sdk.masks.encode_mask.
    """
    bitmap = np.asarray(mask)
    if bitmap.ndim != 2:
        raise ValueError("mask must be a 2D array")
    bitmap = bitmap.astype(bool)
    box = box_from_mask(bitmap)
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        raise ValueError("cannot encode an empty mask")
    flat = bitmap[y1:y2, x1:x2].ravel()
    transitions = np.diff(
        flat,
        prepend=np.asarray([not bool(flat[0])]),
        append=np.asarray([not bool(flat[-1])]),
    )
    run_indices = np.flatnonzero(transitions)
    if bool(flat[0]):
        run_lengths = np.diff(run_indices, prepend=0)
    else:
        run_lengths = np.diff(run_indices)
    return [int(value) for value in run_lengths] + [x1, y1, x2 - 1, y2 - 1]


def mask_to_polygons(
    mask: np.ndarray,
    *,
    epsilon_ratio: float = 0.002,
    min_area: float = 3.0,
) -> list[list[float]]:
    """Convert a mask to simple CVAT polygon point lists.

    Masks with interior holes are rejected rather than silently losing topology.
    Disconnected outer components become separate polygons. OpenCV is an optional
    geometry extra and is imported only when polygon output is requested.
    """
    bitmap = np.asarray(mask).astype(bool)
    if bitmap.ndim != 2 or not bitmap.any():
        raise ValueError("polygon conversion requires a non-empty 2D mask")
    if epsilon_ratio < 0 or min_area < 0:
        raise ValueError("epsilon_ratio and min_area must be non-negative")
    try:
        import cv2
    except ImportError:
        raise RuntimeError(
            "Polygon conversion requires the optional opencv-python-headless geometry dependency"
        ) from None

    contours, hierarchy = cv2.findContours(
        bitmap.astype(np.uint8),
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if hierarchy is None:
        return []
    tree = hierarchy[0]
    if any(int(item[3]) >= 0 for item in tree):
        raise ValueError("mask contains holes; preserve it as a CVAT mask instead of flattening to polygons")

    polygons: list[list[float]] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        approx = cv2.approxPolyDP(contour, epsilon_ratio * perimeter, True)
        points = np.asarray(approx).reshape(-1, 2)
        if len(points) < 3:
            continue
        polygon = [float(coord) for point in points for coord in point]
        polygons.append(polygon)
    if not polygons:
        raise ValueError("mask did not produce a valid polygon with at least three vertices")
    return polygons


def polygon_to_mask(polygons: list[list[float]], image_shape: tuple[int, int]) -> np.ndarray:
    """Rasterize simple CVAT polygon rings into a boolean mask for round-trip QA."""
    height, width = (int(image_shape[0]), int(image_shape[1]))
    if height <= 0 or width <= 0:
        raise ValueError("image_shape must contain positive height and width")
    if not polygons:
        return np.zeros((height, width), dtype=bool)
    try:
        import cv2
    except ImportError:
        raise RuntimeError(
            "Polygon rasterization requires the optional opencv-python-headless geometry dependency"
        ) from None

    rings = []
    for points in polygons:
        values = np.asarray(points, dtype=np.float64)
        if values.ndim != 1 or len(values) < 6 or len(values) % 2:
            raise ValueError("each polygon must contain at least three XY vertices")
        vertices = values.reshape(-1, 2)
        if (
            np.any(vertices[:, 0] < 0) or np.any(vertices[:, 0] >= width)
            or np.any(vertices[:, 1] < 0) or np.any(vertices[:, 1] >= height)
        ):
            raise ValueError("polygon contains points outside the image")
        rings.append(np.rint(vertices).astype(np.int32))
    canvas = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(canvas, rings, color=1)
    return canvas.astype(bool)


def decode_mask_points(points: list[int | float], image_shape: tuple[int, int]) -> np.ndarray:
    """Decode the official CVAT mask points format into a full-frame boolean bitmap."""
    height, width = (int(image_shape[0]), int(image_shape[1]))
    if height <= 0 or width <= 0 or len(points) < 5:
        raise ValueError("invalid mask points or image dimensions")

    values: list[int] = []
    for value in points:
        numeric = float(value)
        if not numeric.is_integer():
            raise ValueError(f"mask RLE values must be integers: {value!r}")
        values.append(int(numeric))
    *run_lengths, x1, y1, x2, y2 = values
    x2 += 1
    y2 += 1
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("encoded mask bbox is outside the source frame")
    crop_size = (x2 - x1) * (y2 - y1)
    if any(length < 0 for length in run_lengths) or sum(run_lengths) != crop_size:
        raise ValueError("mask RLE run lengths do not cover the encoded bbox")
    alternating = (np.arange(len(run_lengths)) & 1) != 0
    crop = np.repeat(alternating, run_lengths)
    if crop.size != crop_size:
        raise ValueError("mask RLE did not decode to the bbox dimensions")
    full = np.zeros((height, width), dtype=bool)
    full[y1:y2, x1:x2] = crop.reshape((y2 - y1, x2 - x1))
    return full


def mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    """Intersection-over-union for two full-frame pixel masks."""
    a = np.asarray(left).astype(bool)
    b = np.asarray(right).astype(bool)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
        raise ValueError("mask IoU requires 2D masks with identical dimensions")
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 0.0
    intersection = int(np.logical_and(a, b).sum())
    return intersection / union
