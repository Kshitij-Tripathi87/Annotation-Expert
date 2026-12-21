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
    """Intersection-over-union for two full-frame pixel masks."""
    left = np.asarray(a).astype(bool)
    right = np.asarray(b).astype(bool)
    if left.ndim != 2 or right.ndim != 2 or left.shape != right.shape:
        raise ValueError("mask IoU requires 2D masks with identical dimensions")
    inter = int(np.logical_and(left, right).sum())
    union = int(np.logical_or(left, right).sum())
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
    """Convert a mask to simple CVAT polygon point lists (requires optional opencv-python-headless)."""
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
        polygons.append([float(coord) for point in points for coord in point])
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


def encode_mask_rle(mask: np.ndarray, *, max_runs: int = 200_000) -> dict:
    """Lossless row-major background-first RLE encoding for a boolean 2D mask."""
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError("Mask must be a 2D array")
    h, w = m.shape
    flat = m.reshape(-1)
    if flat.size == 0:
        raise ValueError("Empty image shape")
    transitions = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    if len(transitions) >= max_runs:
        raise ValueError("Mask exceeds RLE run budget")
    counts = np.diff(np.r_[0, transitions, flat.size]).tolist()
    if flat[0]:
        counts.insert(0, 0)
    return {"size": [int(h), int(w)], "counts": counts, "encoding": "row-major-background-first-v1"}


def decode_mask_rle(rle: dict) -> np.ndarray:
    """Decode a row-major background-first RLE dict back into a boolean 2D mask."""
    if rle.get("encoding") != "row-major-background-first-v1":
        raise ValueError(f"Unsupported RLE encoding: {rle.get('encoding')!r}")
    h, w = rle["size"]
    counts = rle["counts"]
    if h <= 0 or w <= 0 or any(int(c) < 0 for c in counts) or sum(counts) != h * w:
        raise ValueError("Invalid RLE dimensions or run counts")
    flat = np.zeros(h * w, dtype=bool)
    pos = 0
    val = False
    for c in counts:
        n = int(c)
        if val and n > 0:
            flat[pos : pos + n] = True
        pos += n
        val = not val
    return flat.reshape((h, w))


def _moore_boundary(component: np.ndarray) -> list[list[int]]:
    """Trace an ordered outer boundary of a single 2D boolean component (pure NumPy)."""
    ys, xs = np.where(component)
    if xs.size == 0:
        return []
    # Find lexicographically smallest pixel (top-most, then left-most).
    start_idx = int(np.lexsort((xs, ys))[0])
    sy, sx = int(ys[start_idx]), int(xs[start_idx])
    h, w = component.shape
    # Clockwise 8-neighborhood offsets starting from West (entry from empty left pixel).
    dirs = [(0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1)]
    pts: list[list[int]] = [[sx, sy]]
    cy, cx = sy, sx
    backtrack_idx = 0
    max_steps = int(component.sum()) * 4 + 16
    for _ in range(max_steps):
        found = False
        for offset in range(1, 9):
            d_idx = (backtrack_idx + offset) % 8
            dy, dx = dirs[d_idx]
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and component[ny, nx]:
                if (ny, nx) == (sy, sx) and len(pts) >= 3:
                    return pts
                pts.append([nx, ny])
                cy, cx = ny, nx
                backtrack_idx = (d_idx + 4) % 8
                found = True
                break
        if not found:
            break
    return pts


def _rdp_simplify(points: list[list[int]], epsilon: float) -> list[list[int]]:
    """Ramer-Douglas-Peucker polyline simplification keeping >=3 vertices."""
    if len(points) <= 4 or epsilon <= 0:
        return points
    pts = np.asarray(points, dtype=np.float64)
    start, end = pts[0], pts[-1]
    vec = end - start
    norm = float(np.hypot(vec[0], vec[1]))
    if norm < 1e-9:
        dists = np.hypot(pts[:, 0] - start[0], pts[:, 1] - start[1])
    else:
        dists = np.abs(vec[0] * (start[1] - pts[:, 1]) - (start[0] - pts[:, 0]) * vec[1]) / norm
    idx = int(np.argmax(dists))
    if dists[idx] > epsilon:
        left = _rdp_simplify(points[: idx + 1], epsilon)
        right = _rdp_simplify(points[idx:], epsilon)
        return left[:-1] + right
    return [points[0], points[-1]]


def mask_to_polygon(mask: np.ndarray, *, min_iou: float = 0.98) -> tuple[list[list[int]] | None, float | None]:
    """Extract a fidelity-checked polygon only when mask is single & hole-free.

    Masks with multiple disconnected regions or interior holes ALWAYS return (None, None)
    so details are never silently dropped — callers fall back to lossless RLE.
    """
    from PIL import Image, ImageDraw

    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return None, None
    _, n_components = ndi.label(m)
    if n_components != 1:
        return None, None
    filled = ndi.binary_fill_holes(m)
    if not np.array_equal(filled, m):
        return None, None  # Interior holes present — retain lossless RLE instead.

    contour = _moore_boundary(m)
    if len(contour) < 3:
        return None, None
    simplified = _rdp_simplify(contour, epsilon=0.6)
    if len(simplified) < 3 or len(simplified) > 4096:
        simplified = contour[:4096]

    h, w = m.shape
    canvas = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    draw.polygon([(int(x), int(y)) for x, y in simplified], fill=1, outline=1)
    raster = np.asarray(canvas, dtype=bool)
    iou = mask_iou(m, raster)
    if iou < min_iou:
        return None, round(iou, 6)
    return simplified, round(iou, 6)


def mask_geometry(mask: np.ndarray) -> dict:
    """Derive tight bbox, lossless RLE, and optional hole-free polygon from one mask."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        raise ValueError("Cannot derive geometry from an empty mask")
    box = list(box_from_mask(m))
    rle = encode_mask_rle(m)
    polygon, poly_iou = mask_to_polygon(m)
    return {
        "bbox_xyxy": box,
        "mask": rle,
        "polygon": polygon,
        "polygon_raster_iou": poly_iou,
    }
