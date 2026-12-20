"""Deterministic on-screen thermal/salient region proposer for local visual preview.

Uses SciPy morphology + lossless RLE/polygon conversion from ``geometry.py`` — zero
external weights, zero cloud egress, zero fabricated class names. Outputs are strictly
labeled ``provenance="deterministic_salience"`` and ``decision="review"`` so users never
confuse heuristic regions with a trained detector or SAM 3.1.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage as ndi

from ..datasets.validators import inspect_and_normalize_thermal
from ..geometry import mask_geometry


def propose_salient_regions(
    rgb: np.ndarray,
    *,
    roi_box: tuple[int, int, int, int] | None = None,
    min_area: int = 120,
    max_area_frac: float = 0.40,
    max_regions: int = 12,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return review-only candidate regions (RLE mask + optional hole-free polygon + box)."""
    info = inspect_and_normalize_thermal(rgb)
    h, w = info.normalized_u8.shape[:2]
    gray = info.normalized_u8.astype(np.float32).mean(axis=2)

    if roi_box is not None:
        rx1 = max(0, min(w, int(roi_box[0])))
        ry1 = max(0, min(h, int(roi_box[1])))
        rx2 = max(rx1 + 1, min(w, int(roi_box[2])))
        ry2 = max(ry1 + 1, min(h, int(roi_box[3])))
    else:
        rx1, ry1, rx2, ry2 = 0, 0, w, h

    patch = gray[ry1:ry2, rx1:rx2]
    ph, pw = patch.shape
    patch_area = max(1, ph * pw)
    mean_v = float(patch.mean())
    std_v = float(patch.std())
    if std_v < 2.0:
        return [], {
            "modality": "thermal_ir" if info.is_thermal_like else "rgb",
            "bit_depth": info.bit_depth,
            "count": 0,
            "provenance": "deterministic_salience",
        }

    # Thermal frames: high-intensity hot signatures; RGB frames: salient deviation from background mean.
    if info.is_thermal_like:
        binary = patch >= (mean_v + 1.5 * std_v)
    else:
        binary = np.abs(patch - mean_v) >= (1.8 * std_v)

    binary = ndi.binary_opening(binary, iterations=1)
    binary = ndi.binary_closing(binary, iterations=2)
    labeled, n_found = ndi.label(binary)
    if n_found == 0:
        return [], {
            "modality": "thermal_ir" if info.is_thermal_like else "rgb",
            "bit_depth": info.bit_depth,
            "count": 0,
            "provenance": "deterministic_salience",
        }

    sizes = ndi.sum(binary, labeled, index=np.arange(1, n_found + 1))
    order = np.argsort(sizes)[::-1]
    proposals: list[dict[str, Any]] = []
    max_area = int(patch_area * max_area_frac)

    for idx in order:
        area = int(sizes[idx])
        if area < min_area or area > max_area:
            continue
        comp_local = labeled == (idx + 1)
        full_mask = np.zeros((h, w), dtype=bool)
        full_mask[ry1:ry2, rx1:rx2] = comp_local
        geom = mask_geometry(full_mask)
        x1, y1, x2, y2 = geom["bbox_xyxy"]
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        # Skip extreme thin UI chrome strips spanning most of the screen.
        if (bw > 0.85 * pw and bh < 0.08 * ph) or (bh > 0.85 * ph and bw < 0.08 * pw):
            continue
        contrast = float(np.abs(patch[comp_local] - mean_v).mean() / max(std_v, 1e-6))
        conf = round(max(0.35, min(0.89, 0.45 + 0.12 * contrast)), 2)
        proposals.append(
            {
                "label": "target" if info.is_thermal_like else "region",
                "box": geom["bbox_xyxy"],
                "mask": geom["mask"],
                "polygon": geom["polygon"],
                "decision": "review",
                "track": f"r{len(proposals) + 1:03d}",
                "confidence": conf,
                "provenance": "deterministic_salience",
            }
        )
        if len(proposals) >= max_regions:
            break

    return proposals, {
        "modality": "thermal_ir" if info.is_thermal_like else "rgb",
        "bit_depth": info.bit_depth,
        "count": len(proposals),
        "provenance": "deterministic_salience",
    }
