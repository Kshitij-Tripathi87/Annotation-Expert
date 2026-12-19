"""Pure-NumPy/SciPy template tracker, occlusion handling, and continuous metrics.

Avoids mandatory OpenCV dependencies while preserving exact zero-mean normalized
cross-correlation (NCC), missing/obscured object flagging, and re-acquisition.
"""
from __future__ import annotations

from io import BytesIO
from statistics import median

import numpy as np
from PIL import Image
from scipy.signal import fftconvolve


def decode_grayscale(raw: bytes, width: int | None = None, height: int | None = None) -> np.ndarray:
    with Image.open(BytesIO(raw), formats=["JPEG", "PNG"]) as image:
        if width is not None and height is not None and image.size != (width, height):
            raise ValueError(f"Unexpected dimensions {image.size}; expected {(width, height)}")
        gray = image.convert("L")
        arr = np.asarray(gray, dtype=np.float32)
    return arr


def box_iou(a: list[int] | tuple[int, ...] | None, b: list[int] | tuple[int, ...] | None) -> float:
    if a is None or b is None:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def match_template_ncc(search: np.ndarray, template: np.ndarray) -> tuple[float, int, int]:
    """Zero-mean normalized cross-correlation (equivalent to cv2.TM_CCOEFF_NORMED)."""
    s = np.asarray(search, dtype=np.float64)
    t = np.asarray(template, dtype=np.float64)
    th, tw = t.shape
    sh, sw = s.shape
    if th == 0 or tw == 0 or sh < th or sw < tw:
        return 0.0, 0, 0

    t_centered = t - t.mean()
    t_norm = float(np.sqrt(np.sum(t_centered * t_centered)))
    if t_norm < 1e-6:
        return 0.0, 0, 0

    # Sum over th x tw patches using integral images (O(sh * sw) independent of template size).
    s_pad = np.pad(s, ((1, 0), (1, 0)), mode="constant")
    s2_pad = np.pad(s * s, ((1, 0), (1, 0)), mode="constant")
    ii = s_pad.cumsum(axis=0).cumsum(axis=1)
    ii2 = s2_pad.cumsum(axis=0).cumsum(axis=1)

    win_sum = ii[th:, tw:] - ii[:-th, tw:] - ii[th:, :-tw] + ii[:-th, :-tw]
    win_sq = ii2[th:, tw:] - ii2[:-th, tw:] - ii2[th:, :-tw] + ii2[:-th, :-tw]
    area = float(th * tw)
    win_var = np.maximum(win_sq - (win_sum * win_sum) / area, 0.0)
    win_norm = np.sqrt(win_var)

    # Zero-mean template implies sum(patch_centered * t_centered) == sum(patch * t_centered).
    num = fftconvolve(s, t_centered[::-1, ::-1], mode="valid")
    denom = win_norm * t_norm
    corr = np.where(denom > 1e-6, num / np.where(denom > 1e-6, denom, 1.0), 0.0)

    flat_idx = int(np.argmax(corr))
    dy, dx = np.unravel_index(flat_idx, corr.shape)
    return float(corr[dy, dx]), int(dx), int(dy)


class TemplateTracker:
    """Stateful box tracker with explicit missing/obscured detection and re-acquisition."""

    def __init__(
        self,
        template: np.ndarray,
        seed_box: list[int],
        *,
        min_score: float = 0.68,
        reacquire_score: float = 0.72,
        search_margin: int = 16,
        lost_margin: int = 48,
    ):
        self.template = np.asarray(template, dtype=np.float32)
        self.box_w = int(seed_box[2] - seed_box[0])
        self.box_h = int(seed_box[3] - seed_box[1])
        self.min_score = float(min_score)
        self.reacquire_score = float(reacquire_score)
        self.search_margin = int(search_margin)
        self.lost_margin = int(lost_margin)

    def track_step(
        self,
        frame: np.ndarray,
        last_box: list[int] | None,
        was_lost: bool = False,
        last_known_box: list[int] | None = None,
    ) -> dict:
        h, w = frame.shape[:2]
        anchor = last_box if last_box is not None else last_known_box
        if anchor is None:
            return {"box": None, "score": 0.0, "state": "review_required", "occluded": True, "recovered": False}

        margin = self.lost_margin if was_lost else self.search_margin
        lx = max(0, int(anchor[0]) - margin)
        ly = max(0, int(anchor[1]) - margin)
        rx = min(w, int(anchor[2]) + margin)
        by = min(h, int(anchor[3]) + margin)
        roi = frame[ly:by, lx:rx]
        score, dx, dy = match_template_ncc(roi, self.template)

        # If local re-acquisition misses while lost, expand once to full frame.
        if was_lost and score < self.reacquire_score and (lx > 0 or ly > 0 or rx < w or by < h):
            score, dx, dy = match_template_ncc(frame, self.template)
            lx, ly = 0, 0

        threshold = self.reacquire_score if was_lost else self.min_score
        if score >= threshold:
            box = [lx + dx, ly + dy, lx + dx + self.box_w, ly + dy + self.box_h]
            state = "recovered" if was_lost else "suggestion"
            return {
                "box": box,
                "score": round(score, 6),
                "state": state,
                "occluded": False,
                "recovered": bool(was_lost),
            }
        return {
            "box": None,
            "score": round(score, 6),
            "state": "review_required",
            "occluded": True,
            "recovered": False,
        }


def compute_tracking_metrics(
    proposals: list[dict],
    reference: dict[int, list[int] | None],
) -> dict:
    """Compute continuous tracking quality metrics against independent reference annotations."""
    ious: list[float] = []
    tp = fp = fn = tn = 0
    longest_lost = 0
    current_lost = 0
    occlusion_flagged = 0
    recovery_events = 0
    prev_occluded = False

    by_frame = {int(p["frame"]): p for p in proposals}
    for frame_idx in sorted(reference):
        truth = reference[frame_idx]
        prop = by_frame.get(frame_idx)
        pred = prop.get("box") if prop else None
        is_occluded = pred is None

        if is_occluded:
            occlusion_flagged += 1
            current_lost += 1
            longest_lost = max(longest_lost, current_lost)
        else:
            if prev_occluded:
                recovery_events += 1
            current_lost = 0
        prev_occluded = is_occluded

        if truth is None and pred is None:
            tn += 1
        elif truth is None and pred is not None:
            fp += 1
            ious.append(0.0)
        elif truth is not None and pred is None:
            fn += 1
            ious.append(0.0)
        else:
            score = box_iou(pred, truth)
            ious.append(score)
            if score >= 0.5:
                tp += 1
            else:
                fp += 1
                fn += 1

    ref_present = sum(1 for v in reference.values() if v is not None)
    ref_absent = sum(1 for v in reference.values() if v is None)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "scored_frames": len(reference),
        "reference_present_frames": ref_present,
        "reference_absent_frames": ref_absent,
        "mean_box_iou": round(sum(ious) / len(ious), 6) if ious else 0.0,
        "median_box_iou": round(float(median(ious)), 6) if ious else 0.0,
        "iou_at_50": sum(1 for v in ious if v >= 0.5),
        "iou_at_75": sum(1 for v in ious if v >= 0.75),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "detection_rate": round(tp / ref_present, 6) if ref_present else 0.0,
        "occlusion_frames_flagged": occlusion_flagged,
        "longest_lost_streak": longest_lost,
        "recovery_events": recovery_events,
    }
