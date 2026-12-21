"""Object-lifecycle pixel tracker for CVAT-Harness video annotation.

Tracks an annotated object frame-by-frame until it exits the frame or stays lost
past an explicit occlusion grace window. Never fabricates boxes after termination;
exports lossless CVAT XML 1.1 video tracks and computes honest GT tracking metrics.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TrackFrameState:
    frame_index: int
    box: tuple[int, int, int, int] | None  # x1, y1, x2, y2 (exclusive)
    status: str  # born | active | occluded_predicted | reacquired | terminated
    confidence: float
    ncc_score: float
    occluded: bool
    outside: bool
    decision: str  # accept | review | reject
    provenance: str = "cv2_csrt_ncc"


@dataclass
class ObjectTrackResult:
    track_id: int
    label: str
    birth_frame: int
    death_frame: int
    terminated_reason: str  # end_of_video | exited_frame | lost_appearance | tracker_failed
    states: list[TrackFrameState] = field(default_factory=list)
    lifecycle_events: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "label": self.label,
            "birth_frame": self.birth_frame,
            "death_frame": self.death_frame,
            "total_frames_tracked": sum(1 for s in self.states if not s.outside),
            "review_frames": sum(1 for s in self.states if s.decision == "review" and not s.outside),
            "occluded_frames": sum(1 for s in self.states if s.occluded),
            "terminated_reason": self.terminated_reason,
            "lifecycle_events": self.lifecycle_events,
            "states": [asdict(s) for s in self.states],
        }


def _xyxy_to_xywh(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (int(x1), int(y1), max(1, int(x2 - x1)), max(1, int(y2 - y1)))


def _xywh_to_xyxy(box: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    x, y, w, h = box
    return (int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h)))


def _clip_box(box: tuple[int, int, int, int], w: int, h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (max(0, min(w, x1)), max(0, min(h, y1)), max(0, min(w, x2)), max(0, min(h, y2)))


def _visible_fraction(box: tuple[int, int, int, int], w: int, h: int) -> float:
    x1, y1, x2, y2 = box
    raw_area = max(0, x2 - x1) * max(0, y2 - y1)
    if raw_area <= 0:
        return 0.0
    cx1, cy1, cx2, cy2 = _clip_box(box, w, h)
    vis_area = max(0, cx2 - cx1) * max(0, cy2 - cy1)
    return float(vis_area) / float(raw_area)


def box_iou_xyxy(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    ua = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - inter
    return float(inter) / float(ua) if ua > 0 else 0.0


def _create_cv2_tracker():
    import cv2

    for factory in ("TrackerCSRT_create", "TrackerKCF_create", "TrackerMIL_create"):
        if hasattr(cv2, factory):
            return getattr(cv2, factory)(), factory
        legacy = getattr(cv2, "legacy", None)
        if legacy is not None and hasattr(legacy, factory):
            return getattr(legacy, factory)(), f"legacy.{factory}"
    raise RuntimeError("No OpenCV object tracker available; install opencv-contrib-python-headless.")


def _ncc_similarity(ref_gray: np.ndarray, cand_gray: np.ndarray) -> float:
    import cv2

    if ref_gray.size == 0 or cand_gray.size == 0:
        return 0.0
    rh, rw = max(8, ref_gray.shape[0]), max(8, ref_gray.shape[1])
    r = cv2.resize(ref_gray, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32)
    c = cv2.resize(cand_gray, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32)
    r -= float(r.mean())
    c -= float(c.mean())
    denom = float(np.linalg.norm(r) * np.linalg.norm(c))
    if denom < 1e-6:
        return 0.0
    return float(np.clip(np.sum(r * c) / denom, -1.0, 1.0))


def _estimate_global_shift(prev_gray: np.ndarray, cur_gray: np.ndarray) -> tuple[float, float]:
    """Estimate global camera-pan translation (dx, dy) via Hanning-windowed phase correlation."""
    import cv2

    h, w = prev_gray.shape[:2]
    scale = 256.0 / max(h, w, 1)
    if scale < 1.0:
        sw, sh = max(32, int(w * scale)), max(32, int(h * scale))
        p = cv2.resize(prev_gray, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        c = cv2.resize(cur_gray, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    else:
        scale = 1.0
        p = prev_gray.astype(np.float32)
        c = cur_gray.astype(np.float32)
    win = cv2.createHanningWindow((p.shape[1], p.shape[0]), cv2.CV_32F)
    (shift_x, shift_y), resp = cv2.phaseCorrelate(p, c, win)
    if resp < 0.15 or not np.isfinite(shift_x) or not np.isfinite(shift_y):
        return (0.0, 0.0)
    dx, dy = float(shift_x / scale), float(shift_y / scale)
    if abs(dx) > w * 0.25 or abs(dy) > h * 0.25:
        return (0.0, 0.0)
    return (dx, dy)


def select_cvat_keyframes(
    states: list[TrackFrameState],
    *,
    interp_tol_px: float = 3.0,
    scale_tol: float = 0.20,
) -> set[int]:
    """Select minimal CVAT Video Annotation Guide keyframes from tracked frame states.

    Places keyframes at: birth, occlusion enter/exit, reacquire, scale change (>=20%),
    motion/curvature inflection (linear interpolation error > interp_tol_px), last visible
    frame, and first outside=1 frame.
    """
    if not states:
        return set()
    keys: set[int] = {states[0].frame_index}
    for i, st in enumerate(states):
        if st.status in {"born", "reacquired", "terminated"} or st.outside:
            keys.add(st.frame_index)
        if i > 0:
            prev = states[i - 1]
            if st.occluded != prev.occluded:
                keys.add(prev.frame_index)
                keys.add(st.frame_index)
            if prev.outside and not st.outside:
                keys.add(st.frame_index)
            if not prev.outside and st.outside:
                keys.add(prev.frame_index)
                keys.add(st.frame_index)
    # Run recursive Douglas-Peucker style split on contiguous visible segments.
    visible_segs: list[list[TrackFrameState]] = []
    cur_seg: list[TrackFrameState] = []
    for st in states:
        if not st.outside and st.box is not None:
            cur_seg.append(st)
        elif cur_seg:
            visible_segs.append(cur_seg)
            cur_seg = []
    if cur_seg:
        visible_segs.append(cur_seg)

    for seg in visible_segs:
        if len(seg) <= 2:
            for s in seg:
                keys.add(s.frame_index)
            continue
        keys.add(seg[0].frame_index)
        keys.add(seg[-1].frame_index)
        anchor_idxs = sorted(idx for idx, s in enumerate(seg) if s.frame_index in keys)
        changed = True
        while changed:
            changed = False
            next_anchors = list(anchor_idxs)
            for a_pos in range(len(anchor_idxs) - 1):
                lo, hi = anchor_idxs[a_pos], anchor_idxs[a_pos + 1]
                if hi - lo <= 1:
                    continue
                b0 = seg[lo].box
                b1 = seg[hi].box
                assert b0 is not None and b1 is not None
                f0, f1 = seg[lo].frame_index, seg[hi].frame_index
                span = max(1, f1 - f0)
                worst_err = 0.0
                worst_idx = -1
                for m in range(lo + 1, hi):
                    bm = seg[m].box
                    assert bm is not None
                    t = (seg[m].frame_index - f0) / span
                    pred = [b0[c] + t * (b1[c] - b0[c]) for c in range(4)]
                    pos_err = max(abs(bm[c] - pred[c]) for c in range(4))
                    w0, h0 = max(1.0, b0[2] - b0[0]), max(1.0, b0[3] - b0[1])
                    wm, hm = max(1.0, bm[2] - bm[0]), max(1.0, bm[3] - bm[1])
                    sc_err = max(abs(wm - w0) / w0, abs(hm - h0) / h0)
                    if (pos_err > interp_tol_px or sc_err >= scale_tol) and pos_err > worst_err:
                        worst_err = pos_err
                        worst_idx = m
                if worst_idx != -1:
                    next_anchors.append(worst_idx)
                    keys.add(seg[worst_idx].frame_index)
                    changed = True
            anchor_idxs = sorted(set(next_anchors))
    return keys


def track_object_lifecycle(
    frames_rgb: list[np.ndarray],
    init_box_xyxy: tuple[int, int, int, int],
    *,
    label: str = "object",
    track_id: int = 1,
    start_frame: int = 0,
    min_ncc: float = 0.25,
    review_ncc: float = 0.50,
    max_missing_frames: int = 8,
    min_visible_fraction: float = 0.20,
    reacquire_on_low_ncc: bool = True,
    compensate_camera_motion: bool = False,
) -> ObjectTrackResult:
    """Track one object from ``start_frame`` until frame exit, sustained loss, or video end."""
    import cv2

    if not frames_rgb or start_frame >= len(frames_rgb):
        raise ValueError("frames_rgb must contain start_frame")

    h, w = int(frames_rgb[start_frame].shape[0]), int(frames_rgb[start_frame].shape[1])
    seed_box = _clip_box(init_box_xyxy, w, h)
    if seed_box[2] - seed_box[0] < 4 or seed_box[3] - seed_box[1] < 4:
        raise ValueError(f"Initial box too small after clipping: {seed_box}")

    tracker, tracker_name = _create_cv2_tracker()
    seed_bgr = cv2.cvtColor(frames_rgb[start_frame], cv2.COLOR_RGB2BGR)
    tracker.init(seed_bgr, _xyxy_to_xywh(seed_box))

    seed_gray = cv2.cvtColor(frames_rgb[start_frame], cv2.COLOR_RGB2GRAY)
    template_gray = seed_gray[seed_box[1]:seed_box[3], seed_box[0]:seed_box[2]].copy()
    prev_gray = seed_gray

    states: list[TrackFrameState] = [
        TrackFrameState(
            frame_index=start_frame,
            box=seed_box,
            status="born",
            confidence=1.0,
            ncc_score=1.0,
            occluded=False,
            outside=False,
            decision="accept",
            provenance=tracker_name,
        )
    ]
    events: list[dict[str, Any]] = [{"frame": start_frame, "event": "born", "box": list(seed_box), "tracker": tracker_name}]

    # Simple constant-velocity prediction for occlusion grace frames.
    last_cx = 0.5 * (seed_box[0] + seed_box[2])
    last_cy = 0.5 * (seed_box[1] + seed_box[3])
    last_bw = float(seed_box[2] - seed_box[0])
    last_bh = float(seed_box[3] - seed_box[1])
    vx = 0.0
    vy = 0.0
    missing_streak = 0
    death_frame = start_frame
    terminated_reason = "end_of_video"
    was_occluded = False

    for fi in range(start_frame + 1, len(frames_rgb)):
        rgb = frames_rgb[fi]
        fh, fw = int(rgb.shape[0]), int(rgb.shape[1])
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        cam_dx, cam_dy = _estimate_global_shift(prev_gray, gray) if compensate_camera_motion else (0.0, 0.0)
        prev_gray = gray

        ok, xywh = tracker.update(bgr)
        raw_box = _xywh_to_xyxy(xywh) if ok else None
        vis = _visible_fraction(raw_box, fw, fh) if raw_box is not None else 0.0

        if raw_box is not None and vis < min_visible_fraction:
            terminated_reason = "exited_frame"
            states.append(
                TrackFrameState(fi, None, "terminated", 0.0, 0.0, False, True, "reject", tracker_name)
            )
            events.append({"frame": fi, "event": "terminated", "reason": terminated_reason, "visible_fraction": round(vis, 3)})
            break

        ncc = 0.0
        clipped = None
        if raw_box is not None:
            clipped = _clip_box(raw_box, fw, fh)
            if clipped[2] - clipped[0] >= 3 and clipped[3] - clipped[1] >= 3:
                crop = gray[clipped[1]:clipped[3], clipped[0]:clipped[2]]
                ncc = _ncc_similarity(template_gray, crop)

        if ok and clipped is not None and ncc >= min_ncc:
            cx = 0.5 * (clipped[0] + clipped[2])
            cy = 0.5 * (clipped[1] + clipped[3])
            vx = 0.6 * vx + 0.4 * (cx - last_cx)
            vy = 0.6 * vy + 0.4 * (cy - last_cy)
            last_cx, last_cy = cx, cy
            last_bw = float(clipped[2] - clipped[0])
            last_bh = float(clipped[3] - clipped[1])
            status = "reacquired" if was_occluded else "active"
            if was_occluded:
                events.append({"frame": fi, "event": "reacquired", "ncc": round(ncc, 3), "box": list(clipped)})
            was_occluded = False
            missing_streak = 0
            # Gentle EMA template refresh only when confidence is very strong (prevents drift poisoning).
            if ncc >= 0.78:
                cand_resized = cv2.resize(
                    gray[clipped[1]:clipped[3], clipped[0]:clipped[2]],
                    (template_gray.shape[1], template_gray.shape[0]),
                    interpolation=cv2.INTER_AREA,
                )
                template_gray = np.clip(0.9 * template_gray.astype(np.float32) + 0.1 * cand_resized.astype(np.float32), 0, 255).astype(np.uint8)
            conf = float(np.clip(ncc, 0.0, 1.0))
            decision = "accept" if ncc >= review_ncc else "review"
            states.append(TrackFrameState(fi, clipped, status, round(conf, 3), round(ncc, 3), False, False, decision, tracker_name))
            death_frame = fi
            continue

        # Attempt bounded local template re-detection before marking occluded.
        re_hit = None
        re_score = 0.0
        if reacquire_on_low_ncc and template_gray.shape[0] >= 6 and template_gray.shape[1] >= 6:
            pred_cx = last_cx + vx + cam_dx
            pred_cy = last_cy + vy + cam_dy
            pad = int(max(60, 2.0 * max(last_bw, last_bh)))
            sx1 = max(0, int(pred_cx - pad))
            sy1 = max(0, int(pred_cy - pad))
            sx2 = min(fw, int(pred_cx + pad))
            sy2 = min(fh, int(pred_cy + pad))
            roi = gray[sy1:sy2, sx1:sx2]
            if roi.shape[0] > template_gray.shape[0] and roi.shape[1] > template_gray.shape[1]:
                res = cv2.matchTemplate(roi, template_gray, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if max_val >= max(min_ncc + 0.15, 0.45):
                    rx1 = sx1 + int(max_loc[0])
                    ry1 = sy1 + int(max_loc[1])
                    re_hit = (rx1, ry1, rx1 + template_gray.shape[1], ry1 + template_gray.shape[0])
                    re_score = float(max_val)

        if re_hit is not None:
            tracker, tracker_name = _create_cv2_tracker()
            tracker.init(bgr, _xyxy_to_xywh(re_hit))
            last_cx = 0.5 * (re_hit[0] + re_hit[2])
            last_cy = 0.5 * (re_hit[1] + re_hit[3])
            missing_streak = 0
            was_occluded = False
            events.append({"frame": fi, "event": "reacquired_template", "ncc": round(re_score, 3), "box": list(re_hit)})
            states.append(TrackFrameState(fi, re_hit, "reacquired", round(re_score, 3), round(re_score, 3), False, False, "review", f"{tracker_name}+template"))
            death_frame = fi
            continue

        # Occlusion / loss grace window with camera-motion-aware constant-velocity prediction.
        missing_streak += 1
        was_occluded = True
        if missing_streak > max_missing_frames:
            terminated_reason = "lost_appearance" if ok else "tracker_failed"
            states.append(TrackFrameState(fi, None, "terminated", 0.0, round(ncc, 3), False, True, "reject", tracker_name))
            events.append({"frame": fi, "event": "terminated", "reason": terminated_reason, "last_ncc": round(ncc, 3)})
            break
        pred_cx = last_cx + vx + cam_dx
        pred_cy = last_cy + vy + cam_dy
        last_cx, last_cy = pred_cx, pred_cy
        pred_box = _clip_box(
            (int(pred_cx - last_bw / 2), int(pred_cy - last_bh / 2), int(pred_cx + last_bw / 2), int(pred_cy + last_bh / 2)),
            fw,
            fh,
        )
        events.append({"frame": fi, "event": "occluded_predicted", "streak": missing_streak, "ncc": round(ncc, 3)})
        states.append(TrackFrameState(fi, pred_box, "occluded_predicted", round(max(0.0, ncc), 3), round(ncc, 3), True, False, "review", f"{tracker_name}+cv_predict"))
        death_frame = fi

    return ObjectTrackResult(
        track_id=track_id,
        label=label,
        birth_frame=start_frame,
        death_frame=death_frame,
        terminated_reason=terminated_reason,
        states=states,
        lifecycle_events=events,
    )


def track_thermal_night_target(
    frames_rgb: list[np.ndarray],
    init_box_xyxy: tuple[int, int, int, int],
    *,
    label: str = "drone",
    track_id: int = 1,
    start_frame: int = 0,
    max_missing_frames: int = 12,
    min_visible_fraction: float = 0.20,
    compensate_camera_motion: bool = True,
) -> ObjectTrackResult:
    """Domain-specific pure thermal NIGHT IR tracker (White Top-Hat + NCC + Kalman + CSRT).

    White Top-Hat removes slow-varying sky gradients and lens narcissus rings that cause
    generic daytime CSRT/HOG trackers to drift onto empty night sky. Never invents boxes
    when no compact thermal peak exists inside the absence grace window.
    """
    import cv2

    if not frames_rgb or start_frame >= len(frames_rgb):
        raise ValueError("frames_rgb must contain start_frame")

    h0, w0 = int(frames_rgb[start_frame].shape[0]), int(frames_rgb[start_frame].shape[1])
    seed_box = _clip_box(init_box_xyxy, w0, h0)
    bw0 = max(6, seed_box[2] - seed_box[0])
    bh0 = max(6, seed_box[3] - seed_box[1])
    # Top-Hat structuring element sized slightly larger than the seed drone silhouette.
    ksize = max(21, min(121, int(max(bw0, bh0) * 1.9) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))

    def _tophat_gray(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, kernel)
        return g, th

    seed_gray, seed_th = _tophat_gray(frames_rgb[start_frame])
    seed_patch = seed_th[seed_box[1]:seed_box[3], seed_box[0]:seed_box[2]].copy()
    seed_snr = float(np.max(seed_patch)) if seed_patch.size else 20.0
    seed_std = float(np.std(seed_gray[seed_box[1]:seed_box[3], seed_box[0]:seed_box[2]])) if seed_patch.size else 10.0

    tracker, tracker_name = _create_cv2_tracker()
    tracker.init(cv2.cvtColor(seed_th, cv2.COLOR_GRAY2BGR), _xyxy_to_xywh(seed_box))
    prev_gray = seed_gray

    last_cx = 0.5 * (seed_box[0] + seed_box[2])
    last_cy = 0.5 * (seed_box[1] + seed_box[3])
    cur_bw, cur_bh = float(bw0), float(bh0)
    vx = vy = 0.0
    missing_streak = 0
    was_occluded = False
    death_frame = start_frame
    terminated_reason = "end_of_video"
    prov = f"thermal_tophat+{tracker_name}"

    states: list[TrackFrameState] = [
        TrackFrameState(start_frame, seed_box, "born", 1.0, 1.0, False, False, "accept", prov)
    ]
    events: list[dict[str, Any]] = [{"frame": start_frame, "event": "born", "box": list(seed_box), "kernel": ksize}]

    def _find_tophat_candidate(th: np.ndarray, cx_pred: float, cy_pred: float, radius: int, *, global_search: bool = False) -> tuple[tuple[int, int, int, int], float, float] | None:
        fh, fw = th.shape[:2]
        osd_top = 48 if fh >= 480 else 0
        if global_search:
            sx1, sy1, sx2, sy2 = 0, osd_top, fw, fh  # avoid top thermal OSD telemetry bar
        else:
            sx1 = max(0, int(cx_pred - radius))
            sy1 = max(osd_top, int(cy_pred - radius))
            sx2 = min(fw, int(cx_pred + radius))
            sy2 = min(fh, int(cy_pred + radius))
        roi = th[sy1:sy2, sx1:sx2]
        if roi.shape[0] < 8 or roi.shape[1] < 8:
            return None
        bg_med = float(np.median(roi))
        bg_mad = float(np.median(np.abs(roi.astype(np.float32) - bg_med))) + 1.0
        peak_thr = max(14.0, bg_med + 4.5 * 1.4826 * bg_mad, 0.28 * seed_snr)
        bin_m = (roi >= peak_thr).astype(np.uint8) * 255
        bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        num, _lbl, stats, _cen = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
        if num <= 1:
            return None
        best = None
        best_score = -1e9
        max_area = max(400.0, cur_bw * cur_bh * 3.8)
        min_area = max(9.0, cur_bw * cur_bh * 0.08)
        for i in range(1, num):
            x, y, bw, bh, area = stats[i]
            if area < min_area or area > max_area:
                continue
            bx1, by1, bx2, by2 = sx1 + int(x), sy1 + int(y), sx1 + int(x + bw), sy1 + int(y + bh)
            bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
            # Aspect & size sanity against target silhouette
            if bw > cur_bw * 3.0 or bh > cur_bh * 3.0:
                continue
            patch = th[by1:by2, bx1:bx2]
            peak_val = float(np.max(patch)) if patch.size else 0.0
            ncc_th = _ncc_similarity(seed_patch, patch)
            dist_pen = float(np.hypot(bcx - cx_pred, bcy - cy_pred)) / max(radius, 40.0)
            size_pen = abs(np.log((max(1.0, bw) * max(1.0, bh)) / max(1.0, cur_bw * cur_bh)))
            score = (peak_val / max(seed_snr, 1.0)) * 0.9 + max(0.0, ncc_th) * 0.8 - 0.55 * dist_pen - 0.35 * size_pen
            if score > best_score and ncc_th >= 0.15:
                best_score = score
                # Pad tight blob slightly (15%) to include cool rotor arms/edges cleanly.
                pad_x = max(2, int(round(max(cur_bw, bw) * 0.15)))
                pad_y = max(2, int(round(max(cur_bh, bh) * 0.15)))
                best = (_clip_box((bx1 - pad_x, by1 - pad_y, bx2 + pad_x, by2 + pad_y), fw, fh), max(0.0, ncc_th), peak_val / max(seed_snr, 1.0))
        return best

    for fi in range(start_frame + 1, len(frames_rgb)):
        rgb = frames_rgb[fi]
        fh, fw = int(rgb.shape[0]), int(rgb.shape[1])
        gray, th = _tophat_gray(rgb)
        cam_dx, cam_dy = _estimate_global_shift(prev_gray, gray) if compensate_camera_motion else (0.0, 0.0)
        prev_gray = gray

        pred_cx = last_cx + vx + cam_dx
        pred_cy = last_cy + vy + cam_dy

        # 1. Try local White Top-Hat compact target detector first (immune to narcissus ring / flat sky).
        search_r = int(max(55, 2.5 * max(cur_bw, cur_bh) + missing_streak * 18))
        cand = _find_tophat_candidate(th, pred_cx, pred_cy, search_r, global_search=False)
        chosen: tuple[int, int, int, int] | None = None
        ncc_val = 0.0
        conf = 0.0
        mode_tag = "active"
        used_global = False

        if cand is not None:
            chosen, ncc_val, snr_ratio = cand
            conf = float(np.clip(0.55 * ncc_val + 0.45 * min(1.0, snr_ratio), 0.0, 1.0))
            if missing_streak > 0 or was_occluded:
                mode_tag = "reacquired"
        else:
            # 2. Try CSRT on Top-Hat channel ONLY if patch actually retains thermal contrast.
            ok, xywh = tracker.update(cv2.cvtColor(th, cv2.COLOR_GRAY2BGR))
            if ok:
                rb = _clip_box(_xywh_to_xyxy(xywh), fw, fh)
                if _visible_fraction(_xywh_to_xyxy(xywh), fw, fh) >= min_visible_fraction and rb[2] - rb[0] >= 4 and rb[3] - rb[1] >= 4:
                    p_th = th[rb[1]:rb[3], rb[0]:rb[2]]
                    p_g = gray[rb[1]:rb[3], rb[0]:rb[2]]
                    ncc_th = _ncc_similarity(seed_patch, p_th)
                    if float(np.std(p_g)) >= max(3.5, 0.25 * seed_std) and ncc_th >= 0.42:
                        chosen = rb
                        ncc_val = float(ncc_th)
                        conf = float(np.clip(ncc_th, 0.0, 1.0))
                        mode_tag = "reacquired" if was_occluded else "active"

        if chosen is None and missing_streak >= 2:
            # 3. Global re-entry search for same track_id (handles large gimbal jump / post-occlusion re-entry).
            g_cand = _find_tophat_candidate(th, pred_cx, pred_cy, max(fw, fh), global_search=True)
            if g_cand is not None and g_cand[1] >= 0.50 and g_cand[2] >= 0.45:
                chosen, ncc_val, snr_ratio = g_cand
                conf = float(np.clip(0.6 * ncc_val + 0.4 * min(1.0, snr_ratio), 0.0, 1.0))
                mode_tag = "reacquired"
                used_global = True

        if chosen is not None:
            cx = 0.5 * (chosen[0] + chosen[2])
            cy = 0.5 * (chosen[1] + chosen[3])
            if used_global:
                vx = vy = 0.0
            else:
                vx = 0.55 * vx + 0.45 * (cx - last_cx)
                vy = 0.55 * vy + 0.45 * (cy - last_cy)
            last_cx, last_cy = cx, cy
            cur_bw = 0.8 * cur_bw + 0.2 * float(chosen[2] - chosen[0])
            cur_bh = 0.8 * cur_bh + 0.2 * float(chosen[3] - chosen[1])
            # Re-sync CSRT onto Top-Hat only when lock is strong.
            if conf >= 0.65:
                tracker, _ = _create_cv2_tracker()
                tracker.init(cv2.cvtColor(th, cv2.COLOR_GRAY2BGR), _xyxy_to_xywh(chosen))
            if mode_tag == "reacquired":
                events.append({"frame": fi, "event": "reacquired_global" if used_global else "reacquired", "ncc": round(ncc_val, 3), "box": list(chosen)})
            was_occluded = False
            missing_streak = 0
            tiny = (chosen[2] - chosen[0]) < 16 or (chosen[3] - chosen[1]) < 16
            decision = "accept" if (conf >= 0.55 and not tiny and not used_global) else "review"
            states.append(TrackFrameState(fi, chosen, mode_tag, round(conf, 3), round(ncc_val, 3), False, False, decision, prov))
            death_frame = fi
            continue

        # Target absent/occluded — CVAT Video Annotation Guide: mark occluded=1 during brief loss,
        # never fabricate boxes past max_missing_frames (emit outside=1).
        missing_streak += 1
        was_occluded = True
        if missing_streak > max_missing_frames:
            terminated_reason = "lost_appearance"
            states.append(TrackFrameState(fi, None, "terminated", 0.0, 0.0, False, True, "reject", prov))
            events.append({"frame": fi, "event": "terminated", "reason": terminated_reason})
            # Continue scanning remaining frames so same track_id can resume cleanly on re-entry!
            if fi < len(frames_rgb) - 1:
                re = _find_tophat_candidate(th, fw * 0.5, fh * 0.5, max(fw, fh), global_search=True)
                if re is not None and re[1] >= 0.62 and re[2] >= 0.55:
                    rx, ry = 0.5 * (re[0][0] + re[0][2]), 0.5 * (re[0][1] + re[0][3])
                    last_cx, last_cy = rx, ry
                    vx = vy = 0.0
                    missing_streak = 0
                    was_occluded = False
                    terminated_reason = "end_of_video"
                    states[-1] = TrackFrameState(fi, re[0], "reacquired", round(re[1], 3), round(re[1], 3), False, False, "review", prov)
                    events.append({"frame": fi, "event": "reacquired_after_outside", "ncc": round(re[1], 3), "box": list(re[0])})
                    death_frame = fi
                    continue
            continue
        last_cx, last_cy = pred_cx, pred_cy
        pbox = _clip_box(
            (int(pred_cx - cur_bw / 2), int(pred_cy - cur_bh / 2), int(pred_cx + cur_bw / 2), int(pred_cy + cur_bh / 2)),
            fw,
            fh,
        )
        events.append({"frame": fi, "event": "occluded_predicted", "streak": missing_streak})
        states.append(TrackFrameState(fi, pbox, "occluded_predicted", 0.0, 0.0, True, False, "review", f"{prov}+predict"))
        death_frame = fi

    return ObjectTrackResult(
        track_id=track_id,
        label=label,
        birth_frame=start_frame,
        death_frame=death_frame,
        terminated_reason=terminated_reason,
        states=states,
        lifecycle_events=events,
    )


def export_tracks_cvat_xml(
    tracks: list[ObjectTrackResult],
    out_path: str | Path,
    *,
    task_name: str,
    width: int,
    height: int,
    total_frames: int,
    sparse_keyframes: bool = False,
    omit_interpolated: bool = False,
    interp_tol_px: float = 3.0,
) -> Path:
    """Export tracked object lifecycles as lossless CVAT XML 1.1 video track annotations.

    When ``sparse_keyframes=True``, applies the CVAT Video Annotation Guide rule of placing
    ``keyframe="1"`` only at birth, motion/scale inflections, occlusion enter/exit, last
    visible frame, and first ``outside="1"`` frame.
    """
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "name").text = task_name
    ET.SubElement(task, "size").text = str(total_frames)
    ET.SubElement(task, "mode").text = "interpolation"
    orig = ET.SubElement(task, "original_size")
    ET.SubElement(orig, "width").text = str(width)
    ET.SubElement(orig, "height").text = str(height)
    labels_el = ET.SubElement(task, "labels")
    for lbl in sorted({t.label for t in tracks}):
        le = ET.SubElement(labels_el, "label")
        ET.SubElement(le, "name").text = lbl

    for tr in tracks:
        t_el = ET.SubElement(root, "track", id=str(tr.track_id), label=tr.label, source="auto")
        key_frames = select_cvat_keyframes(tr.states, interp_tol_px=interp_tol_px) if sparse_keyframes else None
        for st in tr.states:
            if st.box is None and not st.outside:
                continue
            is_kf = True if key_frames is None else (st.frame_index in key_frames)
            if omit_interpolated and not is_kf:
                continue
            bx = st.box if st.box is not None else (0, 0, 1, 1)
            b_el = ET.SubElement(
                t_el,
                "box",
                frame=str(st.frame_index),
                outside="1" if st.outside else "0",
                occluded="1" if st.occluded else "0",
                keyframe="1" if is_kf else "0",
                xtl=f"{float(bx[0]):.2f}",
                ytl=f"{float(bx[1]):.2f}",
                xbr=f"{float(bx[2]):.2f}",
                ybr=f"{float(bx[3]):.2f}",
                z_order="0",
            )
            ET.SubElement(b_el, "attribute", name="status").text = st.status
            ET.SubElement(b_el, "attribute", name="decision").text = st.decision
            ET.SubElement(b_el, "attribute", name="confidence").text = f"{st.confidence:.3f}"

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(dest, encoding="utf-8", xml_declaration=True)
    return dest


def evaluate_track_against_gt(
    track: ObjectTrackResult,
    gt_boxes_xyxy: dict[int, tuple[int, int, int, int] | None],
    *,
    iou_thr: float = 0.5,
) -> dict[str, Any]:
    """Score one predicted lifecycle track against per-frame GT boxes (None = absent)."""
    pred_map = {s.frame_index: (None if s.outside else s.box) for s in track.states}
    ious: list[float] = []
    center_errs: list[float] = []
    tp = fp = fn = tn = 0
    for fi in sorted(set(gt_boxes_xyxy) | set(pred_map)):
        gt = gt_boxes_xyxy.get(fi)
        pr = pred_map.get(fi)
        if gt is None and pr is None:
            tn += 1
        elif gt is None and pr is not None:
            fp += 1
        elif gt is not None and pr is None:
            fn += 1
        else:
            iou = box_iou_xyxy(pr, gt)
            ious.append(iou)
            pcx, pcy = 0.5 * (pr[0] + pr[2]), 0.5 * (pr[1] + pr[3])
            gcx, gcy = 0.5 * (gt[0] + gt[2]), 0.5 * (gt[1] + gt[3])
            center_errs.append(float(np.hypot(pcx - gcx, pcy - gcy)))
            if iou >= iou_thr:
                tp += 1
            else:
                fp += 1
                fn += 1
    div = lambda a, b: round(a / b, 4) if b else 0.0
    present_frames = [fi for fi, b in gt_boxes_xyxy.items() if b is not None]
    gt_last = max(present_frames) if present_frames else -1
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision_at_0_5": div(tp, tp + fp),
        "recall_at_0_5": div(tp, tp + fn),
        "mean_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "mean_center_err_px": round(float(np.mean(center_errs)), 2) if center_errs else 0.0,
        "gt_last_present_frame": gt_last,
        "pred_death_frame": track.death_frame,
        "survival_gap_frames": (track.death_frame - gt_last) if gt_last >= 0 else 0,
        "terminated_reason": track.terminated_reason,
    }
