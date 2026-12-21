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
            pred_cx = last_cx + vx
            pred_cy = last_cy + vy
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

        # Occlusion / loss grace window with constant-velocity box (marked occluded=True, decision=review).
        missing_streak += 1
        was_occluded = True
        if missing_streak > max_missing_frames:
            terminated_reason = "lost_appearance" if ok else "tracker_failed"
            states.append(TrackFrameState(fi, None, "terminated", 0.0, round(ncc, 3), False, True, "reject", tracker_name))
            events.append({"frame": fi, "event": "terminated", "reason": terminated_reason, "last_ncc": round(ncc, 3)})
            break
        pred_cx = last_cx + vx
        pred_cy = last_cy + vy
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


def export_tracks_cvat_xml(
    tracks: list[ObjectTrackResult],
    out_path: str | Path,
    *,
    task_name: str,
    width: int,
    height: int,
    total_frames: int,
) -> Path:
    """Export tracked object lifecycles as lossless CVAT XML 1.1 video track annotations."""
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
        for st in tr.states:
            if st.box is None and not st.outside:
                continue
            bx = st.box if st.box is not None else (0, 0, 1, 1)
            b_el = ET.SubElement(
                t_el,
                "box",
                frame=str(st.frame_index),
                outside="1" if st.outside else "0",
                occluded="1" if st.occluded else "0",
                keyframe="1",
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
