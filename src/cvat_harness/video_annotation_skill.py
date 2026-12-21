"""Executable CVAT Video Annotation Guide skill + written/voice command parser.

Grounds agents in CVAT's official video annotation methodology
(https://www.cvat.ai/resources/blog/video-annotation-guide):
- Track mode with persistent unique IDs (not frame-by-frame static shapes)
- Sparse keyframes at birth, motion/scale inflections, occlusion enter/exit, and first outside=1
- Same track_id on re-entry; occluded=1 vs outside=1 separation; zero fabricated post-exit boxes
- Pure thermal night IR discipline (no blind RGB low-light boost, bloom-aware tight boxes, camera-pan comp)
- Translates natural written or voice transcripts into reviewable VideoAnnotationPlan objects.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

GUIDE_YAML_PATH = Path(__file__).parent / "defaults" / "cvat_video_annotation_guide.yaml"

_RANGE_RE = re.compile(r"(?:frames?|from)\s*(\d+)\s*(?:to|through|-|–)\s*(\d+)", re.IGNORECASE)
_START_RE = re.compile(r"(?:from|starting(?:\s+at)?)\s+frame\s*(\d+)", re.IGNORECASE)
_END_RE = re.compile(r"(?:until|to|ending(?:\s+at)?)\s+frame\s*(\d+)", re.IGNORECASE)

_KNOWN_CLASSES = (
    ("drone", ("drone", "uav", "quadcopter", "aircraft", "multirotor", "target")),
    ("vehicle", ("vehicle", "car", "truck", "tank", "apc", "van", "bus")),
    ("person", ("person", "pedestrian", "soldier", "human", "people", "walker")),
    ("bicycle", ("bicycle", "bike", "cyclist")),
    ("vessel", ("vessel", "ship", "boat")),
)


@dataclass(frozen=True)
class VideoAnnotationPlan:
    raw_command: str
    target_class: str
    primitive: str  # box | polygon | polyline | ellipse | skeleton | cuboid
    mode: str  # track | shape
    modality: str  # lwir_thermal_night | lwir_thermal | rgb | lidar_3d
    frame_start: int
    frame_end: int | None  # None = until end of clip / disappearance
    track_until_exit: bool
    mark_occlusions: bool
    reacquire_same_id: bool
    sparse_keyframes: bool
    compensate_camera_motion: bool
    max_missing_frames: int
    export_format: str  # cvat_xml_1_1 | coco | datumaro
    requires_human_confirmation: bool = True
    guide_rules_applied: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_video_annotation_guide() -> dict[str, Any]:
    return yaml.safe_load(GUIDE_YAML_PATH.read_text(encoding="utf-8")) or {}


def summarize_guide_for_prompt() -> str:
    """Compact system-prompt grounding block derived from the bundled CVAT Video Guide YAML."""
    g = load_video_annotation_guide()
    rules = g.get("thermal_night_rules", {})
    return (
        "CVAT VIDEO ANNOTATION SKILL (follow strictly):\n"
        "- Use TRACK mode (persistent unique track_id), never disconnected frame-by-frame shapes.\n"
        "- Place sparse KEYFRAMES at: birth frame, direction/speed changes, >=20% scale change, "
        "occlusion enter/exit, last visible frame, and first absent frame with outside=1.\n"
        "- Linearly interpolate between keyframes and flag drift/blur/tiny (<"
        f"{rules.get('flag_tiny_target_below_px', 16)} px) frames as review.\n"
        "- Use occluded=1 while a target still exists behind an obstacle; use outside=1 once it exits FOV "
        "and NEVER invent boxes after exit. Resume the SAME track_id upon re-entry.\n"
        "- Thermal night IR: keep low-light RGB enhancement OFF by default, fit tight boxes excluding bloom halos, "
        "and apply camera-motion compensation on panning UAV footage.\n"
        "- Break long videos into <60 s chunks and pause for human review/confirmation before CVAT writes.\n"
    )


def parse_video_annotation_command(
    command: str,
    *,
    total_frames: int | None = None,
    default_modality: str = "lwir_thermal_night",
    default_class: str = "drone",
) -> VideoAnnotationPlan:
    """Parse a natural written or voice command into a structured CVAT video-annotation plan."""
    text = (command or "").strip()
    low = text.lower()

    # Target class
    target_class = default_class
    for canonical, aliases in _KNOWN_CLASSES:
        if any(re.search(rf"\b{re.escape(a)}s?\b", low) for a in aliases):
            target_class = canonical
            break

    # Primitive selection
    if any(k in low for k in ("polygon", "mask", "segment", "outline")):
        primitive = "polygon"
    elif any(k in low for k in ("cuboid", "3d", "lidar", "point cloud")):
        primitive = "cuboid"
    elif any(k in low for k in ("polyline", "line", "lane", "path", "trajectory")):
        primitive = "polyline"
    elif any(k in low for k in ("skeleton", "keypoint", "pose")):
        primitive = "skeleton"
    elif "ellipse" in low:
        primitive = "ellipse"
    else:
        primitive = "box"

    # Mode: static single-frame vs track across video
    mode = "shape" if any(k in low for k in ("only this frame", "single frame", "this frame only", "static shape")) else "track"

    # Modality
    if any(k in low for k in ("lidar", "point cloud", "pcd", "3d")):
        modality = "lidar_3d"
    elif any(k in low for k in ("night", "dark")) and any(k in low for k in ("thermal", "ir", "infrared", "lwir")):
        modality = "lwir_thermal_night"
    elif any(k in low for k in ("thermal", "ir", "infrared", "lwir")):
        modality = "lwir_thermal"
    elif "rgb" in low or "visible" in low:
        modality = "rgb"
    else:
        modality = default_modality

    # Frame bounds
    frame_start = 0
    frame_end: int | None = None
    m_range = _RANGE_RE.search(text)
    if m_range:
        frame_start = int(m_range.group(1))
        frame_end = int(m_range.group(2))
    else:
        m_s = _START_RE.search(text)
        if m_s:
            frame_start = int(m_s.group(1))
        m_e = _END_RE.search(text)
        if m_e:
            frame_end = int(m_e.group(1))
    if total_frames is not None and total_frames > 0:
        frame_start = max(0, min(total_frames - 1, frame_start))
        if frame_end is not None:
            frame_end = max(frame_start, min(total_frames - 1, frame_end))

    # Track lifecycle semantics from CVAT Video Annotation Guide
    track_until_exit = mode == "track" and (
        frame_end is None
        or any(k in low for k in ("until", "leaves", "exits", "disappear", "existence", "whole", "entire", "remaining", "till"))
    )
    mark_occlusions = "ignore occlusion" not in low
    reacquire_same_id = "new id" not in low and "split id" not in low
    sparse_keyframes = "every frame keyframe" not in low
    compensate_cam = modality in {"lwir_thermal_night", "lwir_thermal"} or any(k in low for k in ("pan", "stabilize", "moving camera", "uav", "drone"))
    export_format = "coco" if "coco" in low else ("datumaro" if "datumaro" in low else "cvat_xml_1_1")
    max_missing = 18 if "long occlusion" in low else (12 if modality == "lwir_thermal_night" else 8)

    applied = [
        "track_mode_persistent_id" if mode == "track" else "single_frame_shape_mode",
        "sparse_keyframes_with_linear_interpolation" if sparse_keyframes else "dense_keyframes",
        "occluded_flag_preserves_track_id" if mark_occlusions else "no_occlusion_flag",
        "same_id_on_reentry" if reacquire_same_id else "split_id_on_reentry",
        "outside_1_on_first_absent_frame",
        "human_confirmation_before_write",
    ]
    if modality.startswith("lwir_thermal"):
        applied.extend(["no_rgb_low_light_boost", "camera_pan_compensation", "tight_box_exclude_bloom"])

    return VideoAnnotationPlan(
        raw_command=text,
        target_class=target_class,
        primitive=primitive,
        mode=mode,
        modality=modality,
        frame_start=frame_start,
        frame_end=frame_end,
        track_until_exit=track_until_exit,
        mark_occlusions=mark_occlusions,
        reacquire_same_id=reacquire_same_id,
        sparse_keyframes=sparse_keyframes,
        compensate_camera_motion=compensate_cam,
        max_missing_frames=max_missing,
        export_format=export_format,
        requires_human_confirmation=True,
        guide_rules_applied=applied,
    )
