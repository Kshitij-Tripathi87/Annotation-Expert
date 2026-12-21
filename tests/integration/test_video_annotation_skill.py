"""Tests for CVAT Video Annotation Guide skill, command parser, sparse keyframes, and camera-motion comp."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from cvat_harness.local_core.vision_brain import system_prompt_for_mode
from cvat_harness.tracking import (
    TrackFrameState,
    export_tracks_cvat_xml,
    select_cvat_keyframes,
    track_object_lifecycle,
)
from cvat_harness.video_annotation_skill import (
    load_video_annotation_guide,
    parse_video_annotation_command,
    summarize_guide_for_prompt,
)


def test_video_annotation_guide_loaded_and_injected_into_vlm_prompts():
    g = load_video_annotation_guide()
    assert g["schema_version"] == "cvat-video-guide.v1"
    assert g["workflow"]["default_mode"] == "track"
    assert g["thermal_night_rules"]["low_light_rgb_enhance_default"] is False
    summary = summarize_guide_for_prompt()
    assert "TRACK mode" in summary and "outside=1" in summary and "occluded=1" in summary
    assert "CVAT VIDEO ANNOTATION SKILL" in system_prompt_for_mode("assist_overlay")
    assert "CVAT VIDEO ANNOTATION SKILL" in system_prompt_for_mode("supervised_act")
    assert "CVAT VIDEO ANNOTATION SKILL" not in system_prompt_for_mode("observe_only")


def test_parse_video_annotation_commands_for_voice_and_text():
    p1 = parse_video_annotation_command(
        "Track the drone in this night thermal video from frame 0 until it leaves the scene, mark occlusions, keep the same ID, and export CVAT XML.",
        total_frames=500,
    )
    assert p1.target_class == "drone"
    assert p1.mode == "track"
    assert p1.primitive == "box"
    assert p1.modality == "lwir_thermal_night"
    assert p1.track_until_exit is True
    assert p1.mark_occlusions is True
    assert p1.reacquire_same_id is True
    assert p1.sparse_keyframes is True
    assert p1.compensate_camera_motion is True
    assert p1.export_format == "cvat_xml_1_1"
    assert p1.requires_human_confirmation is True

    p2 = parse_video_annotation_command(
        "Segment the thermal vehicle from frames 10 to 80 using polygons and export COCO",
        total_frames=120,
    )
    assert p2.target_class == "vehicle"
    assert p2.primitive == "polygon"
    assert p2.frame_start == 10 and p2.frame_end == 80
    assert p2.export_format == "coco"


def test_sparse_cvat_keyframes_compress_linear_spans_and_preserve_transitions(tmp_path: Path):
    # Linear motion 0..20, then occlusion 21..22, then sharp turn 23..30, then exit at 31.
    states = []
    for fi in range(21):
        states.append(TrackFrameState(fi, (10 + fi * 2, 20, 30 + fi * 2, 40), "born" if fi == 0 else "active", 0.9, 0.9, False, False, "accept"))
    states.append(TrackFrameState(21, (52, 20, 72, 40), "occluded_predicted", 0.2, 0.2, True, False, "review"))
    states.append(TrackFrameState(22, (54, 20, 74, 40), "occluded_predicted", 0.2, 0.2, True, False, "review"))
    for k, fi in enumerate(range(23, 31)):
        states.append(TrackFrameState(fi, (56 + k * 2, 20 + k * 8, 76 + k * 2, 40 + k * 8), "reacquired" if k == 0 else "active", 0.85, 0.85, False, False, "accept"))
    states.append(TrackFrameState(31, None, "terminated", 0.0, 0.0, False, True, "reject"))

    kfs = select_cvat_keyframes(states, interp_tol_px=3.0, scale_tol=0.20)
    assert 0 in kfs and 20 in kfs and 21 in kfs and 23 in kfs and 30 in kfs and 31 in kfs
    assert len(kfs) < 12  # huge compression vs 32 dense frames

    from cvat_harness.tracking import ObjectTrackResult

    tr = ObjectTrackResult(1, "drone", 0, 30, "exited_frame", states=states)
    xml_path = export_tracks_cvat_xml(
        [tr], tmp_path / "sparse.xml", task_name="night", width=160, height=160, total_frames=32,
        sparse_keyframes=True, omit_interpolated=True,
    )
    root = ET.parse(xml_path).getroot()
    boxes = root.findall("./track/box")
    assert len(boxes) == len(kfs)
    assert boxes[-1].attrib["outside"] == "1"
    assert any(b.attrib["occluded"] == "1" for b in boxes)


def test_camera_motion_compensation_runs_on_panning_thermal_synthetic_sequence():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(1)
    # Textured background that pans horizontally by -3 px/frame while a bright target stays on it.
    bg = rng.integers(30, 75, size=(180, 360, 3), dtype=np.uint8)
    frames = []
    for fi in range(20):
        ox = fi * 3
        f = bg[:, ox:ox + 220].copy()
        tx = 120 - ox
        f[70:94, tx:tx + 24] = 240
        frames.append(f)
    tr = track_object_lifecycle(
        frames, (120, 70, 144, 94), label="drone", compensate_camera_motion=True, max_missing_frames=6,
    )
    assert tr.death_frame >= 15
    assert tr.states[-1].box is not None


def test_thermal_night_tophat_tracker_ignores_vignette_ring_and_tracks_hot_target():
    pytest.importorskip("cv2")
    from cvat_harness.tracking import track_thermal_night_target

    # Build synthetic night thermal frames with a strong lens narcissus ring + moving bright hot drone.
    yy, xx = np.mgrid[0:240, 0:320]
    ring = (45.0 * np.exp(-((np.hypot(xx - 160, yy - 120) - 42.0) ** 2) / 140.0)).astype(np.float32)
    base_bg = np.clip(35.0 + ring, 0, 255).astype(np.uint8)
    frames = []
    for fi in range(24):
        g = base_bg.copy()
        if fi not in (10, 11):  # 2-frame brief occlusion!
            tx = 90 + fi * 6
            ty = 110 + (fi % 3)
            g[ty:ty + 18, tx:tx + 24] = 170
            g[ty + 4:ty + 14, tx + 6:tx + 18] = 250  # hot core + cooler rotor arms (realistic IR signature)
        frames.append(np.stack([g, g, g], axis=-1))

    tr = track_thermal_night_target(frames, (90, 110, 114, 128), label="drone", max_missing_frames=5)
    assert tr.death_frame == 23
    # Verify final box sits on the hot drone (x ~ 228..252), not on the static center ring (x ~ 160).
    last_box = tr.states[-1].box
    assert last_box is not None
    assert last_box[0] >= 210
