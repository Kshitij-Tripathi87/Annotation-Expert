"""Tests for reference-free 3D LiDAR multi-object tracking, same-ID occlusion recovery, and exit stop."""
from __future__ import annotations

import numpy as np

from cvat_harness.datasets.catalog import LicenseTier, get_dataset_spec
from cvat_harness.lidar_tracker import (
    LidarDetection3D,
    score_tracks_against_reference,
    track_lidar_objects,
)


def test_pandaset_registered_as_permissive_commercial():
    spec = get_dataset_spec("pandaset")
    assert spec.license_tier == LicenseTier.PERMISSIVE_COMMERCIAL
    assert "Car" in spec.labels


def test_lidar_tracker_recovers_same_car_id_after_occlusion_and_stops_at_exit():
    # Car moves at +1.2 m/frame along X from frame 0..35, is occluded frames 12..19 (8 frames),
    # reappears frames 20..35, then permanently exits after frame 35.
    dets_by_frame: list[list[LidarDetection3D]] = []
    ref_by_frame: dict[int, dict[str, tuple[float, float, float]]] = {}
    for fi in range(60):
        wx = 10.0 + fi * 1.2
        if fi <= 35:
            ref_by_frame[fi] = {"ref-car-1": (wx, 2.0, -0.8)}
        if fi <= 35 and not (12 <= fi <= 19):
            dets_by_frame.append([
                LidarDetection3D(fi, (wx, 2.0, -0.8), (4.2, 1.9, 1.5), 120)
            ])
        else:
            dets_by_frame.append([])

    tracks = track_lidar_objects(
        dets_by_frame,
        dt=0.1,
        max_occlusion_frames=12,
        exit_on_fov_leave=False,
    )
    assert len(tracks) == 1
    tr = tracks[0]
    assert tr.recovery_count == 1
    assert tr.terminated_reason == "lost_timeout"
    assert tr.death_frame == 35  # stopped cleanly at last real detection

    # Check same ID present before (f10) and after (f22) occlusion.
    obs_map = {o.frame_index: o for o in tr.observations}
    assert obs_map[10].status == "active"
    assert obs_map[15].occluded is True
    assert obs_map[20].status == "reacquired"
    assert obs_map[48].outside is True

    score = score_tracks_against_reference(tracks, ref_by_frame)
    assert score["id_switches"] == 0
    assert score["matched_pairs"][0]["occlusion_recoveries_same_id"] == 1
    # Note: occlusion grace keeps predicted boxes for 12 frames past last det unless FOV exit terminates earlier.
    assert score["matched_pairs"][0]["pred_span"] == [0, 35]
