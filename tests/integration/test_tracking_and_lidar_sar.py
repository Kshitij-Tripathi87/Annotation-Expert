"""Tests for object-lifecycle tracking, CVAT XML 1.1 export, 3D LiDAR .pcd/clustering, SAR CFAR, and catalog."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from cvat_harness.datasets.catalog import DATASET_CATALOG, LicenseTier, get_dataset_spec
from cvat_harness.lidar_sar import (
    analyze_sar_cfar,
    segment_lidar_ground_and_cluster,
    write_cvat_pcd,
)
from cvat_harness.tracking import (
    evaluate_track_against_gt,
    export_tracks_cvat_xml,
    track_object_lifecycle,
)


def test_new_defense_datasets_registered_with_accurate_licenses():
    for dsid in ("dut_anti_uav", "thermal_drone_augmented", "openearthmap_sar", "sarlo_80", "visdrone_mot", "hrsid"):
        spec = get_dataset_spec(dsid)
        assert spec.source_url.startswith("https://")
    assert DATASET_CATALOG["dut_anti_uav"].license_tier == LicenseTier.PERMISSIVE_COMMERCIAL
    assert DATASET_CATALOG["thermal_drone_augmented"].license_tier == LicenseTier.PERMISSIVE_COMMERCIAL
    assert DATASET_CATALOG["openearthmap_sar"].license_tier == LicenseTier.PERMISSIVE_COMMERCIAL
    assert DATASET_CATALOG["sarlo_80"].license_tier == LicenseTier.NON_COMMERCIAL_EVAL
    assert DATASET_CATALOG["visdrone_mot"].license_tier == LicenseTier.NON_COMMERCIAL_EVAL


def test_object_lifecycle_tracker_terminates_on_frame_exit_and_exports_cvat_xml(tmp_path: Path):
    pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    frames = []
    gt: dict[int, tuple[int, int, int, int] | None] = {}
    # High-contrast textured square moving right until it exits frame completely.
    patch = rng.integers(140, 255, size=(36, 36, 3), dtype=np.uint8)
    for fi in range(28):
        img = rng.integers(10, 40, size=(160, 240, 3), dtype=np.uint8)
        x1 = 40 + fi * 12
        if x1 < 240:
            x2 = min(240, x1 + 36)
            img[62:98, x1:x2] = patch[:, : x2 - x1]
            if x2 - x1 >= 12:
                gt[fi] = (x1, 62, x2, 98)
            else:
                gt[fi] = None
        else:
            gt[fi] = None
        frames.append(img)

    tr = track_object_lifecycle(frames, (40, 62, 76, 98), label="drone", track_id=7, max_missing_frames=4)
    assert tr.terminated_reason in {"exited_frame", "lost_appearance", "tracker_failed"}
    assert tr.death_frame < len(frames) - 1  # stopped when target ceased to exist
    assert tr.states[-1].outside is True

    metrics = evaluate_track_against_gt(tr, gt, iou_thr=0.5)
    assert metrics["mean_iou"] >= 0.6

    xml_path = export_tracks_cvat_xml([tr], tmp_path / "tracks.xml", task_name="demo", width=240, height=160, total_frames=len(frames))
    root = ET.parse(xml_path).getroot()
    assert root.findtext("version") == "1.1"
    boxes = root.findall("./track/box")
    assert len(boxes) >= 2 and boxes[-1].attrib["outside"] == "1"


def test_lidar_pcd_export_ransac_clustering_and_sar_cfar(tmp_path: Path):
    pytest.importorskip("cv2")
    rng = np.random.default_rng(3)
    # Synthetic road plane (z ~ -1.7) + 1 vehicle cluster + 1 NaN point (must be dropped).
    gx = rng.uniform(5.0, 25.0, size=600)
    gy = rng.uniform(-10.0, 10.0, size=600)
    gz = np.full(600, -1.7) + rng.normal(0, 0.03, size=600)
    gi = rng.uniform(0.0, 255.0, size=600)
    vx = rng.uniform(12.0, 16.0, size=140)
    vy = rng.uniform(-1.0, 1.0, size=140)
    vz = rng.uniform(-1.5, 0.2, size=140)
    vi = rng.uniform(0.0, 255.0, size=140)
    pts = np.vstack([
        np.column_stack([gx, gy, gz, gi]),
        np.column_stack([vx, vy, vz, vi]),
        np.array([[np.nan, 0.0, 0.0, 0.0]]),
    ]).astype(np.float32)

    pcd_path = write_cvat_pcd(pts, tmp_path / "scan.pcd")
    raw = pcd_path.read_bytes()
    header_end = raw.index(b"DATA binary\n") + len(b"DATA binary\n")
    header = raw[:header_end].decode("ascii")
    assert "SIZE 4 4 4 4" in header and "TYPE F F F F" in header
    assert f"POINTS {740}" in header
    assert len(raw) - header_end == 740 * 16  # 4 float32 cols * 4 bytes

    gmask, cuboids = segment_lidar_ground_and_cluster(pts[np.isfinite(pts).all(axis=1)], min_cluster_pts=30)
    assert int(gmask.sum()) >= 500
    assert any("vehicle" in c.label_hint for c in cuboids)

    # Synthetic SAR speckle + bright scatterer.
    sar = rng.normal(60, 10, size=(200, 200)).clip(0, 255).astype(np.uint8)
    sar[90:106, 90:106] = 240
    boxes, stats = analyze_sar_cfar(sar, guard_k=3.0, min_area=12)
    assert boxes and stats["provenance"] == "sar_cfar_heuristic_preview"
