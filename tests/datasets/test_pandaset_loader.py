"""Tests for PandaSet sequence loading, GPS-derived poses, and 3D tracker evaluation."""
from __future__ import annotations

import gzip
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from cvat_harness.datasets import (  # noqa: E402
    enu_pose_from_gps,
    evaluate_pandaset_lidar_tracking,
    load_pandaset_sequence,
    pandaset_reference_by_frame,
    score_pandaset_tracks,
)
from cvat_harness.lidar_tracker import LidarTrack3D, LidarTrackObservation  # noqa: E402

_R = 6_371_000.0
_LAT0 = 37.78441
_LON0 = -122.387948
_H0 = 2.9985


def _dump_pkl_gz(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as fh:
        pickle.dump(obj, fh)


def _lidar_df(seed: int = 0) -> "pd.DataFrame":
    rng = np.random.default_rng(seed)
    gx = rng.uniform(-20.0, 20.0, size=1200)
    gy = rng.uniform(-5.0, 40.0, size=1200)
    gz = -0.4 + rng.normal(0.0, 0.02, size=1200)
    # Vehicle-shaped cluster centred at (8, 12, 0.75), 2m wide x 4m long x 1.5m tall.
    cx = rng.uniform(7.0, 9.0, size=600)
    cy = rng.uniform(10.0, 14.0, size=600)
    cz = rng.uniform(0.0, 1.5, size=600)
    x = np.concatenate([gx, cx])
    y = np.concatenate([gy, cy])
    z = np.concatenate([gz, cz])
    return pd.DataFrame({
        "x": x.astype(np.float32),
        "y": y.astype(np.float32),
        "z": z.astype(np.float32),
        "i": rng.uniform(0, 100, size=len(x)).astype(np.float32),
        "t": np.full(len(x), 1557540585.3),
        "d": np.zeros(len(x), dtype=np.int32),
    })


def _cuboids_df(frame: int) -> "pd.DataFrame":
    rows = [
        {
            "uuid": "car-1",
            "label": "Car",
            "yaw": 0.0,
            "stationary": True,
            "camera_used": 0,
            "position.x": 8.0,
            "position.y": 12.0,
            "position.z": 0.75,
            "dimensions.x": 2.0,
            "dimensions.y": 4.0,
            "dimensions.z": 1.5,
            "attributes.object_motion": "Parked",
            "cuboids.sibling_id": None,
            "cuboids.sensor_id": -1,
            "attributes.pedestrian_behavior": None,
            "attributes.pedestrian_age": None,
            "attributes.rider_status": None,
        },
        {
            "uuid": "far-car",
            "label": "Car",
            "yaw": 0.0,
            "stationary": True,
            "camera_used": 0,
            "position.x": 200.0,
            "position.y": 200.0,
            "position.z": 0.75,
            "dimensions.x": 2.0,
            "dimensions.y": 4.0,
            "dimensions.z": 1.5,
            "attributes.object_motion": "Parked",
            "cuboids.sibling_id": None,
            "cuboids.sensor_id": -1,
            "attributes.pedestrian_behavior": None,
            "attributes.pedestrian_age": None,
            "attributes.rider_status": None,
        },
        {
            "uuid": "ped-1",
            "label": "Pedestrian",
            "yaw": 0.2,
            "stationary": False,
            "camera_used": 1,
            "position.x": 5.0 + 0.1 * frame,
            "position.y": 5.0,
            "position.z": 0.5,
            "dimensions.x": 0.6,
            "dimensions.y": 0.7,
            "dimensions.z": 1.7,
            "attributes.object_motion": None,
            "cuboids.sibling_id": None,
            "cuboids.sensor_id": 0,
            "attributes.pedestrian_behavior": "Walking",
            "attributes.pedestrian_age": "Adult",
            "attributes.rider_status": None,
        },
    ]
    return pd.DataFrame(rows)


def _make_sequence(root: Path, n_frames: int = 3) -> Path:
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "lidar").mkdir(parents=True, exist_ok=True)
    (root / "annotations" / "cuboids").mkdir(parents=True, exist_ok=True)
    gps = []
    for fi in range(n_frames):
        gps.append({
            "lat": _LAT0 + math.degrees(fi * 0.62 / _R),
            "long": _LON0,
            "height": _H0 + 0.01 * fi,
            "xvel": 0.0,
            "yvel": 6.2,
        })
    (root / "meta" / "gps.json").write_text(json.dumps(gps), encoding="utf-8")
    (root / "meta" / "timestamps.json").write_text(
        json.dumps([1557540585.3 + 0.1 * fi for fi in range(n_frames)]), encoding="utf-8"
    )
    for fi in range(n_frames):
        _dump_pkl_gz(root / "lidar" / f"{fi:02d}.pkl.gz", _lidar_df(seed=fi))
        _dump_pkl_gz(root / "annotations" / "cuboids" / f"{fi:02d}.pkl.gz", _cuboids_df(fi))
    return root


def test_load_pandaset_sequence_reads_lidar_cuboids_and_enu_poses(tmp_path: Path):
    seq = load_pandaset_sequence(_make_sequence(tmp_path, 3), max_frames=2)
    assert [f.index for f in seq.frames] == [0, 1]
    assert seq.timestamps == pytest.approx([1557540585.3, 1557540585.4])
    assert seq.frames[0].lidar_world_xyzi.shape == (1800, 4)
    assert seq.frames[0].lidar_world_xyzi.dtype == np.float32

    assert seq.frames[0].lidar_pose["position"] == pytest.approx({"x": 0.0, "y": 0.0, "z": 0.0})
    p1 = seq.frames[1].lidar_pose["position"]
    assert p1["x"] == pytest.approx(0.0, abs=1e-3)
    assert p1["y"] == pytest.approx(0.62, abs=1e-3)
    assert p1["z"] == pytest.approx(0.01, abs=1e-6)
    assert seq.frames[1].lidar_pose["heading"] == {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}

    car, far, ped = seq.frames[0].cuboids
    assert car.uuid == "car-1" and car.label == "Car"
    assert car.center_world == pytest.approx((8.0, 12.0, 0.75))
    # PandaSet dims.x=width, dims.y=length -> (length, width, height).
    assert car.size_lwh == pytest.approx((4.0, 2.0, 1.5))
    assert car.sensor_id == -1 and car.stationary is True
    assert far.uuid == "far-car"
    assert ped.label == "Pedestrian" and ped.sensor_id == 0

    ref = pandaset_reference_by_frame(seq)
    assert ref == {
        0: {"car-1": (8.0, 12.0, 0.75), "far-car": (200.0, 200.0, 0.75)},
        1: {"car-1": (8.0, 12.0, 0.75), "far-car": (200.0, 200.0, 0.75)},
    }
    gated = pandaset_reference_by_frame(seq, max_range_m=55.0)
    assert gated == {0: {"car-1": (8.0, 12.0, 0.75)}, 1: {"car-1": (8.0, 12.0, 0.75)}}

    no_lidar = load_pandaset_sequence(tmp_path, max_frames=1, load_lidar=False)
    assert no_lidar.frames[0].lidar_world_xyzi.shape == (0, 4)
    assert enu_pose_from_gps([], 0)["position"] == {"x": 0.0, "y": 0.0, "z": 0.0}
    with pytest.raises(FileNotFoundError):
        load_pandaset_sequence(tmp_path / "missing")


def test_score_pandaset_tracks_counts_tp_fp_fn_and_idf1(tmp_path: Path):
    seq = load_pandaset_sequence(_make_sequence(tmp_path, 3))
    tr = LidarTrack3D(
        track_id=1,
        label="Car",
        birth_frame=0,
        death_frame=1,
        terminated_reason="end_of_sequence",
        observations=[
            LidarTrackObservation(0, (8.2, 12.1, 0.7), (4.0, 2.0, 1.5), None, "active", False, False),
            LidarTrackObservation(1, (8.1, 12.0, 0.7), (4.0, 2.0, 1.5), None, "active", False, False),
        ],
    )
    score = score_pandaset_tracks([tr], seq, max_range_m=55.0)
    assert (score["tp"], score["fp"], score["fn"]) == (2, 0, 1)
    assert score["precision"] == pytest.approx(1.0)
    assert score["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert score["idf1"] == pytest.approx(0.8, abs=1e-4)
    assert score["matched_pairs"][0]["ref_uuid"] == "car-1"
    # Without a range gate the far cuboid counts as a miss in every frame.
    ungated = score_pandaset_tracks([tr], seq)
    assert (ungated["tp"], ungated["fp"], ungated["fn"]) == (2, 0, 4)


def test_evaluate_pandaset_lidar_tracking_end_to_end_and_cli(tmp_path: Path, capsys):
    _make_sequence(tmp_path, 3)
    seq = load_pandaset_sequence(tmp_path)
    report = evaluate_pandaset_lidar_tracking(seq, labels=["Car"])
    assert report["frames"] == 3
    assert report["reference_boxes"] == 3 and report["reference_boxes_total"] == 6
    assert report["range_gate_m"] == pytest.approx(55.0)
    assert report["raw_detections"] >= 3
    assert report["confirmed_tracks"] >= 1
    assert report["dt_s"] == pytest.approx(0.1)
    score = report["score"]
    assert score["tp"] >= 3
    assert score["recall"] == pytest.approx(1.0)
    assert score["precision"] >= 0.9
    assert score["matched_pairs"][0]["pred_track_id"] >= 1
    # Report must be JSON-serializable for CLI output.
    json.dumps(report)
    # The range gate can be disabled (score every annotated cuboid).
    ungated = evaluate_pandaset_lidar_tracking(
        load_pandaset_sequence(tmp_path, max_frames=1), labels=["Car"], reference_range_m=float("inf")
    )
    assert ungated["reference_boxes"] == 2 and ungated["reference_boxes_total"] == 2
    assert ungated["range_gate_m"] is None
    with pytest.raises(ValueError):
        evaluate_pandaset_lidar_tracking(seq, labels=["Car"], reference_range_m=0.0)

    from cvat_harness.cli import main

    out_path = tmp_path / "pandaset_report.json"
    rc = main([
        "eval-pandaset",
        "--sequence", str(tmp_path),
        "--labels", "Car",
        "--max-frames", "1",
        "--output", str(out_path),
    ])
    assert rc == 0
    cli_report = json.loads(out_path.read_text(encoding="utf-8"))
    assert cli_report["frames"] == 1 and cli_report["labels"] == ["Car"]
    assert json.loads(capsys.readouterr().out)["frames"] == 1
