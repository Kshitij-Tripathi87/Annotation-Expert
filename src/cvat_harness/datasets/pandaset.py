"""PandaSet LiDAR sequence loader and reference-free 3D tracker evaluation.

PandaSet stores lidar sweeps and 3D cuboids in a shared world frame (stationary objects
stay fixed and lidar points are static across frames). The raw sequence ships GPS fixes
rather than per-frame sensor poses, so :func:`load_pandaset_sequence` reconstructs a
translation-only world-from-ego pose from ``meta/gps.json`` using a local tangent-plane
approximation anchored at frame 0. Yaw is irrelevant to ground RANSAC, range gating and
world-frame track scoring, which are all rotation-invariant about the vertical axis.

Cuboid ``cuboids.sensor_id`` values (-1/0/1) only record which sensor annotated a box;
positions are world-frame for every row, so reference scoring does not filter on it.
Ground-truth cuboids are used only inside the post-hoc scorer, never by the detector.
"""
from __future__ import annotations

import gzip
import json
import math
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

_EARTH_RADIUS_M = 6_371_000.0
DEFAULT_LABELS: tuple[str, ...] = ("Car",)


@dataclass(frozen=True)
class PandasetCuboid:
    uuid: str
    label: str
    center_world: tuple[float, float, float]
    size_lwh: tuple[float, float, float]  # PandaSet dims.x=width, dims.y=length
    yaw: float
    stationary: bool
    sensor_id: int


@dataclass
class PandasetFrame:
    index: int
    lidar_world_xyzi: np.ndarray  # (N, 4) float32, empty when loaded lazily without lidar
    lidar_pose: dict[str, Any]  # sensor-to-world pose: {"position": {...}, "heading": {...}}
    cuboids: list[PandasetCuboid]
    timestamp: float


@dataclass
class PandasetSequence:
    sequence_dir: Path
    frames: list[PandasetFrame]
    gps: list[dict[str, Any]]

    @property
    def timestamps(self) -> list[float]:
        return [f.timestamp for f in self.frames]


def _require_pandas() -> None:
    try:
        import pandas  # noqa: F401
    except ImportError:
        raise ImportError(
            'PandaSet sequence loading requires pandas: pip install "cvat-harness[pandaset]"'
        ) from None


def _load_pickle_gz(path: Path):
    with gzip.open(path, "rb") as fh:
        return pickle.load(fh)


def _frame_index_from_name(path: Path) -> int:
    return int(path.name.split(".", 1)[0])


def enu_pose_from_gps(gps: list[dict[str, Any]], index: int) -> dict[str, Any]:
    """Build a translation-only sensor-to-world pose (local ENU metres) from GPS fixes."""
    if not gps:
        return {"position": {"x": 0.0, "y": 0.0, "z": 0.0},
                "heading": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}
    ref = gps[0]
    cur = gps[min(max(index, 0), len(gps) - 1)]
    lat0, lon0 = float(ref["lat"]), float(ref["long"])
    h0 = float(ref.get("height", 0.0))
    north = math.radians(float(cur["lat"]) - lat0) * _EARTH_RADIUS_M
    east = math.radians(float(cur["long"]) - lon0) * _EARTH_RADIUS_M * math.cos(math.radians(lat0))
    up = float(cur.get("height", h0)) - h0
    return {
        "position": {"x": east, "y": north, "z": up},
        "heading": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
    }


def _cuboids_from_dataframe(df) -> list[PandasetCuboid]:
    cuboids: list[PandasetCuboid] = []
    for row in df.to_dict("records"):
        try:
            cx, cy, cz = float(row["position.x"]), float(row["position.y"]), float(row["position.z"])
        except (KeyError, TypeError, ValueError):
            continue
        dx = float(row.get("dimensions.x", 0.0) or 0.0)
        dy = float(row.get("dimensions.y", 0.0) or 0.0)
        dz = float(row.get("dimensions.z", 0.0) or 0.0)
        sensor_raw = row.get("cuboids.sensor_id", -1)
        sensor_id = int(sensor_raw) if sensor_raw is not None and not (
            isinstance(sensor_raw, float) and math.isnan(sensor_raw)
        ) else -1
        cuboids.append(
            PandasetCuboid(
                uuid=str(row.get("uuid", "")),
                label=str(row.get("label", "")),
                center_world=(cx, cy, cz),
                size_lwh=(dy, dx, dz),
                yaw=float(row.get("yaw", 0.0) or 0.0),
                stationary=bool(row.get("stationary", False)),
                sensor_id=sensor_id,
            )
        )
    return cuboids


def _lidar_xyzi(df) -> np.ndarray:
    cols = ["x", "y", "z", "i"] if "i" in df.columns else ["x", "y", "z"]
    arr = df[cols].to_numpy(dtype=np.float32, copy=True)
    if arr.shape[1] == 3:
        arr = np.column_stack([arr, np.zeros(len(arr), dtype=np.float32)])
    return arr


def load_pandaset_sequence(
    sequence_dir: str | Path,
    *,
    max_frames: int | None = None,
    load_lidar: bool = True,
) -> PandasetSequence:
    """Load one PandaSet sequence directory (``lidar/``, ``annotations/cuboids/``, ``meta/``).

    Requires the optional ``pandas`` dependency because raw ``*.pkl.gz`` files are pickled
    DataFrames. ``max_frames`` caps the sequence prefix; ``load_lidar=False`` skips point
    clouds when only cuboids/poses are needed.
    """
    _require_pandas()
    root = Path(sequence_dir)
    lidar_dir = root / "lidar"
    cuboid_dir = root / "annotations" / "cuboids"
    if not lidar_dir.is_dir():
        raise FileNotFoundError(f"Missing lidar directory: {lidar_dir}")
    lidar_paths = sorted(lidar_dir.glob("*.pkl.gz"), key=_frame_index_from_name)
    if not lidar_paths:
        raise FileNotFoundError(f"No lidar *.pkl.gz files under {lidar_dir}")
    if max_frames is not None:
        lidar_paths = lidar_paths[: max(0, int(max_frames))]

    gps_path = root / "meta" / "gps.json"
    if not gps_path.is_file():
        raise FileNotFoundError(f"Missing PandaSet GPS metadata: {gps_path}")
    gps = json.loads(gps_path.read_text(encoding="utf-8"))
    ts_path = root / "meta" / "timestamps.json"
    timestamps = json.loads(ts_path.read_text(encoding="utf-8")) if ts_path.is_file() else []

    frames: list[PandasetFrame] = []
    for lidar_path in lidar_paths:
        fi = _frame_index_from_name(lidar_path)
        cuboid_path = cuboid_dir / lidar_path.name
        if not cuboid_path.is_file():
            raise FileNotFoundError(f"Missing cuboid annotations for frame {fi}: {cuboid_path}")
        cuboids = _cuboids_from_dataframe(_load_pickle_gz(cuboid_path))
        points = _lidar_xyzi(_load_pickle_gz(lidar_path)) if load_lidar else np.zeros((0, 4), dtype=np.float32)
        ts = float(timestamps[fi]) if fi < len(timestamps) else float(fi) * 0.1
        frames.append(
            PandasetFrame(
                index=fi,
                lidar_world_xyzi=points,
                lidar_pose=enu_pose_from_gps(gps, fi),
                cuboids=cuboids,
                timestamp=ts,
            )
        )
    return PandasetSequence(sequence_dir=root, frames=frames, gps=gps)


def pandaset_reference_by_frame(
    frames_or_sequence: PandasetSequence | Iterable[PandasetFrame],
    *,
    labels: Iterable[str] = DEFAULT_LABELS,
    max_range_m: float | None = None,
) -> dict[int, dict[str, tuple[float, float, float]]]:
    """Reference UUID -> world XYZ centres per frame (for post-hoc scoring only).

    When ``max_range_m`` is set, only cuboids whose horizontal centre is within that distance
    of the GPS-derived ego sensor position are returned, matching the detector's operating range.
    """
    frames = frames_or_sequence.frames if isinstance(frames_or_sequence, PandasetSequence) else list(frames_or_sequence)
    wanted = set(labels)
    out: dict[int, dict[str, tuple[float, float, float]]] = {}
    for frame in frames:
        pos = (frame.lidar_pose or {}).get("position") or {}
        ex, ey = float(pos.get("x", 0.0)), float(pos.get("y", 0.0))
        refs: dict[str, tuple[float, float, float]] = {}
        for c in frame.cuboids:
            if c.label not in wanted:
                continue
            if max_range_m is not None:
                if math.hypot(c.center_world[0] - ex, c.center_world[1] - ey) > float(max_range_m):
                    continue
            refs[c.uuid] = c.center_world
        out[frame.index] = refs
    return out


def score_pandaset_tracks(
    tracks,
    sequence_or_frames: PandasetSequence | Iterable[PandasetFrame],
    *,
    labels: Iterable[str] = DEFAULT_LABELS,
    match_dist_m: float = 2.5,
    max_range_m: float | None = None,
) -> dict[str, Any]:
    """Score 3D tracks against PandaSet cuboid centres using the reference-free scorer."""
    from ..lidar_tracker import score_tracks_against_reference

    ref = pandaset_reference_by_frame(sequence_or_frames, labels=labels, max_range_m=max_range_m)
    return score_tracks_against_reference(tracks, ref, match_dist_m=match_dist_m)


def evaluate_pandaset_lidar_tracking(
    sequence: PandasetSequence,
    *,
    labels: Iterable[str] = DEFAULT_LABELS,
    max_frames: int | None = None,
    reference_range_m: float | None = None,
    detector_kwargs: dict[str, Any] | None = None,
    tracker_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run reference-free LiDAR detection + tracking and score against cuboid centres.

    Detector sees only raw world points and GPS-derived ego poses. Ground-truth cuboids are
    touched exclusively inside :func:`score_pandaset_tracks` after tracking finishes.

    ``reference_range_m`` limits scored reference boxes to a radius around the ego sensor.
    By default it uses the detector's ``max_range_m`` (55 m) so cuboids beyond the sensor's
    operating range are not counted as misses; pass ``float("inf")`` to score every cuboid.
    """
    from ..lidar_tracker import detect_world_cars_from_lidar, track_lidar_objects

    label_set = set(labels)
    frames = sequence.frames[:max_frames] if max_frames else sequence.frames
    if not frames:
        raise ValueError("PandaSet sequence contains no frames")

    det_kw = dict(detector_kwargs or {})
    raw_gate = (
        reference_range_m if reference_range_m is not None
        else float(det_kw.get("max_range_m", 55.0))
    )
    raw_gate = float(raw_gate)
    if not math.isinf(raw_gate) and raw_gate <= 0.0:
        raise ValueError("reference_range_m must be positive or float('inf')")
    range_gate = None if math.isinf(raw_gate) else raw_gate
    t0 = time.perf_counter()
    detections_by_frame = [
        detect_world_cars_from_lidar(
            frame.lidar_world_xyzi,
            frame.lidar_pose,
            frame_index=frame.index,
            **det_kw,
        )
        for frame in frames
    ]
    detection_seconds = time.perf_counter() - t0

    ts = [frame.timestamp for frame in frames]
    dt = float(np.median(np.diff(ts))) if len(ts) >= 2 else 0.1
    tk = {"dt": dt, "exit_on_fov_leave": False}
    tk.update(tracker_kwargs or {})
    t0 = time.perf_counter()
    tracks = track_lidar_objects(detections_by_frame, **tk)
    tracking_seconds = time.perf_counter() - t0

    score = score_pandaset_tracks(tracks, frames, labels=label_set, max_range_m=range_gate)
    reference_boxes_total = sum(
        1 for frame in frames for cub in frame.cuboids if cub.label in label_set
    )
    reference_boxes = score["tp"] + score["fn"]
    return {
        "frames": len(frames),
        "reference_boxes": reference_boxes,
        "reference_boxes_total": reference_boxes_total,
        "range_gate_m": None if range_gate is None else round(float(range_gate), 2),
        "raw_detections": sum(len(d) for d in detections_by_frame),
        "confirmed_tracks": len(tracks),
        "dt_s": round(dt, 4),
        "detection_seconds": round(detection_seconds, 2),
        "tracking_seconds": round(tracking_seconds, 2),
        "score": score,
    }


def run_pandaset_lidar_eval(
    sequence_dir: str | Path,
    *,
    labels: Iterable[str] = DEFAULT_LABELS,
    max_frames: int | None = None,
    reference_range_m: float | None = None,
    detector_kwargs: dict[str, Any] | None = None,
    tracker_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convenience wrapper: load sequence, run detector+tracker, score and return JSON-safe report."""
    label_list = list(labels)
    seq = load_pandaset_sequence(sequence_dir, max_frames=max_frames)
    report = evaluate_pandaset_lidar_tracking(
        seq,
        labels=label_list,
        reference_range_m=reference_range_m,
        detector_kwargs=detector_kwargs,
        tracker_kwargs=tracker_kwargs,
    )
    report["sequence"] = str(Path(sequence_dir))
    report["labels"] = sorted(set(label_list))
    return report
