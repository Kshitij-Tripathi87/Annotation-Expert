"""Reference-free 3D LiDAR multi-object tracker with occlusion recovery and exit termination.

Takes ONLY raw sensor point clouds and ego/camera poses at inference time. Ground-truth
annotations are accepted ONLY inside ``score_tracks_against_reference()`` for post-hoc scoring.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


def quat_heading_to_matrix(pose: dict[str, Any]) -> np.ndarray:
    """Build 4x4 homogeneous sensor-to-world matrix from PandaSet pose dict."""
    h = pose["heading"]
    w, x, y, z = float(h["w"]), float(h["x"]), float(h["y"]), float(h["z"])
    t = pose["position"]
    rot = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = [float(t["x"]), float(t["y"]), float(t["z"])]
    return mat


def world_to_sensor(points_xyz: np.ndarray, sensor_pose: dict[str, Any]) -> np.ndarray:
    t_sw = quat_heading_to_matrix(sensor_pose)
    t_ws = np.linalg.inv(t_sw)
    pts = np.asarray(points_xyz, dtype=np.float64)
    return (pts @ t_ws[:3, :3].T) + t_ws[:3, 3]


def sensor_to_world(points_xyz: np.ndarray, sensor_pose: dict[str, Any]) -> np.ndarray:
    t_sw = quat_heading_to_matrix(sensor_pose)
    pts = np.asarray(points_xyz, dtype=np.float64)
    return (pts @ t_sw[:3, :3].T) + t_sw[:3, 3]


def project_points_to_camera(
    points_world_xyz: np.ndarray,
    cam_pose: dict[str, Any],
    intrinsics: dict[str, Any],
    img_w: int,
    img_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Project world XYZ points onto camera pixels using pure calibration (zero GT)."""
    pc = world_to_sensor(points_world_xyz, cam_pose)
    z = pc[:, 2]
    in_front = z > 0.5
    fx, fy = float(intrinsics["fx"]), float(intrinsics["fy"])
    cx, cy = float(intrinsics["cx"]), float(intrinsics["cy"])
    u = np.where(in_front, fx * (pc[:, 0] / np.maximum(z, 1e-6)) + cx, -1.0)
    v = np.where(in_front, fy * (pc[:, 1] / np.maximum(z, 1e-6)) + cy, -1.0)
    on_img = in_front & (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
    return np.column_stack([u, v]), on_img


def project_world_cuboid_to_bbox(
    center_w: np.ndarray,
    dims_lwh: np.ndarray,
    cam_pose: dict[str, Any],
    intrinsics: dict[str, Any],
    img_w: int,
    img_h: int,
    *,
    yaw: float = 0.0,
) -> tuple[int, int, int, int] | None:
    """Project a 3D world cuboid to a clipped 2D front-camera bounding box (or None if out of view)."""
    dx, dy, dz = float(dims_lwh[0]) * 0.5, float(dims_lwh[1]) * 0.5, float(dims_lwh[2]) * 0.5
    local = np.array(
        [
            [-dx, -dy, -dz], [dx, -dy, -dz], [dx, dy, -dz], [-dx, dy, -dz],
            [-dx, -dy, dz], [dx, -dy, dz], [dx, dy, dz], [-dx, dy, dz],
        ],
        dtype=np.float64,
    )
    c, s = np.cos(yaw), np.sin(yaw)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    corners_w = (local @ rz.T) + np.asarray(center_w, dtype=np.float64)
    uv, ok = project_points_to_camera(corners_w, cam_pose, intrinsics, img_w, img_h)
    pc = world_to_sensor(corners_w, cam_pose)
    if int(np.count_nonzero(pc[:, 2] > 0.5)) < 4:
        return None
    if int(np.count_nonzero(ok)) == 0:
        return None
    valid_uv = uv[pc[:, 2] > 0.5]
    x1 = max(0, int(np.floor(valid_uv[:, 0].min())))
    y1 = max(0, int(np.floor(valid_uv[:, 1].min())))
    x2 = min(img_w, int(np.ceil(valid_uv[:, 0].max())))
    y2 = min(img_h, int(np.ceil(valid_uv[:, 1].max())))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return (x1, y1, x2, y2)


@dataclass(frozen=True)
class LidarDetection3D:
    frame_index: int
    center_world: tuple[float, float, float]
    size_lwh: tuple[float, float, float]
    num_points: int
    bbox_2d: tuple[int, int, int, int] | None = None
    provenance: str = "ransac_euclidean_world"


@dataclass
class LidarTrackObservation:
    frame_index: int
    center_world: tuple[float, float, float] | None
    size_lwh: tuple[float, float, float] | None
    bbox_2d: tuple[int, int, int, int] | None
    status: str  # active | occluded_predicted | reacquired | outside
    occluded: bool
    outside: bool


@dataclass
class LidarTrack3D:
    track_id: int
    label: str
    birth_frame: int
    death_frame: int
    terminated_reason: str  # end_of_sequence | exited_fov | lost_timeout
    observations: list[LidarTrackObservation] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    recovery_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "label": self.label,
            "birth_frame": self.birth_frame,
            "death_frame": self.death_frame,
            "recovery_count": self.recovery_count,
            "terminated_reason": self.terminated_reason,
            "active_frames": sum(1 for o in self.observations if o.status in {"active", "reacquired"}),
            "occluded_frames": sum(1 for o in self.observations if o.occluded),
            "events": self.events,
            "observations": [asdict(o) for o in self.observations],
        }


def detect_world_cars_from_lidar(
    points_world_xyzi: np.ndarray,
    lidar_pose: dict[str, Any],
    *,
    frame_index: int,
    cam_pose: dict[str, Any] | None = None,
    intrinsics: dict[str, Any] | None = None,
    img_wh: tuple[int, int] = (1920, 1080),
    max_range_m: float = 55.0,
    cluster_eps_m: float = 0.85,
    min_cluster_pts: int = 30,
) -> list[LidarDetection3D]:
    """Reference-free 3D vehicle-candidate detector from raw world LiDAR sweep + ego pose."""
    from .lidar_sar import segment_lidar_ground_and_cluster

    pts_w = np.asarray(points_world_xyzi, dtype=np.float64)
    pts_w = pts_w[np.isfinite(pts_w).all(axis=1)]
    ego_xyz = world_to_sensor(pts_w[:, :3], lidar_pose)
    ego_xyzi = np.column_stack([ego_xyz, pts_w[:, 3]]).astype(np.float32)

    _gmask, cuboids = segment_lidar_ground_and_cluster(
        ego_xyzi,
        max_range_m=max_range_m,
        ground_iters=90,
        ground_dist_m=0.28,
        cluster_eps_m=cluster_eps_m,
        min_cluster_pts=min_cluster_pts,
        seed=frame_index + 7,
    )
    dets: list[LidarDetection3D] = []
    for c in cuboids:
        lx, ly, lz = c.size_lwh
        horiz_max, horiz_min = max(lx, ly), min(lx, ly)
        # Strict passenger-vehicle physical envelope (no buildings, poles, or curbs).
        if not (1.8 <= horiz_max <= 7.2 and 0.9 <= horiz_min <= 3.6 and 0.9 <= lz <= 2.9):
            continue
        cw = sensor_to_world(np.array([c.center_xyz], dtype=np.float64), lidar_pose)[0]
        b2d = None
        if cam_pose is not None and intrinsics is not None:
            b2d = project_world_cuboid_to_bbox(cw, np.array(c.size_lwh), cam_pose, intrinsics, img_wh[0], img_wh[1])
        dets.append(
            LidarDetection3D(
                frame_index=frame_index,
                center_world=(float(cw[0]), float(cw[1]), float(cw[2])),
                size_lwh=c.size_lwh,
                num_points=c.num_points,
                bbox_2d=b2d,
            )
        )
    return dets


@dataclass
class _ActiveState:
    track: LidarTrack3D
    pos: np.ndarray
    vel: np.ndarray
    dims: np.ndarray
    missing: int = 0
    terminated: bool = False
    has_been_occluded: bool = False


def track_lidar_objects(
    detections_by_frame: list[list[LidarDetection3D]],
    *,
    dt: float = 0.1,
    active_gate_m: float = 2.8,
    recovery_base_gate_m: float = 3.2,
    recovery_per_miss_m: float = 0.35,
    max_occlusion_frames: int = 18,
    cam_poses: list[dict[str, Any]] | None = None,
    intrinsics: dict[str, Any] | None = None,
    img_wh: tuple[int, int] = (1920, 1080),
    exit_on_fov_leave: bool = True,
    fov_exit_grace_frames: int = 3,
    min_hits_to_confirm: int = 3,
) -> list[LidarTrack3D]:
    """Reference-free world-frame multi-object tracker with same-ID occlusion recovery & exit stop."""
    next_id = 1
    pool: list[_ActiveState] = []
    fov_miss_streak: dict[int, int] = {}

    for fi, dets in enumerate(detections_by_frame):
        live = [st for st in pool if not st.terminated]
        preds = [st.pos + st.vel * dt for st in live]
        matched_det: set[int] = set()
        matched_live: set[int] = set()

        # Pass 1: active tracks (missing == 0).
        act_idx = [i for i, st in enumerate(live) if st.missing == 0]
        if act_idx and dets:
            cost = np.full((len(act_idx), len(dets)), 1e6, dtype=np.float64)
            for ri, li in enumerate(act_idx):
                p = preds[li]
                d_ref = live[li].dims
                for ci, det in enumerate(dets):
                    dist = float(np.linalg.norm(np.array(det.center_world[:2]) - p[:2]))
                    if dist <= active_gate_m:
                        sz_pen = float(np.linalg.norm(np.array(det.size_lwh) - d_ref)) * 0.2
                        cost[ri, ci] = dist + sz_pen
            rs, cs = linear_sum_assignment(cost)
            for ri, ci in zip(rs, cs):
                if cost[ri, ci] < 1e5:
                    li = act_idx[ri]
                    _update_state(live[li], dets[ci], fi, dt, was_occ=False)
                    matched_live.add(li)
                    matched_det.add(ci)

        # Pass 2: SAME-ID occlusion recovery pool (tracks with 1 <= missing <= max_occlusion_frames).
        occ_idx = [i for i, st in enumerate(live) if st.missing > 0]
        rem_dets = [j for j in range(len(dets)) if j not in matched_det]
        if occ_idx and rem_dets:
            cost = np.full((len(occ_idx), len(rem_dets)), 1e6, dtype=np.float64)
            for ri, li in enumerate(occ_idx):
                st = live[li]
                p = preds[li]
                gate = min(7.0, recovery_base_gate_m + recovery_per_miss_m * st.missing)
                for ci, dj in enumerate(rem_dets):
                    det = dets[dj]
                    dist = float(np.linalg.norm(np.array(det.center_world[:2]) - p[:2]))
                    if dist <= gate:
                        cost[ri, ci] = dist
            rs, cs = linear_sum_assignment(cost)
            for ri, ci in zip(rs, cs):
                if cost[ri, ci] < 1e5:
                    li = occ_idx[ri]
                    dj = rem_dets[ci]
                    _update_state(live[li], dets[dj], fi, dt, was_occ=True)
                    matched_live.add(li)
                    matched_det.add(dj)

        # Handle unmatched live tracks: check FOV exit vs temporary occlusion.
        for li, st in enumerate(live):
            if li in matched_live:
                fov_miss_streak[st.track.track_id] = 0
                continue
            pred_pos = preds[li]
            st.pos = pred_pos
            st.missing += 1
            st.has_been_occluded = True

            outside_fov = False
            if exit_on_fov_leave and cam_poses is not None and intrinsics is not None and fi < len(cam_poses):
                b2d = project_world_cuboid_to_bbox(pred_pos, st.dims, cam_poses[fi], intrinsics, img_wh[0], img_wh[1])
                outside_fov = b2d is None
            if outside_fov:
                fov_miss_streak[st.track.track_id] = fov_miss_streak.get(st.track.track_id, 0) + 1
            else:
                fov_miss_streak[st.track.track_id] = 0

            if outside_fov and fov_miss_streak[st.track.track_id] >= fov_exit_grace_frames:
                st.terminated = True
                st.track.terminated_reason = "exited_fov"
                st.track.observations.append(LidarTrackObservation(fi, None, None, None, "outside", False, True))
                st.track.events.append({"frame": fi, "event": "terminated", "reason": "exited_fov"})
            elif st.missing > max_occlusion_frames:
                st.terminated = True
                st.track.terminated_reason = "lost_timeout"
                st.track.observations.append(LidarTrackObservation(fi, None, None, None, "outside", False, True))
                st.track.events.append({"frame": fi, "event": "terminated", "reason": "lost_timeout"})
            else:
                b2d_pred = None
                if cam_poses is not None and intrinsics is not None and fi < len(cam_poses):
                    b2d_pred = project_world_cuboid_to_bbox(pred_pos, st.dims, cam_poses[fi], intrinsics, img_wh[0], img_wh[1])
                st.track.observations.append(
                    LidarTrackObservation(
                        fi,
                        (round(float(pred_pos[0]), 3), round(float(pred_pos[1]), 3), round(float(pred_pos[2]), 3)),
                        tuple(round(float(v), 2) for v in st.dims),
                        b2d_pred,
                        "occluded_predicted",
                        True,
                        False,
                    )
                )
                st.track.events.append({"frame": fi, "event": "occluded_predicted", "missing": st.missing})

        # Spawn new tracks for unmatched detections.
        for dj in range(len(dets)):
            if dj in matched_det:
                continue
            det = dets[dj]
            tr = LidarTrack3D(
                track_id=next_id,
                label="Car",
                birth_frame=fi,
                death_frame=fi,
                terminated_reason="end_of_sequence",
                observations=[
                    LidarTrackObservation(
                        fi,
                        (round(det.center_world[0], 3), round(det.center_world[1], 3), round(det.center_world[2], 3)),
                        det.size_lwh,
                        det.bbox_2d,
                        "active",
                        False,
                        False,
                    )
                ],
                events=[{"frame": fi, "event": "born", "center_world": [round(x, 2) for x in det.center_world]}],
            )
            pool.append(
                _ActiveState(
                    track=tr,
                    pos=np.array(det.center_world, dtype=np.float64),
                    vel=np.zeros(3, dtype=np.float64),
                    dims=np.array(det.size_lwh, dtype=np.float64),
                )
            )
            next_id += 1

    confirmed = [
        st.track for st in pool
        if sum(1 for o in st.track.observations if o.status in {"active", "reacquired"}) >= min_hits_to_confirm
    ]
    return confirmed


def _update_state(st: _ActiveState, det: LidarDetection3D, fi: int, dt: float, *, was_occ: bool) -> None:
    new_pos = np.array(det.center_world, dtype=np.float64)
    step_dt = max(dt, dt * max(1, st.missing))
    inst_vel = (new_pos - st.pos) / step_dt
    # Clamp implausible velocity spikes from partial-occlusion centroid shifts.
    speed = float(np.linalg.norm(inst_vel[:2]))
    if speed > 30.0:
        inst_vel[:2] *= 30.0 / speed
    st.vel = 0.65 * st.vel + 0.35 * inst_vel
    st.pos = new_pos
    st.dims = 0.7 * st.dims + 0.3 * np.array(det.size_lwh, dtype=np.float64)
    st.missing = 0
    status = "reacquired" if was_occ else "active"
    if was_occ:
        st.track.recovery_count += 1
        st.track.events.append({"frame": fi, "event": "reacquired_after_occlusion", "center_world": [round(x, 2) for x in new_pos]})
    st.track.observations.append(
        LidarTrackObservation(
            fi,
            (round(float(new_pos[0]), 3), round(float(new_pos[1]), 3), round(float(new_pos[2]), 3)),
            tuple(round(float(v), 2) for v in st.dims),
            det.bbox_2d,
            status,
            False,
            False,
        )
    )
    st.track.death_frame = fi


def score_tracks_against_reference(
    pred_tracks: list[LidarTrack3D],
    ref_by_frame: dict[int, dict[str, tuple[float, float, float]]],
    *,
    match_dist_m: float = 2.5,
) -> dict[str, Any]:
    """Post-hoc scorer ONLY: reference UUID -> world center XYZ per frame.

    Reports MOT-style TP/FP/FN, center error, ID switches, IDF1, occlusion recovery proof,
    and post-exit phantom count (predicted boxes emitted after matched ref car exits).
    """
    pred_by_frame: dict[int, list[tuple[int, np.ndarray, bool]]] = {}
    pred_meta: dict[int, LidarTrack3D] = {t.track_id: t for t in pred_tracks}
    for tr in pred_tracks:
        for ob in tr.observations:
            if not ob.outside and ob.center_world is not None:
                pred_by_frame.setdefault(ob.frame_index, []).append(
                    (tr.track_id, np.array(ob.center_world[:2], dtype=np.float64), ob.occluded)
                )

    all_frames = sorted(set(ref_by_frame) | set(pred_by_frame))
    last_match: dict[str, int] = {}
    id_switches = 0
    tp = fp = fn = 0
    errs: list[float] = []
    uuid_to_pred_frames: dict[str, list[tuple[int, int]]] = {}
    pair_hits: dict[tuple[str, int], int] = {}

    for fi in all_frames:
        refs = ref_by_frame.get(fi, {})
        preds = pred_by_frame.get(fi, [])
        ref_ids = list(refs.keys())
        matched_r: set[int] = set()
        matched_p: set[int] = set()
        if ref_ids and preds:
            cost = np.full((len(ref_ids), len(preds)), 1e6, dtype=np.float64)
            for ri, uid in enumerate(ref_ids):
                rxy = np.array(refs[uid][:2], dtype=np.float64)
                for ci, (_tid, pxy, _occ) in enumerate(preds):
                    d = float(np.linalg.norm(rxy - pxy))
                    if d <= match_dist_m:
                        cost[ri, ci] = d
            rs, cs = linear_sum_assignment(cost)
            for ri, ci in zip(rs, cs):
                if cost[ri, ci] < 1e5:
                    uid = ref_ids[ri]
                    tid = preds[ci][0]
                    matched_r.add(ri)
                    matched_p.add(ci)
                    tp += 1
                    errs.append(float(cost[ri, ci]))
                    uuid_to_pred_frames.setdefault(uid, []).append((fi, tid))
                    pair_hits[(uid, tid)] = pair_hits.get((uid, tid), 0) + 1
                    if uid in last_match and last_match[uid] != tid:
                        id_switches += 1
                    last_match[uid] = tid
        fn += len(ref_ids) - len(matched_r)
        fp += len(preds) - len(matched_p)

    # Best global 1-to-1 matching for IDF1
    all_uids = sorted({u for u, _ in pair_hits})
    all_tids = sorted({t for _, t in pair_hits})
    idtp = 0
    best_pairs: list[dict[str, Any]] = []
    if all_uids and all_tids:
        wmat = np.zeros((len(all_uids), len(all_tids)), dtype=np.int64)
        for (u, t), cnt in pair_hits.items():
            wmat[all_uids.index(u), all_tids.index(t)] = cnt
        rs, cs = linear_sum_assignment(-wmat)
        for ri, ci in zip(rs, cs):
            if wmat[ri, ci] > 0:
                uid, tid = all_uids[ri], all_tids[ci]
                idtp += int(wmat[ri, ci])
                ref_fs = sorted(fi for fi, rm in ref_by_frame.items() if uid in rm)
                tr = pred_meta[tid]
                post_exit_phantoms = sum(1 for ob in tr.observations if not ob.outside and ob.frame_index > ref_fs[-1])
                # Check same-ID preservation across gaps in this ref car's matched observations OR predicted occlusions.
                occ_events = [e for e in tr.events if e["event"] == "reacquired_after_occlusion"]
                best_pairs.append({
                    "ref_uuid": uid,
                    "pred_track_id": tid,
                    "matched_frames": int(wmat[ri, ci]),
                    "ref_span": [ref_fs[0], ref_fs[-1]],
                    "pred_span": [tr.birth_frame, tr.death_frame],
                    "terminated_reason": tr.terminated_reason,
                    "occlusion_recoveries_same_id": len(occ_events),
                    "post_exit_phantom_frames": post_exit_phantoms,
                })

    total_gt = sum(len(v) for v in ref_by_frame.values())
    total_pr = sum(len(v) for v in pred_by_frame.values())
    div = lambda a, b: round(a / b, 4) if b else 0.0
    idf1 = div(2 * idtp, total_gt + total_pr)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": div(tp, tp + fp),
        "recall": div(tp, tp + fn),
        "idf1": idf1,
        "id_switches": id_switches,
        "mean_center_err_m": round(float(np.mean(errs)), 3) if errs else 0.0,
        "matched_pairs": sorted(best_pairs, key=lambda x: -x["matched_frames"])[:12],
    }
