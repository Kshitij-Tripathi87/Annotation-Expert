"""3D LiDAR (Velodyne .bin -> CVAT binary float32 .pcd + RANSAC/clustering) and SAR CFAR helpers.

All heuristic outputs carry explicit preview provenance; never claims trained 3D/SAR accuracy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class LidarCuboid3D:
    cluster_id: int
    center_xyz: tuple[float, float, float]
    size_lwh: tuple[float, float, float]
    num_points: int
    label_hint: str
    provenance: str = "ransac_euclidean_cluster_preview"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_kitti_bin(path: str | Path) -> np.ndarray:
    """Load Velodyne float32 (x, y, z, intensity) point cloud, dropping NaN/Inf points."""
    raw = np.fromfile(str(path), dtype=np.float32)
    pts = raw.reshape(-1, 4)
    valid = np.isfinite(pts).all(axis=1)
    return pts[valid]


def load_nuscenes_bin(path: str | Path) -> np.ndarray:
    """Load nuScenes 5-column float32 (x, y, z, intensity, ring) and return (N, 4) xyzi."""
    raw = np.fromfile(str(path), dtype=np.float32)
    pts = raw.reshape(-1, 5)[:, :4]
    valid = np.isfinite(pts).all(axis=1)
    return pts[valid]


def write_cvat_pcd(points_xyzi: np.ndarray, out_path: str | Path) -> Path:
    """Write strict CVAT three.js PCDLoader-safe binary float32 .pcd (no doubles, no NaNs)."""
    pts = np.asarray(points_xyzi, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 4:
        raise ValueError(f"Expected shape (N, 4), got {pts.shape}")
    pts = pts[np.isfinite(pts).all(axis=1)].copy()
    imax = float(np.max(pts[:, 3])) if len(pts) else 1.0
    if imax > 1.0:
        pts[:, 3] = np.clip(pts[:, 3] / imax, 0.0, 1.0)
    n = int(len(pts))
    header = (
        "# .PCD v0.7 - CVAT-Harness binary float32 export\n"
        "VERSION 0.7\n"
        "FIELDS x y z intensity\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA binary\n"
    ).encode("ascii")
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as f:
        f.write(header)
        f.write(pts.astype("<f4", copy=False).tobytes())
    return dest


def segment_lidar_ground_and_cluster(
    points_xyzi: np.ndarray,
    *,
    max_range_m: float = 45.0,
    ground_iters: int = 80,
    ground_dist_m: float = 0.25,
    cluster_eps_m: float = 0.85,
    min_cluster_pts: int = 35,
    seed: int = 7,
) -> tuple[np.ndarray, list[LidarCuboid3D]]:
    """RANSAC ground-plane removal + Euclidean KD-tree clustering into 3D cuboid proposals."""
    pts = np.asarray(points_xyzi, dtype=np.float32)
    xyz = pts[:, :3]
    rng_dist = np.hypot(xyz[:, 0], xyz[:, 1])
    in_roi = (rng_dist >= 2.0) & (rng_dist <= max_range_m) & (xyz[:, 2] >= -3.5) & (xyz[:, 2] <= 3.5)

    # Fit dominant ground plane on the lowest 30% elevation points (handles KITTI z~-1.7m and PandaSet z~-0.3m).
    roi_idx = np.flatnonzero(in_roi)
    if len(roi_idx) >= 30:
        z_cut = float(np.percentile(xyz[roi_idx, 2], 30)) + 0.35
        low_idx = roi_idx[xyz[roi_idx, 2] <= z_cut]
    else:
        low_idx = np.array([], dtype=np.int64)
    ground_mask = np.zeros(len(pts), dtype=bool)
    if len(low_idx) >= 30:
        rng = np.random.default_rng(seed)
        low_xyz = xyz[low_idx]
        best_inliers = None
        best_count = 0
        for _ in range(ground_iters):
            tri = low_xyz[rng.choice(len(low_xyz), size=3, replace=False)]
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            norm = float(np.linalg.norm(n))
            if norm < 1e-6:
                continue
            n = n / norm
            if abs(n[2]) < 0.85:  # roughly horizontal road plane
                continue
            d = -float(np.dot(n, tri[0]))
            dists = np.abs(xyz @ n + d)
            inl = in_roi & (dists <= ground_dist_m)
            cnt = int(np.count_nonzero(inl))
            if cnt > best_count:
                best_count = cnt
                best_inliers = inl
        if best_inliers is not None:
            ground_mask = best_inliers

    obj_idx = np.flatnonzero(in_roi & ~ground_mask)
    if len(obj_idx) < min_cluster_pts:
        return ground_mask, []

    obj_xyz = xyz[obj_idx]
    tree = cKDTree(obj_xyz)
    visited = np.zeros(len(obj_xyz), dtype=bool)
    cuboids: list[LidarCuboid3D] = []
    cid = 1
    for i in range(len(obj_xyz)):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: list[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            if len(comp) > 4000:
                break
            for nb in tree.query_ball_point(obj_xyz[cur], r=cluster_eps_m):
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        if len(comp) < min_cluster_pts:
            continue
        c_pts = obj_xyz[comp]
        lo = c_pts.min(axis=0)
        hi = c_pts.max(axis=0)
        dx, dy, dz = float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2])
        if max(dx, dy) > 14.0 or dz < 0.35 or dz > 4.2 or max(dx, dy) < 0.25:
            continue
        center = ((lo + hi) * 0.5).tolist()
        if max(dx, dy) >= 2.6 and dz >= 1.0:
            hint = "vehicle_candidate"
        elif max(dx, dy) <= 1.3 and dz >= 1.1:
            hint = "pedestrian_candidate"
        else:
            hint = "obstacle_candidate"
        cuboids.append(
            LidarCuboid3D(
                cluster_id=cid,
                center_xyz=(round(center[0], 2), round(center[1], 2), round(center[2], 2)),
                size_lwh=(round(dx, 2), round(dy, 2), round(dz, 2)),
                num_points=len(comp),
                label_hint=hint,
            )
        )
        cid += 1
    cuboids.sort(key=lambda c: -c.num_points)
    return ground_mask, cuboids[:40]


def render_lidar_bev(
    points_xyzi: np.ndarray,
    ground_mask: np.ndarray,
    cuboids: list[LidarCuboid3D],
    out_png: str | Path,
    *,
    range_m: float = 40.0,
    size_px: int = 800,
    title: str = "LiDAR BEV",
) -> Path:
    """Render a crisp dark-theme Bird's-Eye-View LiDAR plot with detected 3D cuboids."""
    canvas = np.full((size_px, size_px, 3), (12, 16, 23), dtype=np.uint8)
    scale = (size_px * 0.5) / range_m
    cx = size_px * 0.5
    cy = size_px * 0.5

    x = points_xyzi[:, 0]
    y = points_xyzi[:, 1]
    px = np.round(cx - y * scale).astype(np.int32)
    py = np.round(cy - x * scale).astype(np.int32)
    inside = (px >= 0) & (px < size_px) & (py >= 0) & (py < size_px)
    g = inside & ground_mask
    ng = inside & ~ground_mask
    canvas[py[g], px[g]] = (48, 62, 82)
    canvas[py[ng], px[ng]] = (95, 212, 255)

    img = Image.fromarray(canvas)
    dr = ImageDraw.Draw(img)
    for r_m in (10, 20, 30):
        rr = int(r_m * scale)
        dr.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=(35, 48, 68), width=1)
    # Ego sensor marker
    dr.polygon([(cx, cy - 8), (cx - 6, cy + 6), (cx + 6, cy + 6)], fill=(52, 211, 153))

    for cub in cuboids[:20]:
        ux, uy, _uz = cub.center_xyz
        lx, ly, _lz = cub.size_lwh
        bx1 = cx - (uy + ly * 0.5) * scale
        bx2 = cx - (uy - ly * 0.5) * scale
        by1 = cy - (ux + lx * 0.5) * scale
        by2 = cy - (ux - lx * 0.5) * scale
        color = (245, 158, 11) if "vehicle" in cub.label_hint else ((52, 211, 153) if "pedestrian" in cub.label_hint else (167, 139, 250))
        dr.rectangle((bx1, by1, bx2, by2), outline=color, width=2)
    dr.rectangle((0, 0, size_px, 34), fill=(20, 26, 36))
    dr.text((12, 10), f"{title} | pts={len(points_xyzi):,} | clusters={len(cuboids)} (RANSAC+KDTree preview)", fill=(226, 232, 240))
    dest = Path(out_png)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest)
    return dest


def analyze_sar_cfar(gray_img: np.ndarray, *, guard_k: float = 3.2, min_area: int = 12) -> tuple[list[tuple[int, int, int, int]], dict[str, Any]]:
    """Simple log-domain local median CFAR-like bright scatterer preview for SAR chips."""
    import cv2

    g = np.asarray(gray_img, dtype=np.float32)
    if g.ndim == 3:
        g = cv2.cvtColor(g.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    log_g = np.log1p(np.maximum(g, 0.0))
    bg = cv2.blur(log_g, (31, 31))
    diff = log_g - bg
    std = float(np.std(diff)) + 1e-5
    thr = guard_k * std
    mask = (diff > thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    num, _lbl, stats, _cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes: list[tuple[int, int, int, int]] = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if int(area) >= min_area and int(area) < (g.shape[0] * g.shape[1] * 0.25):
            boxes.append((int(x), int(y), int(x + w), int(y + h)))
    boxes.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    return boxes[:30], {
        "count": len(boxes[:30]),
        "std_log_diff": round(std, 4),
        "threshold": round(thr, 4),
        "provenance": "sar_cfar_heuristic_preview",
    }
