"""Synthetic scenes so the whole pipeline can be exercised without a GPU or a CVAT server."""
from __future__ import annotations

import numpy as np

CLASS_COLORS = {"crate": (150, 90, 40), "ball": (40, 80, 220), "cone": (240, 140, 20)}
DECOY = {"ball": (80, 105, 195)}     # near-ball colour that is NOT an object (clutter)


def _shape_mask(kind, cx, cy, w, h, size):
    yy, xx = np.mgrid[:size, :size]
    if kind == "ball":
        return (xx - cx) ** 2 + (yy - cy) ** 2 <= (w / 2) ** 2
    if kind == "cone":    # triangle
        top = (yy >= cy - h / 2) & (yy <= cy + h / 2)
        half = (yy - (cy - h / 2)) / max(h, 1) * (w / 2)
        return top & (np.abs(xx - cx) <= half)
    return (np.abs(xx - cx) <= w / 2) & (np.abs(yy - cy) <= h / 2)


def make_scene(seed: int = 0, n_frames: int = 10, size: int = 150, decoys: int = 2):
    """3x3 grid, one moving object per occupied cell (no overlaps). Returns (frames, gold)."""
    rng = np.random.default_rng(seed)
    cell = size // 3
    objs = []
    for gx in range(3):
        for gy in range(3):
            if rng.random() < 0.65:
                kind = str(rng.choice(list(CLASS_COLORS)))
                objs.append({"kind": kind, "decoy": False, "cx": gx * cell + cell / 2, "cy": gy * cell + cell / 2,
                             "w": int(rng.integers(16, 26)), "h": int(rng.integers(14, 24)),
                             "vx": float(rng.uniform(-1.2, 1.2)), "vy": float(rng.uniform(-1.2, 1.2))})
            elif decoys > 0 and rng.random() < 0.5:
                decoys -= 1
                objs.append({"kind": "ball", "decoy": True, "cx": gx * cell + cell / 2, "cy": gy * cell + cell / 2,
                             "w": 18, "h": 18, "vx": 0.0, "vy": 0.0})
    frames, gold = [], {}
    for t in range(n_frames):
        img = np.full((size, size, 3), 205.0) + rng.normal(0, 6, (size, size, 3))
        gts = []
        for o in objs:
            cx, cy = o["cx"] + o["vx"] * t, o["cy"] + o["vy"] * t
            m = _shape_mask(o["kind"], cx, cy, o["w"], o["h"], size)
            col = DECOY["ball"] if o["decoy"] else CLASS_COLORS[o["kind"]]
            img[m] = np.array(col) + rng.normal(0, 6, (int(m.sum()), 3))
            if not o["decoy"] and m.sum() > 20:
                gts.append({"label": o["kind"], "mask": m})
        frames.append(np.clip(img, 0, 255).astype(np.uint8))
        gold[t] = gts
    return frames, gold


def _bounce(lo: float, hi: float, speed: float, t: int) -> float:
    """Deterministic triangle-wave trajectory; objects stay in frame for 1000s of frames."""
    span = max(hi - lo, 1.0)
    u = (speed * t) % (2 * span)
    return lo + (u if u <= span else 2 * span - u)


def make_tracking_scene(seed: int = 0, n_frames: int = 1000, size: int = 150):
    """Long-video demo: crate/ball cross paths (confusable tracking), cone exits and re-enters,
    and a near-ball decoy stays in the scene. Returns (frames, gold), like make_scene."""
    rng = np.random.default_rng(seed)
    s = float(size)
    w = max(16, int(s * 0.14))
    objects = [
        {"kind": "ball", "decoy": True, "cx": s * 0.20, "cy": s * 0.76, "w": 18, "h": 18},
        {"kind": "crate", "decoy": False, "w": w, "h": max(14, int(s * 0.12)),
         "xy": lambda t: (_bounce(s * 0.18, s * 0.78, max(0.8, s / 150), t),
                          s * 0.32 + np.sin(t / 35.0) * s * 0.035)},
        {"kind": "ball", "decoy": False, "w": max(18, int(s * 0.13)), "h": max(18, int(s * 0.13)),
         "xy": lambda t: (s * 0.96 - _bounce(s * 0.18, s * 0.78, max(0.9, s / 145), t),
                          s * 0.37 + np.sin(t / 45.0 + 1) * s * 0.035)},
        {"kind": "cone", "decoy": False, "w": max(18, int(s * 0.13)), "h": max(18, int(s * 0.15)),
         "visible": lambda t: not 200 <= t % 400 < 250,
         "xy": lambda t: (s * 0.72 + np.sin(t / 60.0) * s * 0.05,
                          _bounce(s * 0.20, s * 0.78, max(0.7, s / 170), t))},
    ]
    frames, gold = [], {}
    for t in range(n_frames):
        img = np.full((size, size, 3), 205.0) + rng.normal(0, 6, (size, size, 3))
        gts = []
        for o in objects:
            if o.get("visible") and not o["visible"](t):
                continue
            cx, cy = (o["cx"], o["cy"]) if o["decoy"] else o["xy"](t)
            m = _shape_mask(o["kind"], cx, cy, o["w"], o["h"], size)
            col = DECOY["ball"] if o["decoy"] else CLASS_COLORS[o["kind"]]
            img[m] = np.array(col) + rng.normal(0, 6, (int(m.sum()), 3))
            if not o["decoy"] and m.sum() > 20:
                gts.append({"label": o["kind"], "mask": m})
        frames.append(np.clip(img, 0, 255).astype(np.uint8))
        gold[t] = gts
    return frames, gold
