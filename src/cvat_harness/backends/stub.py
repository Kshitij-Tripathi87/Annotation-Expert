"""Deterministic stand-in models for tests and the demo. They work on the synthetic images."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from ..types import RawCandidate, VerifyRequest
from .base import register


def _colors(cfg):
    return {c.name: np.array(c.params["stub_color"], dtype=float) for c in cfg.classes
            if "stub_color" in c.params}


@register("proposer", "stub_color")
class StubColorProposer:
    """Segments by colour, then deliberately behaves like a sloppy model:
    dilates masks, jitters its own box, occasionally mislabels, and fires on clutter."""

    def __init__(self, cfg, name="stub_color", tol=60.0, dilate=2, box_jitter=6,
                 flip_rate=0.12, seed=0, **_):
        self.cfg, self.name, self.tol, self.dilate = cfg, name, tol, dilate
        self.box_jitter, self.flip_rate = box_jitter, flip_rate
        self.seed = seed
        self.colors = _colors(cfg)

    def propose(self, image, frame_index):
        rng = np.random.default_rng(self.seed * 100003 + frame_index)
        names = list(self.colors)
        out = []
        for cname, col in self.colors.items():
            dist = np.linalg.norm(image.astype(float) - col, axis=2)
            lab, n = ndi.label(dist < self.tol)
            for i in range(1, n + 1):
                m = lab == i
                area = int(m.sum())
                if area < 8:
                    continue
                d = int(rng.integers(0, self.dilate + 1))
                if d:
                    m = ndi.binary_dilation(m, iterations=d)
                ys, xs = np.where(m)
                j = self.box_jitter
                box = (int(xs.min() + rng.integers(-j, j + 1)), int(ys.min() + rng.integers(-j, j + 1)),
                       int(xs.max() + 1 + rng.integers(-j, j + 1)), int(ys.max() + 1 + rng.integers(-j, j + 1)))
                label = cname
                if rng.random() < self.flip_rate:
                    label = str(rng.choice([n_ for n_ in names if n_ != cname]))
                score = float(min(0.99, 0.35 + area / 1500.0 + rng.normal(0, 0.03)))
                out.append(RawCandidate(mask=m, score=score, label=label, source=self.name, model_box=box))
        return out


@register("verifier", "stub_color")
class StubColorVerifier:
    """Judges by mean colour inside the mask. Rejects colours that match no class."""

    def __init__(self, cfg, reject_dist=90.0, **_):
        self.colors, self.reject_dist = _colors(cfg), reject_dist

    def verify(self, req: VerifyRequest) -> dict:
        c = req.crop.reshape(-1, 3).astype(float)
        # median of the crop's most saturated pixels approximates the object colour
        sat = c.max(1) - c.min(1)
        px = c[sat >= np.percentile(sat, 60)] if len(c) else c
        mean = np.median(px, axis=0) if len(px) else np.zeros(3)
        d = {k: float(np.linalg.norm(mean - v)) for k, v in self.colors.items()}
        best = min(d, key=d.get)
        if d[best] > self.reject_dist:
            return {"class": "none", "is_whole_object": False, "boundary_quality": "wrong",
                    "occluded": False, "confidence": 0.95, "reason": "colour matches no class"}
        others = sorted(v for k, v in d.items() if k != best) or [d[best] + 100]
        margin = (others[0] - d[best]) / (others[0] + 1e-6)
        return {"class": best, "is_whole_object": True, "boundary_quality": "good",
                "occluded": False, "confidence": float(np.clip(0.5 + margin, 0, 0.99)),
                "reason": f"nearest class colour {best}"}


@register("embedder", "color_hist")
class ColorHistEmbedder:
    def __init__(self, cfg, bins=4, **_):
        self.bins = bins

    def embed(self, image):
        q = (image.reshape(-1, 3) // (256 // self.bins)).astype(int)
        idx = q[:, 0] * self.bins ** 2 + q[:, 1] * self.bins + q[:, 2]
        h = np.bincount(idx, minlength=self.bins ** 3).astype(np.float32)
        return h / (np.linalg.norm(h) + 1e-9)
