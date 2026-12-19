"""Memory layers: retrieval, exemplar bank, correction logging, rule mining."""
from __future__ import annotations

import base64
import io
from typing import Protocol

import numpy as np
from PIL import Image

from .config import OrgConfig
from .geometry import box_from_mask, box_iou, crop_with_margin, mask_iou
from .storage import Store


def png_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def from_png_b64(s: str) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB"))


class VectorIndex(Protocol):
    def search(self, query: np.ndarray, rows: list, k: int) -> list: ...


class FlatIndex:
    """Cosine search in numpy. Replace with pgvector/FAISS/etc. behind the same interface."""

    def search(self, query: np.ndarray, rows: list, k: int) -> list:
        if not rows:
            return []
        mat = np.array([r.embedding for r in rows], dtype=np.float32)
        q = np.asarray(query, dtype=np.float32)
        sims = (mat @ q) / (np.linalg.norm(mat, axis=1) * np.linalg.norm(q) + 1e-9)
        idx = np.argsort(-sims)[:k]
        return [rows[i] for i in idx]


class Retriever:
    def __init__(self, cfg: OrgConfig, store: Store, embedder, index: VectorIndex | None = None):
        self.cfg, self.store, self.embedder = cfg, store, embedder
        self.index = index or FlatIndex()

    def guidelines(self, candidate_class: str) -> list[str]:
        spec = self.cfg.spec(candidate_class)
        classes = [candidate_class] + spec.confusable
        out = []
        if spec.prompt:
            out.append(f"[definition:{candidate_class}] {spec.prompt}")
        out += [f"[{g.kind}:{g.class_name or 'global'} v{g.version}] {g.text}"
                for g in self.store.guidelines_for(classes)]
        return out

    def exemplars(self, crop: np.ndarray, candidate_class: str, k: int = 3) -> list[dict]:
        spec = self.cfg.spec(candidate_class)
        rows = self.store.exemplars([candidate_class] + spec.confusable)
        hits = self.index.search(self.embedder.embed(crop), rows, k)
        return [{"class": h.class_name, "is_negative": h.is_negative,
                 "crop": from_png_b64(h.crop_png_b64) if h.crop_png_b64 else None} for h in hits]


def add_exemplar_from_shape(store: Store, embedder, image: np.ndarray, mask: np.ndarray,
                            class_name: str, margin: float, is_negative: bool = False,
                            task: int | None = None, frame: int | None = None, quality: float = 1.0):
    crop = crop_with_margin(image, box_from_mask(mask), margin)
    if crop.size == 0:
        return None
    return store.add_exemplar(class_name=class_name, is_negative=is_negative,
                              crop_png_b64=png_b64(crop), embedding=embedder.embed(crop).tolist(),
                              quality_score=quality, source_task=task, source_frame=frame)


def categorize_corrections(predicted: list[dict], final: list[dict], iou_match: float = 0.3,
                           boundary_iou: float = 0.9) -> list[dict]:
    """Compare harness output to the human-final annotation. Shapes: {label, mask}.

    Returns rows: wrong_class, bad_boundary, extra (predicted but removed), missed (human added).
    """
    rows, used = [], set()
    for p in predicted:
        best, best_iou = None, 0.0
        for j, f in enumerate(final):
            if j in used:
                continue
            v = mask_iou(p["mask"], f["mask"])
            if v > best_iou:
                best, best_iou = j, v
        if best is None or best_iou < iou_match:
            rows.append({"category": "extra", "class_name": p["label"], "before": {"label": p["label"]},
                         "after": {}, "verdict": p.get("verdict") or {}, "_mask": p["mask"]})
            continue
        used.add(best)
        f = final[best]
        if f["label"] != p["label"]:
            rows.append({"category": "wrong_class", "class_name": f["label"],
                         "before": {"label": p["label"]}, "after": {"label": f["label"]},
                         "verdict": p.get("verdict") or {}})
        elif best_iou < boundary_iou:
            rows.append({"category": "bad_boundary", "class_name": f["label"],
                         "before": {"box": list(box_from_mask(p["mask"]))},
                         "after": {"box": list(box_from_mask(f["mask"])), "iou": round(best_iou, 3)},
                         "verdict": p.get("verdict") or {}})
    for j, f in enumerate(final):
        if j not in used:
            rows.append({"category": "missed", "class_name": f["label"], "before": {},
                         "after": {"label": f["label"]}, "verdict": {}, "_mask": f["mask"]})
    return rows


RULE_TEMPLATES = {
    "wrong_class": "Humans frequently re-label objects as '{c}'. Re-check '{c}' look-alikes against the definition before accepting another class.",
    "bad_boundary": "Boundaries for '{c}' are often corrected. Include the full visible object; exclude shadows and background.",
    "extra": "Detections labelled '{c}' are often deleted by humans. Reject partial or background regions.",
    "missed": "Humans often add '{c}' objects the system missed. Look for small, occluded or low-contrast '{c}' instances.",
}


def mine_draft_rules(store: Store, min_count: int) -> list:
    """Turn recurring corrections into DRAFT guideline entries. A person must approve them."""
    existing = {(g.class_name, g.evidence.get("category")) for g in store.list_guidelines()
                if g.source == "mined_from_corrections"}
    made = []
    for (cls, cat), n in store.correction_counts().items():
        if n >= min_count and cat in RULE_TEMPLATES and (cls, cat) not in existing:
            made.append(store.add_guideline(
                RULE_TEMPLATES[cat].format(c=cls), class_name=cls, kind="edge_case", status="draft",
                source="mined_from_corrections", evidence={"category": cat, "count": n}))
    return made
