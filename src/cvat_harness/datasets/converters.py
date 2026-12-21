"""Multi-format defense-tech dataset converters targeting CVAT canonical structures.

Supports bounded ingestion from COCO 1.0 (HBB + rotated OBB -> polygon), Pascal VOC XML,
YOLO (.yaml/.txt), Anti-UAV sequences (gt.txt / IR_label.json), DUT Anti-UAV parquet shards
(frames + xyxy boxes embedded), native CVAT XML 1.1 round-trip (including polygons with holes),
2D contextual related_images zips, 3D Option 2 archives (pcd + calibration sidecars), and
Generic TSV 1.0 audio intervals.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import math
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from .catalog import LicenseTier, TaskKind
from .validators import validate_and_normalize_pcd


@dataclass(frozen=True)
class DatasetAnnotation:
    label: str
    shape_type: str  # rectangle | polygon | tag
    points: list[float]  # [x1,y1,x2,y2] or flat polygon vertices
    track_id: str | None = None
    occluded: bool = False
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetFrame:
    index: int
    path: Path
    width: int
    height: int
    sha256: str
    annotations: list[DatasetAnnotation] = field(default_factory=list)
    related_paths: list[Path] = field(default_factory=list)
    present: bool = True  # Anti-UAV exist=0 tracking flag
    modality_hint: str = "rgb"
    source_bit_depth: int = 8
    needs_agc: bool = False


@dataclass
class DatasetSlice:
    dataset_id: str
    task_kind: TaskKind
    license_tier: LicenseTier
    labels: list[str]
    frames: list[DatasetFrame]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _probe_image(path: Path) -> tuple[int, int, str, int, bool]:
    """Return (w, h, modality, bit_depth, needs_agc); same rules as inspect_and_normalize_thermal
    without building the float32 AGC preview/percentiles the loaders never use.

    JPEGs decode at 1/4 DCT scale (modality/bit-depth/gray checks only need coarse pixels);
    reported width/height are always the original header dimensions.
    """
    with Image.open(path) as img:
        w, h = int(img.size[0]), int(img.size[1])
        if (img.format or "").upper() == "JPEG" and min(w, h) > 4:
            img.draft(img.mode, (max(1, w // 4), max(1, h // 4)))
        arr = np.asarray(img)
    if arr.size == 0:
        raise ValueError(f"Cannot probe empty image: {path}")
    is_uint16 = arr.dtype == np.uint16
    max_val = float(arr.max())
    if is_uint16:
        bits, agc = (14 if max_val <= 16383 else 16), True
    elif arr.dtype == np.uint8:
        bits, agc = 8, False
    else:
        bits, agc = (16 if max_val > 255 else 8), (max_val > 255 or arr.dtype.kind == "f")

    gray_like = arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1)
    if not gray_like and arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[..., :3]
        if rgb.dtype == np.uint8:
            r, g, b = (np.asarray(rgb[..., c], dtype=np.int16) for c in range(3))
            chroma = float(np.max(np.abs(r - g) + np.abs(g - b)))
        else:
            f = rgb.astype(np.float32)
            chroma = float(np.max(np.abs(f[..., 0] - f[..., 1]) + np.abs(f[..., 1] - f[..., 2])))
        gray_like = chroma < 2.0
    modality = "thermal_ir" if (gray_like or is_uint16) else "rgb"
    return w, h, modality, bits, agc


def _clip_xyxy(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> list[float] | None:
    cx1 = max(0.0, min(float(w), x1))
    cy1 = max(0.0, min(float(h), y1))
    cx2 = max(0.0, min(float(w), x2))
    cy2 = max(0.0, min(float(h), y2))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return [round(cx1, 2), round(cy1, 2), round(cx2, 2), round(cy2, 2)]


def _obb_to_polygon(cx: float, cy: float, bw: float, bh: float, angle_rad: float, w: int, h: int) -> list[float]:
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
    dx, dy = bw / 2.0, bh / 2.0
    corners = [(-dx, -dy), (dx, -dy), (dx, dy), (-dx, dy)]
    pts: list[float] = []
    for ox, oy in corners:
        px = max(0.0, min(float(w), cx + ox * cos_a - oy * sin_a))
        py = max(0.0, min(float(h), cy + ox * sin_a + oy * cos_a))
        pts.extend([round(px, 2), round(py, 2)])
    return pts


def load_coco_slice(
    json_path: str | Path,
    images_dir: str | Path,
    *,
    dataset_id: str = "hit_uav",
    max_frames: int = 50,
    license_tier: LicenseTier = LicenseTier.PERMISSIVE_COMMERCIAL,
    ignore_labels: tuple[str, ...] = ("DontCare",),
) -> DatasetSlice:
    """Load standard COCO 1.0 JSON (including HIT-UAV HBB or rotated OBB annotations)."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    img_root = Path(images_dir)
    cat_map = {int(c["id"]): str(c["name"]) for c in data.get("categories", [])}
    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    for ann in data.get("annotations", []):
        anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    ignore = {s.lower() for s in ignore_labels}
    frames: list[DatasetFrame] = []
    labels_seen: list[str] = [n for n in cat_map.values() if n.lower() not in ignore]
    for img_meta in data.get("images", [])[: max(1, max_frames)]:
        fpath = img_root / str(img_meta["file_name"])
        if not fpath.is_file():
            continue
        w, h, mod, bits, agc = _probe_image(fpath)
        f_anns: list[DatasetAnnotation] = []
        for ann in anns_by_img.get(int(img_meta["id"]), []):
            label = cat_map.get(int(ann["category_id"]), "")
            if not label or label.lower() in ignore:
                continue
            seg = ann.get("segmentation")
            if isinstance(seg, list) and seg and isinstance(seg[0], list) and len(seg[0]) >= 6:
                pts = [round(float(v), 2) for v in seg[0]]
                f_anns.append(DatasetAnnotation(label=label, shape_type="polygon", points=pts))
                continue
            bbox = ann.get("bbox", [])
            if len(bbox) == 5:
                # Rotated OBB [cx, cy, w, h, angle_rad] -> polygon preserves orientation cleanly.
                pts = _obb_to_polygon(*(float(v) for v in bbox), w, h)
                f_anns.append(DatasetAnnotation(label=label, shape_type="polygon", points=pts, attributes={"obb": True}))
            elif len(bbox) == 4:
                x, y, bw, bh = (float(v) for v in bbox)
                box = _clip_xyxy(x, y, x + bw, y + bh, w, h)
                if box is not None:
                    f_anns.append(DatasetAnnotation(label=label, shape_type="rectangle", points=box))
        frames.append(
            DatasetFrame(
                index=len(frames),
                path=fpath,
                width=w,
                height=h,
                sha256=_sha256_file(fpath),
                annotations=f_anns,
                modality_hint=mod,
                source_bit_depth=bits,
                needs_agc=agc,
            )
        )
    return DatasetSlice(dataset_id=dataset_id, task_kind=TaskKind.IMAGE_2D, license_tier=license_tier, labels=labels_seen, frames=frames)


def load_voc_slice(
    annotations_dir: str | Path,
    images_dir: str | Path,
    *,
    dataset_id: str = "hit_uav",
    max_frames: int = 50,
    license_tier: LicenseTier = LicenseTier.PERMISSIVE_COMMERCIAL,
    ignore_labels: tuple[str, ...] = ("DontCare",),
) -> DatasetSlice:
    """Load Pascal VOC XML bounding-box annotations (filtering DontCare by default)."""
    ann_root = Path(annotations_dir)
    img_root = Path(images_dir)
    ignore = {s.lower() for s in ignore_labels}
    frames: list[DatasetFrame] = []
    label_set: list[str] = []
    for xml_path in sorted(ann_root.glob("*.xml"))[: max(1, max_frames)]:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        filename = (root.findtext("filename") or "").strip()
        fpath = img_root / filename if filename else next(iter(sorted(img_root.glob(f"{xml_path.stem}.*"))), Path(""))
        if not fpath.is_file():
            continue
        w, h, mod, bits, agc = _probe_image(fpath)
        f_anns: list[DatasetAnnotation] = []
        for obj in root.findall("object"):
            label = (obj.findtext("name") or "").strip()
            if not label or label.lower() in ignore:
                continue
            if label not in label_set:
                label_set.append(label)
            bnd = obj.find("bndbox")
            if bnd is None:
                continue
            box = _clip_xyxy(
                float(bnd.findtext("xmin") or 0),
                float(bnd.findtext("ymin") or 0),
                float(bnd.findtext("xmax") or 0),
                float(bnd.findtext("ymax") or 0),
                w,
                h,
            )
            if box is not None:
                difficult = (obj.findtext("difficult") or "0").strip() == "1"
                f_anns.append(
                    DatasetAnnotation(
                        label=label,
                        shape_type="rectangle",
                        points=box,
                        attributes={"difficult": difficult},
                    )
                )
        frames.append(
            DatasetFrame(
                index=len(frames),
                path=fpath,
                width=w,
                height=h,
                sha256=_sha256_file(fpath),
                annotations=f_anns,
                modality_hint=mod,
                source_bit_depth=bits,
                needs_agc=agc,
            )
        )
    return DatasetSlice(dataset_id=dataset_id, task_kind=TaskKind.IMAGE_2D, license_tier=license_tier, labels=label_set, frames=frames)


def load_yolo_slice(
    root_dir: str | Path,
    *,
    dataset_id: str = "military_uav_yolo",
    split: str = "images",
    max_frames: int = 50,
    license_tier: LicenseTier = LicenseTier.RESEARCH_VERIFY,
) -> DatasetSlice:
    """Load YOLO / Ultralytics dataset slice using data.yaml or classes.txt."""
    base = Path(root_dir)
    names: dict[int, str] = {}
    yaml_path = base / "data.yaml"
    classes_path = base / "classes.txt"
    if yaml_path.is_file():
        meta = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        raw_names = meta.get("names", {})
        if isinstance(raw_names, list):
            names = {i: str(v) for i, v in enumerate(raw_names)}
        elif isinstance(raw_names, dict):
            names = {int(k): str(v) for k, v in raw_names.items()}
    elif classes_path.is_file():
        lines = [ln.strip() for ln in classes_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        names = {i: ln for i, ln in enumerate(lines)}

    img_dir = base / split if (base / split).is_dir() else (base / "images" if (base / "images").is_dir() else base)
    lbl_dir = base / "labels" if (base / "labels").is_dir() else img_dir
    img_paths = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
    frames: list[DatasetFrame] = []
    for fpath in img_paths[: max(1, max_frames)]:
        w, h, mod, bits, agc = _probe_image(fpath)
        txt = lbl_dir / f"{fpath.stem}.txt"
        if not txt.is_file():
            txt = fpath.with_suffix(".txt")
        f_anns: list[DatasetAnnotation] = []
        if txt.is_file():
            for line in txt.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cid = int(parts[0])
                label = names.get(cid, f"class_{cid}")
                if cid not in names:
                    names[cid] = label
                if len(parts) == 5:
                    cx, cy, bw, bh = (float(v) for v in parts[1:5])
                    box = _clip_xyxy((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h, w, h)
                    if box is not None:
                        f_anns.append(DatasetAnnotation(label=label, shape_type="rectangle", points=box))
                elif len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
                    coords = [float(v) for v in parts[1:]]
                    pts = [round(c * (w if i % 2 == 0 else h), 2) for i, c in enumerate(coords)]
                    f_anns.append(DatasetAnnotation(label=label, shape_type="polygon", points=pts))
        frames.append(
            DatasetFrame(
                index=len(frames),
                path=fpath,
                width=w,
                height=h,
                sha256=_sha256_file(fpath),
                annotations=f_anns,
                modality_hint=mod,
                source_bit_depth=bits,
                needs_agc=agc,
            )
        )
    return DatasetSlice(dataset_id=dataset_id, task_kind=TaskKind.IMAGE_2D, license_tier=license_tier, labels=list(names.values()), frames=frames)


def load_anti_uav_sequence(
    seq_dir: str | Path,
    *,
    dataset_id: str = "anti_uav",
    max_frames: int = 60,
    license_tier: LicenseTier = LicenseTier.RESEARCH_VERIFY,
) -> DatasetSlice:
    """Load Anti-UAV IR_label.json or gt.txt sequence preserving exist=0 occlusion frames."""
    base = Path(seq_dir)
    img_paths = sorted(p for p in base.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"})
    json_path = base / "IR_label.json"
    gt_path = base / "gt.txt"

    exists: list[int] = [1] * len(img_paths)
    rects: list[list[float]] = []
    if json_path.is_file():
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        exists = [int(v) for v in meta.get("exist", [])]
        rects = [list(r) for r in meta.get("gt_rect", [])]
    elif gt_path.is_file():
        for line in gt_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            vals = [float(v) for v in line.replace("\t", ",").split(",")]
            if len(vals) >= 4:
                rects.append(vals[:4])
        exists = [1 if (r[2] > 0 and r[3] > 0) else 0 for r in rects]

    frames: list[DatasetFrame] = []
    for i, fpath in enumerate(img_paths[: max(1, max_frames)]):
        w, h, mod, bits, agc = _probe_image(fpath)
        present = bool(exists[i]) if i < len(exists) else False
        f_anns: list[DatasetAnnotation] = []
        if present and i < len(rects) and len(rects[i]) == 4:
            x, y, bw, bh = (float(v) for v in rects[i])
            box = _clip_xyxy(x, y, x + bw, y + bh, w, h)
            if box is not None:
                f_anns.append(DatasetAnnotation(label="drone", shape_type="rectangle", points=box, track_id="0"))
        frames.append(
            DatasetFrame(
                index=i,
                path=fpath,
                width=w,
                height=h,
                sha256=_sha256_file(fpath),
                annotations=f_anns,
                present=present,
                modality_hint=mod,
                source_bit_depth=bits,
                needs_agc=agc,
            )
        )
    return DatasetSlice(dataset_id=dataset_id, task_kind=TaskKind.VIDEO, license_tier=license_tier, labels=["drone"], frames=frames)


def _parse_dut_objects(raw: Any) -> tuple[list[list[float]], list[int]]:
    """Parse DUT ``objects`` (Python-repr string or decoded struct) into xyxy boxes + category ids."""
    if raw is None:
        return [], []
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return [], []
        try:
            raw = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            raise ValueError("DUT objects column is not a parseable bbox/category mapping") from None
    if not isinstance(raw, dict):
        return [], []
    boxes: list[list[float]] = []
    for item in raw.get("bbox") or []:
        try:
            coords = [float(v) for v in item]
        except (TypeError, ValueError):
            continue
        if len(coords) >= 4:
            boxes.append(coords[:4])
    cats: list[int] = []
    for item in raw.get("category") or []:
        try:
            cats.append(int(item))
        except (TypeError, ValueError):
            cats.append(0)
    return boxes, cats


def _dut_payload(image: Any, shard: Path) -> tuple[bytes | None, str]:
    """Return embedded frame bytes, falling back to an ``image.path`` relative to the shard."""
    payload: Any = None
    rel = ""
    if isinstance(image, dict):
        payload = image.get("bytes")
        rel = str(image.get("path") or "")
    if isinstance(payload, (bytes, bytearray)) and payload:
        return bytes(payload), rel
    if rel:
        candidate = Path(rel)
        if not candidate.is_absolute():
            candidate = shard.parent / rel
        if candidate.is_file():
            return candidate.read_bytes(), rel
    return None, rel


def _sniff_image_ext(payload: bytes) -> str:
    try:
        with Image.open(io.BytesIO(payload)) as img:
            fmt = (img.format or "").upper()
    except Exception:
        fmt = ""
    return {"PNG": ".png", "JPEG": ".jpg", "JPG": ".jpg", "BMP": ".bmp", "TIFF": ".tif", "WEBP": ".webp"}.get(fmt, ".jpg")


def load_dut_parquet_slice(
    source: str | Path,
    *,
    dataset_id: str = "dut_anti_uav",
    max_frames: int = 50,
    license_tier: LicenseTier = LicenseTier.PERMISSIVE_COMMERCIAL,
    frames_dir: str | Path | None = None,
    label_map: dict[int, str] | None = None,
    shard_glob: str = "**/*.parquet",
) -> DatasetSlice:
    """Load DUT Anti-UAV HuggingFace detection parquet shards (frames + xyxy boxes embedded).

    Rows carry the JPEG/PNG payload in ``image.bytes`` (``image.path`` is a fallback) and
    ``objects`` as a Python-repr string like ``{'bbox': [[x1,y1,x2,y2]], 'category': [0]}``.
    Frames are materialized to disk because the canonical ``DatasetFrame`` is path-backed;
    the default ``<shard dir>/frames`` keeps val/test apart because both reuse image IDs.
    Requires the optional ``pyarrow`` dependency (``pip install "cvat-harness[parquet]"``).
    """
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise ImportError(
            'DUT parquet loading requires pyarrow: pip install "cvat-harness[parquet]"'
        ) from None

    base = Path(source)
    if base.is_file():
        shards = [base]
    elif base.is_dir():
        shards = sorted(p for p in base.glob(shard_glob) if p.is_file())
    else:
        raise FileNotFoundError(f"Parquet source not found: {base}")
    if not shards:
        raise FileNotFoundError(f"No parquet shards found under {base}")

    mapping = {int(k): str(v) for k, v in (label_map or {0: "drone"}).items()}
    frames: list[DatasetFrame] = []
    labels_seen: list[str] = []

    for shard in shards:
        if len(frames) >= max_frames:
            break
        out_dir = Path(frames_dir) if frames_dir is not None else shard.parent / "frames"
        table = pq.read_table(shard, columns=["image_id", "image", "width", "height", "objects"])
        rows = sorted(table.to_pylist(), key=lambda r: str(r.get("image_id", "")))
        for row in rows:
            if len(frames) >= max_frames:
                break
            payload, _rel = _dut_payload(row.get("image"), shard)
            if payload is None:
                continue
            stem = str(row.get("image_id") or f"frame_{len(frames):05d}").strip() or f"frame_{len(frames):05d}"
            fpath = out_dir / f"{stem}{_sniff_image_ext(payload)}"
            fpath.parent.mkdir(parents=True, exist_ok=True)
            if not fpath.is_file() or fpath.stat().st_size != len(payload):
                fpath.write_bytes(payload)
            w, h, mod, bits, agc = _probe_image(fpath)
            f_anns: list[DatasetAnnotation] = []
            boxes, cats = _parse_dut_objects(row.get("objects"))
            for idx, (x1, y1, x2, y2) in enumerate(boxes):
                cid = cats[idx] if idx < len(cats) else 0
                label = mapping.get(cid, f"class_{cid}")
                box = _clip_xyxy(x1, y1, x2, y2, w, h)
                if box is None:
                    continue
                if label not in labels_seen:
                    labels_seen.append(label)
                f_anns.append(DatasetAnnotation(label=label, shape_type="rectangle", points=box))
            frames.append(
                DatasetFrame(
                    index=len(frames),
                    path=fpath,
                    width=w,
                    height=h,
                    sha256=hashlib.sha256(payload).hexdigest(),
                    annotations=f_anns,
                    modality_hint=mod,
                    source_bit_depth=bits,
                    needs_agc=agc,
                )
            )
    if not labels_seen:
        labels_seen = list(dict.fromkeys(mapping.values()))
    return DatasetSlice(dataset_id=dataset_id, task_kind=TaskKind.IMAGE_2D, license_tier=license_tier, labels=labels_seen, frames=frames)


def export_cvat_xml_1_1(slice_data: DatasetSlice, *, task_name: str | None = None) -> str:
    """Export a DatasetSlice to lossless CVAT XML 1.1 (supporting boxes, polygons with holes, tracks)."""
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "name").text = task_name or slice_data.dataset_id
    ET.SubElement(task, "size").text = str(len(slice_data.frames))
    ET.SubElement(task, "mode").text = "interpolation" if slice_data.task_kind == TaskKind.VIDEO else "annotation"
    labels_el = ET.SubElement(task, "labels")
    for lbl in slice_data.labels:
        l_el = ET.SubElement(labels_el, "label")
        ET.SubElement(l_el, "name").text = lbl

    if slice_data.task_kind == TaskKind.VIDEO:
        tracks: dict[str, list[tuple[DatasetFrame, DatasetAnnotation]]] = {}
        for frame in slice_data.frames:
            for ann in frame.annotations:
                tid = ann.track_id or "0"
                tracks.setdefault(f"{ann.label}:{tid}", []).append((frame, ann))
        for idx, (key, items) in enumerate(tracks.items()):
            lbl = key.split(":", 1)[0]
            tr = ET.SubElement(root, "track", id=str(idx), label=lbl, source="manual")
            for frame, ann in items:
                if ann.shape_type == "rectangle":
                    x1, y1, x2, y2 = ann.points[:4]
                    ET.SubElement(
                        tr,
                        "box",
                        frame=str(frame.index),
                        outside="0",
                        occluded=str(int(ann.occluded)),
                        keyframe="1",
                        xtl=f"{x1:.2f}",
                        ytl=f"{y1:.2f}",
                        xbr=f"{x2:.2f}",
                        ybr=f"{y2:.2f}",
                    )
                elif ann.shape_type == "polygon":
                    pts_str = ";".join(f"{ann.points[i]:.2f},{ann.points[i+1]:.2f}" for i in range(0, len(ann.points), 2))
                    ET.SubElement(
                        tr,
                        "polygon",
                        frame=str(frame.index),
                        outside="0",
                        occluded=str(int(ann.occluded)),
                        keyframe="1",
                        points=pts_str,
                    )
    else:
        for frame in slice_data.frames:
            img_el = ET.SubElement(
                root,
                "image",
                id=str(frame.index),
                name=frame.path.name,
                width=str(frame.width),
                height=str(frame.height),
            )
            for ann in frame.annotations:
                if ann.shape_type == "rectangle":
                    x1, y1, x2, y2 = ann.points[:4]
                    ET.SubElement(
                        img_el,
                        "box",
                        label=ann.label,
                        occluded=str(int(ann.occluded)),
                        source="manual",
                        xtl=f"{x1:.2f}",
                        ytl=f"{y1:.2f}",
                        xbr=f"{x2:.2f}",
                        ybr=f"{y2:.2f}",
                    )
                elif ann.shape_type == "polygon":
                    pts_str = ";".join(f"{ann.points[i]:.2f},{ann.points[i+1]:.2f}" for i in range(0, len(ann.points), 2))
                    ET.SubElement(
                        img_el,
                        "polygon",
                        label=ann.label,
                        occluded=str(int(ann.occluded)),
                        source="manual",
                        points=pts_str,
                    )
                elif ann.shape_type == "tag":
                    ET.SubElement(img_el, "tag", label=ann.label, source="manual")
    return ET.tostring(root, encoding="unicode")


def load_cvat_xml_1_1(xml_text_or_path: str | Path) -> dict[str, Any]:
    """Parse CVAT XML 1.1 annotations cleanly (for native IPID/B3D round-trip validation)."""
    if isinstance(xml_text_or_path, Path) or ("\n" not in str(xml_text_or_path) and Path(xml_text_or_path).is_file()):
        raw = Path(xml_text_or_path).read_text(encoding="utf-8")
    else:
        raw = str(xml_text_or_path)
    root = ET.fromstring(raw)
    labels = [el.text.strip() for el in root.findall("./meta/task/labels/label/name") if el.text]
    images = []
    for img in root.findall("./image"):
        shapes = []
        for box in img.findall("./box"):
            shapes.append({
                "type": "rectangle",
                "label": box.attrib["label"],
                "points": [float(box.attrib["xtl"]), float(box.attrib["ytl"]), float(box.attrib["xbr"]), float(box.attrib["ybr"])],
            })
        for poly in img.findall("./polygon"):
            pts = [float(v) for pair in poly.attrib["points"].split(";") for v in pair.split(",")]
            shapes.append({"type": "polygon", "label": poly.attrib["label"], "points": pts})
        for tag in img.findall("./tag"):
            shapes.append({"type": "tag", "label": tag.attrib["label"], "points": []})
        images.append({"id": int(img.attrib["id"]), "name": img.attrib["name"], "shapes": shapes})
    tracks = []
    for tr in root.findall("./track"):
        items = []
        for child in tr:
            if child.tag == "box":
                items.append({
                    "type": "rectangle",
                    "frame": int(child.attrib["frame"]),
                    "points": [float(child.attrib["xtl"]), float(child.attrib["ytl"]), float(child.attrib["xbr"]), float(child.attrib["ybr"])],
                })
            elif child.tag == "polygon":
                pts = [float(v) for pair in child.attrib["points"].split(";") for v in pair.split(",")]
                items.append({"type": "polygon", "frame": int(child.attrib["frame"]), "points": pts})
        tracks.append({"id": tr.attrib["id"], "label": tr.attrib["label"], "shapes": items})
    return {"version": (root.findtext("version") or "").strip(), "labels": labels, "images": images, "tracks": tracks}


def build_2d_contextual_zip(
    primary_to_contexts: list[tuple[Path, list[Path]]],
    output_zip: str | Path,
) -> Path:
    """Package paired 2D RGB-T / multiband frames using CVAT's related_images/{name}/ layout."""
    out = Path(output_zip)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for primary, contexts in primary_to_contexts:
            if len(contexts) > 12:
                raise ValueError(f"CVAT allows at most 12 contextual images per frame; got {len(contexts)} for {primary.name}")
            zf.write(primary, arcname=primary.name)
            for ctx in contexts:
                zf.write(ctx, arcname=f"related_images/{primary.name}/{ctx.name}")
    return out


def build_3d_option2_zip(
    entries: list[dict[str, Any]],
    output_zip: str | Path,
) -> tuple[Path, list[dict[str, Any]]]:
    """Build CVAT 3D Default Option 2 zip normalizing every .pcd and checking calibration matrices.

    Each entry expects: {"stem": str, "pcd": Path, "contexts": [{"image": Path, "intrinsic_matrix": ..., "extrinsic_matrix": ...}]}
    """
    out = Path(output_zip)
    reports: list[dict[str, Any]] = []
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for entry in entries:
            stem = str(entry["stem"])
            pcd_bytes, report = validate_and_normalize_pcd(entry["pcd"])
            reports.append({"stem": stem, **report})
            zf.writestr(f"data/{stem}/{stem}.pcd", pcd_bytes)
            contexts = entry.get("contexts", [])
            if len(contexts) > 12:
                raise ValueError(f"CVAT allows at most 12 3D contextual images per cloud; got {len(contexts)}")
            for ctx in contexts:
                img_path = Path(ctx["image"])
                zf.write(img_path, arcname=f"data/{stem}/{img_path.name}")
                k = np.asarray(ctx["intrinsic_matrix"], dtype=np.float64)
                e = np.asarray(ctx["extrinsic_matrix"], dtype=np.float64)
                if k.shape != (3, 3) or not np.all(np.isfinite(k)) or abs(float(np.linalg.det(k))) <= 1e-6:
                    raise ValueError(f"{stem}/{img_path.name}: intrinsic_matrix must be finite and invertible 3x3")
                if e.shape not in {(3, 4), (4, 4)} or not np.all(np.isfinite(e)):
                    raise ValueError(f"{stem}/{img_path.name}: extrinsic_matrix must be finite 3x4 or 4x4")
                sidecar = {
                    "intrinsic_matrix": k.tolist(),
                    "extrinsic_matrix": e[:3, :4].tolist(),
                }
                zf.writestr(f"data/{stem}/{img_path.name}.json", json.dumps(sidecar, indent=2))
    return out, reports


def export_generic_tsv_audio(intervals: list[dict[str, Any]]) -> str:
    """Export 1D audio intervals (e.g., ITU ARIS Acoustic Drone) in CVAT Generic TSV 1.0 format."""
    lines = ["start\tend\tlabel"]
    for item in intervals:
        start = float(item["start"])
        end = float(item["end"])
        label = str(item["label"]).replace("\t", " ")
        if end <= start or start < 0:
            raise ValueError(f"Invalid audio interval ({start}, {end})")
        lines.append(f"{start:.3f}\t{end:.3f}\t{label}")
    return "\n".join(lines) + "\n"
