"""Ingestion safety validators for multi-sensor defense-tech CVAT datasets.

Guards against the sharpest documented CVAT multi-sensor failure modes:
1. Blank 3D LiDAR scenes caused by SIZE 8 doubles, ASCII colors, 0-255 integer intensities, or NaNs.
2. Mismatched 3D .pcd / related_images stems and singular/non-invertible 3x3 calibration matrices.
3. Radiometric 14-bit / 16-bit thermal TIFF frames passed raw into 8-bit browser/VLM canvases.
4. Mixed 2D and 3D primary media in the same CVAT task.
5. Non-commercial dataset promotion into commercial outputs.
"""
from __future__ import annotations

import hashlib
import io
import json
import struct
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .catalog import LicenseTier, TaskKind

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
_POINTCLOUD_EXTS = {".pcd", ".bin"}
_AUDIO_EXTS = {".wav", ".flac", ".ogg"}


class LicensePolicyError(PermissionError):
    """Raised when a non-commercial or unknown-license dataset is routed to a commercial target."""


def assert_license_allowed(license_tier: LicenseTier | str | None, *, commercial_target: bool) -> None:
    """Enforce commercial vs non-commercial/unknown segregation across ingestion and export."""
    raw = license_tier.value if isinstance(license_tier, LicenseTier) else str(license_tier or "").strip().lower()
    if not raw or raw == "unknown":
        if commercial_target:
            raise LicensePolicyError(
                "Dataset license tier 'unknown' cannot be exported or promoted to a commercial target"
            )
        return
    try:
        tier = LicenseTier(raw)
    except ValueError:
        if commercial_target:
            raise LicensePolicyError(
                f"Unrecognized dataset license tier {raw!r} cannot be exported or promoted to a commercial target"
            ) from None
        return
    if commercial_target and tier != LicenseTier.PERMISSIVE_COMMERCIAL:
        raise LicensePolicyError(
            f"Dataset license tier {tier.value!r} cannot be exported or promoted to a commercial target"
        )


@dataclass(frozen=True)
class ConversionReport:
    """Loss-aware validation and conversion outcome for a single ingested file."""

    source_name: str
    file_sha256: str
    media_kind: str
    status: str  # "ok" | "converted_with_loss" | "quarantined"
    reason_code: str
    detail: str
    conversion_losses: tuple[str, ...] = ()


def validate_file_for_ingestion(
    filename: str,
    raw: bytes,
    *,
    expected_kind: TaskKind | None = None,
) -> tuple[bytes | None, ConversionReport]:
    """Validate one raw uploaded file, perform loss-aware conversion where supported, or quarantine."""
    digest = hashlib.sha256(raw).hexdigest()
    name = Path(filename or "unnamed").name
    ext = Path(name).suffix.lower()
    if not raw:
        return None, ConversionReport(
            source_name=name,
            file_sha256=digest,
            media_kind="unknown",
            status="quarantined",
            reason_code="empty_file",
            detail="Uploaded file is empty (0 bytes).",
        )
    if ext == ".pcd":
        if expected_kind is not None and expected_kind != TaskKind.LIDAR_3D:
            return None, ConversionReport(
                source_name=name,
                file_sha256=digest,
                media_kind="3d",
                status="quarantined",
                reason_code="media_kind_mismatch",
                detail=f"Expected {expected_kind.value} media, received 3D .pcd file.",
            )
        try:
            normalized, meta = validate_and_normalize_pcd(raw)
        except Exception as exc:
            return None, ConversionReport(
                source_name=name,
                file_sha256=digest,
                media_kind="3d",
                status="quarantined",
                reason_code="malformed_pcd",
                detail=f"PCD validation failed: {exc}",
            )
        losses = tuple(str(x) for x in meta.get("issues_fixed", []))
        return normalized, ConversionReport(
            source_name=name,
            file_sha256=digest,
            media_kind="3d",
            status="converted_with_loss" if losses else "ok",
            reason_code="normalized_pcd" if losses else "valid_pcd",
            detail=f"{meta['output_points']}/{meta['input_points']} points retained.",
            conversion_losses=losses,
        )
    if ext in _IMAGE_EXTS:
        if expected_kind is not None and expected_kind not in {TaskKind.IMAGE_2D, TaskKind.VIDEO}:
            return None, ConversionReport(
                source_name=name,
                file_sha256=digest,
                media_kind="2d",
                status="quarantined",
                reason_code="media_kind_mismatch",
                detail=f"Expected {expected_kind.value} media, received 2D image {ext}.",
            )
        try:
            from PIL import Image

            with Image.open(io.BytesIO(raw)) as img:
                img.verify()
        except Exception as exc:
            return None, ConversionReport(
                source_name=name,
                file_sha256=digest,
                media_kind="2d",
                status="quarantined",
                reason_code="malformed_image",
                detail=f"Image header/data validation failed: {exc}",
            )
        return raw, ConversionReport(
            source_name=name,
            file_sha256=digest,
            media_kind="2d",
            status="ok",
            reason_code="valid_image",
            detail=f"Validated {ext} image.",
        )
    if ext in _AUDIO_EXTS:
        if expected_kind is not None and expected_kind != TaskKind.AUDIO_1D:
            return None, ConversionReport(
                source_name=name,
                file_sha256=digest,
                media_kind="audio",
                status="quarantined",
                reason_code="media_kind_mismatch",
                detail=f"Expected {expected_kind.value} media, received audio {ext}.",
            )
        if ext == ".wav":
            try:
                with wave.open(io.BytesIO(raw), "rb") as wav:
                    if wav.getnframes() <= 0 or wav.getframerate() <= 0:
                        raise ValueError("empty audio stream")
            except Exception as exc:
                return None, ConversionReport(
                    source_name=name,
                    file_sha256=digest,
                    media_kind="audio",
                    status="quarantined",
                    reason_code="malformed_audio",
                    detail=f"WAV validation failed: {exc}",
                )
        return raw, ConversionReport(
            source_name=name,
            file_sha256=digest,
            media_kind="audio",
            status="ok",
            reason_code="valid_audio",
            detail=f"Validated {ext} audio file.",
        )
    return None, ConversionReport(
        source_name=name,
        file_sha256=digest,
        media_kind="unknown",
        status="quarantined",
        reason_code="unsupported_format",
        detail=f"Unsupported file extension {ext or '<none>'!r}; file quarantined for manual inspection.",
    )


def assert_homogeneous_task_media(paths: list[Path | str], expected_kind: TaskKind | None = None) -> TaskKind:
    """Reject CVAT tasks that mix 2D images and 3D point clouds as primary media."""
    has_2d = False
    has_3d = False
    has_audio = False
    for raw in paths:
        ext = Path(raw).suffix.lower()
        if ext in _IMAGE_EXTS:
            has_2d = True
        elif ext in _POINTCLOUD_EXTS:
            has_3d = True
        elif ext in {".wav", ".flac", ".ogg"}:
            has_audio = True
    kinds = sum((has_2d, has_3d, has_audio))
    if kinds == 0:
        raise ValueError("No supported primary media files found")
    if kinds > 1:
        raise ValueError("CVAT prohibits mixing 2D images, 3D point clouds, and audio in one primary task")
    detected = TaskKind.LIDAR_3D if has_3d else (TaskKind.AUDIO_1D if has_audio else TaskKind.IMAGE_2D)
    if expected_kind is not None and not (expected_kind == TaskKind.VIDEO and detected == TaskKind.IMAGE_2D):
        if detected != expected_kind:
            raise ValueError(f"Task declares {expected_kind.value} media but files are {detected.value}")
    return detected


@dataclass(frozen=True)
class ThermalInspection:
    source_dtype: str
    bit_depth: int
    is_thermal_like: bool
    needs_agc: bool
    min_val: float
    max_val: float
    p2: float
    p98: float
    normalized_u8: np.ndarray


def inspect_and_normalize_thermal(image: np.ndarray) -> ThermalInspection:
    """Detect uint16 / 14-bit radiometric thermal frames and compute deterministic AGC uint8 preview."""
    arr = np.asarray(image)
    if arr.size == 0:
        raise ValueError("Cannot inspect empty image array")
    is_uint16 = arr.dtype == np.uint16
    min_val = float(arr.min())
    max_val = float(arr.max())
    if is_uint16:
        bit_depth = 14 if max_val <= 16383 else 16
        needs_agc = True
    elif arr.dtype == np.uint8:
        bit_depth = 8
        needs_agc = False
    else:
        bit_depth = 16 if max_val > 255 else 8
        needs_agc = max_val > 255 or arr.dtype.kind == "f"

    gray_like = arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1)
    if not gray_like and arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[..., :3].astype(np.float32)
        chroma = float(np.max(np.abs(rgb[..., 0] - rgb[..., 1]) + np.abs(rgb[..., 1] - rgb[..., 2])))
        gray_like = chroma < 2.0

    flat = arr.astype(np.float32)
    p2 = float(np.percentile(flat, 2))
    p98 = float(np.percentile(flat, 98))
    if needs_agc:
        span = max(p98 - p2, 1e-6)
        scaled = np.clip((flat - p2) / span, 0.0, 1.0) * 255.0
        u8 = np.rint(scaled).astype(np.uint8)
    else:
        u8 = np.clip(flat, 0.0, 255.0).astype(np.uint8)
    if u8.ndim == 2:
        u8_rgb = np.stack([u8, u8, u8], axis=-1)
    elif u8.ndim == 3 and u8.shape[2] == 1:
        u8_rgb = np.repeat(u8, 3, axis=-1)
    else:
        u8_rgb = u8[..., :3]

    return ThermalInspection(
        source_dtype=str(arr.dtype),
        bit_depth=bit_depth,
        is_thermal_like=bool(gray_like or is_uint16),
        needs_agc=needs_agc,
        min_val=min_val,
        max_val=max_val,
        p2=p2,
        p98=p98,
        normalized_u8=u8_rgb,
    )


def _parse_pcd(raw: bytes) -> tuple[dict[str, str], list[str], np.ndarray]:
    marker = b"\nDATA "
    idx = raw.find(marker)
    if idx == -1:
        raise ValueError("Invalid PCD file: missing DATA header")
    eol = raw.find(b"\n", idx + 1)
    if eol == -1:
        raise ValueError("Invalid PCD file: incomplete DATA line")
    header_text = raw[:eol].decode("ascii", errors="strict")
    headers: dict[str, str] = {}
    for line in header_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split(None, 1)
        if len(parts) == 2:
            headers[parts[0].upper()] = parts[1].strip()
    data_mode = headers.get("DATA", "").lower()
    fields = headers.get("FIELDS", "").split()
    sizes = [int(v) for v in headers.get("SIZE", "").split()]
    types = [v.upper() for v in headers.get("TYPE", "").split()]
    counts = [int(v) for v in headers.get("COUNT", " ".join(["1"] * len(fields))).split()]
    if not fields or len(sizes) != len(fields) or len(types) != len(fields):
        raise ValueError("Malformed PCD FIELDS/SIZE/TYPE headers")
    if any(c != 1 for c in counts):
        raise ValueError("Only scalar PCD fields (COUNT 1) are supported")
    body = raw[eol + 1 :]
    if data_mode == "ascii":
        rows = []
        for line in body.decode("ascii", errors="strict").splitlines():
            s = line.strip()
            if not s:
                continue
            vals = [float(tok) for tok in s.split()]
            if len(vals) != len(fields):
                raise ValueError("PCD ASCII row width does not match FIELDS")
            rows.append(vals)
        arr = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, len(fields)), dtype=np.float64)
        return headers, fields, arr
    if data_mode == "binary":
        dtype_map = {("F", 4): "<f4", ("F", 8): "<f8", ("U", 1): "<u1", ("U", 2): "<u2", ("U", 4): "<u4", ("I", 4): "<i4"}
        struct_parts = []
        for typ, sz in zip(types, sizes):
            key = (typ, sz)
            if key not in dtype_map:
                raise ValueError(f"Unsupported binary PCD field type/size: {key}")
            struct_parts.append(dtype_map[key])
        rec_dtype = np.dtype([(name, dt) for name, dt in zip(fields, struct_parts)])
        if len(body) % rec_dtype.itemsize != 0:
            raise ValueError("Binary PCD payload length is not aligned to record size")
        structured = np.frombuffer(body, dtype=rec_dtype)
        arr = np.column_stack([structured[name].astype(np.float64) for name in fields]) if len(structured) else np.zeros((0, len(fields)), dtype=np.float64)
        return headers, fields, arr
    raise ValueError(f"Unsupported PCD DATA mode: {data_mode!r}")


def validate_and_normalize_pcd(
    raw_or_path: bytes | str | Path,
    *,
    output_path: str | Path | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Sanitize a .pcd file for CVAT three.js PCDLoader compatibility.

    Converts SIZE 8 doubles, ASCII rows/colors, and 0-255 integer intensities into binary
    float32 (SIZE 4, TYPE F), strips NaN/Inf points, and clamps/scales intensity to [0.0, 1.0].
    """
    raw = raw_or_path if isinstance(raw_or_path, (bytes, bytearray)) else Path(raw_or_path).read_bytes()
    headers, fields, arr = _parse_pcd(bytes(raw))
    field_idx = {name.lower(): i for i, name in enumerate(fields)}
    if not {"x", "y", "z"}.issubset(field_idx):
        raise ValueError("PCD file must contain x, y, and z fields")

    issues: list[str] = []
    sizes = [int(v) for v in headers.get("SIZE", "").split()]
    types = [v.upper() for v in headers.get("TYPE", "").split()]
    if any(sz == 8 or t == "D" for sz, t in zip(sizes, types)):
        issues.append("normalized_float64_to_float32")
    if headers.get("DATA", "").lower() == "ascii":
        issues.append("converted_ascii_to_binary")
    if "rgb" in field_idx or "rgba" in field_idx:
        issues.append("dropped_ascii_color_field")

    xyz = arr[:, [field_idx["x"], field_idx["y"], field_idx["z"]]].astype(np.float64)
    valid = np.all(np.isfinite(xyz), axis=1)
    dropped_nan = int((~valid).sum())
    if dropped_nan:
        issues.append(f"stripped_non_finite_points:{dropped_nan}")
    xyz = xyz[valid].astype(np.float32)

    has_intensity = "intensity" in field_idx
    if has_intensity:
        inten = arr[valid, field_idx["intensity"]].astype(np.float64)
        inten = np.nan_to_num(inten, nan=0.0, posinf=1.0, neginf=0.0)
        if inten.size and float(inten.max()) > 1.0:
            inten = inten / 255.0
            issues.append("scaled_intensity_to_unit_range")
        inten_f32 = np.clip(inten, 0.0, 1.0).astype(np.float32)
        out_arr = np.column_stack([xyz, inten_f32]).astype("<f4")
        out_fields = "x y z intensity"
        out_size = "4 4 4 4"
        out_type = "F F F F"
        out_count = "1 1 1 1"
    else:
        out_arr = xyz.astype("<f4")
        out_fields = "x y z"
        out_size = "4 4 4"
        out_type = "F F F"
        out_count = "1 1 1"

    n_pts = int(out_arr.shape[0])
    header = (
        "# .PCD v0.7 - CVAT-HARNESS normalized float32 binary\n"
        "VERSION 0.7\n"
        f"FIELDS {out_fields}\n"
        f"SIZE {out_size}\n"
        f"TYPE {out_type}\n"
        f"COUNT {out_count}\n"
        f"WIDTH {n_pts}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n_pts}\n"
        "DATA binary\n"
    ).encode("ascii")
    payload = header + out_arr.tobytes()
    if output_path is not None:
        Path(output_path).write_bytes(payload)
    # Sanity verify binary header size matches exactly.
    expected_len = n_pts * (4 if has_intensity else 3) * struct.calcsize("<f")
    assert len(payload) - len(header) == expected_len
    return payload, {
        "input_points": int(arr.shape[0]),
        "output_points": n_pts,
        "dropped_non_finite": dropped_nan,
        "has_intensity": has_intensity,
        "issues_fixed": issues,
    }


def validate_3d_archive_sidecars(root_dir: str | Path) -> list[str]:
    """Validate 3D .pcd stem parity and invertible 3x3 intrinsic + 3x4 extrinsic JSON sidecars."""
    base = Path(root_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"3D archive directory not found: {base}")
    pcd_files = sorted(base.rglob("*.pcd"))
    if not pcd_files:
        raise ValueError(f"No .pcd point clouds found under {base}")

    warnings: list[str] = []
    for pcd in pcd_files:
        stem = pcd.stem
        # Accept either Option 2 (same folder sidecar JSONs) or Velodyne related_images/{stem}_pcd/
        rel_dir = base / "related_images" / f"{stem}_pcd"
        opt2_dir = pcd.parent
        sidecar_dir = rel_dir if rel_dir.is_dir() else opt2_dir
        sidecars = sorted(p for p in sidecar_dir.glob("*.json"))
        if sidecar_dir == rel_dir and not sidecars:
            warnings.append(f"{stem}: related_images directory exists without calibration JSON sidecars")
        for sc in sidecars:
            data = json.loads(sc.read_text(encoding="utf-8"))
            if "intrinsic_matrix" in data:
                k = np.asarray(data["intrinsic_matrix"], dtype=np.float64)
                if k.shape != (3, 3) or not np.all(np.isfinite(k)):
                    raise ValueError(f"{sc.name}: intrinsic_matrix must be a finite 3x3 matrix")
                if abs(float(np.linalg.det(k))) <= 1e-6:
                    raise ValueError(f"{sc.name}: intrinsic_matrix is singular / not invertible")
            if "extrinsic_matrix" in data:
                e = np.asarray(data["extrinsic_matrix"], dtype=np.float64)
                if e.shape not in {(3, 4), (4, 4)} or not np.all(np.isfinite(e)):
                    raise ValueError(f"{sc.name}: extrinsic_matrix must be a finite 3x4 or 4x4 matrix")
            # Confirm paired context image exists alongside sidecar (.jpg/.png/.jpeg).
            img_stem = sc.name[: -len(".json")]
            if not (sidecar_dir / img_stem).is_file():
                raise ValueError(f"{sc.name}: missing matching contextual image {img_stem!r}")
    return warnings
