"""Cross-platform portable segmentation and video-tracking worker (Mode A: works without VLM/LLM).

Runs identically on AWS (EC2 GPU / AgentCore) and On-Premises Enterprise Kubernetes/Linux or
Windows dev workstations:
- Direct Python internal tool contract (no MCP dependency).
- Checkpoint SHA-256 and license verification (never auto-downloads models).
- Manifest & input-frame SHA-256 verification with EXIF normalization and pixel-budget caps.
- Lossless RLE masks, tight bounding boxes, and hole-preserving polygon fidelity guard.
- Cross-platform exclusive journal locking (fcntl on POSIX, msvcrt on Windows).
- Pause, Stop, Replay, Resume, and divergent-replay blocking.
- Read-only outputs (``review_required=True``, ``coverage_verified=False``); never writes CVAT.
"""
from __future__ import annotations

import enum
import hashlib
import json
import os
import re
import sqlite3
import tempfile
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..geometry import mask_geometry

MAX_FRAMES_PER_WINDOW = 300
MAX_TOTAL_FRAMES = 5000
MAX_PIXELS = 1920 * 1080
MAX_OBJECTS = 16
MAX_IMAGE_BYTES = 12_000_000
MAX_SEQUENCE_PIXELS = 250_000_000

TOOL_CONCEPT_TRACK = "inspect_concept_track.v1"
TOOL_SELECTED_TRACK = "track_selected_object.v1"
REGISTERED_PORTABLE_TOOLS = frozenset({TOOL_CONCEPT_TRACK, TOOL_SELECTED_TRACK})
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SAFE_JOB_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SAFE_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _-]{0,63}$")


class ExecutionMode(str, enum.Enum):
    MODE_A_NO_VLM = "mode_a_no_vlm"
    MODE_B_LLM_ASSISTED = "mode_b_llm_assisted"
    MODE_C_MULTIMODAL = "mode_c_multimodal"


class WorkerConflictError(RuntimeError):
    """Raised on divergent replay or concurrent journal lock ownership."""


def _canonical_digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ValueError(message)


@dataclass(frozen=True)
class CheckpointPin:
    model_id: str
    version: str
    sha256: str
    license: str
    weights_path: Path | None = None
    require_single_gpu: bool = False
    provenance: str = "pinned_checkpoint"

    def verify(self) -> None:
        _require(bool(self.model_id and self.version), "model_id and version are required")
        _require(bool(SHA256_RE.fullmatch(self.sha256)), "Valid 64-hex checkpoint sha256 required")
        _require(bool(self.license and self.license.strip()), "License identifier required")
        if self.weights_path is not None:
            p = Path(self.weights_path)
            _require(p.exists() and p.is_file(), f"Checkpoint weights not found: {p}")
            h = hashlib.sha256()
            with p.open("rb") as f:
                while chunk := f.read(1024 * 1024):
                    h.update(chunk)
            _require(h.hexdigest() == self.sha256, "Checkpoint weight SHA-256 mismatch")
        if self.require_single_gpu:
            import torch

            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("Expose exactly one CUDA GPU to this portable worker")


@contextmanager
def _exclusive_journal_lock(lock_path: Path):
    """Cross-platform non-blocking exclusive file lock (POSIX fcntl / Windows msvcrt)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise WorkerConflictError("Journal already owned by another worker") from exc
            try:
                yield
            finally:
                try:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        else:
            import fcntl

            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise WorkerConflictError("Journal already owned by another worker") from exc
            try:
                yield
            finally:
                try:
                    fcntl.flock(handle, fcntl.LOCK_UN)
                except OSError:
                    pass


def validate_portable_request(request: dict[str, Any], manifest: dict[str, Any]) -> None:
    _require(isinstance(request, dict) and "tool" in request and "label" in request, "Invalid tool request")
    tool = request["tool"]
    _require(tool in REGISTERED_PORTABLE_TOOLS, f"Unregistered portable tool: {tool!r}")
    _require(request["label"] == manifest["label"], "Requested label does not match approved manifest label")
    if tool == TOOL_SELECTED_TRACK:
        seed_box = request.get("seed_box")
        _require(
            isinstance(seed_box, list) and len(seed_box) == 4 and all(type(v) is int for v in seed_box)
            and seed_box[0] < seed_box[2] and seed_box[1] < seed_box[3],
            "track_selected_object.v1 requires a valid integer seed_box [x1, y1, x2, y2]",
        )


@contextmanager
def stage_verified_manifest(manifest_path: str | Path) -> Iterator[tuple[dict[str, Any], Path, tuple[int, int]]]:
    """Verify manifest schema, frame digests, EXIF orientation, dimensions, and pixel budgets."""
    mpath = Path(manifest_path)
    _require(mpath.stat().st_size <= 2_000_000, "Manifest exceeds 2MB size limit")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    _require(isinstance(manifest, dict), "Manifest must be a JSON object")
    required = {"version", "job", "label", "frames", "source_policy"}
    _require(required <= set(manifest), f"Manifest missing required keys: {sorted(required - set(manifest))}")
    _require(manifest["version"] == 1, "Manifest version must be 1")
    _require(
        manifest["source_policy"] in ("approved_public_inspection", "approved_enterprise_inspection"),
        f"Unsupported source_policy: {manifest['source_policy']!r}",
    )
    _require(isinstance(manifest["job"], str) and bool(SAFE_JOB_RE.fullmatch(manifest["job"])), "Invalid job ID")
    _require(
        isinstance(manifest["label"], str) and bool(SAFE_LABEL_RE.fullmatch(manifest["label"])),
        "Invalid approved concept label",
    )
    frames = manifest["frames"]
    _require(isinstance(frames, list) and 1 <= len(frames) <= MAX_TOTAL_FRAMES, "Invalid frame count")

    root = mpath.parent.resolve()
    size: tuple[int, int] | None = None
    total_pixels = 0
    with tempfile.TemporaryDirectory(prefix="pvh-portable-") as tmp:
        tmp_dir = Path(tmp)
        for i, entry in enumerate(frames):
            _require(isinstance(entry, dict) and {"file", "sha256"} <= set(entry), "Invalid frame entry")
            expected = str(entry["sha256"])
            _require(bool(SHA256_RE.fullmatch(expected)), "Invalid frame SHA-256")
            rel = str(entry["file"])
            src = (root / rel).resolve()
            _require(root in src.parents or src.parent == root, f"Frame path escapes manifest dir: {rel!r}")
            with src.open("rb") as f:
                data = f.read(MAX_IMAGE_BYTES + 1)
            _require(len(data) <= MAX_IMAGE_BYTES, "Frame exceeds size limit")
            _require(hashlib.sha256(data).hexdigest() == expected, f"Frame {i} SHA-256 digest mismatch")

            with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as img:
                w, h = img.size
                _require(0 < w * h <= MAX_PIXELS, "Frame dimensions exceed MAX_PIXELS")
                _require(img.getexif().get(274, 1) == 1, "EXIF orientation must be normalized")
                total_pixels += w * h
                _require(total_pixels <= MAX_SEQUENCE_PIXELS, "Sequence pixel budget exceeded")
                _require(size is None or size == (w, h), "Mixed frame dimensions in manifest")
                size = (w, h)
            ext = src.suffix.lower() or ".jpg"
            (tmp_dir / f"{i:06d}{ext}").write_bytes(data)
        yield manifest, tmp_dir, size or (0, 0)


def review_frame(
    frame_index: int,
    ids: np.ndarray,
    masks: np.ndarray,
    size: tuple[int, int],
    source_sha256: str,
    label: str,
) -> dict[str, Any]:
    """Build verified, read-only geometry proposals from native binary masks."""
    w, h = size
    _require(ids.ndim == 1 and ids.dtype.kind in "iu" and len(ids) <= MAX_OBJECTS, "Invalid or excessive object IDs")
    _require(masks.dtype == np.bool_ and masks.shape == (len(ids), h, w), "Masks must be boolean (N, H, W)")
    identities = [int(v) for v in ids]
    _require(len(set(identities)) == len(identities) and all(0 <= v < 2**53 for v in identities), "Duplicate track IDs")

    proposals: list[dict[str, Any]] = []
    for idx in np.argsort(ids):
        if not masks[idx].any():
            continue
        geom = mask_geometry(masks[idx])
        proposals.append(
            {
                "track_id": f"sam3-{int(ids[idx])}",
                "label": label,
                "geometry": geom,
                "review_required": True,
            }
        )
    return {
        "frame": frame_index,
        "source_sha256": source_sha256,
        "proposals": proposals,
        "state": "review_required",
        "coverage_verified": False,
        "reason": "unverified_model_output" if proposals else "no_independent_coverage",
    }


BackendFactory = Callable[[Path, dict[str, Any], dict[str, Any], tuple[int, int], int], Iterator[tuple[int, np.ndarray, np.ndarray]]]


def run_portable_worker(
    manifest_path: str | Path,
    journal_path: str | Path,
    request: dict[str, Any],
    backend_factory: BackendFactory,
    checkpoint: CheckpointPin,
    *,
    stop: Callable[[], bool] = lambda: False,
    window_size: int = MAX_FRAMES_PER_WINDOW,
    execution_mode: ExecutionMode = ExecutionMode.MODE_A_NO_VLM,
) -> dict[str, Any]:
    """Execute read-only concept or seeded segmentation/tracking with durable checkpoints."""
    checkpoint.verify()
    jpath = Path(journal_path).resolve()
    with _exclusive_journal_lock(jpath.with_suffix(jpath.suffix + ".lock")):
        with stage_verified_manifest(manifest_path) as (manifest, staged_dir, size):
            validate_portable_request(request, manifest)
            scope = _canonical_digest(
                {
                    "manifest_job": manifest["job"],
                    "label": manifest["label"],
                    "frames": manifest["frames"],
                    "request": request,
                    "checkpoint_sha256": checkpoint.sha256,
                    "model_id": checkpoint.model_id,
                    "model_version": checkpoint.version,
                    "worker_version": 1,
                }
            )
            with closing(sqlite3.connect(jpath, timeout=30)) as db, db:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS portable_scope(id INTEGER PRIMARY KEY CHECK (id=1), scope TEXT NOT NULL, mode TEXT NOT NULL, status TEXT NOT NULL)"
                )
                db.execute(
                    "CREATE TABLE IF NOT EXISTS portable_frames(idx INTEGER PRIMARY KEY, payload TEXT NOT NULL)"
                )
                row = db.execute("SELECT scope, status FROM portable_scope WHERE id=1").fetchone()
                if row is not None and row[0] != scope:
                    raise WorkerConflictError(
                        "Divergent replay blocked: journal belongs to a different manifest, request, or model digest"
                    )
                if row is None:
                    db.execute(
                        "INSERT INTO portable_scope(id, scope, mode, status) VALUES(1, ?, ?, 'running')",
                        (scope, execution_mode.value),
                    )
                else:
                    db.execute("UPDATE portable_scope SET status='running' WHERE id=1")

                done_frames = {
                    int(r[0]) for r in db.execute("SELECT idx FROM portable_frames").fetchall()
                }
                total_frames = len(manifest["frames"])
                frame_shas = [str(e["sha256"]) for e in manifest["frames"]]
                next_start = max(done_frames) + 1 if done_frames else 0
                stopped_early = False

                if next_start < total_frames:
                    # Stream bounded windows from next unfinished frame so 2,000+ frames resume seamlessly.
                    for win_start in range(next_start, total_frames, max(1, min(window_size, MAX_FRAMES_PER_WINDOW))):
                        if stop():
                            stopped_early = True
                            break
                        stream = backend_factory(staged_dir, manifest, request, size, win_start)
                        for frame_idx, ids, masks in stream:
                            if frame_idx in done_frames:
                                continue
                            if frame_idx >= total_frames:
                                break
                            reviewed = review_frame(
                                frame_idx, ids, masks, size, frame_shas[frame_idx], manifest["label"]
                            )
                            db.execute(
                                "INSERT INTO portable_frames(idx, payload) VALUES(?, ?)",
                                (frame_idx, json.dumps(reviewed)),
                            )
                            db.commit()
                            done_frames.add(frame_idx)
                            if stop():
                                stopped_early = True
                                break
                        if stopped_early:
                            break

                status = "paused" if stopped_early or len(done_frames) < total_frames else "complete"
                db.execute("UPDATE portable_scope SET status=? WHERE id=1", (status,))
                results = [
                    json.loads(r[0])
                    for r in db.execute("SELECT payload FROM portable_frames ORDER BY idx ASC").fetchall()
                ]
                return {
                    "job": manifest["job"],
                    "tool": request["tool"],
                    "execution_mode": execution_mode.value,
                    "requires_vlm": False,
                    "status": status,
                    "processed_frames": len(results),
                    "total_frames": total_frames,
                    "scope_digest": scope,
                    "model": {"id": checkpoint.model_id, "version": checkpoint.version, "sha256": checkpoint.sha256},
                    "write_to_cvat": False,
                    "frames": results,
                }
