"""Qualification tests for the cross-platform portable SAM3/tracking worker and geometry tools."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cvat_harness.geometry import (
    decode_mask_rle,
    encode_mask_rle,
    mask_geometry,
    mask_to_polygon,
)
from cvat_harness.workers.portable_sam3_worker import (
    CheckpointPin,
    ExecutionMode,
    WorkerConflictError,
    run_portable_worker,
)


def _create_manifest(root: Path, n_frames: int = 16, width: int = 120, height: int = 90) -> Path:
    entries = []
    for i in range(n_frames):
        arr = np.full((height, width, 3), 24, dtype=np.uint8)
        arr[20:60, 20 + i : 55 + i] = 220
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=92)
        raw = buf.getvalue()
        fname = f"f_{i:04d}.jpg"
        (root / fname).write_bytes(raw)
        entries.append({"file": fname, "sha256": hashlib.sha256(raw).hexdigest()})
    mpath = root / "manifest.json"
    mpath.write_text(
        json.dumps(
            {
                "version": 1,
                "job": "visp-portable-test",
                "label": "cube",
                "source_policy": "approved_public_inspection",
                "frames": entries,
            }
        ),
        encoding="utf-8",
    )
    return mpath


def _pin(tmp_path: Path) -> CheckpointPin:
    weights = tmp_path / "sam3_stub.safetensors"
    weights.write_bytes(b"pinned-sam3-weights-v1")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    return CheckpointPin(
        model_id="sam3-video",
        version="3.1.0",
        sha256=digest,
        license="Apache-2.0",
        weights_path=weights,
        require_single_gpu=False,
    )


def _fixture_backend(staged_dir: Path, manifest: dict, request: dict, size: tuple[int, int], win_start: int):
    w, h = size
    total = len(manifest["frames"])
    for idx in range(win_start, min(total, win_start + 300)):
        mask = np.zeros((1, h, w), dtype=bool)
        mask[0, 20:60, 20 + (idx % 10) : 55 + (idx % 10)] = True
        yield idx, np.asarray([1], dtype=np.int64), mask


def test_rle_roundtrip_and_hole_disconnected_polygon_guard():
    # Solid rectangle -> lossless RLE round-trip AND valid polygon with IoU >= 0.98
    solid = np.zeros((80, 100), dtype=bool)
    solid[15:55, 20:70] = True
    rle = encode_mask_rle(solid)
    assert np.array_equal(decode_mask_rle(rle), solid)
    geom = mask_geometry(solid)
    assert geom["bbox_xyxy"] == [20, 15, 70, 55]
    assert geom["polygon"] is not None and geom["polygon_raster_iou"] >= 0.98

    # Mask with an interior hole -> NEVER drops the hole; polygon must be None!
    with_hole = solid.copy()
    with_hole[28:40, 35:50] = False
    poly_h, _ = mask_to_polygon(with_hole)
    assert poly_h is None
    assert np.array_equal(decode_mask_rle(encode_mask_rle(with_hole)), with_hole)

    # Disconnected regions -> polygon must be None so parts are retained in RLE
    split = np.zeros((80, 100), dtype=bool)
    split[10:25, 10:25] = True
    split[45:60, 60:80] = True
    poly_s, _ = mask_to_polygon(split)
    assert poly_s is None


def test_portable_worker_mode_a_without_vlm_pause_resume_and_divergent_block(tmp_path: Path):
    mpath = _create_manifest(tmp_path, n_frames=16)
    pin = _pin(tmp_path)
    journal = tmp_path / "portable.db"
    req = {"tool": "inspect_concept_track.v1", "label": "cube"}

    # Pause after 5 frames.
    calls = {"n": 0}

    def stop_at_5() -> bool:
        calls["n"] += 1
        return calls["n"] >= 6

    paused = run_portable_worker(
        mpath, journal, req, _fixture_backend, pin, stop=stop_at_5, execution_mode=ExecutionMode.MODE_A_NO_VLM
    )
    assert paused["execution_mode"] == "mode_a_no_vlm"
    assert paused["requires_vlm"] is False
    assert paused["write_to_cvat"] is False
    assert paused["status"] == "paused"
    assert paused["processed_frames"] == 5

    # Resume finishes remaining frames without duplicating frames 0..4.
    done = run_portable_worker(mpath, journal, req, _fixture_backend, pin)
    assert done["status"] == "complete"
    assert done["processed_frames"] == 16
    assert [f["frame"] for f in done["frames"]] == list(range(16))
    assert all(f["state"] == "review_required" and f["coverage_verified"] is False for f in done["frames"])

    # Divergent replay (different request / tool) must be blocked!
    with pytest.raises(WorkerConflictError, match="Divergent replay"):
        run_portable_worker(
            mpath, journal, {"tool": "track_selected_object.v1", "label": "cube", "seed_box": [10, 10, 40, 40]},
            _fixture_backend, pin,
        )


def test_portable_worker_rejects_tampered_frame_unauthorized_tool_and_runs_2050_seeded_frames(tmp_path: Path):
    mpath = _create_manifest(tmp_path / "s2" if not (tmp_path / "s2").exists() else tmp_path, n_frames=4) if False else None
    sub = tmp_path / "seq"
    sub.mkdir()
    mpath = _create_manifest(sub, n_frames=4)
    pin = _pin(tmp_path)

    # Unauthorized tool rejected.
    with pytest.raises(ValueError, match="Unregistered portable tool"):
        run_portable_worker(mpath, tmp_path / "j1.db", {"tool": "shell_exec", "label": "cube"}, _fixture_backend, pin)

    # Tampered frame image rejected by SHA-256 verification.
    (sub / "f_0002.jpg").write_bytes(b"corrupted-bytes")
    with pytest.raises(ValueError, match="SHA-256 digest mismatch"):
        run_portable_worker(mpath, tmp_path / "j2.db", {"tool": "inspect_concept_track.v1", "label": "cube"}, _fixture_backend, pin)

    # Seeded 2,050-frame streaming track_selected_object.v1 (without writing 2,050 JPEGs via fast tiny frames)
    long_dir = tmp_path / "long2050"
    long_dir.mkdir()
    tiny_buf = io.BytesIO()
    Image.fromarray(np.full((32, 32, 3), 50, dtype=np.uint8)).save(tiny_buf, format="JPEG")
    tiny_raw = tiny_buf.getvalue()
    tiny_sha = hashlib.sha256(tiny_raw).hexdigest()
    (long_dir / "shared.jpg").write_bytes(tiny_raw)
    long_m = long_dir / "manifest.json"
    long_m.write_text(
        json.dumps(
            {
                "version": 1,
                "job": "long-seeded-2050",
                "label": "cube",
                "source_policy": "approved_enterprise_inspection",
                "frames": [{"file": "shared.jpg", "sha256": tiny_sha} for _ in range(2050)],
            }
        ),
        encoding="utf-8",
    )

    out = run_portable_worker(
        long_m,
        tmp_path / "long.db",
        {"tool": "track_selected_object.v1", "label": "cube", "seed_box": [4, 4, 16, 16]},
        _fixture_backend,
        pin,
    )
    assert out["status"] == "complete"
    assert out["processed_frames"] == 2050
