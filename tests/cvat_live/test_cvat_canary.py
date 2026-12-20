"""Live CVAT Cloud / self-hosted acceptance tests (skipped unless CVAT_CANARY_ENABLED=1).

Separates read-only sample project perception from disposable write/readback/safe-undo checks.
"""
from __future__ import annotations

import os
import uuid

import pytest


def _require_live_env(*names: str) -> dict[str, str]:
    if os.environ.get("CVAT_CANARY_ENABLED") != "1":
        pytest.skip(
            "Live CVAT Cloud canary requires CVAT_CANARY_ENABLED=1, CVAT_HOST, CVAT_TOKEN, and disposable job IDs"
        )
    out: dict[str, str] = {}
    for name in names:
        val = os.environ.get(name, "").strip()
        if not val:
            pytest.skip(f"Missing required live canary env var: {name}")
        out[name] = val
    return out


def test_live_cvat_sample_project_readonly_perceive():
    env = _require_live_env("CVAT_HOST", "CVAT_TOKEN", "CVAT_CANARY_TASK_ID")
    from cvat_harness.cvat_adapter import CvatSdkAdapter
    from cvat_harness.datasets.validators import inspect_and_normalize_thermal

    adapter = CvatSdkAdapter(host=env["CVAT_HOST"], token=env["CVAT_TOKEN"])
    task_id = int(env["CVAT_CANARY_TASK_ID"])
    before = adapter.snapshot(task_id)
    meta = adapter.inspect_task_metadata(task_id)
    assert meta["frame_count"] > 0
    frame0 = adapter.get_frame(task_id, 0)
    info = inspect_and_normalize_thermal(frame0)
    assert info.normalized_u8.shape[:2] == frame0.shape[:2]
    after = adapter.snapshot(task_id)
    assert before == after  # Read-only guarantee: zero mutations on sample project.


def test_live_cvat_disposable_canary_write_readback_and_safe_undo():
    env = _require_live_env("CVAT_HOST", "CVAT_TOKEN", "CVAT_DISPOSABLE_TASK_ID")
    from cvat_harness.cvat_adapter import CvatSdkAdapter

    adapter = CvatSdkAdapter(host=env["CVAT_HOST"], token=env["CVAT_TOKEN"])
    task_id = int(env["CVAT_DISPOSABLE_TASK_ID"])
    meta = adapter.inspect_task_metadata(task_id)
    if not meta["writable_canary"]:
        pytest.skip(
            f"Disposable task {task_id} lacks required harness attributes: {meta['missing_harness_attributes']}"
        )
    label = meta["labels"][0]
    run_id = f"canary-{uuid.uuid4().hex[:8]}"
    created = adapter.create_draft_shapes(
        task_id,
        [
            {
                "frame": 0,
                "label": label,
                "type": "rectangle",
                "points": [10.0, 10.0, 40.0, 40.0],
                "attributes": {
                    "run_id": run_id,
                    "source": "agent",
                    "needs_review": True,
                    "confidence": "0.91",
                    "track_id": "t0",
                },
            }
        ],
    )
    assert len(created) == 1
    sid = int(created[0]["id"])
    readback = [r for r in adapter.read_annotations(task_id, 0) if r.get("id") == sid]
    assert len(readback) == 1
    saved = adapter.save_state(task_id)
    adapter.restore_state(task_id, [s for s in saved if int(getattr(s, "id", -1) if not isinstance(s, dict) else s.get("id", -1)) != sid])
    adapter.delete_annotations_by_ids(task_id, [sid])
    assert not any(r.get("id") == sid for r in adapter.read_annotations(task_id, 0))
