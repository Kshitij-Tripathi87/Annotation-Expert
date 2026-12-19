"""Live CVAT Cloud canary test (skipped unless CVAT_CANARY_ENABLED=1 with real scoped credentials)."""
from __future__ import annotations

import os

import pytest


@pytest.mark.skipif(
    os.environ.get("CVAT_CANARY_ENABLED") != "1",
    reason="Live CVAT Cloud canary requires CVAT_CANARY_ENABLED=1, CVAT_HOST, CVAT_TOKEN, and disposable job IDs",
)
def test_live_cvat_cloud_canary():
    host = os.environ["CVAT_HOST"]
    token = os.environ["CVAT_TOKEN"]
    task_id = int(os.environ["CVAT_CANARY_TASK_ID"])
    from cvat_harness.cvat_adapter import CvatSdkAdapter

    adapter = CvatSdkAdapter(host=host, token=token)
    before = adapter.snapshot(task_id)
    assert isinstance(before, dict)
