from types import SimpleNamespace

import pytest

from cvat_harness.config import BackendSpec
from cvat_harness.cvat_adapter import CvatSdkAdapter, build_adapter


def _plain(value):
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "to_dict"):
        return _plain(value.to_dict())
    return value


class FakeTask:
    def __init__(self):
        self.labels = [{"id": 7, "name": "cube", "attributes": [
            {"id": 9, "name": "needs_review"}, {"id": 10, "name": "confidence"},
            {"id": 11, "name": "source"}, {"id": 12, "name": "run_id"},
            {"id": 13, "name": "track_id"},
        ]}]
        self.shapes = [
            {"id": 1, "frame": 0, "label_id": 7, "type": "rectangle", "points": [1, 2, 8, 9],
             "attributes": []},
            {"id": 2, "frame": 1, "label_id": 7, "type": "rectangle", "points": [3, 4, 10, 12],
             "attributes": [{"spec_id": 9, "value": "true"}, {"spec_id": 10, "value": "0.91"},
                            {"spec_id": 11, "value": "vlm_boxes"}, {"spec_id": 12, "value": "run-a"}]},
        ]

    def get_labels(self):
        return self.labels

    def get_annotations(self):
        return {"shapes": self.shapes}

    def update_annotations(self, patch, create_params=None):
        deleted = set(patch.get("deleted_annotation_ids", []))
        self.shapes = [s for s in self.shapes if s["id"] not in deleted]
        for item in create_params or []:
            shape = _plain(item)
            shape["attributes"] = _plain(shape.get("attributes") or [])
            shape["id"] = max((s["id"] for s in self.shapes), default=0) + 1
            self.shapes.append(shape)


def adapter_for(task):
    adapter = CvatSdkAdapter.__new__(CvatSdkAdapter)
    adapter.client = SimpleNamespace(tasks=SimpleNamespace(retrieve=lambda task_id: task))
    adapter.ground_truth_task_id = None
    adapter.ground_truth_job_id = None
    return adapter


def test_sdk_adapter_decodes_attributes_and_snapshots_owned_drafts():
    task = FakeTask()
    adapter = adapter_for(task)
    shapes = adapter.existing_shapes(12, 1)
    assert shapes[0]["label"] == "cube"
    assert shapes[0]["attributes"] == {
        "needs_review": "true", "confidence": "0.91", "source": "vlm_boxes", "run_id": "run-a"
    }
    snap = adapter.snapshot(12)
    assert [s["id"] for s in snap[1][0]] == [2]
    assert [s["id"] for s in snap[1][1]] == [2]


def test_sdk_adapter_writes_attributes_and_undo_preserves_human_shapes():
    task = FakeTask()
    adapter = adapter_for(task)
    before = adapter.save_state(12)
    adapter.write_shapes(12, 2, [{"label": "cube", "box": [4, 5, 14, 18], "attributes": {
        "needs_review": True, "confidence": 0.7, "source": "vlm_boxes", "run_id": "run-b",
        "track_id": "track-1",
    }}])
    new = task.shapes[-1]
    assert new["type"] == "rectangle" and new["label_id"] == 7
    assert {a["spec_id"]: a["value"] for a in new["attributes"]} == {
        9: "true", 10: "0.7", 11: "vlm_boxes", 12: "run-b", 13: "track-1"
    }

    adapter.restore_state(12, before)
    assert [s["id"] for s in task.shapes if s["id"] == 1] == [1]  # human shape is untouched
    assert len(task.shapes) == 2  # one human shape and the original managed draft
    assert any(any(a.get("spec_id") == 12 and a.get("value") == "run-a" for a in s["attributes"])
               for s in task.shapes)


def test_sdk_adapter_resolves_environment_tokens(monkeypatch):
    captured = {}

    class Adapter:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("cvat_harness.cvat_adapter.CvatSdkAdapter", Adapter)
    monkeypatch.setenv("CVAT_TEST_TOKEN", "secret-value")
    build_adapter(BackendSpec("sdk", {"host": "http://cvat", "token": "${CVAT_TEST_TOKEN}"}))
    assert captured == {"host": "http://cvat", "token": "secret-value"}
    monkeypatch.delenv("CVAT_TEST_TOKEN")
    with pytest.raises(ValueError, match="CVAT_TEST_TOKEN"):
        build_adapter(BackendSpec("sdk", {"host": "http://cvat", "token": "${CVAT_TEST_TOKEN}"}))
