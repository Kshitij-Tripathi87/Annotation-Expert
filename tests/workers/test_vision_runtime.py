from __future__ import annotations

import numpy as np
import pytest

from cvat_harness.types import RawCandidate
from cvat_harness.workers.vision_runtime import Sam3MaskProposer, VisionModelIdentity


class FakeSamImageBackend:
    def __init__(self):
        self.calls = []

    def segment_image(self, image, *, prompt, label, positive_box=None, negative_box=None):
        self.calls.append((prompt, label, image.shape))
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[2:6, 3:9] = True
        return [RawCandidate(mask=mask, score=0.91, label=label, source="fake-sam")]


def test_sam_proposer_uses_authoritative_cvAT_labels_and_emits_review_masks():
    backend = FakeSamImageBackend()
    proposer = Sam3MaskProposer(
        backend,
        VisionModelIdentity("sam3-image", "qualified-v1"),
    )
    image = np.zeros((12, 16, 3), dtype=np.uint8)

    proposals = proposer(image, 7, {
        "organization_id": "org-1",
        "project_id": "project-1",
        "run_id": "run-1",
        "task_id": 10,
        "job_id": 20,
        "frame_start": 0,
        "frame_end": 12,
        "classes": [],
        "label_names": ["helmet", "vest"],
    })

    assert len(proposals) == 2
    assert [call[0] for call in backend.calls] == ["helmet", "vest"]
    assert all(item["decision"] == "review" for item in proposals)
    assert all(item["provenance"] == "local_model" for item in proposals)
    assert all(item["model_id"] == "sam3-image" for item in proposals)
    assert all(item["mask"].shape == image.shape[:2] for item in proposals)
    assert all(item["box"] == [3, 2, 9, 6] for item in proposals)


def test_sam_proposer_refuses_to_guess_labels_or_prompt_without_cvat_context():
    proposer = Sam3MaskProposer(
        FakeSamImageBackend(),
        VisionModelIdentity("sam3-image", "qualified-v1"),
    )
    with pytest.raises(ValueError, match="No CVAT label names"):
        proposer(np.zeros((8, 8, 3), dtype=np.uint8), 0, {
            "organization_id": "org-1",
            "project_id": "project-1",
            "run_id": "run-1",
            "task_id": 10,
            "job_id": 20,
            "frame_start": 0,
            "frame_end": 0,
            "classes": [],
            "label_names": [],
        })
