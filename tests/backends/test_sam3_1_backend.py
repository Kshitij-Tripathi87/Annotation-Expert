from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from cvat_harness.backends.sam3_1 import (
    CheckpointRef,
    Sam3Backend,
    Sam3BackendConfig,
    SamBackendError,
)


def checkpoint(tmp_path: Path, name: str) -> CheckpointRef:
    path = tmp_path / name
    path.write_bytes(b"qualified-test-checkpoint")
    return CheckpointRef(
        path=str(path),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


class FakeImageProcessor:
    def __init__(self):
        self.prompts = []
        self.threshold = None

    def set_image(self, image):
        return {"image_size": image.size, "masks": None, "scores": None}

    def add_geometric_prompt(self, *, box, label, state):
        self.prompts.append((box, label))
        return state

    def set_text_prompt(self, prompt, state):
        assert prompt == "safety helmet"
        state["masks"] = np.zeros((2, 1, 12, 16), dtype=bool)
        state["masks"][0, 0, 2:8, 3:10] = True
        state["masks"][1, 0, 1:4, 1:4] = True
        state["scores"] = np.array([0.93, 0.2], dtype=np.float32)
        return state


class FakeVideoPredictor:
    def __init__(self):
        self.requests = []
        self.closed = []

    def handle_request(self, request):
        self.requests.append(request)
        if request["type"] == "start_session":
            return {"session_id": "session-1"}
        if request["type"] == "add_prompt":
            return {
                "frame_index": request["frame_index"],
                "outputs": {
                    "out_obj_ids": np.array([7]),
                    "out_binary_masks": np.pad(
                        np.ones((1, 5, 6), dtype=bool),
                        ((0, 0), (2, 5), (3, 7)),
                    ),
                },
            }
        if request["type"] == "close_session":
            self.closed.append(request["session_id"])
            return {"is_success": True}
        raise AssertionError(request)

    def handle_stream_request(self, request):
        yield {
            "frame_index": 3,
            "outputs": {
                "out_obj_ids": np.array([7, 9]),
                "out_binary_masks": np.stack([
                    np.pad(np.ones((2, 3), dtype=bool), ((1, 5), (2, 7))),
                    np.pad(np.ones((3, 2), dtype=bool), ((4, 2), (8, 5))),
                ]),
            },
        }

    def shutdown(self):
        pass


def test_image_segmentation_uses_signed_checkpoint_and_returns_mask_candidates(tmp_path):
    ref = checkpoint(tmp_path, "sam3-image.pt")
    processor = FakeImageProcessor()
    backend = Sam3Backend(
        Sam3BackendConfig(
            workspace_root=str(tmp_path),
            image_checkpoint=ref,
            device="cpu",
        ),
        image_runtime_factory=lambda _cfg, path: processor,
    )

    image = np.zeros((12, 16, 3), dtype=np.uint8)
    proposals = backend.segment_image(
        image,
        prompt="safety helmet",
        label="helmet",
        positive_box=(2, 1, 12, 10),
        negative_box=(0, 0, 2, 2),
    )

    assert len(proposals) == 1
    assert proposals[0].source == "sam3_image"
    assert proposals[0].label == "helmet"
    assert proposals[0].score == pytest.approx(0.93)
    assert proposals[0].mask.shape == (12, 16)
    assert proposals[0].model_box == (3, 2, 10, 8)
    assert processor.prompts[0][1] is True
    assert processor.prompts[1][1] is False
    assert processor.prompts[0][0] == pytest.approx([0.4375, 0.4583333333, 0.625, 0.75])


def test_bad_checkpoint_digest_fails_before_model_factory_is_called(tmp_path):
    ref = checkpoint(tmp_path, "bad-digest.pt")
    bad_ref = CheckpointRef(path=ref.path, sha256="0" * 64)
    invoked = []
    backend = Sam3Backend(
        Sam3BackendConfig(
            workspace_root=str(tmp_path),
            image_checkpoint=bad_ref,
            device="cpu",
        ),
        image_runtime_factory=lambda *_: invoked.append(True),
    )

    with pytest.raises(SamBackendError, match="does not match"):
        backend.segment_image(
            np.zeros((4, 4, 3), dtype=np.uint8),
            prompt="object",
            label="object",
        )
    assert invoked == []


def test_video_session_prompt_propagation_and_close_use_official_request_contract(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    video_resource = workspace / "clip.mp4"
    video_resource.write_bytes(b"fake-video")
    video_ref = checkpoint(tmp_path, "sam3.1-multiplex.pt")
    predictor = FakeVideoPredictor()
    backend = Sam3Backend(
        Sam3BackendConfig(
            workspace_root=str(workspace),
            video_checkpoint=video_ref,
            device="cuda",
        ),
        video_predictor_factory=lambda _cfg, path: predictor,
    )

    session_id = backend.start_video_session(video_resource)
    seed = backend.add_video_prompt(
        session_id,
        frame_index=2,
        text="forklift",
        object_id=7,
        box=(10, 20, 30, 60),
        image_width=100,
        image_height=100,
    )
    propagated = list(backend.propagate_video(
        session_id,
        direction="forward",
        start_frame_index=2,
        max_frames=20,
    ))
    backend.close_video_session(session_id)

    assert session_id == "session-1"
    assert seed[0].frame_index == 2
    assert seed[0].object_id == 7
    assert seed[0].box == (3, 2, 9, 7)
    assert [item.object_id for item in propagated] == [7, 9]
    assert [item.frame_index for item in propagated] == [3, 3]
    assert all(item.score is None and item.requires_review for item in propagated)
    assert predictor.requests[0]["type"] == "start_session"
    prompt_request = predictor.requests[1]
    assert prompt_request["type"] == "add_prompt"
    assert prompt_request["bounding_box_labels"] == [1]
    assert prompt_request["bounding_boxes"][0] == pytest.approx([0.2, 0.4, 0.2, 0.4])
    assert predictor.closed == ["session-1"]


def test_video_resource_must_be_inside_the_assigned_workspace(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"fake-video")
    ref = checkpoint(tmp_path, "sam3.1.pt")
    invoked = []
    backend = Sam3Backend(
        Sam3BackendConfig(
            workspace_root=str(workspace),
            video_checkpoint=ref,
            device="cuda",
        ),
        video_predictor_factory=lambda *_: invoked.append(True),
    )

    with pytest.raises(PermissionError, match="assigned workspace"):
        backend.start_video_session(outside)
    assert invoked == []


def test_sam31_video_is_not_silently_faked_on_cpu(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    video_path = workspace / "clip.mp4"
    video_path.write_bytes(b"video")
    ref = checkpoint(tmp_path, "sam3.1.pt")
    invoked = []
    backend = Sam3Backend(
        Sam3BackendConfig(
            workspace_root=str(workspace),
            video_checkpoint=ref,
            device="cpu",
        ),
        video_predictor_factory=lambda *_: invoked.append(True),
    )

    with pytest.raises(SamBackendError, match="requires a CUDA worker"):
        backend.start_video_session(video_path)
    assert invoked == []
