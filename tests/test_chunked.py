import numpy as np
import pytest

from cvat_harness.backends.stub import StubColorProposer
from cvat_harness.cvat_adapter import MockCVAT
from cvat_harness.pipeline import Harness
from cvat_harness.storage import Store


class AcceptVerifier:
    """Chunking tests isolate linking/write-back from the deliberately sloppy stub models."""

    def verify(self, req):
        return {"class": req.candidate_class, "is_whole_object": True, "boundary_quality": "good",
                "occluded": False, "confidence": 0.95, "reason": "deterministic test verifier"}


def moving_crate_video(n_frames=8, size=64):
    """One crate moving 1 px/frame: deterministic, no other classes, crosses chunk boundaries."""
    frames = []
    for t in range(n_frames):
        img = np.full((size, size, 3), 205, dtype=np.uint8)
        img[16:32, 8 + t:24 + t] = (150, 90, 40)       # crate from example_org.yaml
        frames.append(img)
    return frames


@pytest.fixture
def task(cfg):
    proposer = StubColorProposer(cfg, dilate=0, box_jitter=0, flip_rate=0)
    h = Harness(cfg, Store("sqlite:///:memory:"), proposers=[proposer], verifier=AcceptVerifier())
    a = MockCVAT()
    a.add_task(1, moving_crate_video())
    return h, a


def track_at(a, frame):
    shapes = a.tasks[1]["predicted"][frame]
    assert len(shapes) == 1
    return shapes[0]["attributes"]["track_id"]


def test_chunks_write_and_track_ids_survive_boundary(task):
    h, a = task
    out = h.run_task_chunked(a, 1, chunk_frames=4)
    m = out["metrics"]
    assert m["chunked"] and m["chunk_frames"] == 4 and m["frames"] == 8
    assert [c["range"] for c in m["chunks"]] == [[0, 3], [4, 7]]
    assert all(c["written"] for c in m["chunks"])
    assert m["completed_chunks"] == [[0, 3], [4, 7]]
    assert not m["stopped_early"]
    assert track_at(a, 3) == track_at(a, 4) == track_at(a, 7)   # stitched across the boundary
    assert m["chunks"][0]["tracks"][0]["label"] == "crate"


def test_rejected_chunk_writes_nothing(task):
    h, a = task
    seen = []

    def gate(info):
        seen.append(info["range"])
        return "reject" if info["range"] == [0, 3] else "approve"

    out = h.run_task_chunked(a, 1, chunk_frames=4, on_chunk=gate)
    assert seen == [[0, 3], [4, 7]]
    assert not set(range(4)) & set(a.tasks[1]["predicted"])       # frames 0-3 untouched
    assert set(range(4, 8)) <= set(a.tasks[1]["predicted"])
    assert out["chunks"][0]["decision"] == "reject" and not out["chunks"][0]["written"]
    assert out["metrics"]["completed_chunks"] == [[4, 7]]


def test_stop_then_resume_skips_approved_chunks_and_keeps_track_id(task):
    h, a = task
    state = {}

    def stop_at_second(info):
        return "approve" if info["range"] == [0, 3] else "stop"

    first = h.run_task_chunked(a, 1, chunk_frames=4, on_chunk=stop_at_second, state=state)
    assert first["metrics"]["stopped_early"]
    assert state["done"] == [[0, 3]]
    assert set(a.tasks[1]["predicted"]) == set(range(4))
    first_track = track_at(a, 3)

    seen = []

    def approve(info):
        seen.append(info["range"])
        return True                                            # bool accepted as approve

    second = h.run_task_chunked(a, 1, chunk_frames=4, on_chunk=approve, state=state)
    assert seen == [[4, 7]]                                    # approved chunk not reprocessed
    assert not second["metrics"]["stopped_early"]
    assert state["done"] == [[0, 3], [4, 7]]
    assert set(a.tasks[1]["predicted"]) == set(range(8))
    assert track_at(a, 4) == first_track                       # resume seed is the approved chunk


def test_stop_mid_chunk_is_not_marked_done(task):
    h, a = task
    calls = {"n": 0}

    def should_stop():
        calls["n"] += 1
        return calls["n"] > 6                                  # stops inside the second chunk

    state = {}
    out = h.run_task_chunked(a, 1, chunk_frames=4, should_stop=should_stop, state=state)
    assert out["metrics"]["stopped_early"]
    assert state["done"] == [[0, 3]]                           # partial chunk will be reprocessed
    resumed = h.run_task_chunked(a, 1, chunk_frames=4, state=state)
    assert resumed["metrics"]["frames"] == 4                   # only the unfinished chunk
    assert state["done"] == [[0, 3], [4, 7]]


def test_invalid_chunk_decision_and_size(task):
    h, a = task
    with pytest.raises(ValueError):
        h.run_task_chunked(a, 1, chunk_frames=0)
    with pytest.raises(ValueError):
        h.run_task_chunked(a, 1, chunk_frames=4, on_chunk=lambda info: "yolo")
