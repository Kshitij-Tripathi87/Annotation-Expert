"""Day 2 acceptance tests: server-owned 2,000+ frame runs, restart, cancel, occlusion, metrics."""
from __future__ import annotations

import secrets
import threading
import time
from pathlib import Path

import numpy as np
import yaml
from fastapi.testclient import TestClient

from inspection.cube.registry import load_registry
from inspection.cube.server_runner import ServerRunner
from inspection.cube.worker import Worker, app


class _StreamingScene:
    """Generates frames on demand (O(1) memory) with motion, occlusion, and reappearance."""

    def __init__(
        self,
        total_frames: int,
        width: int = 128,
        height: int = 96,
        box_w: int = 22,
        box_h: int = 22,
        occluded_range: tuple[int, int] = (500, 540),
    ):
        self.total_frames = total_frames
        self.width = width
        self.height = height
        self.box_w = box_w
        self.box_h = box_h
        self.occluded_range = occluded_range
        self.frames_generated = 0
        self._bg = np.random.default_rng(7).integers(20, 55, size=(height, width), dtype=np.uint8)
        patch_rng = np.random.default_rng(42)
        self._patch = patch_rng.integers(140, 250, size=(box_h, box_w), dtype=np.uint8)
        self._patch[:3, :] = 255
        self._patch[:, :3] = 10

    def box_at(self, idx: int) -> list[int] | None:
        if self.occluded_range[0] <= idx <= self.occluded_range[1]:
            return None
        # Smooth bounded oscillation across the frame.
        span_x = self.width - self.box_w - 20
        span_y = self.height - self.box_h - 20
        x = 10 + int((idx * 3) % (2 * span_x))
        if x > 10 + span_x:
            x = 10 + 2 * span_x - (x - 10)
        y = 10 + int((idx * 2) % (2 * span_y))
        if y > 10 + span_y:
            y = 10 + 2 * span_y - (y - 10)
        return [x, y, x + self.box_w, y + self.box_h]

    def frame(self, source_id: str, idx: int) -> np.ndarray:
        self.frames_generated += 1
        img = self._bg.copy()
        box = self.box_at(idx)
        if box is not None:
            x1, y1, x2, y2 = box
            img[y1:y2, x1:x2] = self._patch
        return img.astype(np.float32)

    def reference(self, source_id: str, start: int, end: int) -> dict[int, list[int] | None]:
        return {i: self.box_at(i) for i in range(start, end + 1)}


def _build_env(tmp_path: Path, total_frames: int = 2050, occluded_range: tuple[int, int] = (500, 540)):
    scene = _StreamingScene(total_frames=total_frames, occluded_range=occluded_range)
    tok1 = secrets.token_urlsafe(32)
    tok2 = secrets.token_urlsafe(32)
    cfg_path = tmp_path / "approved_jobs.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "approved-jobs.v1",
                "cvat": {"origin": "https://app.cvat.ai"},
                "sources": [
                    {
                        "id": "long-video-stream",
                        "width": scene.width,
                        "height": scene.height,
                        "frame_count": total_frames,
                    }
                ],
                "operators": [
                    {"id": "op-one", "cvat_user_id": "101", "token_env": "OP_ONE_TOKEN"},
                    {"id": "op-two", "cvat_user_id": "202", "token_env": "OP_TWO_TOKEN"},
                ],
                "jobs": [
                    {
                        "id": "long-job",
                        "display_name": "Long inspection stream",
                        "task_id": 9001,
                        "job_id": 9101,
                        "operator_ids": ["op-one"],
                        "source_id": "long-video-stream",
                        "frame_start": 0,
                        "frame_end": total_frames - 1,
                        "operations": ["track_selected_part"],
                        "enabled": True,
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    registry = load_registry(cfg_path, {"OP_ONE_TOKEN": tok1, "OP_TWO_TOKEN": tok2})
    return scene, registry, tok1, tok2


def test_day2_server_owned_2050_frames_with_occlusion_and_metrics(tmp_path: Path):
    total = 2050
    scene, registry, tok1, tok2 = _build_env(tmp_path, total_frames=total, occluded_range=(500, 540))
    db_path = tmp_path / "server.db"
    runner = ServerRunner(
        db_path,
        scene.frame,
        reference_provider=scene.reference,
        min_score=0.68,
        reacquire_score=0.72,
        search_margin=12,
        lost_margin=32,
    )
    worker = Worker(tmp_path, db_path, registry, server_runner=runner, verify_source_pixels=False)
    client = TestClient(app(worker))
    h1 = {"Authorization": f"Bearer {tok1}"}
    h2 = {"Authorization": f"Bearer {tok2}"}

    job = client.get("/v1/jobs/long-job", headers=h1).json()
    ctx = client.post(
        "/v1/contexts",
        headers=h1,
        json={"job_id": "long-job", "config_digest": registry.config_digest},
    ).json()

    seed = scene.box_at(0)
    start_res = client.post(
        "/v1/jobs/long-job/server-runs",
        headers=h1,
        json={
            "context_id": ctx["context_id"],
            "config_digest": registry.config_digest,
            "source_digest": job["source_digest"],
            "start_frame": 0,
            "selection": seed,
            "command": "Track this part through the remaining frames.",
        },
    )
    assert start_res.status_code == 202
    run_id = start_res.json()["run_id"]
    assert start_res.json()["server_owned"] is True
    assert start_res.json()["write_to_cvat"] is False

    # Idempotent duplicate submission returns the exact same run_id.
    dup = client.post(
        "/v1/jobs/long-job/server-runs",
        headers=h1,
        json={
            "context_id": ctx["context_id"],
            "config_digest": registry.config_digest,
            "source_digest": job["source_digest"],
            "start_frame": 0,
            "selection": seed,
            "command": "Track this part through the remaining frames.",
        },
    )
    assert dup.status_code == 202
    assert dup.json()["run_id"] == run_id

    # Cross-operator polling & cancellation rejected.
    assert client.get(f"/v1/server-runs/{run_id}", headers=h2).status_code == 403
    assert client.post(f"/v1/server-runs/{run_id}/cancel", headers=h2).status_code == 403

    # Server finishes on its own even with no client connected.
    assert runner.wait(run_id, timeout=120.0), "server run timed out"

    final = client.get(f"/v1/server-runs/{run_id}?include_proposals=false", headers=h1).json()
    assert final["status"] == "complete"
    assert final["processed_frames"] == total
    assert final["last_frame"] == total - 1
    assert final["write_to_cvat"] is False

    metrics = final["metrics"]
    assert metrics is not None
    assert metrics["scored_frames"] == total
    assert metrics["occlusion_frames_flagged"] == 41  # frames 500..540 inclusive
    assert metrics["longest_lost_streak"] == 41
    assert metrics["recovery_events"] >= 1
    assert metrics["mean_box_iou"] > 0.99
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["true_negatives"] == 41

    # Verify paginated proposal access during/after run.
    occ_page = client.get(f"/v1/server-runs/{run_id}?offset=500&limit=5", headers=h1).json()
    assert all(p["box"] is None and p["state"] == "review_required" for p in occ_page["proposals"])
    rec_page = client.get(f"/v1/server-runs/{run_id}?offset=541&limit=1", headers=h1).json()
    assert rec_page["proposals"][0]["box"] is not None
    assert rec_page["proposals"][0]["state"] == "recovered"


def test_day2_restart_resume_equals_clean_run(tmp_path: Path):
    total = 120
    scene_clean, registry, _, _ = _build_env(tmp_path, total_frames=total, occluded_range=(40, 50))
    op = registry.operators["op-one"]
    job = registry.jobs["long-job"]
    seed = scene_clean.box_at(0)

    clean_runner = ServerRunner(tmp_path / "clean.db", scene_clean.frame, reference_provider=scene_clean.reference)
    clean_run = clean_runner.start_run(
        op, job, "ctx-clean-0000000000001", registry.config_digest, 0, seed,
        "Track the selected part.", "track_selected_part", async_exec=False,
    )
    clean_full = clean_runner.status(clean_run["run_id"], op, limit=500)

    # Simulate hard crash after frame 59 (stop inside a fresh ServerRunner).
    scene_res = _StreamingScene(total_frames=total, occluded_range=(40, 50))
    interrupted_db = tmp_path / "resume.db"

    class _CrashAfterFrame(RuntimeError):
        pass

    crashed = {"done": False}

    def crash_hook(run_id: str, idx: int) -> None:
        if idx == 59 and not crashed["done"]:
            crashed["done"] = True
            raise _CrashAfterFrame("simulated power loss")

    runner1 = ServerRunner(
        interrupted_db, scene_res.frame, reference_provider=scene_res.reference, step_hook=crash_hook
    )
    started = runner1.start_run(
        op, job, "ctx-resume-000000000001", registry.config_digest, 0, seed,
        "Track the selected part.", "track_selected_part", async_exec=False,
    )
    assert started["status"] == "failed"
    assert started["processed_frames"] == 60
    assert started["last_frame"] == 59

    # New ServerRunner instance on the same SQLite DB resumes cleanly from frame 60.
    runner2 = ServerRunner(interrupted_db, scene_res.frame, reference_provider=scene_res.reference)
    resumed = runner2.resume(started["run_id"], op, async_exec=False)
    assert resumed["status"] == "complete"
    assert resumed["processed_frames"] == total
    resumed_full = runner2.status(started["run_id"], op, limit=500)

    assert resumed_full["proposals"] == clean_full["proposals"]
    assert resumed_full["metrics"] == clean_full["metrics"]


def test_day2_graceful_cancellation_halts_between_frames(tmp_path: Path):
    total = 200
    scene, registry, tok1, _ = _build_env(tmp_path, total_frames=total, occluded_range=(999, 1000))
    reached = threading.Event()
    proceed = threading.Event()

    def slow_hook(run_id: str, idx: int) -> None:
        if idx == 15:
            reached.set()
            proceed.wait(timeout=10.0)

    db_path = tmp_path / "cancel.db"
    runner = ServerRunner(db_path, scene.frame, step_hook=slow_hook)
    worker = Worker(tmp_path, db_path, registry, server_runner=runner, verify_source_pixels=False)
    client = TestClient(app(worker))
    h1 = {"Authorization": f"Bearer {tok1}"}

    job = client.get("/v1/jobs/long-job", headers=h1).json()
    ctx = client.post(
        "/v1/contexts",
        headers=h1,
        json={"job_id": "long-job", "config_digest": registry.config_digest},
    ).json()
    run_id = client.post(
        "/v1/jobs/long-job/server-runs",
        headers=h1,
        json={
            "context_id": ctx["context_id"],
            "config_digest": registry.config_digest,
            "source_digest": job["source_digest"],
            "start_frame": 0,
            "selection": scene.box_at(0),
            "command": "Track the selected part.",
        },
    ).json()["run_id"]

    assert reached.wait(timeout=10.0)
    cancel_res = client.post(f"/v1/server-runs/{run_id}/cancel", headers=h1)
    assert cancel_res.status_code == 200
    proceed.set()
    assert runner.wait(run_id, timeout=10.0)

    status = client.get(f"/v1/server-runs/{run_id}?include_proposals=false", headers=h1).json()
    assert status["status"] == "cancelled"
    assert 16 <= status["processed_frames"] < total

    # Resuming a cancelled run finishes the remaining frames cleanly.
    res = client.post(f"/v1/server-runs/{run_id}/resume", headers=h1)
    assert res.status_code == 202
    assert runner.wait(run_id, timeout=30.0)
    done = client.get(f"/v1/server-runs/{run_id}?include_proposals=false", headers=h1).json()
    assert done["status"] == "complete"
    assert done["processed_frames"] == total
    # Small sanity sleep not needed; verify events recorded cancel + resume + complete.
    event_names = [e["event"] for e in runner.events(run_id, registry.operators["op-one"])]
    assert "cancel_requested" in event_names
    assert "cancelled" in event_names
    assert "resume_requested" in event_names
    assert event_names[-1] == "complete"
    assert time.time() > done["created"]
